#!/usr/bin/env python3
"""Train lightweight, self-contained deployable physics-augmented ADMET liability
models for the OpenADMET-PhysNet CLI (`python -m openadmet_physics.predict_cli predict --smiles ...`).

Trained strictly on the curated training splits (NEVER touching test splits),
combining MapLight multi-resolution fingerprints + RDKit2D/MQN + our 144 mechanistic
2D/3D physics descriptors (pKa microspecies, LogD7.4, CYP heme-Fe ligation, SOM/TDI
alerts, 3D Cavalli/CYP pharmacophores).
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from .featurizers import smiles_to_maplight_fp, smiles_to_rdkit2d_mqn

ROOT = Path(__file__).resolve().parents[2]
CUR = ROOT / "data" / "curated"
FEAT = ROOT / "data" / "features"
MODEL_DIR = ROOT / "results" / "cli_models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DEPLOY_SPECS = [
    ("CYP1A2_Inhibition_prob", "tdc/CYP1A2_Veith_train.parquet", "Y", "classification", None),
    ("CYP2C9_Inhibition_prob", "tdc/CYP2C9_Veith_train.parquet", "Y", "classification", None),
    ("CYP2C19_Inhibition_prob", "tdc/CYP2C19_Veith_train.parquet", "Y", "classification", None),
    ("CYP2D6_Inhibition_prob", "tdc/CYP2D6_Veith_train.parquet", "Y", "classification", None),
    ("CYP3A4_Inhibition_prob", "tdc/CYP3A4_Veith_train.parquet", "Y", "classification", None),
    ("CYP1A2_pIC50_OpenADMET", "openadmet/cyp_inhibition_train.parquet", "CYP1A2_pIC50_direct_inhibition", "regression", None),
    ("CYP2C9_pIC50_OpenADMET", "openadmet/cyp_inhibition_train.parquet", "CYP2C9_pIC50_direct_inhibition", "regression", None),
    ("CYP2D6_pIC50_OpenADMET", "openadmet/cyp_inhibition_train.parquet", "CYP2D6_pIC50_direct_inhibition", "regression", None),
    ("CYP3A4_pIC50_OpenADMET", "openadmet/cyp_inhibition_train.parquet", "CYP3A4_pIC50_direct_inhibition", "regression", None),
    ("CYP2D6_TDI_prob", "openadmet/cyp_tdi_train.parquet", "CYP2D6_is_TDI", "classification", None),
    ("CYP3A4_TDI_prob", "openadmet/cyp_tdi_train.parquet", "CYP3A4_is_TDI", "classification", None),
    ("hERG_Block_prob_TDC", "tdc/hERG_train.parquet", "Y", "classification", None),
    ("hERG_Block_prob_Karim", "tdc/hERG_Karim_train.parquet", "Y", "classification", None),
    ("DILI_Risk_prob", "tdc/DILI_train.parquet", "Y", "classification", None),
    ("PXR_pEC50_OpenADMET", "openadmet/pxr_induction_train.parquet", "pEC50", "regression", None),
    ("Clearance_Microsome_AZ_mL_min_g", "tdc/Clearance_Microsome_AZ_train.parquet", "Y", "regression", "log1p"),
    ("Clearance_Hepatocyte_AZ_uL_min_1e6", "tdc/Clearance_Hepatocyte_AZ_train.parquet", "Y", "regression", "log1p"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="Optional endpoint names to refresh inside existing bundle")
    args = ap.parse_args()
    only_set = set(args.only) if args.only else None

    t0 = time.time()
    phys_df = pd.read_parquet(FEAT / "master_physics_3d.parquet").drop_duplicates("can_smiles").set_index("can_smiles")
    phys_cols = [c for c in phys_df.columns if c not in ("mol_id", "_valid")]

    out_p = MODEL_DIR / "openadmet_deploy_models.joblib"
    models = joblib.load(out_p)["models"] if (only_set is not None and out_p.exists()) else {}
    for ep_name, rel_p, tcol, task, transform in DEPLOY_SPECS:
        if only_set is not None and ep_name not in only_set:
            continue
        df = pd.read_parquet(CUR / rel_p)
        df = df[df[tcol].notna()].reset_index(drop=True)
        smis = df["can_smiles"].tolist()
        y = df[tcol].values.astype(np.float64)
        if transform == "log1p":
            y = np.log1p(np.clip(y, 0.0, None))
        elif transform == "log10p1":
            y = np.log10(np.clip(y, 0.0, None) + 1.0)

        X_map = smiles_to_maplight_fp(smis, include_rdkit_fp=True)
        X_rdk, _ = smiles_to_rdkit2d_mqn(smis)
        X_rdk = np.nan_to_num(X_rdk, nan=0.0, posinf=0.0, neginf=0.0)
        X_phys = np.nan_to_num(phys_df.reindex(smis)[phys_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        X = np.hstack([X_map, X_rdk, X_phys])

        is_small = len(df) < 1600
        params = dict(
            n_estimators=550 if not is_small else 350,
            learning_rate=0.03,
            num_leaves=31 if not is_small else 15,
            min_child_samples=20 if not is_small else 10,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.35,
            reg_alpha=0.5,
            reg_lambda=2.0,
            n_jobs=int(os.environ.get("OMP_NUM_THREADS", "2")),
            random_state=42,
            verbose=-1,
        )
        sw = None
        std_col = f"{tcol}_std"
        if std_col in df.columns:
            s = np.nan_to_num(df[std_col].values.astype(np.float64), nan=0.25)
            sw = np.clip(1.0 / (1.0 + (s / 0.35) ** 2), 0.25, 1.0)

        if task == "classification":
            m = lgb.LGBMClassifier(**params)
            m.fit(X, y.astype(int), sample_weight=sw)
        else:
            m = lgb.LGBMRegressor(**params)
            m.fit(X, y, sample_weight=sw)
        models[ep_name] = {"model": m, "task": task, "transform": transform, "n_train": int(len(df))}
        print(f"[DEPLOY] Trained {ep_name:36s} (n={len(df):5d}, task={task})", flush=True)

    joblib.dump({"phys_cols": phys_cols, "models": models}, out_p, compress=3)
    print(f"[DEPLOY] Saved {len(models)} CLI models -> {out_p} ({out_p.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
