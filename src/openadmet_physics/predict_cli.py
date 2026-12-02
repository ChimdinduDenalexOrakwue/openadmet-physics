#!/usr/bin/env python3
"""OpenADMET-PhysNet Reproducible CLI & Mechanistic Drug-Safety Scorer.

Provides:
  - `inspect`: Summarize curated datasets, zero-leakage audits, and benchmark metrics.
  - `featurize --smiles <SMILES>`: Compute full mechanistic pKa microspecies, LogD7.4,
    CYP heme-Fe ligation accessibility, SOM/TDI/DILI structural alerts, and 3D ETKDGv3
    hERG/CYP2D6/CYP2C9 pharmacophore geometry for any molecule.
  - `predict --smiles <SMILES> [--smiles ...]`: Run trained physics-augmented ADMET
    safety models (saved during training) and print calibrated risk scores + mechanistic
    biophysical flags (basic amine pKa, hERG Cavalli triad, unhindered heme-Fe N, TDI alerts).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

from .curate_datasets import canonicalize_smiles
from .featurizers import smiles_to_maplight_fp, smiles_to_rdkit2d_mqn
from .physics_features import featurize_single_smiles

MODEL_DIR = ROOT / "results" / "cli_models"
RES_DIR = ROOT / "results"
CUR_DIR = ROOT / "data" / "curated"


def mechanistic_flags(phys: Dict[str, float]) -> List[str]:
    flags = []
    if phys.get("phys_est_basic_pka_max", 0.0) >= 7.5 and phys.get("phys_logp", 0.0) >= 2.5:
        flags.append(
            f"HIGH_BASIC_AMINE_HERG_CYP2D6_RISK (est_pKa={phys['phys_est_basic_pka_max']:.1f}, "
            f"f_cat_pH7.4={phys['phys_frac_cation_ph74']:.2f}, LogP={phys['phys_logp']:.2f})"
        )
    if phys.get("p3d_herg_cavalli_triad", 0.0) > 0.5:
        flags.append("3D_HERG_CAVALLI_PHARMACOPHORE_TRIAD_PRESENT")
    if phys.get("phys_n_unhindered_heme_N", 0.0) >= 1.0:
        flags.append(
            f"CYP_TYPE2_UNHINDERED_HEME_LIGAND (n_unhindered_sp2_N={int(phys['phys_n_unhindered_heme_N'])})"
        )
    if phys.get("phys_n_tdi_alert_classes", 0.0) >= 1.0:
        flags.append(f"CYP_TDI_REACTIVE_METABOLITE_ALERT (classes={int(phys['phys_n_tdi_alert_classes'])})")
    if phys.get("phys_n_dili_alert_classes", 0.0) >= 1.0:
        flags.append(f"DILI_STRUCTURAL_ALERT (classes={int(phys['phys_n_dili_alert_classes'])})")
    if phys.get("phys_cyp1a2_planarity_idx", 0.0) >= 1.8 and phys.get("p3d_pbf", 1.0) <= 0.35:
        flags.append(f"CYP1A2_PLANAR_SANDWICH_RISK (PBF={phys.get('p3d_pbf', 0.0):.2f} A)")
    if phys.get("phys_frac_anion_ph74", 0.0) >= 0.5 and phys.get("phys_logp", 0.0) >= 2.0:
        flags.append(f"CYP2C9_ARG108_ANIONIC_BINDING_RISK (est_acid_pKa={phys['phys_est_acidic_pka_min']:.1f})")
    if phys.get("phys_softspot_x_logp", 0.0) >= 15.0:
        flags.append(
            f"HIGH_OXIDATIVE_CLEARANCE_SOFTSPOT_LOAD (SOM={int(phys['phys_total_metabolic_softspots'])}, LogP={phys['phys_logp']:.2f})"
        )
    if not flags:
        flags.append("LOW_MECHANISTIC_STRUCTURAL_LIABILITY")
    return flags


def cmd_featurize(smiles_list: List[str], as_json: bool = False):
    out = []
    for raw in smiles_list:
        can, scaf = canonicalize_smiles(raw)
        if can is None:
            out.append({"input_smiles": raw, "error": "Invalid SMILES"})
            continue
        phys = featurize_single_smiles((can, True))
        rec = {
            "input_smiles": raw,
            "canonical_smiles": can,
            "scaffold": scaf,
            "est_basic_pka_max": round(float(phys["phys_est_basic_pka_max"]), 2),
            "est_acidic_pka_min": round(float(phys["phys_est_acidic_pka_min"]), 2),
            "est_logD_pH74": round(float(phys["phys_est_logd_ph74"]), 2),
            "frac_cation_pH74": round(float(phys["phys_frac_cation_ph74"]), 3),
            "frac_anion_pH74": round(float(phys["phys_frac_anion_ph74"]), 3),
            "herg_cat_lipo_idx": round(float(phys["phys_herg_cat_lipo_idx"]), 2),
            "n_unhindered_heme_N": int(phys["phys_n_unhindered_heme_N"]),
            "n_metabolic_softspots": int(phys["phys_total_metabolic_softspots"]),
            "n_tdi_alerts": int(phys["phys_n_tdi_alert_classes"]),
            "n_dili_alerts": int(phys["phys_n_dili_alert_classes"]),
            "p3d_pbf_planarity_A": round(float(phys["p3d_pbf"]), 3) if np.isfinite(phys["p3d_pbf"]) else None,
            "p3d_herg_cavalli_triad": bool(phys["p3d_herg_cavalli_triad"] > 0.5) if np.isfinite(phys["p3d_herg_cavalli_triad"]) else False,
            "mechanistic_flags": mechanistic_flags(phys),
        }
        out.append(rec)
    if as_json:
        print(json.dumps(out, indent=2))
    else:
        for r in out:
            print(f"\nSMILES: {r.get('canonical_smiles', r['input_smiles'])}")
            if "error" in r:
                print("  ERROR:", r["error"])
                continue
            print(
                f"  pKa(base)={r['est_basic_pka_max']} | pKa(acid)={r['est_acidic_pka_min']} | "
                f"LogD7.4={r['est_logD_pH74']} | f_cat7.4={r['frac_cation_pH74']} | "
                f"Heme_N(unhindered)={r['n_unhindered_heme_N']} | SOM={r['n_metabolic_softspots']} | "
                f"TDI_alerts={r['n_tdi_alerts']} | DILI_alerts={r['n_dili_alerts']} | PBF={r['p3d_pbf_planarity_A']}"
            )
            print("  Flags:", "; ".join(r["mechanistic_flags"]))


def cmd_predict(smiles_list: List[str], as_json: bool = False):
    bundle_p = MODEL_DIR / "openadmet_deploy_models.joblib"
    if not bundle_p.exists():
        cwd_bundle = Path.cwd() / "results" / "cli_models" / "openadmet_deploy_models.joblib"
        if cwd_bundle.exists():
            bundle_p = cwd_bundle
    if not bundle_p.exists():
        print(f"Deploy model bundle not found at {bundle_p}. Run `python -m openadmet_physics.train_deploy_models` first.", file=sys.stderr)
        sys.exit(1)
    bundle = joblib.load(bundle_p)
    phys_cols = bundle["phys_cols"]
    models = bundle["models"]

    valid_idx, can_list, phys_rows = [], [], []
    results = []
    for i, raw in enumerate(smiles_list):
        can, scaf = canonicalize_smiles(raw)
        if can is None:
            results.append({"input_smiles": raw, "error": "Invalid SMILES"})
            continue
        p = featurize_single_smiles((can, True))
        valid_idx.append(i)
        can_list.append(can)
        phys_rows.append(p)
        results.append({
            "input_smiles": raw,
            "canonical_smiles": can,
            "scaffold": scaf,
            "mechanistic_flags": mechanistic_flags(p),
            "predictions": {},
        })

    if can_list:
        X_map = smiles_to_maplight_fp(can_list, include_rdkit_fp=True)
        X_rdk, _ = smiles_to_rdkit2d_mqn(can_list)
        X_rdk = np.nan_to_num(X_rdk, nan=0.0, posinf=0.0, neginf=0.0)
        X_phys = np.array([[float(r.get(c, 0.0)) for c in phys_cols] for r in phys_rows], dtype=np.float32)
        X_phys = np.nan_to_num(X_phys, nan=0.0, posinf=0.0, neginf=0.0)
        X = np.hstack([X_map, X_rdk, X_phys])

        for ep_name, info in models.items():
            clf = info["model"]
            if info["task"] == "classification":
                pred = clf.predict_proba(X)[:, 1]
                for k, orig_i in enumerate(valid_idx):
                    results[orig_i]["predictions"][ep_name] = round(float(pred[k]), 4)
            else:
                pred = clf.predict(X)
                if info.get("transform") == "log1p":
                    pred = np.expm1(np.clip(pred, -5, 10))
                elif info.get("transform") == "log10p1":
                    pred = np.maximum(0.0, 10.0 ** np.clip(pred, -2, 6) - 1.0)
                for k, orig_i in enumerate(valid_idx):
                    results[orig_i]["predictions"][ep_name] = round(float(pred[k]), 3)

    if as_json:
        print(json.dumps(results, indent=2))
    else:
        for r in results:
            print(f"\n=== {r.get('canonical_smiles', r['input_smiles'])} ===")
            if "error" in r:
                print("  ERROR:", r["error"])
                continue
            for ep, val in r["predictions"].items():
                print(f"  {ep:34s}: {val}")
            print("  Mechanistic Flags:", "; ".join(r["mechanistic_flags"]))


def cmd_inspect():
    sum_p = RES_DIR / "benchmark_summary.json"
    if not sum_p.exists():
        cwd_sum = Path.cwd() / "results" / "benchmark_summary.json"
        if cwd_sum.exists():
            sum_p = cwd_sum
    if not sum_p.exists():
        print("benchmark_summary.json not yet generated.")
        return
    d = json.loads(sum_p.read_text())
    print(f"Engine: {d['engine']} | Benchmarks: {d['total_benchmarks']} | Endpoints: {d['total_endpoints']} | Zero-Leakage: {d['zero_leakage_verified']}")
    for tag, b in d["benchmarks"].items():
        for tcol, td in b["targets"].items():
            m = td["primary_metric"]
            full = td["models"]["OpenADMET_PhysNet_Full"]
            ml = td["models"]["MapLight_GBDT"]
            print(
                f"  {tag:40s} | {tcol:28s} | {m:8s} | MapLight={ml['test']:.4f} | "
                f"PhysNet={full['test']:.4f} {full['ci_95']}"
            )


def main():
    ap = argparse.ArgumentParser(description="OpenADMET-PhysNet Drug-Safety & Metabolic Liability CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inspect", help="Display verified benchmark summary")
    p_feat = sub.add_parser("featurize", help="Compute mechanistic physics & 3D pharmacophore features")
    p_feat.add_argument("--smiles", nargs="+", required=True)
    p_feat.add_argument("--json", action="store_true")
    p_pred = sub.add_parser("predict", help="Predict CYP/hERG/PXR/DILI/Clearance liabilities")
    p_pred.add_argument("--smiles", nargs="+", required=True)
    p_pred.add_argument("--json", action="store_true")

    args = ap.parse_args()
    if args.cmd == "inspect":
        cmd_inspect()
    elif args.cmd == "featurize":
        cmd_featurize(args.smiles, as_json=args.json)
    elif args.cmd == "predict":
        cmd_predict(args.smiles, as_json=args.json)


if __name__ == "__main__":
    main()
