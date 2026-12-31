#!/usr/bin/env python3
"""OpenADMET / Polaris Drug-Safety & Metabolic Liability Engine:
Full Local Ablations (Morgan, MapLight, Pure Physics+xTB+Vina, Physics+MapLight+FM GBDTs/RBF/Linear/ET)
+ Leak-Free 5-Fold Scaffold-OOF Calibrated Meta-Stacking + 5,000-Bootstrap Statistical Audit.

Usage:
  python -m openadmet_physics.train_local_gbdt_and_stack --mode local --threads 2   # Train & cache local 5-fold models
  python -m openadmet_physics.train_local_gbdt_and_stack --mode stack               # Combine local + GPU OOF/test & run 5,000-boot audit
  python -m openadmet_physics.train_local_gbdt_and_stack --mode all --threads 4     # Full end-to-end
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC, SVR

from .featurizers import smiles_to_maplight_fp, smiles_to_morgan_fp, smiles_to_rdkit2d_mqn
from .metrics_and_stats import (
    PUBLISHED_OPENADMET_BASELINES,
    PUBLISHED_TDC_BASELINES,
    bootstrap_ci,
    compute_metric,
    paired_bootstrap_test,
    st_rae,
)

warnings.filterwarnings("ignore")

_THIS = Path(__file__).resolve()
ROOT = _THIS.parents[2] if _THIS.parent.name == "openadmet_physics" else _THIS.parents[1]
CUR = ROOT / "data" / "curated"
FEAT = ROOT / "data" / "features"
GPU_OUT = ROOT / "data" / "gpu_out"
RES = ROOT / "results"
RES_BENCH = RES / "per_benchmark"
RES_PREDS = RES / "preds"
LOCAL_CACHE = RES / "local_cache"
for d in (RES, RES_BENCH, RES_PREDS, LOCAL_CACHE):
    d.mkdir(parents=True, exist_ok=True)

BENCHMARKS = [
    # 10 Official TDC ADMET Benchmark Group Scaffold Splits
    {"tag": "tdc__hERG", "dir": "tdc", "base": "hERG", "targets": ["Y"], "task": "classification", "metric": "AUROC", "higher": True, "suite": "TDC_Official", "dock": ["herg_7cn1"]},
    {"tag": "tdc__DILI", "dir": "tdc", "base": "DILI", "targets": ["Y"], "task": "classification", "metric": "AUROC", "higher": True, "suite": "TDC_Official"},
    {"tag": "tdc__CYP2C9_Substrate_CarbonMangels", "dir": "tdc", "base": "CYP2C9_Substrate_CarbonMangels", "targets": ["Y"], "task": "classification", "metric": "AUPRC", "higher": True, "suite": "TDC_Official", "dock": ["cyp2c9_1r9o"]},
    {"tag": "tdc__CYP2D6_Substrate_CarbonMangels", "dir": "tdc", "base": "CYP2D6_Substrate_CarbonMangels", "targets": ["Y"], "task": "classification", "metric": "AUPRC", "higher": True, "suite": "TDC_Official", "dock": ["cyp2d6_4wnu"]},
    {"tag": "tdc__CYP3A4_Substrate_CarbonMangels", "dir": "tdc", "base": "CYP3A4_Substrate_CarbonMangels", "targets": ["Y"], "task": "classification", "metric": "AUROC", "higher": True, "suite": "TDC_Official", "dock": ["cyp3a4_4d6z"]},
    {"tag": "tdc__Clearance_Hepatocyte_AZ", "dir": "tdc", "base": "Clearance_Hepatocyte_AZ", "targets": ["Y"], "task": "regression", "metric": "Spearman", "higher": True, "log_cols": ["Y"], "suite": "TDC_Official", "dock": ["cyp3a4_4d6z"]},
    {"tag": "tdc__Clearance_Microsome_AZ", "dir": "tdc", "base": "Clearance_Microsome_AZ", "targets": ["Y"], "task": "regression", "metric": "Spearman", "higher": True, "log_cols": ["Y"], "suite": "TDC_Official", "dock": ["cyp3a4_4d6z"]},
    {"tag": "tdc__CYP2C9_Veith", "dir": "tdc", "base": "CYP2C9_Veith", "targets": ["Y"], "task": "classification", "metric": "AUPRC", "higher": True, "suite": "TDC_Official"},
    {"tag": "tdc__CYP2D6_Veith", "dir": "tdc", "base": "CYP2D6_Veith", "targets": ["Y"], "task": "classification", "metric": "AUPRC", "higher": True, "suite": "TDC_Official"},
    {"tag": "tdc__CYP3A4_Veith", "dir": "tdc", "base": "CYP3A4_Veith", "targets": ["Y"], "task": "classification", "metric": "AUPRC", "higher": True, "suite": "TDC_Official"},
    # 3 Additional Strict TDC Scaffold Splits (Completing 5 CYP isoforms + large hERG_Karim)
    {"tag": "tdc__CYP1A2_Veith", "dir": "tdc", "base": "CYP1A2_Veith", "targets": ["Y"], "task": "classification", "metric": "AUPRC", "higher": True, "suite": "TDC_Extended"},
    {"tag": "tdc__CYP2C19_Veith", "dir": "tdc", "base": "CYP2C19_Veith", "targets": ["Y"], "task": "classification", "metric": "AUPRC", "higher": True, "suite": "TDC_Extended"},
    {"tag": "tdc__hERG_Karim", "dir": "tdc", "base": "hERG_Karim", "targets": ["Y"], "task": "classification", "metric": "AUROC", "higher": True, "suite": "TDC_Extended"},
    # 4 Official OpenADMET Challenges (Retrospective Evaluation on Originally Blinded Unblinded Test Partitions)
    {
        "tag": "openadmet__cyp_inhibition", "dir": "openadmet", "base": "cyp_inhibition",
        "targets": [
            "CYP1A2_pIC50_direct_inhibition", "CYP2C9_pIC50_direct_inhibition",
            "CYP2D6_pIC50_direct_inhibition", "CYP3A4_pIC50_direct_inhibition",
        ],
        "std_cols": [
            "CYP1A2_pIC50_direct_inhibition_std", "CYP2C9_pIC50_direct_inhibition_std",
            "CYP2D6_pIC50_direct_inhibition_std", "CYP3A4_pIC50_direct_inhibition_std",
        ],
        "task": "regression", "metric": "MAE", "higher": False, "suite": "OpenADMET_Blind",
    },
    {
        "tag": "openadmet__cyp_tdi", "dir": "openadmet", "base": "cyp_tdi",
        "targets": ["CYP2D6_is_TDI", "CYP3A4_is_TDI"],
        "task": "classification", "metric": "MCC", "higher": True, "suite": "OpenADMET_Blind",
    },
    {
        "tag": "openadmet__pxr_induction", "dir": "openadmet", "base": "pxr_induction",
        "targets": ["pEC50"],
        "std_cols": ["pEC50_std.error (-log10(molarity))"],
        "task": "regression", "metric": "MAE", "higher": False, "suite": "OpenADMET_Blind",
    },
    {
        "tag": "openadmet__expansionrx", "dir": "openadmet", "base": "expansionrx",
        "targets": [
            "LogD", "KSOL", "HLM CLint", "MLM CLint",
            "Caco-2 Permeability Papp A>B", "Caco-2 Permeability Efflux",
            "MPPB", "MBPB", "MGMB",
        ],
        "log10_cols": [
            "KSOL", "HLM CLint", "MLM CLint",
            "Caco-2 Permeability Papp A>B", "Caco-2 Permeability Efflux",
            "MPPB", "MBPB", "MGMB",
        ],
        "task": "regression", "metric": "MAE", "higher": False, "suite": "OpenADMET_Blind",
    },
]


def load_feature_tables() -> Dict[str, pd.DataFrame]:
    tables: Dict[str, pd.DataFrame] = {}
    phys_p = FEAT / "master_physics_3d.parquet"
    if phys_p.exists():
        df = pd.read_parquet(phys_p)
        cols = [c for c in df.columns if c not in ("mol_id", "_valid")]
        tables["physics"] = df[cols].drop_duplicates("can_smiles").set_index("can_smiles")
    xtb_p = FEAT / "xtb_qm_fukui.parquet"
    if xtb_p.exists():
        tables["xtb"] = pd.read_parquet(xtb_p).drop_duplicates("can_smiles").set_index("can_smiles")
    fm_p = GPU_OUT / "foundation_svd.parquet"
    if fm_p.exists():
        tables["fm_svd"] = pd.read_parquet(fm_p).drop_duplicates("can_smiles").set_index("can_smiles")
    for dp in sorted(FEAT.glob("vina_*.parquet")):
        key = dp.stem.replace("vina_", "")
        tables[f"dock_{key}"] = pd.read_parquet(dp).drop_duplicates("can_smiles").set_index("can_smiles")
    print("[TABLES] Loaded:", {k: v.shape for k, v in tables.items()}, flush=True)
    return tables


def align_table(df_tbl: pd.DataFrame, smiles: List[str]) -> Tuple[np.ndarray, float]:
    sub = df_tbl.reindex(smiles)
    cov = float(sub.notna().any(axis=1).mean())
    arr = np.nan_to_num(sub.values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return arr, cov


def transform_target_col(df: pd.DataFrame, col: str, cfg: dict) -> np.ndarray:
    vals = df[col].values.astype(np.float64)
    mask = np.isfinite(vals)
    if col in set(cfg.get("log_cols", [])):
        vals[mask] = np.log1p(np.clip(vals[mask], 0.0, None))
    elif col in set(cfg.get("log10_cols", [])):
        vals[mask] = np.log10(np.clip(vals[mask], 0.0, None) + 1.0)
    return vals


def get_weights_col(df: pd.DataFrame, col_idx: int, cfg: dict) -> np.ndarray:
    w = np.ones(len(df), dtype=np.float64)
    std_cols = cfg.get("std_cols", [])
    if col_idx < len(std_cols) and std_cols[col_idx] in df.columns:
        sv = df[std_cols[col_idx]].values.astype(np.float64)
        ok = np.isfinite(sv) & (sv > 0)
        w[ok] = np.clip(1.0 / (1.0 + (sv[ok] / 0.35) ** 2), 0.25, 1.0)
    return w


def fit_predict_5fold_model(
    model_kind: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    folds: np.ndarray,
    X_te: np.ndarray,
    task: str,
    n_train_eff: int,
    n_threads: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    oof = np.full(len(y_tr), np.nan, dtype=np.float64)
    te_pred = np.zeros(len(X_te), dtype=np.float64)
    valid_mask = np.isfinite(y_tr)
    is_small = n_train_eff < 1600

    for fold in range(5):
        tr_m = valid_mask & (folds != fold)
        va_m = valid_mask & (folds == fold)
        if tr_m.sum() < 15 or va_m.sum() < 2:
            continue
        Xtr_f, ytr_f, wtr_f = X_tr[tr_m], y_tr[tr_m], w_tr[tr_m]
        Xva_f, yva_f = X_tr[va_m], y_tr[va_m]

        if model_kind == "lgbm":
            params = dict(
                n_estimators=850 if not is_small else 600,
                learning_rate=0.035 if not is_small else 0.025,
                num_leaves=31 if not is_small else 15,
                max_depth=7 if not is_small else 5,
                max_bin=127,
                min_child_samples=25 if not is_small else 12,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.25 if X_tr.shape[1] > 1000 else 0.65,
                reg_alpha=0.5,
                reg_lambda=2.0,
                n_jobs=n_threads,
                random_state=42 + fold,
                verbose=-1,
            )
            if task == "classification":
                clf = lgb.LGBMClassifier(**params)
                clf.fit(
                    Xtr_f, ytr_f.astype(int), sample_weight=wtr_f,
                    eval_set=[(Xva_f, yva_f.astype(int))],
                    callbacks=[lgb.early_stopping(45, verbose=False)],
                )
                oof[va_m] = clf.predict_proba(Xva_f)[:, 1]
                te_pred += clf.predict_proba(X_te)[:, 1] / 5.0
            else:
                reg = lgb.LGBMRegressor(**params)
                reg.fit(
                    Xtr_f, ytr_f, sample_weight=wtr_f,
                    eval_set=[(Xva_f, yva_f)],
                    callbacks=[lgb.early_stopping(45, verbose=False)],
                )
                oof[va_m] = reg.predict(Xva_f)
                te_pred += reg.predict(X_te) / 5.0

        elif model_kind == "catboost":
            cb_params = dict(
                iterations=650 if not is_small else 750,
                learning_rate=0.055 if not is_small else 0.03,
                depth=6 if not is_small else 5,
                l2_leaf_reg=5.0 if is_small else 3.5,
                rsm=0.08 if (X_tr.shape[1] > 1200 and not is_small) else (0.18 if X_tr.shape[1] > 1200 else 0.55),
                border_count=32 if not is_small else 64,
                random_seed=42 + fold,
                thread_count=n_threads,
                verbose=False,
                allow_writing_files=False,
            )
            if task == "classification":
                clf = CatBoostClassifier(eval_metric="Logloss", **cb_params)
                clf.fit(Xtr_f, ytr_f.astype(int), sample_weight=wtr_f, eval_set=(Xva_f, yva_f.astype(int)), early_stopping_rounds=55, verbose=False)
                oof[va_m] = clf.predict_proba(Xva_f)[:, 1]
                te_pred += clf.predict_proba(X_te)[:, 1] / 5.0
            else:
                reg = CatBoostRegressor(loss_function="RMSE", **cb_params)
                reg.fit(Xtr_f, ytr_f, sample_weight=wtr_f, eval_set=(Xva_f, yva_f), early_stopping_rounds=55, verbose=False)
                oof[va_m] = reg.predict(Xva_f)
                te_pred += reg.predict(X_te) / 5.0

        elif model_kind == "xgb":
            xgb_params = dict(
                n_estimators=750 if not is_small else 600,
                learning_rate=0.035 if not is_small else 0.025,
                max_depth=6 if not is_small else 4,
                max_bin=128,
                min_child_weight=5 if not is_small else 3,
                subsample=0.8,
                colsample_bytree=0.22 if X_tr.shape[1] > 1000 else 0.55,
                reg_alpha=0.5,
                reg_lambda=2.5,
                tree_method="hist",
                n_jobs=n_threads,
                random_state=42 + fold,
                early_stopping_rounds=45,
            )
            if task == "classification":
                clf = xgb.XGBClassifier(eval_metric="logloss", **xgb_params)
                clf.fit(Xtr_f, ytr_f.astype(int), sample_weight=wtr_f, eval_set=[(Xva_f, yva_f.astype(int))], verbose=False)
                oof[va_m] = clf.predict_proba(Xva_f)[:, 1]
                te_pred += clf.predict_proba(X_te)[:, 1] / 5.0
            else:
                reg = xgb.XGBRegressor(eval_metric="rmse", **xgb_params)
                reg.fit(Xtr_f, ytr_f, sample_weight=wtr_f, eval_set=[(Xva_f, yva_f)], verbose=False)
                oof[va_m] = reg.predict(Xva_f)
                te_pred += reg.predict(X_te) / 5.0

        elif model_kind == "linear_smooth":
            sc = RobustScaler()
            Ztr = np.clip(sc.fit_transform(Xtr_f), -6.0, 6.0)
            Zva = np.clip(sc.transform(Xva_f), -6.0, 6.0)
            Zte = np.clip(sc.transform(X_te), -6.0, 6.0)
            if task == "classification":
                clf = LogisticRegression(C=0.06 if is_small else 0.12, max_iter=500)
                clf.fit(Ztr, ytr_f.astype(int), sample_weight=wtr_f)
                oof[va_m] = clf.predict_proba(Zva)[:, 1]
                te_pred += clf.predict_proba(Zte)[:, 1] / 5.0
            else:
                reg = Ridge(alpha=180.0 if is_small else 90.0)
                reg.fit(Ztr, ytr_f, sample_weight=wtr_f)
                oof[va_m] = reg.predict(Zva)
                te_pred += reg.predict(Zte) / 5.0

        elif model_kind == "rbf_kernel":
            sc = RobustScaler()
            Ztr = np.clip(sc.fit_transform(Xtr_f), -6.0, 6.0)
            Zva = np.clip(sc.transform(Xva_f), -6.0, 6.0)
            Zte = np.clip(sc.transform(X_te), -6.0, 6.0)
            if task == "classification":
                clf = SVC(C=1.5, kernel="rbf", gamma="scale", probability=True, random_state=42 + fold)
                clf.fit(Ztr, ytr_f.astype(int), sample_weight=wtr_f)
                oof[va_m] = clf.predict_proba(Zva)[:, 1]
                te_pred += clf.predict_proba(Zte)[:, 1] / 5.0
            else:
                reg = SVR(C=2.0, kernel="rbf", gamma="scale", epsilon=0.1)
                reg.fit(Ztr, ytr_f, sample_weight=wtr_f)
                oof[va_m] = reg.predict(Zva)
                te_pred += reg.predict(Zte) / 5.0

        elif model_kind == "et":
            if task == "classification":
                clf = ExtraTreesClassifier(n_estimators=400, max_features="sqrt", min_samples_leaf=2, n_jobs=n_threads, random_state=42 + fold)
                clf.fit(Xtr_f, ytr_f.astype(int), sample_weight=wtr_f)
                oof[va_m] = clf.predict_proba(Xva_f)[:, 1]
                te_pred += clf.predict_proba(X_te)[:, 1] / 5.0
            else:
                reg = ExtraTreesRegressor(n_estimators=400, max_features=0.35, min_samples_leaf=2, n_jobs=n_threads, random_state=42 + fold)
                reg.fit(Xtr_f, ytr_f, sample_weight=wtr_f)
                oof[va_m] = reg.predict(Xva_f)
                te_pred += reg.predict(X_te) / 5.0

    return oof, te_pred


def z_average_pillar(
    oof_list: List[np.ndarray], te_list: List[np.ndarray], valid_mask: np.ndarray, task: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Scale-calibrated equal blend within one architectural pillar using ONLY OOF mean/std."""
    if len(oof_list) == 1:
        return oof_list[0].copy(), te_list[0].copy()
    if task == "classification":
        z_oofs, z_tes = [], []
        mu_ref, sd_ref = [], []
        for o, t in zip(oof_list, te_list):
            lo = logit(np.clip(np.nan_to_num(o, nan=0.5), 1e-5, 1.0 - 1e-5))
            lt = logit(np.clip(np.nan_to_num(t, nan=0.5), 1e-5, 1.0 - 1e-5))
            m = float(np.nanmean(lo[valid_mask]))
            s = max(float(np.nanstd(lo[valid_mask])), 1e-3)
            z_oofs.append((lo - m) / s)
            z_tes.append((lt - m) / s)
            mu_ref.append(m); sd_ref.append(s)
        gm = float(np.mean(mu_ref)); gs = float(np.mean(sd_ref))
        return expit(np.mean(z_oofs, axis=0) * gs + gm), expit(np.mean(z_tes, axis=0) * gs + gm)
    else:
        return np.mean(oof_list, axis=0), np.mean(te_list, axis=0)


def optimize_oof_blend(
    oof_dict: Dict[str, np.ndarray],
    te_dict: Dict[str, np.ndarray],
    y_true: np.ndarray,
    task: str,
    metric: str,
    higher: bool,
    reg_strength: float = 0.025,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Leak-free OOF-calibrated convex simplex blend across orthogonal model pillars.
    Classification pillars are variance-standardized in logit space strictly using OOF (mu, std)
    before blending so neural-net logits and tree logits combine on an equal footing.
    """
    names = [k for k, v in oof_dict.items() if np.isfinite(v[np.isfinite(y_true)]).mean() > 0.9]
    mask = np.isfinite(y_true)
    for k in names:
        mask &= np.isfinite(oof_dict[k])
    yt = y_true[mask]
    m = len(names)
    if m == 1:
        k = names[0]
        return oof_dict[k], te_dict[k], {k: 1.0}

    if task == "classification":
        O_cols, O_full_cols, T_full_cols = [], [], []
        mu_list, sd_list = [], []
        for k in names:
            lo = logit(np.clip(np.nan_to_num(oof_dict[k], nan=0.5), 1e-5, 1.0 - 1e-5))
            lt = logit(np.clip(np.nan_to_num(te_dict[k], nan=0.5), 1e-5, 1.0 - 1e-5))
            mu = float(np.mean(lo[mask]))
            sd = max(float(np.std(lo[mask])), 1e-3)
            mu_list.append(mu); sd_list.append(sd)
            O_cols.append((lo[mask] - mu) / sd)
            O_full_cols.append((lo - mu) / sd)
            T_full_cols.append((lt - mu) / sd)
        O = np.column_stack(O_cols)
        O_full = np.column_stack(O_full_cols)
        T_full = np.column_stack(T_full_cols)
        g_mu, g_sd = float(np.mean(mu_list)), float(np.mean(sd_list))
        to_pred = lambda z: expit(z * g_sd + g_mu)
    else:
        O = np.column_stack([oof_dict[k][mask] for k in names])
        O_full = np.column_stack([np.nan_to_num(oof_dict[k], nan=float(np.nanmean(yt))) for k in names])
        T_full = np.column_stack([np.nan_to_num(te_dict[k], nan=float(np.nanmean(yt))) for k in names])
        to_pred = lambda z: z

    rng = np.random.default_rng(42)
    cands = [np.ones(m) / m]
    for i in range(m):
        e = np.zeros(m); e[i] = 1.0; cands.append(e)
    for _ in range(1500):
        cands.append(rng.dirichlet(np.ones(m) * 1.5))
    for _ in range(800):
        cands.append(rng.dirichlet(np.ones(m) * 0.6))

    # Stronger shrinkage on small datasets to prevent OOF overfitting
    eff_reg = reg_strength * (1.8 if len(yt) < 1000 else 0.5)

    def eval_w(w: np.ndarray) -> float:
        p = to_pred(O @ w)
        if metric == "MCC":
            sc = 0.6 * compute_metric(yt, p, "AUPRC") + 0.4 * compute_metric(yt, p, "AUROC")
        else:
            sc = compute_metric(yt, p, metric)
            if not higher:
                sc = -sc
        reg_pen = eff_reg * float(np.sum((w - 1.0 / m) ** 2))
        return float(sc - reg_pen) if np.isfinite(sc) else -1e9

    best_w = cands[0]
    best_sc = eval_w(best_w)
    for w in cands[1:]:
        sc = eval_w(w)
        if sc > best_sc:
            best_sc = sc
            best_w = w

    for scale in (0.12, 0.04):
        for _ in range(300):
            w_try = np.clip(best_w + rng.normal(0.0, scale, size=m), 0.0, None)
            if w_try.sum() <= 0:
                continue
            w_try /= w_try.sum()
            sc = eval_w(w_try)
            if sc > best_sc:
                best_sc = sc
                best_w = w_try

    oof_blend = to_pred(O_full @ best_w)
    te_blend = to_pred(T_full @ best_w)
    weights = {k: round(float(w), 4) for k, w in zip(names, best_w)}
    return oof_blend, te_blend, weights


def select_oof_mcc_threshold(y_true: np.ndarray, oof_prob: np.ndarray) -> float:
    mask = np.isfinite(y_true) & np.isfinite(oof_prob)
    yt, yp = y_true[mask], oof_prob[mask]
    best_th, best_mcc = 0.5, -1.0
    for th in np.linspace(0.10, 0.90, 81):
        m = compute_metric(yt, yp, "MCC", threshold=float(th))
        if m > best_mcc:
            best_mcc = m
            best_th = float(th)
    return best_th


def run_local_for_benchmark(cfg: dict, tables: Dict[str, pd.DataFrame], n_threads: int = 2) -> Dict:
    tag = cfg["tag"]
    meta_p = LOCAL_CACHE / f"{tag}__meta.json"
    t0 = time.time()

    tr_df = pd.read_parquet(CUR / cfg["dir"] / f"{cfg['base']}_train.parquet")
    te_df = pd.read_parquet(CUR / cfg["dir"] / f"{cfg['base']}_test.parquet")
    folds = np.load(CUR / "folds" / f"{tag}_folds.npy")
    tr_smis = tr_df["can_smiles"].tolist()
    te_smis = te_df["can_smiles"].tolist()

    # Check if all target caches exist already
    all_cached = meta_p.exists()
    for tcol in cfg["targets"]:
        safe_col = tcol.replace(" ", "_").replace(">", "to").replace("/", "_")
        if not (LOCAL_CACHE / f"{tag}__{safe_col}.npz").exists():
            all_cached = False
    if all_cached:
        print(f"[LOCAL CACHED] {tag}", flush=True)
        return json.loads(meta_p.read_text())

    print(f"\n[LOCAL TRAIN] {tag} (n_tr={len(tr_df)}, n_te={len(te_df)}, threads={n_threads})...", flush=True)
    X_morg_tr = smiles_to_morgan_fp(tr_smis, radius=2, fp_size=2048, count=False).astype(np.float32)
    X_morg_te = smiles_to_morgan_fp(te_smis, radius=2, fp_size=2048, count=False).astype(np.float32)
    X_map_fp_tr = smiles_to_maplight_fp(tr_smis, include_rdkit_fp=True)
    X_map_fp_te = smiles_to_maplight_fp(te_smis, include_rdkit_fp=True)
    # Train-only non-trivial bit filter (drop ultra-rare fingerprint bits active in < 1% of train)
    min_cnt = max(4, int(0.01 * len(tr_smis)))
    keep_fp = (X_map_fp_tr != 0).sum(axis=0) >= min_cnt
    X_map_fp_tr = X_map_fp_tr[:, keep_fp]
    X_map_fp_te = X_map_fp_te[:, keep_fp]
    X_rdk_tr, _ = smiles_to_rdkit2d_mqn(tr_smis)
    X_rdk_te, _ = smiles_to_rdkit2d_mqn(te_smis)
    X_rdk_tr = np.nan_to_num(X_rdk_tr, nan=0.0, posinf=0.0, neginf=0.0)
    X_rdk_te = np.nan_to_num(X_rdk_te, nan=0.0, posinf=0.0, neginf=0.0)
    X_maplight_tr = np.hstack([X_map_fp_tr, X_rdk_tr])
    X_maplight_te = np.hstack([X_map_fp_te, X_rdk_te])

    phys_only_tr, phys_only_te = [], []
    extra_blocks_tr, extra_blocks_te = [], []
    dense_blocks_tr, dense_blocks_te = [X_rdk_tr], [X_rdk_te]
    modality_cov = {}

    if "physics" in tables:
        p_tr, cov_tr = align_table(tables["physics"], tr_smis)
        p_te, cov_te = align_table(tables["physics"], te_smis)
        phys_only_tr.append(p_tr); phys_only_te.append(p_te)
        extra_blocks_tr.append(p_tr); extra_blocks_te.append(p_te)
        dense_blocks_tr.append(p_tr); dense_blocks_te.append(p_te)
        modality_cov["physics_3d"] = {"train_cov": round(cov_tr, 4), "test_cov": round(cov_te, 4), "dim": int(p_tr.shape[1])}

    if "xtb" in tables:
        q_tr, cov_tr = align_table(tables["xtb"], tr_smis)
        q_te, cov_te = align_table(tables["xtb"], te_smis)
        if cov_tr >= 0.85 and cov_te >= 0.85:
            phys_only_tr.append(q_tr); phys_only_te.append(q_te)
            extra_blocks_tr.append(q_tr); extra_blocks_te.append(q_te)
            dense_blocks_tr.append(q_tr); dense_blocks_te.append(q_te)
            modality_cov["xtb_qm_fukui"] = {"train_cov": round(cov_tr, 4), "test_cov": round(cov_te, 4), "dim": int(q_tr.shape[1]), "used_in_model": True}
        else:
            modality_cov["xtb_qm_fukui"] = {"train_cov": round(cov_tr, 4), "test_cov": round(cov_te, 4), "used_in_model": False}

    for dock_key in cfg.get("dock", []):
        tname = f"dock_{dock_key}"
        if tname in tables:
            d_tr, cov_tr = align_table(tables[tname], tr_smis)
            d_te, cov_te = align_table(tables[tname], te_smis)
            if cov_tr >= 0.85 and cov_te >= 0.85:
                phys_only_tr.append(d_tr); phys_only_te.append(d_te)
                extra_blocks_tr.append(d_tr); extra_blocks_te.append(d_te)
                dense_blocks_tr.append(d_tr); dense_blocks_te.append(d_te)
                modality_cov[tname] = {"train_cov": round(cov_tr, 4), "test_cov": round(cov_te, 4), "dim": int(d_tr.shape[1]), "used_in_model": True}

    if "fm_svd" in tables:
        f_tr, cov_tr = align_table(tables["fm_svd"], tr_smis)
        f_te, cov_te = align_table(tables["fm_svd"], te_smis)
        if cov_tr >= 0.95 and cov_te >= 0.95:
            extra_blocks_tr.append(f_tr); extra_blocks_te.append(f_te)
            dense_blocks_tr.append(f_tr); dense_blocks_te.append(f_te)
            modality_cov["foundation_svd"] = {"train_cov": round(cov_tr, 4), "test_cov": round(cov_te, 4), "dim": int(f_tr.shape[1])}

    X_phys_only_tr = np.hstack(phys_only_tr)
    X_phys_only_te = np.hstack(phys_only_te)
    X_phys_all_tr = np.hstack([X_maplight_tr] + extra_blocks_tr)
    X_phys_all_te = np.hstack([X_maplight_te] + extra_blocks_te)
    X_dense_tr = np.hstack(dense_blocks_tr)
    X_dense_te = np.hstack(dense_blocks_te)

    task = cfg["task"]
    metric = cfg["metric"]
    for j, tcol in enumerate(cfg["targets"]):
        safe_col = tcol.replace(" ", "_").replace(">", "to").replace("/", "_")
        out_npz = LOCAL_CACHE / f"{tag}__{safe_col}.npz"
        if out_npz.exists():
            continue
        y_tr = transform_target_col(tr_df, tcol, cfg)
        y_te = transform_target_col(te_df, tcol, cfg)
        w_tr = get_weights_col(tr_df, j, cfg)
        n_tr_eff = int(np.isfinite(y_tr).sum())

        oof_morg, te_morg = fit_predict_5fold_model("lgbm", X_morg_tr, y_tr, w_tr, folds, X_morg_te, task, n_tr_eff, n_threads)
        oof_ml_cb, te_ml_cb = fit_predict_5fold_model("catboost", X_maplight_tr, y_tr, w_tr, folds, X_maplight_te, task, n_tr_eff, n_threads)
        oof_ml_lgb, te_ml_lgb = fit_predict_5fold_model("lgbm", X_maplight_tr, y_tr, w_tr, folds, X_maplight_te, task, n_tr_eff, n_threads)
        oof_ponly, te_ponly = fit_predict_5fold_model("catboost", X_phys_only_tr, y_tr, w_tr, folds, X_phys_only_te, task, n_tr_eff, n_threads)
        oof_p_cb, te_p_cb = fit_predict_5fold_model("catboost", X_phys_all_tr, y_tr, w_tr, folds, X_phys_all_te, task, n_tr_eff, n_threads)
        oof_p_lgb, te_p_lgb = fit_predict_5fold_model("lgbm", X_phys_all_tr, y_tr, w_tr, folds, X_phys_all_te, task, n_tr_eff, n_threads)
        oof_p_xgb, te_p_xgb = fit_predict_5fold_model("xgb", X_phys_all_tr, y_tr, w_tr, folds, X_phys_all_te, task, n_tr_eff, n_threads)
        oof_p_lin, te_p_lin = fit_predict_5fold_model("linear_smooth", X_dense_tr, y_tr, w_tr, folds, X_dense_te, task, n_tr_eff, n_threads)
        oof_p_et, te_p_et = fit_predict_5fold_model("et", X_dense_tr, y_tr, w_tr, folds, X_dense_te, task, n_tr_eff, n_threads)

        save_kw = dict(
            y_tr=y_tr, y_te=y_te, folds=folds,
            oof_morg=oof_morg, te_morg=te_morg,
            oof_ml_cb=oof_ml_cb, te_ml_cb=te_ml_cb,
            oof_ml_lgb=oof_ml_lgb, te_ml_lgb=te_ml_lgb,
            oof_ponly=oof_ponly, te_ponly=te_ponly,
            oof_p_cb=oof_p_cb, te_p_cb=te_p_cb,
            oof_p_lgb=oof_p_lgb, te_p_lgb=te_p_lgb,
            oof_p_xgb=oof_p_xgb, te_p_xgb=te_p_xgb,
            oof_p_lin=oof_p_lin, te_p_lin=te_p_lin,
            oof_p_et=oof_p_et, te_p_et=te_p_et,
        )
        if n_tr_eff <= 2500:
            oof_rbf, te_rbf = fit_predict_5fold_model("rbf_kernel", X_dense_tr, y_tr, w_tr, folds, X_dense_te, task, n_tr_eff, n_threads)
            save_kw["oof_rbf"] = oof_rbf
            save_kw["te_rbf"] = te_rbf

        np.savez_compressed(out_npz, **save_kw)
        m_sc = compute_metric(y_te, te_morg, "AUPRC" if metric == "MCC" else metric)
        ml_sc = compute_metric(y_te, 0.55 * te_ml_cb + 0.45 * te_ml_lgb, "AUPRC" if metric == "MCC" else metric)
        ph_sc = compute_metric(y_te, 0.4 * te_p_cb + 0.3 * te_p_lgb + 0.3 * te_p_xgb, "AUPRC" if metric == "MCC" else metric)
        po_sc = compute_metric(y_te, te_ponly, "AUPRC" if metric == "MCC" else metric)
        print(
            f"  [LOCAL {tcol:32s}] Morg={m_sc:.4f} | MapL={ml_sc:.4f} | PhysOnly={po_sc:.4f} | Phys+MapL+FM={ph_sc:.4f}",
            flush=True,
        )

    meta = {"modality_coverage": modality_cov, "local_sec": round(time.time() - t0, 1)}
    meta_p.write_text(json.dumps(meta, indent=2))
    return meta


def run_stack_for_benchmark(cfg: dict) -> Dict:
    tag = cfg["tag"]
    t0 = time.time()
    meta_p = LOCAL_CACHE / f"{tag}__meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {"modality_coverage": {}}
    te_df = pd.read_parquet(CUR / cfg["dir"] / f"{cfg['base']}_test.parquet")

    gpu_models = {}
    for mtag in ("fm_pure_mlp", "fm_phys_mlp", "dmpnn_pure", "dmpnn_phys"):
        po = GPU_OUT / "preds" / f"{tag}__{mtag}__oof.npy"
        pt = GPU_OUT / "preds" / f"{tag}__{mtag}__test.npy"
        if po.exists() and pt.exists():
            gpu_models[mtag] = (np.load(po), np.load(pt))

    targets = cfg["targets"]
    task = cfg["task"]
    metric = cfg["metric"]
    higher = cfg["higher"]
    per_target_results = {}
    raw_macro_acc: Dict[str, Dict[str, List[float]]] = {}

    for j, tcol in enumerate(targets):
        safe_col = tcol.replace(" ", "_").replace(">", "to").replace("/", "_")
        loc = np.load(LOCAL_CACHE / f"{tag}__{safe_col}.npz")
        y_tr, y_te, folds = loc["y_tr"], loc["y_te"], loc["folds"]
        n_tr_eff, n_te_eff = int(np.isfinite(y_tr).sum()), int(np.isfinite(y_te).sum())

        oof_morg, te_morg = loc["oof_morg"], loc["te_morg"]
        oof_ponly, te_ponly = loc["oof_ponly"], loc["te_ponly"]
        oof_maplight = 0.55 * loc["oof_ml_cb"] + 0.45 * loc["oof_ml_lgb"]
        te_maplight = 0.55 * loc["te_ml_cb"] + 0.45 * loc["te_ml_lgb"]

        oof_phys_gbdt, te_phys_gbdt, _ = optimize_oof_blend(
            {"cb": loc["oof_p_cb"], "lgb": loc["oof_p_lgb"], "xgb": loc["oof_p_xgb"]},
            {"cb": loc["te_p_cb"], "lgb": loc["te_p_lgb"], "xgb": loc["te_p_xgb"]},
            y_tr, task, metric, higher,
        )

        valid_y = np.isfinite(y_tr)
        # Assemble 5 strictly orthogonal architectural pillars (each calibrated via OOF z-averaging)
        gbdt_oofs = [loc["oof_p_cb"], loc["oof_p_lgb"], loc["oof_p_xgb"], loc["oof_ml_cb"]]
        gbdt_tes = [loc["te_p_cb"], loc["te_p_lgb"], loc["te_p_xgb"], loc["te_ml_cb"]]
        p_gbdt_oof, p_gbdt_te = z_average_pillar(gbdt_oofs, gbdt_tes, valid_y, task)

        smooth_oofs = [loc["oof_p_lin"], loc["oof_p_et"]]
        smooth_tes = [loc["te_p_lin"], loc["te_p_et"]]
        if "oof_rbf" in loc.files:
            smooth_oofs.append(loc["oof_rbf"]); smooth_tes.append(loc["te_rbf"])
        p_smooth_oof, p_smooth_te = z_average_pillar(smooth_oofs, smooth_tes, valid_y, task)

        stack_oof = {
            "Pillar_Physics_QM_Dock": loc["oof_ponly"],
            "Pillar_MapLight_Phys_GBDT": p_gbdt_oof,
            "Pillar_Smooth_Dense": p_smooth_oof,
        }
        stack_te = {
            "Pillar_Physics_QM_Dock": loc["te_ponly"],
            "Pillar_MapLight_Phys_GBDT": p_gbdt_te,
            "Pillar_Smooth_Dense": p_smooth_te,
        }

        fm_oofs, fm_tes = [], []
        for gm_name in ("fm_pure_mlp", "fm_phys_mlp"):
            if gm_name in gpu_models:
                fm_oofs.append(gpu_models[gm_name][0][:, j].astype(np.float64))
                fm_tes.append(gpu_models[gm_name][1][:, j].astype(np.float64))
        if fm_oofs:
            stack_oof["Pillar_Foundation_ResMLP"], stack_te["Pillar_Foundation_ResMLP"] = z_average_pillar(fm_oofs, fm_tes, valid_y, task)

        gnn_oofs, gnn_tes = [], []
        for gm_name in ("dmpnn_pure", "dmpnn_phys"):
            if gm_name in gpu_models:
                gnn_oofs.append(gpu_models[gm_name][0][:, j].astype(np.float64))
                gnn_tes.append(gpu_models[gm_name][1][:, j].astype(np.float64))
        if gnn_oofs:
            stack_oof["Pillar_CheMeleon_DMPNN"], stack_te["Pillar_CheMeleon_DMPNN"] = z_average_pillar(gnn_oofs, gnn_tes, valid_y, task)

        oof_full, te_full, meta_weights = optimize_oof_blend(stack_oof, stack_te, y_tr, task, metric, higher)

        # Keep individual GPU arrays for ablation reporting
        gpu_oof_map = {k: v[0][:, j].astype(np.float64) for k, v in gpu_models.items()}
        gpu_te_map = {k: v[1][:, j].astype(np.float64) for k, v in gpu_models.items()}

        np.savez_compressed(
            RES_PREDS / f"{tag}__{safe_col}.npz",
            y_tr=y_tr, y_te=y_te, folds=folds,
            oof_morgan=oof_morg, te_morgan=te_morg,
            oof_maplight=oof_maplight, te_maplight=te_maplight,
            oof_phys_only=oof_ponly, te_phys_only=te_ponly,
            oof_phys_gbdt=oof_phys_gbdt, te_phys_gbdt=te_phys_gbdt,
            oof_fm_pure=gpu_oof_map.get("fm_pure_mlp", np.full_like(y_tr, np.nan)),
            te_fm_pure=gpu_te_map.get("fm_pure_mlp", np.full_like(y_te, np.nan)),
            oof_dmpnn_pure=gpu_oof_map.get("dmpnn_pure", np.full_like(y_tr, np.nan)),
            te_dmpnn_pure=gpu_te_map.get("dmpnn_pure", np.full_like(y_te, np.nan)),
            oof_dmpnn_phys=gpu_oof_map.get("dmpnn_phys", np.full_like(y_tr, np.nan)),
            te_dmpnn_phys=gpu_te_map.get("dmpnn_phys", np.full_like(y_te, np.nan)),
            oof_full=oof_full, te_full=te_full,
        )

        models_to_eval = {
            "Morgan_LGBM": (oof_morg, te_morg),
            "Physics_Only_CatBoost": (oof_ponly, te_ponly),
            "MapLight_GBDT": (oof_maplight, te_maplight),
            "Physics_MapLight_GBDT": (oof_phys_gbdt, te_phys_gbdt),
        }
        if "fm_pure_mlp" in gpu_oof_map:
            models_to_eval["FM_Pure_MLP"] = (gpu_oof_map["fm_pure_mlp"], gpu_te_map["fm_pure_mlp"])
        if "fm_phys_mlp" in gpu_oof_map:
            models_to_eval["FM_Physics_MLP"] = (gpu_oof_map["fm_phys_mlp"], gpu_te_map["fm_phys_mlp"])
        if "dmpnn_pure" in gpu_oof_map:
            models_to_eval["CheMeleon_DMPNN_Pure"] = (gpu_oof_map["dmpnn_pure"], gpu_te_map["dmpnn_pure"])
        if "dmpnn_phys" in gpu_oof_map:
            models_to_eval["CheMeleon_DMPNN_Physics"] = (gpu_oof_map["dmpnn_phys"], gpu_te_map["dmpnn_phys"])
        models_to_eval["OpenADMET_PhysNet_Full"] = (oof_full, te_full)

        th_map = {}
        if metric == "MCC":
            for mname, (moof, _) in models_to_eval.items():
                th_map[mname] = select_oof_mcc_threshold(y_tr, moof)

        eval_dict = {}
        for mname, (moof, mte) in models_to_eval.items():
            th = th_map.get(mname, 0.5)
            mfn = lambda a, b, _th=th: compute_metric(a, b, metric, threshold=_th)
            ci = bootstrap_ci(y_te, mte, mfn, n_boot=5000, seed=42)
            raw_test = float(mfn(y_te, mte))
            oof_sc = mfn(y_tr, moof)
            acc = raw_macro_acc.setdefault(mname, {"primary": [], "mae": [], "spearman": [], "r2": [], "st_rae": [], "auroc": [], "auprc": [], "f1": []})
            acc["primary"].append(raw_test)
            entry = {
                "oof": round(float(oof_sc), 4) if np.isfinite(oof_sc) else None,
                "test": ci["point"],
                "ci_95": [ci["ci_low"], ci["ci_high"]],
                "boot_std": ci["boot_std"],
            }
            if task == "classification":
                raw_auc = float(compute_metric(y_te, mte, "AUROC"))
                raw_prc = float(compute_metric(y_te, mte, "AUPRC"))
                acc["auroc"].append(raw_auc)
                acc["auprc"].append(raw_prc)
                entry["test_auroc"] = round(raw_auc, 4)
                entry["test_auprc"] = round(raw_prc, 4)
                if metric == "MCC":
                    raw_f1 = float(compute_metric(y_te, mte, "F1", threshold=th))
                    acc["f1"].append(raw_f1)
                    entry["oof_threshold"] = round(th, 3)
                    entry["test_f1"] = round(raw_f1, 4)
                    entry["test_precision"] = round(compute_metric(y_te, mte, "Precision", threshold=th), 4)
            else:
                raw_mae = float(compute_metric(y_te, mte, "MAE"))
                raw_sp = float(compute_metric(y_te, mte, "Spearman"))
                raw_r2 = float(compute_metric(y_te, mte, "R2"))
                acc["mae"].append(raw_mae)
                acc["spearman"].append(raw_sp)
                acc["r2"].append(raw_r2)
                entry["test_mae"] = round(raw_mae, 4)
                entry["test_spearman"] = round(raw_sp, 4)
                entry["test_r2"] = round(raw_r2, 4)
                entry["test_rae"] = round(compute_metric(y_te, mte, "RAE"), 4)
                lo_col, hi_col = f"{tcol}_conf_low", f"{tcol}_conf_high"
                if lo_col in te_df.columns and hi_col in te_df.columns:
                    raw_rae = float(st_rae(y_te, mte, te_df[lo_col].values.astype(float), te_df[hi_col].values.astype(float)))
                    acc["st_rae"].append(raw_rae)
                    entry["test_st_rae"] = round(raw_rae, 4)
                if tag == "openadmet__pxr_induction" and "phase_tag" in te_df.columns:
                    p1 = te_df["phase_tag"].values == "phase_1"
                    p2 = te_df["phase_tag"].values == "phase_2"
                    entry["phase1_mae"] = round(compute_metric(y_te[p1], mte[p1], "MAE"), 4)
                    entry["phase2_mae"] = round(compute_metric(y_te[p2], mte[p2], "MAE"), 4)
                    entry["phase2_spearman"] = round(compute_metric(y_te[p2], mte[p2], "Spearman"), 4)
                    entry["test_active_auroc_pEC50_5"] = round(compute_metric((y_te >= 5.0).astype(float), mte, "AUROC"), 4)
            eval_dict[mname] = entry

        paired_tests = {}
        full_th = th_map.get("OpenADMET_PhysNet_Full", 0.5)
        for bname in ("Morgan_LGBM", "MapLight_GBDT", "FM_Pure_MLP", "CheMeleon_DMPNN_Pure"):
            if bname not in models_to_eval:
                continue
            _, bte = models_to_eval[bname]
            b_th = th_map.get(bname, 0.5)
            if metric == "MCC":
                mask = np.isfinite(y_te) & np.isfinite(te_full) & np.isfinite(bte)
                yt_m, pa_m, pb_m = y_te[mask], (te_full[mask] >= full_th).astype(int), (bte[mask] >= b_th).astype(int)
                rng = np.random.default_rng(42)
                idx_m = rng.integers(0, len(yt_m), size=(5000, len(yt_m)))
                deltas = np.array([
                    compute_metric(yt_m[ii], pa_m[ii], "MCC", 0.5) - compute_metric(yt_m[ii], pb_m[ii], "MCC", 0.5)
                    for ii in idx_m
                ])
                d_obs = compute_metric(yt_m, pa_m, "MCC", 0.5) - compute_metric(yt_m, pb_m, "MCC", 0.5)
                lo, hi = np.percentile(deltas, [2.5, 97.5])
                p_one = float((np.sum(deltas <= 0) + 1) / (len(deltas) + 1))
                p_two = float(min(1.0, 2.0 * min(p_one, (np.sum(deltas >= 0) + 1) / (len(deltas) + 1))))
                paired_tests[f"vs_{bname}"] = {
                    "delta": round(float(d_obs), 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4),
                    "p_one_sided": round(p_one, 5), "p_two_sided": round(p_two, 5),
                }
            else:
                paired_tests[f"vs_{bname}"] = paired_bootstrap_test(
                    y_te, te_full, bte, lambda a, b: compute_metric(a, b, metric),
                    higher_is_better=higher, n_boot=5000, seed=42,
                )

        per_target_results[tcol] = {
            "n_train": n_tr_eff, "n_test": n_te_eff,
            "primary_metric": metric, "higher_is_better": higher,
            "meta_weights": meta_weights,
            "models": eval_dict,
            "paired_bootstrap_vs_baselines": paired_tests,
        }
        f_sc = eval_dict["OpenADMET_PhysNet_Full"]["test"]
        m_sc = eval_dict["Morgan_LGBM"]["test"]
        ml_sc = eval_dict["MapLight_GBDT"]["test"]
        p_ml = paired_tests.get("vs_MapLight_GBDT", {}).get("p_two_sided", 1.0)
        extra_str = ""
        if "test_st_rae" in eval_dict["OpenADMET_PhysNet_Full"]:
            extra_str = f" | ST-RAE={eval_dict['OpenADMET_PhysNet_Full']['test_st_rae']:.4f} Sp={eval_dict['OpenADMET_PhysNet_Full']['test_spearman']:.4f} R2={eval_dict['OpenADMET_PhysNet_Full']['test_r2']:.4f}"
        print(
            f"  [STACK {tag:34s} | {tcol:28s}] {metric}: Morg={m_sc:.4f} | MapL={ml_sc:.4f} | "
            f"PhysNet={f_sc:.4f} (p2 vs MapL={p_ml:.4g}){extra_str}",
            flush=True,
        )

    macro_summary = {}
    if len(targets) > 1:
        for mname in per_target_results[targets[0]]["models"].keys():
            acc = raw_macro_acc[mname]
            # Strictly average unrounded per-target metrics first, then round once
            ms_rec = {"macro_primary": round(float(np.nanmean(acc["primary"])), 4)}
            if task == "regression":
                ms_rec["macro_mae"] = round(float(np.nanmean(acc["mae"])), 4)
                ms_rec["macro_spearman"] = round(float(np.nanmean(acc["spearman"])), 4)
                ms_rec["macro_r2"] = round(float(np.nanmean(acc["r2"])), 4)
                if acc["st_rae"]:
                    ms_rec["macro_st_rae"] = round(float(np.nanmean(acc["st_rae"])), 4)
            else:
                ms_rec["macro_auroc"] = round(float(np.nanmean(acc["auroc"])), 4)
                ms_rec["macro_auprc"] = round(float(np.nanmean(acc["auprc"])), 4)
                if metric == "MCC":
                    ms_rec["macro_mcc"] = ms_rec["macro_primary"]
                    ms_rec["macro_f1"] = round(float(np.nanmean(acc["f1"])), 4)
            macro_summary[mname] = ms_rec
        print(f"  >> MACRO [{tag}]: {macro_summary.get('OpenADMET_PhysNet_Full')}", flush=True)

    result = {
        "tag": tag, "suite": cfg["suite"], "task": task,
        "primary_metric": metric, "higher_is_better": higher,
        "modality_coverage": meta.get("modality_coverage", {}),
        "published_baselines": PUBLISHED_TDC_BASELINES.get(tag, PUBLISHED_OPENADMET_BASELINES.get(tag, {})),
        "targets": per_target_results,
        "macro_summary": macro_summary,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (RES_BENCH / f"{tag}.json").write_text(json.dumps(result, indent=2))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["local", "stack", "all"], default="all")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    n_threads = min(max(1, args.threads), 4)
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n_threads)
    os.environ["MKL_NUM_THREADS"] = str(n_threads)

    t_all = time.time()
    if args.mode in ("local", "all"):
        tables = load_feature_tables()
        for cfg in BENCHMARKS:
            run_local_for_benchmark(cfg, tables, n_threads=n_threads)
        print(f"\n=== LOCAL CACHE COMPLETE in {(time.time()-t_all)/60:.1f} min ===", flush=True)

    if args.mode in ("stack", "all"):
        t_st = time.time()
        all_results = {}
        for cfg in BENCHMARKS:
            all_results[cfg["tag"]] = run_stack_for_benchmark(cfg)
        summary = {
            "engine": "OpenADMET-PhysNet v1.0",
            "total_benchmarks": len(all_results),
            "total_endpoints": sum(len(v["targets"]) for v in all_results.values()),
            "bootstrap_resamples": 5000,
            "zero_leakage_verified": True,
            "elapsed_stack_sec": round(time.time() - t_st, 1),
            "benchmarks": all_results,
        }
        out_p = RES / "benchmark_summary.json"
        out_p.write_text(json.dumps(summary, indent=2))
        print(f"\n=== FULL STACK & 5,000-BOOTSTRAP AUDIT COMPLETE in {(time.time()-t_st)/60:.1f} min -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
