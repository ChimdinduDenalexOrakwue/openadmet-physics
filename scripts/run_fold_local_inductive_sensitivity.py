#!/usr/bin/env python3
"""Strictly Fold-Local Hill & Fold-Inductive SVD Sensitivity Training & Replay Driver.

Refits all potentially transductive preprocessing strictly inside each Bemis-Murcko
scaffold training fold (`folds != k`; zero validation or test feature peeking), while using
standard validation-fold early stopping (`eval_set`) for LightGBM/CatBoost/XGBoost tree-count
model selection (and validation checkpointing for neural pillars):

  Part A (`--part hill_gpu`, `--part hill_local_stack`):
    Full 5-pillar `openadmet__cyp_inhibition` (4 isoforms) where inside EACH fold k in {0..4}:
      1. The 3-parameter Hill isotherm (b_k, delta_k, slope_k) is fitted STRICTLY on
         overlapping DRC rows in `folds != k` (zero validation fold k DRC labels used).
      2. Missing single-conc entries in train (`folds != k`) and val (`folds == k`) are
         imputed using fold-k-external parameters (b_k, delta_k, slope_k), recording all
         20 per-fold fits in `results/fold_local_hill_params.json`.
      3. Compact 288-d TruncatedSVD (128+96+64) and fingerprint frequency mask `keep_fp`
         are fitted STRICTLY on `folds != k` molecular structures (zero valid/test feature peeking).
      4. All 5 pillars (GPU FM ResMLP, GPU CheMeleon D-MPNN, local GBDTs & dense learners,
         using standard validation-fold early stopping for tree-count/epoch selection)
         are re-trained end-to-end and stacked via OOF simplex on the untouched 750-mol test set.

  Part B (`--part svd_all`):
    Strictly fold-inductive TruncatedSVD (128+96+64) + fold-local `keep_fp` + training-fold-only
    optional feature-block (`xtb`, `dock_*`) admission (`cov_tr_fold >= 0.85`; zero validation or
    test feature peeking) across ALL 17 benchmark suites (29 endpoints). Re-trains EVERY tabular learner
    across Pillars 1-3 (`ponly`, `ml_cb`, `ml_lgb`, `p_cb`, `p_lgb`, `p_xgb`, `p_lin`, `p_et`,
    and `rbf` when `n_eff <= 2500`) inside each fold k on `folds != k` (using standard validation-fold
    `eval_set` early stopping for LightGBM/CatBoost/XGBoost tree-count model selection) without reusing
    any cached tabular OOF/test predictions. Pillars 4-5 (`fm_pure_mlp`, `fm_phys_mlp`,
    `dmpnn_pure`, `dmpnn_phys`) are held fixed from `data/gpu_out/preds/` because
    `gpu_foundation_dmpnn.py` never uses TruncatedSVD, `keep_fp`, or optional xTB/docking gating
    and already fits all feature/target scalers strictly inside each training fold (`folds != k`).
    Archives all 29 `fold_inductive__<tag>__<safe_col>.npz` files and writes
    `results/fold_inductive_svd_sensitivity.json`.

  Part C (`--part replay`):
    100% standalone zero-training replay (ZERO `openadmet_physics` package import required; works
    directly inside a flat downloaded GitHub Release directory OR a nested repository checkout)
    checking directly from archived `.npz` arrays and JSONs:
      - Strictly validates schema, physical bounds, 5-fold partition invariants, and exact
        cross-archive agreement of all 20 archived fold-local Hill fits (4 enzymes x folds 0-4)
        between `fold_local_hill_params.json` and `openadmet__cyp_inhibition_fold_local_inductive.json`
        (raw-data refitting is performed by `--part hill_gpu` / `--part hill_local_stack`).
      - Replays all 4 fold-local Hill + fold-inductive SVD CYP `.npz` files reproducing Macro MAE
        `0.6655`, `MA-ST-RAE 0.5666`, Macro Spearman `0.7419`, and Macro R^2 `0.5647`.
      - Replays all 29 strictly fold-local tabular sensitivity `.npz` archives reproducing all 29/29
        metrics and exact direction-normalized & raw signed summary medians/win counts.

Usage:
  # Standalone replay inside a flat downloaded GitHub Release directory (no repo clone needed):
  python run_fold_local_inductive_sensitivity.py --part replay --release-dir .

  # Replay inside a repository checkout:
  python scripts/run_fold_local_inductive_sensitivity.py --part replay \\
      --preds-dir results/preds --inductive-dir release_assets --results-dir results

  # Full end-to-end retraining (requires curated parquets + fm_cache embeddings):
  python scripts/run_fold_local_inductive_sensitivity.py --part hill_gpu
  python scripts/run_fold_local_inductive_sensitivity.py --part hill_local_stack
  python scripts/run_fold_local_inductive_sensitivity.py --part svd_all
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

DEFAULT_ROOT = Path(__file__).resolve().parents[1]

CONC_M = 49.5049505e-6
PC = 4.305351369446624
ASSAY_FLOOR_PIC50 = 2.15
ASSAY_CEIL_PIC50 = 7.0
EXPECTED_CYP_ISOFORMS: tuple[str, ...] = ("CYP1A2", "CYP2C9", "CYP2D6", "CYP3A4")
EXPECTED_CYP_TARGETS: frozenset[str] = frozenset(f"{iso}_pIC50_direct_inhibition" for iso in EXPECTED_CYP_ISOFORMS)
EXPECTED_HILL_RECORD_KEYS: frozenset[str] = frozenset({"fold", "n_fit_drc", "params_b_delta_slope", "train_fold_fit_mae"})
EXPECTED_HILL_MACRO_KEYS: frozenset[str] = frozenset({"macro_primary", "macro_mae", "macro_st_rae", "macro_spearman", "macro_r2"})
HILL_CONC_UM: float = 49.5049505
HILL_BOUNDS_B: tuple[float, float] = (-0.5, 0.8)
HILL_BOUNDS_DELTA: tuple[float, float] = (-1.5, 1.5)
HILL_BOUNDS_SLOPE: tuple[float, float] = (0.4, 2.0)
HILL_MIN_TRAIN_DRC: int = 100


def _require(cond: bool, msg: str = "Verification check failed") -> None:
    if not cond:
        raise RuntimeError(msg)


def _require_strict_int(val: Any, name: str) -> int:
    _require(
        isinstance(val, int) and not isinstance(val, bool),
        f"Strict integer type violation for {name}: expected int (not bool/float/str), got {type(val).__name__}={val!r}",
    )
    return val


def _require_strict_bool(val: Any, name: str) -> bool:
    _require(
        isinstance(val, bool),
        f"Strict boolean type violation for {name}: expected bool, got {type(val).__name__}={val!r}",
    )
    return val


def _require_strict_num(val: Any, name: str) -> float:
    _require(
        isinstance(val, (int, float)) and not isinstance(val, bool),
        f"Strict numeric type violation for {name}: expected int/float (not bool/str), got {type(val).__name__}={val!r}",
    )
    fval = float(val)
    _require(math.isfinite(fval), f"Non-finite numeric value for {name}: {val!r}")
    return fval


def _validate_hill_param_map(
    param_map: Any,
    source_name: str,
) -> dict[str, dict[int, tuple[int, tuple[float, float, float], float]]]:
    """Strictly validate structure, types, 5-fold completeness, and physical bounds for all 20 Hill records."""
    _require(isinstance(param_map, dict), f"{source_name}.fold_local_hill_parameters must be dict, got {type(param_map).__name__}")
    _require(
        set(param_map.keys()) == set(EXPECTED_CYP_ISOFORMS),
        f"{source_name}.fold_local_hill_parameters keys mismatch: got {sorted(param_map.keys())} != expected {list(EXPECTED_CYP_ISOFORMS)}",
    )
    parsed: dict[str, dict[int, tuple[int, tuple[float, float, float], float]]] = {}
    max_mae_span = ASSAY_CEIL_PIC50 - ASSAY_FLOOR_PIC50
    for iso in EXPECTED_CYP_ISOFORMS:
        recs = param_map[iso]
        _require(
            isinstance(recs, list) and len(recs) == 5,
            f"{source_name}.fold_local_hill_parameters.{iso} must be a 5-element list, got {type(recs).__name__} len={len(recs) if isinstance(recs, list) else 'N/A'}",
        )
        seen_folds: dict[int, tuple[int, tuple[float, float, float], float]] = {}
        n_fit_values: list[int] = []
        for idx, rec in enumerate(recs):
            rec_name = f"{source_name}.fold_local_hill_parameters.{iso}[{idx}]"
            _require(isinstance(rec, dict), f"{rec_name} must be dict, got {type(rec).__name__}")
            _require(
                set(rec.keys()) == EXPECTED_HILL_RECORD_KEYS,
                f"{rec_name} keys mismatch: got {sorted(rec.keys())} != expected {sorted(EXPECTED_HILL_RECORD_KEYS)}",
            )
            fold = _require_strict_int(rec["fold"], f"{rec_name}.fold")
            _require(0 <= fold <= 4, f"{rec_name}.fold={fold} outside valid fold set {{0, 1, 2, 3, 4}}")
            _require(fold not in seen_folds, f"Duplicate fold {fold} in {source_name}.fold_local_hill_parameters.{iso}")

            n_fit = _require_strict_int(rec["n_fit_drc"], f"{rec_name}.n_fit_drc")
            _require(
                n_fit >= HILL_MIN_TRAIN_DRC,
                f"{rec_name}.n_fit_drc={n_fit} invalid (must be strict int >= {HILL_MIN_TRAIN_DRC})",
            )

            params = rec["params_b_delta_slope"]
            _require(
                isinstance(params, list) and len(params) == 3,
                f"{rec_name}.params_b_delta_slope must be a 3-element list [b, delta, slope], got {params!r}",
            )
            b = _require_strict_num(params[0], f"{rec_name}.params_b_delta_slope[0](b)")
            delta = _require_strict_num(params[1], f"{rec_name}.params_b_delta_slope[1](delta)")
            slope = _require_strict_num(params[2], f"{rec_name}.params_b_delta_slope[2](slope)")
            _require(
                HILL_BOUNDS_B[0] <= b <= HILL_BOUNDS_B[1],
                f"{rec_name}.b={b} outside valid Hill bound {HILL_BOUNDS_B}",
            )
            _require(
                HILL_BOUNDS_DELTA[0] <= delta <= HILL_BOUNDS_DELTA[1],
                f"{rec_name}.delta={delta} outside valid Hill bound {HILL_BOUNDS_DELTA}",
            )
            _require(
                HILL_BOUNDS_SLOPE[0] <= slope <= HILL_BOUNDS_SLOPE[1],
                f"{rec_name}.slope={slope} outside physically valid positive Hill slope bound {HILL_BOUNDS_SLOPE}",
            )

            fit_mae = _require_strict_num(rec["train_fold_fit_mae"], f"{rec_name}.train_fold_fit_mae")
            _require(
                0.0 < fit_mae < max_mae_span,
                f"{rec_name}.train_fold_fit_mae={fit_mae} outside physically valid domain (0.0, {max_mae_span:.2f})",
            )

            seen_folds[fold] = (n_fit, (b, delta, slope), fit_mae)
            n_fit_values.append(n_fit)

        _require(
            set(seen_folds.keys()) == {0, 1, 2, 3, 4},
            f"{source_name}.fold_local_hill_parameters.{iso} missing folds: got {sorted(seen_folds.keys())}",
        )
        # In 5-fold CV, each overlapping DRC molecule belongs to folds != k in exactly 4 of 5 folds.
        total_train_sum = sum(n_fit_values)
        _require(
            total_train_sum % 4 == 0,
            f"{source_name}.fold_local_hill_parameters.{iso} n_fit_drc={n_fit_values} violates 5-fold partition invariant sum % 4 == 0 (sum={total_train_sum})",
        )
        n_total = total_train_sum // 4
        for f_id, (nf, _, _) in seen_folds.items():
            _require(
                0 < nf < n_total,
                f"{source_name}.fold_local_hill_parameters.{iso} fold {f_id} n_fit_drc={nf} violates 0 < n_fit_drc < n_total={n_total}",
            )
        parsed[iso] = seen_folds

    n_pairs = sum(len(v) for v in parsed.values())
    _require(n_pairs == 20, f"{source_name} expected 20 unique (isoform, fold) Hill records, got {n_pairs}")
    return parsed


def _validate_archived_hill_fits(hill: Any, fl_cyp: Any) -> float:
    """Validate schema, physical bounds, and exact cross-archive agreement of all 20 archived Hill fits."""
    _require(isinstance(hill, dict), f"fold_local_hill_params.json root must be dict, got {type(hill).__name__}")
    _require(isinstance(fl_cyp, dict), f"openadmet__cyp_inhibition_fold_local_inductive.json root must be dict, got {type(fl_cyp).__name__}")

    _require(isinstance(hill.get("protocol_note"), str) and len(hill["protocol_note"].strip()) > 0, "fold_local_hill_params.json missing protocol_note")
    conc_uM = _require_strict_num(hill.get("screening_conc_uM"), "hill.screening_conc_uM")
    _require(conc_uM > 0.0 and abs(conc_uM - HILL_CONC_UM) <= 1e-6, f"hill.screening_conc_uM={conc_uM} mismatch vs {HILL_CONC_UM}")
    pC = _require_strict_num(hill.get("pC"), "hill.pC")
    expected_pC = -math.log10(conc_uM * 1e-6)
    _require(abs(pC - expected_pC) <= 1e-6, f"hill.pC={pC} inconsistent with -log10(screening_conc_uM*1e-6)={expected_pC}")
    floor_val = _require_strict_num(hill.get("assay_floor_pIC50"), "hill.assay_floor_pIC50")
    _require(abs(floor_val - ASSAY_FLOOR_PIC50) <= 1e-6, f"hill.assay_floor_pIC50={floor_val} mismatch vs {ASSAY_FLOOR_PIC50}")
    _require(_require_strict_int(hill.get("n_isoforms"), "hill.n_isoforms") == 4, "hill.n_isoforms != 4")
    _require(_require_strict_int(hill.get("n_folds"), "hill.n_folds") == 5, "hill.n_folds != 5")
    _require(_require_strict_int(hill.get("total_fold_fits"), "hill.total_fold_fits") == 20, "hill.total_fold_fits != 20")

    _require(
        fl_cyp.get("tag") == "openadmet__cyp_inhibition_fold_local_inductive",
        f"Unexpected fl_cyp.tag={fl_cyp.get('tag')!r}",
    )
    _require(
        isinstance(fl_cyp.get("targets"), dict) and set(fl_cyp["targets"].keys()) == EXPECTED_CYP_TARGETS,
        f"fl_cyp.targets keys mismatch: expected {sorted(EXPECTED_CYP_TARGETS)}",
    )

    hill_macro = hill.get("macro_summary_physnet_full")
    fl_macro_all = fl_cyp.get("macro_summary")
    _require(isinstance(hill_macro, dict) and set(hill_macro.keys()) == EXPECTED_HILL_MACRO_KEYS, "Invalid hill.macro_summary_physnet_full keys")
    _require(
        isinstance(fl_macro_all, dict)
        and isinstance(fl_macro_all.get("OpenADMET_PhysNet_Full"), dict)
        and set(fl_macro_all["OpenADMET_PhysNet_Full"].keys()) == EXPECTED_HILL_MACRO_KEYS,
        "Invalid fl_cyp.macro_summary.OpenADMET_PhysNet_Full keys",
    )
    fl_macro = fl_macro_all["OpenADMET_PhysNet_Full"]
    for mk in EXPECTED_HILL_MACRO_KEYS:
        hv = _require_strict_num(hill_macro[mk], f"hill.macro_summary_physnet_full.{mk}")
        fv = _require_strict_num(fl_macro[mk], f"fl_cyp.macro_summary.OpenADMET_PhysNet_Full.{mk}")
        _require(abs(hv - fv) == 0.0, f"Cross-archive macro_summary mismatch on {mk}: hill={hv} vs fl_cyp={fv}")

    # Independently validate BOTH JSON copies so Python equality (0 == 0.0 == False) cannot hide type tampering
    parsed_hill = _validate_hill_param_map(hill.get("fold_local_hill_parameters"), "fold_local_hill_params.json")
    parsed_fl = _validate_hill_param_map(fl_cyp.get("fold_local_hill_parameters"), "openadmet__cyp_inhibition_fold_local_inductive.json")

    _require(
        hill["fold_local_hill_parameters"] == fl_cyp["fold_local_hill_parameters"],
        "Cross-archive mismatch: fold_local_hill_params.json != openadmet__cyp_inhibition_fold_local_inductive.json",
    )
    max_hill_diff = 0.0
    for iso in EXPECTED_CYP_ISOFORMS:
        for fold in range(5):
            nf_h, (b_h, d_h, s_h), mae_h = parsed_hill[iso][fold]
            nf_f, (b_f, d_f, s_f), mae_f = parsed_fl[iso][fold]
            _require(nf_h == nf_f, f"Cross-archive n_fit_drc mismatch on {iso} fold {fold}: {nf_h} != {nf_f}")
            max_hill_diff = max(max_hill_diff, abs(b_h - b_f), abs(d_h - d_f), abs(s_h - s_f), abs(mae_h - mae_f))
    _require(max_hill_diff == 0.0, f"Cross-archive Hill parameter numerical mismatch: max|Delta|={max_hill_diff}")
    return max_hill_diff


def _import_pkg_module(root: Path, mod_name: str):
    """Import a single internal package module without loading unrelated torch/GBDT libraries."""
    import importlib

    for p in (root / "src", root):
        sp = str(p)
        if p.exists() and sp not in sys.path:
            sys.path.insert(0, sp)
    for prefix in ("openadmet_physics", "src"):
        try:
            return importlib.import_module(f"{prefix}.{mod_name}")
        except ImportError:
            continue
    raise ImportError(f"Could not import {mod_name} from openadmet_physics or src under {root}")


def pred_hill(params, l2fc):
    import numpy as np

    b, delta, slope = params
    frac_inh = np.clip(1.0 - 2.0 ** (slope * (l2fc - b)), 0.004, 0.996)
    return np.clip(PC + np.log10(frac_inh / (1.0 - frac_inh)) + delta, ASSAY_FLOOR_PIC50, 7.0)


def build_fold_local_hill_targets(root: Path):
    """Fit 3-parameter Hill isotherms strictly inside each training fold (folds != k)."""
    import numpy as np
    import pandas as pd
    from scipy.optimize import minimize

    curate_datasets = _import_pkg_module(root, "curate_datasets")
    canonicalize_smiles = curate_datasets.canonicalize_smiles

    cur_dir = root / "data" / "curated"
    raw_dir = root / "data" / "raw" / "openadmet"

    tr_drc = pd.read_parquet(cur_dir / "openadmet" / "cyp_inhibition_train_drc_only.parquet")
    folds = np.load(cur_dir / "folds" / "openadmet__cyp_inhibition_folds.npy")
    sc = pd.read_csv(raw_dir / "cyp_single_conc_train.csv")
    sc["can_smiles"] = [canonicalize_smiles(s)[0] for s in sc["SMILES"]]
    sc = sc[sc["can_smiles"].notna()].copy()

    isos = ["CYP1A2", "CYP2C9", "CYP2D6", "CYP3A4"]
    targets = [f"{e}_pIC50_direct_inhibition" for e in isos]
    std_cols = [f"{e}_pIC50_direct_inhibition_std" for e in isos]

    sc_by_enz = {}
    for enz in isos:
        sc_by_enz[enz] = (
            sc[sc["enzyme"] == enz]
            .groupby("can_smiles", as_index=False)
            .agg({"log2fc_estimate": "median", "log2fc_fdr": "min"})
        )

    n_tr = len(tr_drc)
    fold_Y = {}
    fold_W = {}
    hill_audit = {enz: [] for enz in isos}
    Y_oof_ext = np.full((n_tr, 4), np.nan, dtype=np.float64)

    for k in range(5):
        Yk = np.full((n_tr, 4), np.nan, dtype=np.float64)
        Wk = np.ones((n_tr, 4), dtype=np.float64)
        tr_mask_k = folds != k
        va_mask_k = folds == k

        for j, (enz, col, scol) in enumerate(zip(isos, targets, std_cols)):
            sub = sc_by_enz[enz]
            tr_sub_df = tr_drc.loc[tr_mask_k, ["can_smiles", col]].dropna()
            m = tr_sub_df.merge(sub, on="can_smiles")
            l2_fit = m["log2fc_estimate"].values.astype(float)
            y_fit = m[col].values.astype(float)
            res = minimize(
                lambda p: float(np.mean(np.abs(y_fit - pred_hill(p, l2_fit)))),
                x0=np.array([0.0, 0.0, 1.0]),
                bounds=[(-0.5, 0.8), (-1.5, 1.5), (0.4, 2.0)],
                method="L-BFGS-B",
            )
            fit_mae = float(np.mean(np.abs(y_fit - pred_hill(res.x, l2_fit))))
            hill_audit[enz].append(
                {
                    "fold": k,
                    "n_fit_drc": int(len(m)),
                    "params_b_delta_slope": [round(float(x), 4) for x in res.x],
                    "train_fold_fit_mae": round(fit_mae, 4),
                }
            )

            sc_vals = pred_hill(res.x, sub["log2fc_estimate"].values.astype(float))
            is_inact = (sub["log2fc_fdr"].values > 0.05) | (sub["log2fc_estimate"].values >= -0.15)
            sc_vals = np.where(is_inact, ASSAY_FLOOR_PIC50, sc_vals)
            sc_map = dict(zip(sub["can_smiles"].tolist(), sc_vals.tolist()))

            y_raw = tr_drc[col].values.astype(np.float64).copy()
            s_raw = (
                tr_drc[scol].values.astype(np.float64).copy()
                if scol in tr_drc.columns
                else np.full(n_tr, np.nan)
            )
            smis = tr_drc["can_smiles"].tolist()
            for i in range(n_tr):
                if not np.isfinite(y_raw[i]) and smis[i] in sc_map:
                    y_raw[i] = sc_map[smis[i]]
                    s_raw[i] = 0.55
            w_col = np.ones(n_tr, dtype=np.float64)
            ok_s = np.isfinite(s_raw) & (s_raw > 0)
            w_col[ok_s] = np.clip(1.0 / (1.0 + (s_raw[ok_s] / 0.35) ** 2), 0.25, 1.0)
            Yk[:, j] = y_raw
            Wk[:, j] = w_col
            Y_oof_ext[va_mask_k, j] = y_raw[va_mask_k]

        fold_Y[k] = Yk.astype(np.float32)
        fold_W[k] = Wk.astype(np.float32)

    return tr_drc, folds, fold_Y, fold_W, Y_oof_ext, hill_audit


def fit_fold_svd(E_cm, E_mf, E_cb, tr_idx_f, va_idx_f, te_idx):
    """Fit TruncatedSVD (128+96+64=288d) STRICTLY on training fold indices `tr_idx_f`."""
    import numpy as np
    from sklearn.decomposition import TruncatedSVD

    z_tr_list, z_va_list, z_te_list = [], [], []
    for arr, n_comp in [(E_cm, 128), (E_mf, 96), (E_cb, 64)]:
        A_tr = arr[tr_idx_f]
        mu = A_tr.mean(axis=0, keepdims=True)
        nc = min(n_comp, A_tr.shape[0] - 1, A_tr.shape[1] - 1)
        svd = TruncatedSVD(n_components=nc, random_state=42)
        z_tr_list.append(svd.fit_transform(A_tr - mu).astype(np.float32))
        z_va_list.append(svd.transform(arr[va_idx_f] - mu).astype(np.float32))
        z_te_list.append(svd.transform(arr[te_idx] - mu).astype(np.float32))
    return np.hstack(z_tr_list), np.hstack(z_va_list), np.hstack(z_te_list)


def run_hill_gpu(root: Path, cache_hill: Path):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import numpy as np
    import pandas as pd
    import torch
    from chemprop import featurizers as cp_feat
    from chemprop.data import BatchMolGraph
    from rdkit import Chem, RDLogger
    from sklearn.preprocessing import RobustScaler

    gfd = _import_pkg_module(root, "gpu_foundation_dmpnn")
    RDLogger.DisableLog("rdApp.*")

    cur_dir = root / "data" / "curated"
    feat_dir = root / "data" / "features"
    fm_cache = root / "scratch" / "fm_cache"
    cache_hill.mkdir(parents=True, exist_ok=True)

    print(f"[FOLD-LOCAL HILL GPU] device={gfd.DEVICE}", flush=True)
    tr_drc, folds, fold_Y, fold_W, Y_oof_ext, hill_audit = build_fold_local_hill_targets(root)
    (cache_hill / "fold_local_hill_audit.json").write_text(json.dumps(hill_audit, indent=2) + "\n")
    np.save(cache_hill / "Y_oof_ext.npy", Y_oof_ext)
    te_df = pd.read_parquet(cur_dir / "openadmet" / "cyp_inhibition_test.parquet")

    master_df = pd.read_parquet(cur_dir / "master_molecules.parquet")
    phys_df = pd.read_parquet(feat_dir / "master_physics_3d.parquet")
    all_smis = master_df["can_smiles"].tolist()
    smi_to_idx = {s: i for i, s in enumerate(all_smis)}
    phys_cols = [c for c in phys_df.columns if c not in ("mol_id", "can_smiles", "_valid")]
    phys_aligned = master_df[["can_smiles"]].merge(
        phys_df[["can_smiles"] + phys_cols], on="can_smiles", how="left"
    )
    X_PHYS_ALL = gfd.sanitize(phys_aligned[phys_cols].values)

    E_FM_ALL = np.hstack(
        [
            np.load(fm_cache / "emb_chemeleon.npy").astype(np.float32),
            np.load(fm_cache / "emb_molformer.npy").astype(np.float32),
            np.load(fm_cache / "emb_chemberta.npy").astype(np.float32),
        ]
    ).astype(np.float32)

    tr_idx = np.array([smi_to_idx[s] for s in tr_drc["can_smiles"].tolist()], dtype=int)
    te_idx = np.array([smi_to_idx[s] for s in te_df["can_smiles"].tolist()], dtype=int)
    n_tr, n_te, n_tasks = len(tr_idx), len(te_idx), 4

    def train_fm_fold_local(X_tr_raw, X_te_raw):
        oof = np.full((n_tr, n_tasks), np.nan, dtype=np.float32)
        test_preds = np.zeros((n_te, n_tasks), dtype=np.float32)
        epochs, bs = 32, 256
        for fold in range(5):
            Y_tr = fold_Y[fold]
            W_tr = fold_W[fold]
            va_mask = folds == fold
            tr_pos = np.where(~va_mask)[0]
            va_pos = np.where(va_mask)[0]

            y_mu = np.zeros(n_tasks, dtype=np.float32)
            y_sd = np.ones(n_tasks, dtype=np.float32)
            for j in range(n_tasks):
                v = Y_tr[tr_pos, j]
                v = v[np.isfinite(v)]
                y_mu[j] = float(v.mean())
                y_sd[j] = max(float(v.std()), 1e-4)
            Y_tr_s = (Y_tr - y_mu) / y_sd

            mu_x = X_tr_raw[tr_pos].mean(axis=0, keepdims=True)
            sd_x = np.maximum(X_tr_raw[tr_pos].std(axis=0, keepdims=True), 1e-4)
            Xtr_t = torch.tensor(np.clip((X_tr_raw[tr_pos] - mu_x) / sd_x, -6.0, 6.0), device=gfd.DEVICE)
            Xva_t = torch.tensor(np.clip((X_tr_raw[va_pos] - mu_x) / sd_x, -6.0, 6.0), device=gfd.DEVICE)
            Xte_t = torch.tensor(np.clip((X_te_raw - mu_x) / sd_x, -6.0, 6.0), device=gfd.DEVICE)
            Ytr_t = torch.tensor(Y_tr_s[tr_pos], device=gfd.DEVICE)
            Wtr_t = torch.tensor(W_tr[tr_pos], device=gfd.DEVICE)
            y_sd_t = torch.tensor(y_sd, device=gfd.DEVICE)
            y_mu_t = torch.tensor(y_mu, device=gfd.DEVICE)

            fold_va_ens = np.zeros((len(va_pos), n_tasks), dtype=np.float32)
            fold_te_ens = np.zeros((n_te, n_tasks), dtype=np.float32)
            for sd_i in range(2):
                torch.manual_seed(2024 + fold * 10 + sd_i)
                model = gfd.ResidualFMMLP(X_tr_raw.shape[1], n_tasks, hidden=640, dropout=0.28).to(gfd.DEVICE)
                opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=3e-3)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
                best_sc, best_va, best_te = -1e9, None, None
                rng = np.random.default_rng(300 + fold * 10 + sd_i)
                for ep in range(epochs):
                    model.train()
                    order = rng.permutation(len(tr_pos))
                    for i in range(0, len(order), bs):
                        idx = order[i : i + bs]
                        opt.zero_grad(set_to_none=True)
                        loss = gfd.masked_loss(model(Xtr_t[idx]), Ytr_t[idx], Wtr_t[idx], "regression")
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                    sched.step()
                    if (ep + 1) % 3 == 0 or ep >= epochs - 5:
                        model.eval()
                        with torch.no_grad():
                            vp = (model(Xva_t) * y_sd_t + y_mu_t).cpu().numpy()
                        sc = float(
                            np.mean(
                                [
                                    gfd.score_metric(Y_tr[va_pos, j], vp[:, j], "regression", "MAE")
                                    for j in range(n_tasks)
                                ]
                            )
                        )
                        if sc > best_sc:
                            best_sc, best_va = sc, vp
                            with torch.no_grad():
                                best_te = (model(Xte_t) * y_sd_t + y_mu_t).cpu().numpy()
                fold_va_ens += best_va / 2.0
                fold_te_ens += best_te / 2.0
                del model
            oof[va_pos] = fold_va_ens
            test_preds += fold_te_ens / 5.0
            del Xtr_t, Xva_t, Xte_t
            gfd.sync_and_clear()
        return oof, test_preds

    t0 = time.time()
    for mtag, Xtr, Xte in [
        ("fm_pure_mlp", E_FM_ALL[tr_idx], E_FM_ALL[te_idx]),
        (
            "fm_phys_mlp",
            np.hstack([E_FM_ALL[tr_idx], X_PHYS_ALL[tr_idx]]),
            np.hstack([E_FM_ALL[te_idx], X_PHYS_ALL[te_idx]]),
        ),
    ]:
        oof, te_p = train_fm_fold_local(Xtr, Xte)
        np.save(cache_hill / f"{mtag}__oof.npy", oof)
        np.save(cache_hill / f"{mtag}__test.npy", te_p)
        print(f"  [HILL GPU {mtag}] done ({time.time() - t0:.1f}s)", flush=True)

    del E_FM_ALL
    gc.collect()
    gfd.sync_and_clear()

    ckpt = torch.load(fm_cache / "chemeleon_mp.pt", map_location="cpu", weights_only=True)
    chemeleon_hp, chemeleon_sd = ckpt["hyper_parameters"], ckpt["state_dict"]
    featurizer = cp_feat.SimpleMoleculeMolGraphFeaturizer()
    uniq_idx = sorted(set(tr_idx.tolist()) | set(te_idx.tolist()))
    idx_to_pos = {u: i for i, u in enumerate(uniq_idx)}
    mgraphs_sub = [featurizer(Chem.MolFromSmiles(all_smis[u])) for u in uniq_idx]
    tr_sub = [mgraphs_sub[idx_to_pos[u]] for u in tr_idx]
    te_sub = [mgraphs_sub[idx_to_pos[u]] for u in te_idx]
    X_PHYS_TR = X_PHYS_ALL[tr_idx]
    X_PHYS_TE = X_PHYS_ALL[te_idx]
    use_amp = gfd.DEVICE.type in ("cuda", "mps")

    for mtag, use_phys in [("dmpnn_pure", False), ("dmpnn_phys", True)]:
        t1 = time.time()
        oof = np.full((n_tr, n_tasks), np.nan, dtype=np.float32)
        test_preds = np.zeros((n_te, n_tasks), dtype=np.float32)
        epochs, bs = 8, 256
        for fold in range(5):
            Y_tr = fold_Y[fold]
            W_tr = fold_W[fold]
            va_mask = folds == fold
            tr_pos = np.where(~va_mask)[0]
            va_pos = np.where(va_mask)[0]

            y_mu = np.zeros(n_tasks, dtype=np.float32)
            y_sd = np.ones(n_tasks, dtype=np.float32)
            for j in range(n_tasks):
                v = Y_tr[tr_pos, j]
                v = v[np.isfinite(v)]
                y_mu[j] = float(v.mean())
                y_sd[j] = max(float(v.std()), 1e-4)
            Y_tr_s = (Y_tr - y_mu) / y_sd
            y_sd_t = torch.tensor(y_sd, device=gfd.DEVICE)
            y_mu_t = torch.tensor(y_mu, device=gfd.DEVICE)

            if use_phys:
                sc = RobustScaler()
                Xp_tr = np.clip(sc.fit_transform(X_PHYS_TR[tr_pos]), -6.0, 6.0).astype(np.float32)
                Xp_va = np.clip(sc.transform(X_PHYS_TR[va_pos]), -6.0, 6.0).astype(np.float32)
                Xp_te = np.clip(sc.transform(X_PHYS_TE), -6.0, 6.0).astype(np.float32)
                extra_dim = Xp_tr.shape[1]
            else:
                Xp_tr = Xp_va = Xp_te = None
                extra_dim = 0

            torch.manual_seed(42 + fold)
            model = gfd.CheMeleonFineTuneNet(
                chemeleon_hp, chemeleon_sd, n_tasks, extra_dim=extra_dim, dropout=0.22
            ).to(gfd.DEVICE)
            opt = torch.optim.AdamW(
                [
                    {"params": model.mp.parameters(), "lr": 1.8e-4, "weight_decay": 1e-4},
                    {
                        "params": [p for n, p in model.named_parameters() if not n.startswith("mp.")],
                        "lr": 1.2e-3,
                        "weight_decay": 1e-4,
                    },
                ]
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
            best_sc, best_va, best_state = -1e9, None, None
            rng = np.random.default_rng(100 + fold)

            for ep in range(epochs):
                model.train()
                order = rng.permutation(len(tr_pos))
                for i in range(0, len(order), bs):
                    b_loc = order[i : i + bs]
                    b_orig = tr_pos[b_loc]
                    bmg = BatchMolGraph([tr_sub[k] for k in b_orig])
                    bmg.to(device=gfd.DEVICE)
                    yb = torch.tensor(Y_tr_s[b_orig], device=gfd.DEVICE)
                    wb = torch.tensor(W_tr[b_orig], device=gfd.DEVICE)
                    xb = torch.tensor(Xp_tr[b_loc], device=gfd.DEVICE) if use_phys else None
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(gfd.DEVICE.type, dtype=torch.float16, enabled=use_amp):
                        logits = model(bmg, xb)
                    loss = gfd.masked_loss(logits.float(), yb, wb, "regression")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
                if ep >= 2 and ((ep + 1) % 2 == 0 or ep >= epochs - 3):
                    model.eval()
                    va_ps = []
                    with torch.no_grad():
                        for i in range(0, len(va_pos), 256):
                            b_orig = va_pos[i : i + 256]
                            bmg = BatchMolGraph([tr_sub[k] for k in b_orig])
                            bmg.to(device=gfd.DEVICE)
                            xb = torch.tensor(Xp_va[i : i + 256], device=gfd.DEVICE) if use_phys else None
                            with torch.amp.autocast(gfd.DEVICE.type, dtype=torch.float16, enabled=use_amp):
                                out = model(bmg, xb)
                            va_ps.append((out.float() * y_sd_t + y_mu_t).cpu().numpy())
                    vp = np.vstack(va_ps)
                    sc_v = float(
                        np.mean(
                            [
                                gfd.score_metric(Y_tr[va_pos, j], vp[:, j], "regression", "MAE")
                                for j in range(n_tasks)
                            ]
                        )
                    )
                    if sc_v > best_sc:
                        best_sc, best_va = sc_v, vp
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            oof[va_pos] = best_va
            model.load_state_dict({k: v.to(gfd.DEVICE) for k, v in best_state.items()})
            model.eval()
            te_ps = []
            with torch.no_grad():
                for i in range(0, n_te, 256):
                    bmg = BatchMolGraph(te_sub[i : i + 256])
                    bmg.to(device=gfd.DEVICE)
                    xb = torch.tensor(Xp_te[i : i + 256], device=gfd.DEVICE) if use_phys else None
                    with torch.amp.autocast(gfd.DEVICE.type, dtype=torch.float16, enabled=use_amp):
                        out = model(bmg, xb)
                    te_ps.append((out.float() * y_sd_t + y_mu_t).cpu().numpy())
            test_preds += np.vstack(te_ps) / 5.0
            del model, best_state
            gfd.sync_and_clear()
        np.save(cache_hill / f"{mtag}__oof.npy", oof)
        np.save(cache_hill / f"{mtag}__test.npy", test_preds)
        print(f"  [HILL GPU {mtag}] done ({time.time() - t1:.1f}s)", flush=True)
    print(f"[FOLD-LOCAL HILL GPU DONE] total={time.time() - t0:.1f}s", flush=True)


def fit_single_fold_tab(model_kind, Xtr_f, ytr_f, wtr_f, Xva_f, yva_f, Xte_f, task, n_tr_eff, fold, n_threads=4):
    import lightgbm as lgb
    import numpy as np
    import xgboost as xgb
    from catboost import CatBoostClassifier, CatBoostRegressor
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import RobustScaler
    from sklearn.svm import SVC, SVR

    is_small = n_tr_eff < 1600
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
            colsample_bytree=0.25 if Xtr_f.shape[1] > 1000 else 0.65,
            reg_alpha=0.5,
            reg_lambda=2.0,
            n_jobs=n_threads,
            random_state=42 + fold,
            verbose=-1,
        )
        if task == "classification":
            m = lgb.LGBMClassifier(**params)
            m.fit(
                Xtr_f,
                ytr_f.astype(int),
                sample_weight=wtr_f,
                eval_set=[(Xva_f, yva_f.astype(int))],
                callbacks=[lgb.early_stopping(45, verbose=False)],
            )
            return m.predict_proba(Xva_f)[:, 1], m.predict_proba(Xte_f)[:, 1]
        m = lgb.LGBMRegressor(**params)
        m.fit(
            Xtr_f,
            ytr_f,
            sample_weight=wtr_f,
            eval_set=[(Xva_f, yva_f)],
            callbacks=[lgb.early_stopping(45, verbose=False)],
        )
        return m.predict(Xva_f), m.predict(Xte_f)
    if model_kind == "catboost":
        params = dict(
            iterations=650 if not is_small else 750,
            learning_rate=0.055 if not is_small else 0.03,
            depth=6 if not is_small else 5,
            l2_leaf_reg=5.0 if is_small else 3.5,
            rsm=0.08 if (Xtr_f.shape[1] > 1200 and not is_small) else (0.18 if Xtr_f.shape[1] > 1200 else 0.55),
            border_count=32 if not is_small else 64,
            random_seed=42 + fold,
            thread_count=n_threads,
            verbose=False,
            allow_writing_files=False,
        )
        if task == "classification":
            m = CatBoostClassifier(eval_metric="Logloss", **params)
            m.fit(
                Xtr_f,
                ytr_f.astype(int),
                sample_weight=wtr_f,
                eval_set=(Xva_f, yva_f.astype(int)),
                early_stopping_rounds=55,
                verbose=False,
            )
            return m.predict_proba(Xva_f)[:, 1], m.predict_proba(Xte_f)[:, 1]
        m = CatBoostRegressor(loss_function="RMSE", **params)
        m.fit(
            Xtr_f,
            ytr_f,
            sample_weight=wtr_f,
            eval_set=(Xva_f, yva_f),
            early_stopping_rounds=55,
            verbose=False,
        )
        return m.predict(Xva_f), m.predict(Xte_f)
    if model_kind == "xgb":
        params = dict(
            n_estimators=750 if not is_small else 600,
            learning_rate=0.035 if not is_small else 0.025,
            max_depth=6 if not is_small else 4,
            max_bin=128,
            min_child_weight=5 if not is_small else 3,
            subsample=0.8,
            colsample_bytree=0.22 if Xtr_f.shape[1] > 1000 else 0.55,
            reg_alpha=0.5,
            reg_lambda=2.5,
            tree_method="hist",
            n_jobs=n_threads,
            random_state=42 + fold,
            early_stopping_rounds=45,
        )
        if task == "classification":
            m = xgb.XGBClassifier(eval_metric="logloss", **params)
            m.fit(Xtr_f, ytr_f.astype(int), sample_weight=wtr_f, eval_set=[(Xva_f, yva_f.astype(int))], verbose=False)
            return m.predict_proba(Xva_f)[:, 1], m.predict_proba(Xte_f)[:, 1]
        m = xgb.XGBRegressor(eval_metric="rmse", **params)
        m.fit(Xtr_f, ytr_f, sample_weight=wtr_f, eval_set=[(Xva_f, yva_f)], verbose=False)
        return m.predict(Xva_f), m.predict(Xte_f)
    if model_kind == "linear_smooth":
        sc = RobustScaler()
        Ztr = np.clip(sc.fit_transform(Xtr_f), -6, 6)
        Zva = np.clip(sc.transform(Xva_f), -6, 6)
        Zte = np.clip(sc.transform(Xte_f), -6, 6)
        if task == "classification":
            m = LogisticRegression(C=0.06 if is_small else 0.12, max_iter=500)
            m.fit(Ztr, ytr_f.astype(int), sample_weight=wtr_f)
            return m.predict_proba(Zva)[:, 1], m.predict_proba(Zte)[:, 1]
        m = Ridge(alpha=180.0 if is_small else 90.0)
        m.fit(Ztr, ytr_f, sample_weight=wtr_f)
        return m.predict(Zva), m.predict(Zte)
    if model_kind == "rbf_kernel":
        sc = RobustScaler()
        Ztr = np.clip(sc.fit_transform(Xtr_f), -6, 6)
        Zva = np.clip(sc.transform(Xva_f), -6, 6)
        Zte = np.clip(sc.transform(Xte_f), -6, 6)
        if task == "classification":
            m = SVC(C=1.5, kernel="rbf", gamma="scale", probability=True, random_state=42 + fold)
            m.fit(Ztr, ytr_f.astype(int), sample_weight=wtr_f)
            return m.predict_proba(Zva)[:, 1], m.predict_proba(Zte)[:, 1]
        m = SVR(C=2.0, kernel="rbf", gamma="scale", epsilon=0.1)
        m.fit(Ztr, ytr_f, sample_weight=wtr_f)
        return m.predict(Zva), m.predict(Zte)
    if model_kind == "et":
        if task == "classification":
            m = ExtraTreesClassifier(
                n_estimators=400, max_features="sqrt", min_samples_leaf=2, n_jobs=n_threads, random_state=42 + fold
            )
            m.fit(Xtr_f, ytr_f.astype(int), sample_weight=wtr_f)
            return m.predict_proba(Xva_f)[:, 1], m.predict_proba(Xte_f)[:, 1]
        m = ExtraTreesRegressor(
            n_estimators=400, max_features=0.35, min_samples_leaf=2, n_jobs=n_threads, random_state=42 + fold
        )
        m.fit(Xtr_f, ytr_f, sample_weight=wtr_f)
        return m.predict(Xva_f), m.predict(Xte_f)
    raise ValueError(model_kind)


def run_hill_local_and_stack(root: Path, cache_hill: Path):
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["OPENBLAS_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"

    import numpy as np
    import pandas as pd

    featurizers = _import_pkg_module(root, "featurizers")
    metrics_mod = _import_pkg_module(root, "metrics_and_stats")
    tls = _import_pkg_module(root, "train_local_gbdt_and_stack")
    smiles_to_maplight_fp = featurizers.smiles_to_maplight_fp
    smiles_to_morgan_fp = featurizers.smiles_to_morgan_fp
    smiles_to_rdkit2d_mqn = featurizers.smiles_to_rdkit2d_mqn
    bootstrap_ci = metrics_mod.bootstrap_ci
    compute_metric = metrics_mod.compute_metric
    paired_bootstrap_test = metrics_mod.paired_bootstrap_test
    st_rae = metrics_mod.st_rae

    cur_dir = root / "data" / "curated"
    feat_dir = root / "data" / "features"
    fm_cache = root / "scratch" / "fm_cache"
    res_dir = root / "results"
    res_bench = res_dir / "per_benchmark"
    res_preds = res_dir / "preds"
    res_bench.mkdir(parents=True, exist_ok=True)
    res_preds.mkdir(parents=True, exist_ok=True)

    tr_drc, folds, fold_Y, fold_W, Y_oof_ext, hill_audit = build_fold_local_hill_targets(root)
    te_df = pd.read_parquet(cur_dir / "openadmet" / "cyp_inhibition_test.parquet")
    master_df = pd.read_parquet(cur_dir / "master_molecules.parquet")
    smi_to_idx = {s: i for i, s in enumerate(master_df["can_smiles"].tolist())}

    E_cm = np.load(fm_cache / "emb_chemeleon.npy").astype(np.float32)
    E_mf = np.load(fm_cache / "emb_molformer.npy").astype(np.float32)
    E_cb = np.load(fm_cache / "emb_chemberta.npy").astype(np.float32)

    phys_df = pd.read_parquet(feat_dir / "master_physics_3d.parquet")
    phys_tbl = (
        phys_df[[c for c in phys_df.columns if c not in ("mol_id", "_valid")]]
        .drop_duplicates("can_smiles")
        .set_index("can_smiles")
    )

    tr_smis = tr_drc["can_smiles"].tolist()
    te_smis = te_df["can_smiles"].tolist()
    tr_idx = np.array([smi_to_idx[s] for s in tr_smis], dtype=int)
    te_idx = np.array([smi_to_idx[s] for s in te_smis], dtype=int)

    t0 = time.time()
    X_morg_tr = smiles_to_morgan_fp(tr_smis, radius=2, fp_size=2048, count=False).astype(np.float32)
    X_morg_te = smiles_to_morgan_fp(te_smis, radius=2, fp_size=2048, count=False).astype(np.float32)
    X_map_fp_tr = smiles_to_maplight_fp(tr_smis, include_rdkit_fp=True)
    X_map_fp_te = smiles_to_maplight_fp(te_smis, include_rdkit_fp=True)
    X_rdk_tr, _ = smiles_to_rdkit2d_mqn(tr_smis)
    X_rdk_te, _ = smiles_to_rdkit2d_mqn(te_smis)
    X_rdk_tr = np.nan_to_num(X_rdk_tr, nan=0.0, posinf=0.0, neginf=0.0)
    X_rdk_te = np.nan_to_num(X_rdk_te, nan=0.0, posinf=0.0, neginf=0.0)
    p_tr, _ = tls.align_table(phys_tbl, tr_smis)
    p_te, _ = tls.align_table(phys_tbl, te_smis)

    fold_blocks = {}
    for k in range(5):
        tr_m = folds != k
        va_m = folds == k
        f_tr_k, f_va_k, f_te_k = fit_fold_svd(E_cm, E_mf, E_cb, tr_idx[tr_m], tr_idx[va_m], te_idx)
        min_cnt = max(4, int(0.01 * int(tr_m.sum())))
        keep_fp = (X_map_fp_tr[tr_m] != 0).sum(axis=0) >= min_cnt
        X_ml_tr = np.hstack([X_map_fp_tr[tr_m][:, keep_fp], X_rdk_tr[tr_m]])
        X_ml_va = np.hstack([X_map_fp_tr[va_m][:, keep_fp], X_rdk_tr[va_m]])
        X_ml_te = np.hstack([X_map_fp_te[:, keep_fp], X_rdk_te])
        fold_blocks[k] = {
            "tr_m": tr_m,
            "va_m": va_m,
            "morg": (X_morg_tr[tr_m], X_morg_tr[va_m], X_morg_te),
            "ml": (X_ml_tr, X_ml_va, X_ml_te),
            "po": (p_tr[tr_m], p_tr[va_m], p_te),
            "pa": (
                np.hstack([X_ml_tr, p_tr[tr_m], f_tr_k]),
                np.hstack([X_ml_va, p_tr[va_m], f_va_k]),
                np.hstack([X_ml_te, p_te, f_te_k]),
            ),
            "dn": (
                np.hstack([X_rdk_tr[tr_m], p_tr[tr_m], f_tr_k]),
                np.hstack([X_rdk_tr[va_m], p_tr[va_m], f_va_k]),
                np.hstack([X_rdk_te, p_te, f_te_k]),
            ),
        }
    print(f"  [HILL LOCAL] Built strictly fold-inductive SVD + keep_fp blocks in {time.time() - t0:.1f}s", flush=True)

    gpu_models = {
        mtag: (np.load(cache_hill / f"{mtag}__oof.npy"), np.load(cache_hill / f"{mtag}__test.npy"))
        for mtag in ("fm_pure_mlp", "fm_phys_mlp", "dmpnn_pure", "dmpnn_phys")
    }
    targets = [
        "CYP1A2_pIC50_direct_inhibition",
        "CYP2C9_pIC50_direct_inhibition",
        "CYP2D6_pIC50_direct_inhibition",
        "CYP3A4_pIC50_direct_inhibition",
    ]

    per_target = {}
    unrounded_store = {}
    vs_orig = {}

    for j, tcol in enumerate(targets):
        n_tr, n_te = len(tr_smis), len(te_smis)
        y_te = te_df[tcol].values.astype(np.float64)
        lo_te = te_df[f"{tcol}_conf_low"].values.astype(np.float64)
        hi_te = te_df[f"{tcol}_conf_high"].values.astype(np.float64)
        y_oof_j = Y_oof_ext[:, j]

        names_tab = [
            ("morg", "lgbm", "morg"),
            ("ml_cb", "catboost", "ml"),
            ("ml_lgb", "lgbm", "ml"),
            ("ponly", "catboost", "po"),
            ("p_cb", "catboost", "pa"),
            ("p_lgb", "lgbm", "pa"),
            ("p_xgb", "xgb", "pa"),
            ("p_lin", "linear_smooth", "dn"),
            ("p_et", "et", "dn"),
        ]
        oofs = {nm: np.full(n_tr, np.nan, dtype=np.float64) for nm, _, _ in names_tab}
        tes = {nm: np.zeros(n_te, dtype=np.float64) for nm, _, _ in names_tab}

        for k in range(5):
            fb = fold_blocks[k]
            tr_m, va_m = fb["tr_m"], fb["va_m"]
            yk = fold_Y[k][:, j].astype(np.float64)
            wk = fold_W[k][:, j].astype(np.float64)
            tr_ok = np.isfinite(yk[tr_m])
            va_ok = np.isfinite(yk[va_m])
            ytr_f, wtr_f = yk[tr_m][tr_ok], wk[tr_m][tr_ok]
            yva_f = yk[va_m][va_ok]
            n_eff = int(np.isfinite(yk).sum())
            va_global_idx = np.where(va_m)[0][va_ok]

            for nm, kind, bkey in names_tab:
                Xtr_b, Xva_b, Xte_b = fb[bkey]
                vp, tp = fit_single_fold_tab(
                    kind, Xtr_b[tr_ok], ytr_f, wtr_f, Xva_b[va_ok], yva_f, Xte_b, "regression", n_eff, k, 4
                )
                oofs[nm][va_global_idx] = vp
                tes[nm] += tp / 5.0

        valid_y = np.isfinite(y_oof_j)
        oof_maplight = 0.55 * oofs["ml_cb"] + 0.45 * oofs["ml_lgb"]
        te_maplight = 0.55 * tes["ml_cb"] + 0.45 * tes["ml_lgb"]
        oof_phys_gbdt, te_phys_gbdt, _ = tls.optimize_oof_blend(
            {"cb": oofs["p_cb"], "lgb": oofs["p_lgb"], "xgb": oofs["p_xgb"]},
            {"cb": tes["p_cb"], "lgb": tes["p_lgb"], "xgb": tes["p_xgb"]},
            y_oof_j,
            "regression",
            "MAE",
            False,
        )
        p_gbdt_oof, p_gbdt_te = tls.z_average_pillar(
            [oofs["p_cb"], oofs["p_lgb"], oofs["p_xgb"], oofs["ml_cb"]],
            [tes["p_cb"], tes["p_lgb"], tes["p_xgb"], tes["ml_cb"]],
            valid_y,
            "regression",
        )
        p_sm_oof, p_sm_te = tls.z_average_pillar(
            [oofs["p_lin"], oofs["p_et"]], [tes["p_lin"], tes["p_et"]], valid_y, "regression"
        )
        p_fm_oof, p_fm_te = tls.z_average_pillar(
            [gpu_models["fm_pure_mlp"][0][:, j].astype(float), gpu_models["fm_phys_mlp"][0][:, j].astype(float)],
            [gpu_models["fm_pure_mlp"][1][:, j].astype(float), gpu_models["fm_phys_mlp"][1][:, j].astype(float)],
            valid_y,
            "regression",
        )
        p_cm_oof, p_cm_te = tls.z_average_pillar(
            [gpu_models["dmpnn_pure"][0][:, j].astype(float), gpu_models["dmpnn_phys"][0][:, j].astype(float)],
            [gpu_models["dmpnn_pure"][1][:, j].astype(float), gpu_models["dmpnn_phys"][1][:, j].astype(float)],
            valid_y,
            "regression",
        )
        oof_full, te_full, meta_w = tls.optimize_oof_blend(
            {
                "Pillar_Physics_QM_Dock": oofs["ponly"],
                "Pillar_MapLight_Phys_GBDT": p_gbdt_oof,
                "Pillar_Smooth_Dense": p_sm_oof,
                "Pillar_Foundation_ResMLP": p_fm_oof,
                "Pillar_CheMeleon_DMPNN": p_cm_oof,
            },
            {
                "Pillar_Physics_QM_Dock": tes["ponly"],
                "Pillar_MapLight_Phys_GBDT": p_gbdt_te,
                "Pillar_Smooth_Dense": p_sm_te,
                "Pillar_Foundation_ResMLP": p_fm_te,
                "Pillar_CheMeleon_DMPNN": p_cm_te,
            },
            y_oof_j,
            "regression",
            "MAE",
            False,
        )

        safe_col = tcol.replace(" ", "_").replace(">", "to").replace("/", "_")
        np.savez_compressed(
            res_preds / f"openadmet__cyp_inhibition_fold_local_inductive__{safe_col}.npz",
            y_te=y_te,
            conf_low=lo_te,
            conf_high=hi_te,
            te_morgan=tes["morg"],
            te_maplight=te_maplight,
            te_phys_only=tes["ponly"],
            te_phys_gbdt=te_phys_gbdt,
            te_fm_pure=gpu_models["fm_pure_mlp"][1][:, j].astype(float),
            te_fm_phys=gpu_models["fm_phys_mlp"][1][:, j].astype(float),
            te_dmpnn_pure=gpu_models["dmpnn_pure"][1][:, j].astype(float),
            te_dmpnn_phys=gpu_models["dmpnn_phys"][1][:, j].astype(float),
            te_full=te_full,
        )

        models_eval = {
            "Morgan_LGBM": tes["morg"],
            "Physics_Only_CatBoost": tes["ponly"],
            "MapLight_GBDT": te_maplight,
            "Physics_MapLight_GBDT": te_phys_gbdt,
            "FM_Pure_MLP": gpu_models["fm_pure_mlp"][1][:, j].astype(float),
            "FM_Physics_MLP": gpu_models["fm_phys_mlp"][1][:, j].astype(float),
            "CheMeleon_DMPNN_Pure": gpu_models["dmpnn_pure"][1][:, j].astype(float),
            "CheMeleon_DMPNN_Physics": gpu_models["dmpnn_phys"][1][:, j].astype(float),
            "OpenADMET_PhysNet_Full": te_full,
        }
        eval_dict = {}
        for mname, mte in models_eval.items():
            ci = bootstrap_ci(y_te, mte, lambda a, b: compute_metric(a, b, "MAE"), n_boot=5000, seed=42)
            raw_mae = float(compute_metric(y_te, mte, "MAE"))
            raw_rae = float(st_rae(y_te, mte, lo_te, hi_te))
            raw_sp = float(compute_metric(y_te, mte, "Spearman"))
            raw_r2 = float(compute_metric(y_te, mte, "R2"))
            unrounded_store.setdefault(mname, {"mae": [], "st_rae": [], "sp": [], "r2": []})
            unrounded_store[mname]["mae"].append(raw_mae)
            unrounded_store[mname]["st_rae"].append(raw_rae)
            unrounded_store[mname]["sp"].append(raw_sp)
            unrounded_store[mname]["r2"].append(raw_r2)
            eval_dict[mname] = {
                "test": round(raw_mae, 4),
                "ci_95": [ci["ci_low"], ci["ci_high"]],
                "test_mae": round(raw_mae, 4),
                "test_st_rae": round(raw_rae, 4),
                "test_spearman": round(raw_sp, 4),
                "test_r2": round(raw_r2, 4),
            }

        orig_z = np.load(res_preds / f"openadmet__cyp_inhibition__{safe_col}.npz")
        vs_orig[tcol] = paired_bootstrap_test(
            y_te, te_full, orig_z["te_full"], lambda a, b: compute_metric(a, b, "MAE"), False, 5000, 42
        )
        per_target[tcol] = {
            "n_test": int(np.isfinite(y_te).sum()),
            "meta_weights": meta_w,
            "models": eval_dict,
        }
        print(
            f"  [FOLD-LOCAL HILL {tcol:32s}] MAE={eval_dict['OpenADMET_PhysNet_Full']['test_mae']:.4f} | "
            f"ST-RAE={eval_dict['OpenADMET_PhysNet_Full']['test_st_rae']:.4f} | "
            f"vs_orig_delta={vs_orig[tcol]['delta']:+.4f} (p2={vs_orig[tcol]['p_two_sided']:.4f})",
            flush=True,
        )

    macro_summary = {}
    for mname, d in unrounded_store.items():
        macro_summary[mname] = {
            "macro_primary": round(float(np.mean(d["mae"])), 4),
            "macro_mae": round(float(np.mean(d["mae"])), 4),
            "macro_st_rae": round(float(np.mean(d["st_rae"])), 4),
            "macro_spearman": round(float(np.mean(d["sp"])), 4),
            "macro_r2": round(float(np.mean(d["r2"])), 4),
        }
    out = {
        "tag": "openadmet__cyp_inhibition_fold_local_inductive",
        "protocol_note": "Strictly fold-local 3-parameter Hill fitting (folds != k) AND strictly fold-inductive preprocessing (288-d TruncatedSVD + keep_fp on folds != k; zero validation or test feature peeking) across all 5 pillars, with standard validation-fold early stopping (eval_set / validation checkpointing) for tree-count and epoch model selection.",
        "fold_local_hill_parameters": hill_audit,
        "targets": per_target,
        "macro_summary": macro_summary,
        "paired_bootstrap_fold_local_vs_global_train": vs_orig,
    }
    out_p = res_bench / "openadmet__cyp_inhibition_fold_local_inductive.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")

    hill_params_obj = {
        "protocol_note": "Per-fold 3-parameter Hill isotherm fits (b, delta, slope) fitted strictly on overlapping DRC training compounds in folds != k (zero validation fold k or test peeking) for OpenADMET::CYP_Inhibition.",
        "screening_conc_uM": 49.5049505,
        "pC": PC,
        "assay_floor_pIC50": ASSAY_FLOOR_PIC50,
        "n_isoforms": 4,
        "n_folds": 5,
        "total_fold_fits": 20,
        "macro_summary_physnet_full": macro_summary["OpenADMET_PhysNet_Full"],
        "fold_local_hill_parameters": hill_audit,
    }
    (res_dir / "fold_local_hill_params.json").write_text(json.dumps(hill_params_obj, indent=2) + "\n")
    print("\n=== FOLD-LOCAL HILL + FOLD-INDUCTIVE SVD MACRO SUMMARY ===")
    print(json.dumps(macro_summary["OpenADMET_PhysNet_Full"], indent=2))
    print(f"Saved -> {out_p} in {time.time() - t0:.1f}s")


def _standalone_st_ae(y_pred, lo, hi):
    import numpy as np

    return np.maximum(0.0, lo - y_pred) + np.maximum(0.0, y_pred - hi)


def _standalone_st_rae(y_true, y_pred, lo, hi) -> float:
    import numpy as np

    mask = np.isfinite(y_true) & np.isfinite(y_pred) & np.isfinite(lo) & np.isfinite(hi)
    if int(mask.sum()) < 5:
        return float("nan")
    yt, yp, l, h = y_true[mask], y_pred[mask], lo[mask], hi[mask]
    denom = float(np.sum(_standalone_st_ae(np.full_like(yt, float(np.mean(yt))), l, h)))
    if denom <= 1e-12:
        return float("nan")
    return float(np.sum(_standalone_st_ae(yp, l, h)) / denom)


def _standalone_compute_metric(y_true, y_pred, metric: str, threshold: float = 0.5) -> float:
    import numpy as np
    from scipy.stats import spearmanr
    from sklearn.metrics import (
        average_precision_score,
        f1_score,
        matthews_corrcoef,
        mean_absolute_error,
        precision_score,
        r2_score,
        roc_auc_score,
    )

    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if int(mask.sum()) < 5:
        return float("nan")
    yt, yp = y_true[mask], y_pred[mask]
    if metric == "AUPRC":
        return float("nan") if len(np.unique(yt)) < 2 else float(average_precision_score(yt, yp))
    if metric == "AUROC":
        return float("nan") if len(np.unique(yt)) < 2 else float(roc_auc_score(yt, yp))
    if metric == "MCC":
        return float(matthews_corrcoef(yt, (yp >= threshold).astype(int)))
    if metric == "F1":
        return float(f1_score(yt, (yp >= threshold).astype(int), zero_division=0))
    if metric == "Precision":
        return float(precision_score(yt, (yp >= threshold).astype(int), zero_division=0))
    if metric == "Spearman":
        r = spearmanr(yt, yp)[0]
        return float(r) if np.isfinite(r) else 0.0
    if metric == "MAE":
        return float(mean_absolute_error(yt, yp))
    if metric == "RAE":
        denom = float(np.sum(np.abs(yt - np.mean(yt))))
        return float(np.sum(np.abs(yt - yp)) / max(denom, 1e-12))
    if metric == "R2":
        return float(r2_score(yt, yp))
    raise ValueError(f"Unknown metric: {metric}")


def _precompute_suite_deterministic_fps(args_tuple):
    """Precompute purely per-molecule deterministic SMILES fingerprints/RDKit2D once per suite.

    Contains ZERO cross-molecule statistics, ZERO frequency filtering, and ZERO label/test peeking.
    """
    cfg, root, feat_cache_dir = args_tuple
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"

    import numpy as np
    import pandas as pd

    featurizers = _import_pkg_module(root, "featurizers")
    tag = cfg["tag"]
    out_p = feat_cache_dir / f"{tag}__det_fps.npz"
    if out_p.exists():
        return tag

    cur_dir = root / "data" / "curated"
    tr_df = pd.read_parquet(cur_dir / cfg["dir"] / f"{cfg['base']}_train.parquet")
    te_df = pd.read_parquet(cur_dir / cfg["dir"] / f"{cfg['base']}_test.parquet")
    tr_smis = tr_df["can_smiles"].tolist()
    te_smis = te_df["can_smiles"].tolist()

    X_map_fp_tr = featurizers.smiles_to_maplight_fp(tr_smis, include_rdkit_fp=True)
    X_map_fp_te = featurizers.smiles_to_maplight_fp(te_smis, include_rdkit_fp=True)
    X_rdk_tr, _ = featurizers.smiles_to_rdkit2d_mqn(tr_smis)
    X_rdk_te, _ = featurizers.smiles_to_rdkit2d_mqn(te_smis)
    X_rdk_tr = np.nan_to_num(X_rdk_tr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_rdk_te = np.nan_to_num(X_rdk_te, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    np.savez(
        out_p,
        X_map_fp_tr=X_map_fp_tr,
        X_map_fp_te=X_map_fp_te,
        X_rdk_tr=X_rdk_tr,
        X_rdk_te=X_rdk_te,
    )
    return tag


def _run_one_svd_target(args_tuple):
    """Run 100% strictly fold-local tabular sensitivity for one (suite, target) endpoint.

    Strictly inside each training fold k (`folds != k`; ZERO validation or test feature peeking):
      - Optional feature blocks (`xtb`, `dock_*`) are admitted strictly from training-fold
        coverage (`cov_tr_k >= 0.85`), NEVER inspecting validation or test coverage.
      - 288-d TruncatedSVD (128+96+64) is fit strictly on training-fold structures.
      - Fingerprint frequency filter `keep_fp` is fit strictly on training-fold rows.
      - ALL tabular base learners across Pillars 1-3 (`ponly`, `ml_cb`, `ml_lgb`, `p_cb`,
        `p_lgb`, `p_xgb`, `p_lin`, `p_et`, and `rbf` when `n_eff <= 2500`) are trained fresh
        inside each fold k (using standard validation-fold `eval_set` early stopping for
        LightGBM/CatBoost/XGBoost tree-count model selection); ZERO cached tabular predictions
        from `results/local_cache` are used.
    Pillars 4-5 (`fm_pure_mlp`, `fm_phys_mlp`, `dmpnn_pure`, `dmpnn_phys`) are held fixed from
    `data/gpu_out/preds/` because `gpu_foundation_dmpnn.py` never uses TruncatedSVD, `keep_fp`,
    or optional xTB/docking gating and already fits all scalers strictly per training fold.
    """
    cfg, j, tcol, root, cache_svd, n_threads, force = args_tuple
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n_threads)
    os.environ["MKL_NUM_THREADS"] = str(n_threads)

    import numpy as np
    import pandas as pd

    metrics_mod = _import_pkg_module(root, "metrics_and_stats")
    tls = _import_pkg_module(root, "train_local_gbdt_and_stack")
    compute_metric = metrics_mod.compute_metric
    paired_bootstrap_test = metrics_mod.paired_bootstrap_test

    cur_dir = root / "data" / "curated"
    feat_dir = root / "data" / "features"
    gpu_out = root / "data" / "gpu_out"
    fm_cache = root / "scratch" / "fm_cache"
    res_preds = root / "results" / "preds"
    feat_cache_dir = cache_svd / "_feat_cache"
    target_cache_dir = cache_svd / "_targets"
    target_cache_dir.mkdir(parents=True, exist_ok=True)

    tag = cfg["tag"]
    safe_col = tcol.replace(" ", "_").replace(">", "to").replace("/", "_")
    out_j = target_cache_dir / f"{tag}__{safe_col}.json"
    out_npz = cache_svd / f"fold_inductive__{tag}__{safe_col}.npz"
    if (not force) and out_j.exists() and out_npz.exists():
        return tag, tcol, json.loads(out_j.read_text())

    t0 = time.time()
    master_df = pd.read_parquet(cur_dir / "master_molecules.parquet", columns=["can_smiles"])
    smi_to_idx = {s: i for i, s in enumerate(master_df["can_smiles"].tolist())}
    del master_df

    tr_df = pd.read_parquet(cur_dir / cfg["dir"] / f"{cfg['base']}_train.parquet")
    te_df = pd.read_parquet(cur_dir / cfg["dir"] / f"{cfg['base']}_test.parquet")
    folds = np.load(cur_dir / "folds" / f"{tag}_folds.npy")
    tr_smis = tr_df["can_smiles"].tolist()
    te_smis = te_df["can_smiles"].tolist()
    tr_idx = np.array([smi_to_idx[s] for s in tr_smis], dtype=int)
    te_idx = np.array([smi_to_idx[s] for s in te_smis], dtype=int)
    del smi_to_idx

    # Slice only this suite's rows from memory-mapped foundation embeddings (tiny RAM footprint)
    def _slice_emb(path: Path):
        arr = np.load(path, mmap_mode="r")
        tr_e = np.array(arr[tr_idx], dtype=np.float32)
        te_e = np.array(arr[te_idx], dtype=np.float32)
        return tr_e, te_e

    E_cm_tr, E_cm_te = _slice_emb(fm_cache / "emb_chemeleon.npy")
    E_mf_tr, E_mf_te = _slice_emb(fm_cache / "emb_molformer.npy")
    E_cb_tr, E_cb_te = _slice_emb(fm_cache / "emb_chemberta.npy")

    phys_df = pd.read_parquet(feat_dir / "master_physics_3d.parquet")
    tables = {
        "physics": phys_df[[c for c in phys_df.columns if c not in ("mol_id", "_valid")]]
        .drop_duplicates("can_smiles")
        .set_index("can_smiles")
    }
    del phys_df
    xtb_p = feat_dir / "xtb_qm_fukui.parquet"
    if xtb_p.exists():
        tables["xtb"] = pd.read_parquet(xtb_p).drop_duplicates("can_smiles").set_index("can_smiles")
    for dp in sorted(feat_dir.glob("vina_*.parquet")):
        tables[f"dock_{dp.stem.replace('vina_', '')}"] = (
            pd.read_parquet(dp).drop_duplicates("can_smiles").set_index("can_smiles")
        )

    fp_z = np.load(feat_cache_dir / f"{tag}__det_fps.npz")
    X_map_fp_tr = fp_z["X_map_fp_tr"]
    X_map_fp_te = fp_z["X_map_fp_te"]
    X_rdk_tr = fp_z["X_rdk_tr"]
    X_rdk_te = fp_z["X_rdk_te"]

    y_tr = tls.transform_target_col(tr_df, tcol, cfg)
    y_te = tls.transform_target_col(te_df, tcol, cfg)
    w_tr = tls.get_weights_col(tr_df, j, cfg)
    n_eff = int(np.isfinite(y_tr).sum())
    n_tr, n_te = len(y_tr), len(y_te)
    task, metric, higher = cfg["task"], cfg["metric"], cfg["higher"]

    # Refit ALL tabular base learners across Pillars 1-3 strictly one fold at a time (low peak RAM; training-fold-only preprocessing + standard val-fold eval_set early stopping)
    tab_models = [
        ("ponly", "catboost", "po"),
        ("ml_cb", "catboost", "ml"),
        ("ml_lgb", "lgbm", "ml"),
        ("p_cb", "catboost", "pa"),
        ("p_lgb", "lgbm", "pa"),
        ("p_xgb", "xgb", "pa"),
        ("p_lin", "linear_smooth", "dn"),
        ("p_et", "et", "dn"),
    ]
    if n_eff <= 2500:
        tab_models.append(("rbf", "rbf_kernel", "dn"))
    oofs = {nm: np.full(n_tr, np.nan, dtype=np.float64) for nm, _, _ in tab_models}
    tes = {nm: np.zeros(n_te, dtype=np.float64) for nm, _, _ in tab_models}

    admitted_blocks_by_fold = {}
    keep_fp_bits_by_fold = {}
    optional_block_names = ["xtb"] + [f"dock_{d}" for d in cfg.get("dock", [])]

    from sklearn.decomposition import TruncatedSVD

    for k in range(5):
        tr_m = folds != k
        va_m = folds == k
        tr_ok = np.isfinite(y_tr[tr_m])
        va_ok = np.isfinite(y_tr[va_m])
        if tr_ok.sum() < 15 or va_ok.sum() < 2:
            continue

        tr_smis_k = [tr_smis[i] for i in range(n_tr) if tr_m[i]]
        va_smis_k = [tr_smis[i] for i in range(n_tr) if va_m[i]]

        # 1. Deterministic Layer-1 physics + optional xTB/dock blocks admitted STRICTLY by
        #    training-fold coverage (`cov_tr_k >= 0.85`; NEVER reading val or test coverage!)
        po_tr_list, po_va_list, po_te_list = [], [], []
        p_tr_k, _ = tls.align_table(tables["physics"], tr_smis_k)
        p_va_k, _ = tls.align_table(tables["physics"], va_smis_k)
        p_te_k, _ = tls.align_table(tables["physics"], te_smis)
        po_tr_list.append(p_tr_k)
        po_va_list.append(p_va_k)
        po_te_list.append(p_te_k)

        admitted_k = ["physics"]
        for bname in optional_block_names:
            if bname not in tables:
                continue
            b_tr_k, cov_tr_k = tls.align_table(tables[bname], tr_smis_k)
            if cov_tr_k >= 0.85:
                b_va_k, _ = tls.align_table(tables[bname], va_smis_k)
                b_te_k, _ = tls.align_table(tables[bname], te_smis)
                po_tr_list.append(b_tr_k)
                po_va_list.append(b_va_k)
                po_te_list.append(b_te_k)
                admitted_k.append(bname)
        admitted_blocks_by_fold[str(k)] = admitted_k

        X_po_tr = np.hstack(po_tr_list)
        X_po_va = np.hstack(po_va_list)
        X_po_te = np.hstack(po_te_list)

        # 2. Strictly fold-inductive 288-d TruncatedSVD (128+96+64) fit ONLY on training fold rows
        z_tr_l, z_va_l, z_te_l = [], [], []
        for arr_tr, arr_te, n_comp in [(E_cm_tr, E_cm_te, 128), (E_mf_tr, E_mf_te, 96), (E_cb_tr, E_cb_te, 64)]:
            A_tr = arr_tr[tr_m]
            mu = A_tr.mean(axis=0, keepdims=True)
            nc = min(n_comp, A_tr.shape[0] - 1, A_tr.shape[1] - 1)
            svd = TruncatedSVD(n_components=nc, random_state=42)
            z_tr_l.append(svd.fit_transform(A_tr - mu).astype(np.float32))
            z_va_l.append(svd.transform(arr_tr[va_m] - mu).astype(np.float32))
            z_te_l.append(svd.transform(arr_te - mu).astype(np.float32))
        f_tr_k, f_va_k, f_te_k = np.hstack(z_tr_l), np.hstack(z_va_l), np.hstack(z_te_l)

        # 3. Strictly fold-local fingerprint frequency mask fit ONLY on training fold rows
        min_cnt = max(4, int(0.01 * int(tr_m.sum())))
        keep_fp = (X_map_fp_tr[tr_m] != 0).sum(axis=0) >= min_cnt
        keep_fp_bits_by_fold[str(k)] = int(keep_fp.sum())

        X_ml_tr = np.hstack([X_map_fp_tr[tr_m][:, keep_fp], X_rdk_tr[tr_m]])
        X_ml_va = np.hstack([X_map_fp_tr[va_m][:, keep_fp], X_rdk_tr[va_m]])
        X_ml_te = np.hstack([X_map_fp_te[:, keep_fp], X_rdk_te])

        fb = {
            "po": (X_po_tr, X_po_va, X_po_te),
            "ml": (X_ml_tr, X_ml_va, X_ml_te),
            "pa": (
                np.hstack([X_ml_tr, X_po_tr, f_tr_k]),
                np.hstack([X_ml_va, X_po_va, f_va_k]),
                np.hstack([X_ml_te, X_po_te, f_te_k]),
            ),
            "dn": (
                np.hstack([X_rdk_tr[tr_m], X_po_tr, f_tr_k]),
                np.hstack([X_rdk_tr[va_m], X_po_va, f_va_k]),
                np.hstack([X_rdk_te, X_po_te, f_te_k]),
            ),
        }

        ytr_f, wtr_f = y_tr[tr_m][tr_ok], w_tr[tr_m][tr_ok]
        yva_f = y_tr[va_m][va_ok]
        va_global_idx = np.where(va_m)[0][va_ok]
        for nm, kind, bkey in tab_models:
            Xtr_b, Xva_b, Xte_b = fb[bkey]
            vp, tp = fit_single_fold_tab(
                kind, Xtr_b[tr_ok], ytr_f, wtr_f, Xva_b[va_ok], yva_f, Xte_b, task, n_eff, k, n_threads
            )
            oofs[nm][va_global_idx] = vp
            tes[nm] += tp / 5.0

        del fb, X_po_tr, X_po_va, X_po_te, X_ml_tr, X_ml_va, X_ml_te, f_tr_k, f_va_k, f_te_k
        gc.collect()

    # Pillars 4-5: held fixed from data/gpu_out/preds/ (already strictly fold-local in gpu_foundation_dmpnn.py)
    gpu_models = {}
    for mtag in ("fm_pure_mlp", "fm_phys_mlp", "dmpnn_pure", "dmpnn_phys"):
        po = gpu_out / "preds" / f"{tag}__{mtag}__oof.npy"
        pt = gpu_out / "preds" / f"{tag}__{mtag}__test.npy"
        if po.exists() and pt.exists():
            gpu_models[mtag] = (np.load(po), np.load(pt))

    valid_y = np.isfinite(y_tr)
    oof_maplight_ind = 0.55 * oofs["ml_cb"] + 0.45 * oofs["ml_lgb"]
    te_maplight_ind = 0.55 * tes["ml_cb"] + 0.45 * tes["ml_lgb"]

    p_gbdt_oof, p_gbdt_te = tls.z_average_pillar(
        [oofs["p_cb"], oofs["p_lgb"], oofs["p_xgb"], oofs["ml_cb"]],
        [tes["p_cb"], tes["p_lgb"], tes["p_xgb"], tes["ml_cb"]],
        valid_y,
        task,
    )
    sm_o, sm_t = [oofs["p_lin"], oofs["p_et"]], [tes["p_lin"], tes["p_et"]]
    if "rbf" in oofs:
        sm_o.append(oofs["rbf"])
        sm_t.append(tes["rbf"])
    p_sm_oof, p_sm_te = tls.z_average_pillar(sm_o, sm_t, valid_y, task)
    p_fm_oof, p_fm_te = tls.z_average_pillar(
        [gpu_models["fm_pure_mlp"][0][:, j].astype(float), gpu_models["fm_phys_mlp"][0][:, j].astype(float)],
        [gpu_models["fm_pure_mlp"][1][:, j].astype(float), gpu_models["fm_phys_mlp"][1][:, j].astype(float)],
        valid_y,
        task,
    )
    p_cm_oof, p_cm_te = tls.z_average_pillar(
        [gpu_models["dmpnn_pure"][0][:, j].astype(float), gpu_models["dmpnn_phys"][0][:, j].astype(float)],
        [gpu_models["dmpnn_pure"][1][:, j].astype(float), gpu_models["dmpnn_phys"][1][:, j].astype(float)],
        valid_y,
        task,
    )
    oof_full, te_full, meta_w = tls.optimize_oof_blend(
        {
            "Pillar_Physics_QM_Dock": oofs["ponly"],
            "Pillar_MapLight_Phys_GBDT": p_gbdt_oof,
            "Pillar_Smooth_Dense": p_sm_oof,
            "Pillar_Foundation_ResMLP": p_fm_oof,
            "Pillar_CheMeleon_DMPNN": p_cm_oof,
        },
        {
            "Pillar_Physics_QM_Dock": tes["ponly"],
            "Pillar_MapLight_Phys_GBDT": p_gbdt_te,
            "Pillar_Smooth_Dense": p_sm_te,
            "Pillar_Foundation_ResMLP": p_fm_te,
            "Pillar_CheMeleon_DMPNN": p_cm_te,
        },
        y_tr,
        task,
        metric,
        higher,
    )
    _, te_pgbdt, _ = tls.optimize_oof_blend(
        {"cb": oofs["p_cb"], "lgb": oofs["p_lgb"], "xgb": oofs["p_xgb"]},
        {"cb": tes["p_cb"], "lgb": tes["p_lgb"], "xgb": tes["p_xgb"]},
        y_tr,
        task,
        metric,
        higher,
    )

    # Compare post-hoc against archived primary pipeline predictions
    pred_orig = np.load(res_preds / f"{tag}__{safe_col}.npz")
    th_ind = tls.select_oof_mcc_threshold(y_tr, oof_full) if metric == "MCC" else 0.5
    th_ori = tls.select_oof_mcc_threshold(y_tr, pred_orig["oof_full"]) if metric == "MCC" else 0.5
    th_ml_ind = tls.select_oof_mcc_threshold(y_tr, oof_maplight_ind) if metric == "MCC" else 0.5

    sc_ind = float(compute_metric(y_te, te_full, metric, threshold=th_ind))
    sc_ori = float(compute_metric(y_te, pred_orig["te_full"], metric, threshold=th_ori))
    sc_ml_ind = float(compute_metric(y_te, te_maplight_ind, metric, threshold=th_ml_ind))

    sc_ind_4 = round(sc_ind, 4)
    sc_ori_4 = round(sc_ori, 4)
    sign = 1.0 if higher else -1.0
    delta_dir_4 = round(sign * (sc_ind_4 - sc_ori_4), 4)
    delta_raw_4 = round(sc_ind_4 - sc_ori_4, 4)

    wins_vs = {}
    for bk, npz_k in [
        ("Morgan_LGBM", "te_morgan"),
        ("MapLight_GBDT", "te_maplight"),
        ("FM_Pure_MLP", "te_fm_pure"),
        ("CheMeleon_DMPNN_Pure", "te_dmpnn_pure"),
    ]:
        b_th = tls.select_oof_mcc_threshold(y_tr, pred_orig[npz_k.replace("te_", "oof_")]) if metric == "MCC" else 0.5
        bsc = float(compute_metric(y_te, pred_orig[npz_k], metric, threshold=b_th))
        wins_vs[bk] = bool((sc_ind > bsc) if higher else (sc_ind < bsc))
    win_vs_fl_maplight = bool((sc_ind > sc_ml_ind) if higher else (sc_ind < sc_ml_ind))

    if metric == "MCC":
        mask = np.isfinite(y_te) & np.isfinite(te_full) & np.isfinite(pred_orig["te_full"])
        yt_m = y_te[mask]
        pa_b = (te_full[mask] >= th_ind).astype(int)
        pb_b = (pred_orig["te_full"][mask] >= th_ori).astype(int)
        rng = np.random.default_rng(42)
        idx_m = rng.integers(0, len(yt_m), size=(5000, len(yt_m)))
        ds = np.array(
            [compute_metric(yt_m[ii], pa_b[ii], "MCC", 0.5) - compute_metric(yt_m[ii], pb_b[ii], "MCC", 0.5) for ii in idx_m]
        )
        p1 = float((np.sum(ds <= 0) + 1) / (len(ds) + 1))
        p2 = float(min(1.0, 2.0 * min(p1, (np.sum(ds >= 0) + 1) / (len(ds) + 1))))
        pbt = {"delta": delta_dir_4, "p_two_sided": round(p2, 5)}
    else:
        pbt = paired_bootstrap_test(
            y_te, te_full, pred_orig["te_full"], lambda a, b: compute_metric(a, b, metric), higher, 5000, 42
        )

    rec_t = {
        "metric": metric,
        "higher_is_better": higher,
        "transductive_svd_test": sc_ori_4,
        "fold_inductive_svd_test": sc_ind_4,
        "fold_local_maplight_test": round(sc_ml_ind, 4),
        "delta_inductive_minus_transductive": delta_dir_4,
        "raw_signed_delta_inductive_minus_transductive": delta_raw_4,
        "delta_unrounded_dir": round(float(sign * (sc_ind - sc_ori)), 6),
        "abs_diff": round(abs(sc_ind_4 - sc_ori_4), 4),
        "paired_bootstrap_p_two_sided": pbt["p_two_sided"],
        "wins_vs_baselines_inductive": wins_vs,
        "win_vs_fold_local_maplight": win_vs_fl_maplight,
        "meta_weights_inductive": meta_w,
        "admitted_optional_blocks_by_fold": admitted_blocks_by_fold,
        "keep_fp_active_bits_by_fold": keep_fp_bits_by_fold,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    npz_kw = dict(
        y_te=y_te,
        te_full_inductive=te_full,
        te_phys_gbdt_inductive=te_pgbdt,
        te_maplight_inductive=te_maplight_ind,
        te_ponly_inductive=tes["ponly"],
    )
    if metric == "MCC":
        rec_t["oof_threshold_inductive"] = round(float(th_ind), 4)
        npz_kw["oof_threshold"] = np.array([th_ind], dtype=np.float64)
    np.savez_compressed(out_npz, **npz_kw)
    out_j.write_text(json.dumps(rec_t, indent=2) + "\n")
    print(
        f"[FOLD-LOCAL DONE] {tag:34s} | {tcol:30s} ({time.time() - t0:5.1f}s) | "
        f"orig={sc_ori_4:.4f} -> ind={sc_ind_4:.4f} (dirΔ={delta_dir_4:+.4f}, p2={pbt['p_two_sided']:.4f})",
        flush=True,
    )
    return tag, tcol, rec_t


def run_svd_all(root: Path, cache_svd: Path, workers: int = 0, threads: int = 2, force: bool = False):
    import numpy as np

    tls = _import_pkg_module(root, "train_local_gbdt_and_stack")
    cache_svd.mkdir(parents=True, exist_ok=True)
    feat_cache_dir = cache_svd / "_feat_cache"
    feat_cache_dir.mkdir(parents=True, exist_ok=True)

    ncpu = os.cpu_count() or 8
    if workers <= 0:
        workers = max(1, min(8, ncpu // max(1, threads)))

    t0 = time.time()
    print(
        f"Running 100% strictly fold-local tabular sensitivity across all {len(tls.BENCHMARKS)} suites "
        f"(29 endpoints; workers={workers}, threads={threads}, force={force})...",
        flush=True,
    )
    # Step 1: Precompute deterministic per-molecule fingerprints/RDKit2D once per suite
    t_fp = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_precompute_suite_deterministic_fps, [(cfg, root, feat_cache_dir) for cfg in tls.BENCHMARKS]))
    print(f"  Precomputed deterministic per-molecule fingerprints for {len(tls.BENCHMARKS)} suites in {time.time() - t_fp:.1f}s", flush=True)

    # Step 2: Fan out all 29 targets sorted largest-first to maximize core utilization
    jobs = []
    cur_dir = root / "data" / "curated"
    for cfg in tls.BENCHMARKS:
        n_tr_rows = len(
            __import__("pandas").read_parquet(cur_dir / cfg["dir"] / f"{cfg['base']}_train.parquet", columns=["can_smiles"])
        )
        for j, tcol in enumerate(cfg["targets"]):
            jobs.append((n_tr_rows, cfg, j, tcol))
    jobs.sort(key=lambda x: -x[0])

    target_results = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for tag, tcol, rec_t in ex.map(
            _run_one_svd_target,
            [(cfg, j, tcol, root, cache_svd, threads, force) for _, cfg, j, tcol in jobs],
        ):
            target_results[(tag, tcol)] = rec_t

    # Assemble in canonical benchmark/target order
    all_res = {}
    dir_deltas, raw_deltas, abs_diffs = [], [], []
    non_tdi_dir, non_tdi_raw, non_tdi_abs = [], [], []
    sig_diffs = 0
    wins_cnt = {"Morgan_LGBM": 0, "MapLight_GBDT": 0, "FM_Pure_MLP": 0, "CheMeleon_DMPNN_Pure": 0}
    wins_fl_ml = 0
    n_eps = 0
    for cfg in tls.BENCHMARKS:
        tag = cfg["tag"]
        res_targets = {}
        suite_elapsed = 0.0
        for tcol in cfg["targets"]:
            td = target_results[(tag, tcol)]
            res_targets[tcol] = td
            suite_elapsed += float(td.get("elapsed_sec", 0.0))
            n_eps += 1
            dir_deltas.append(td["delta_inductive_minus_transductive"])
            raw_deltas.append(td["raw_signed_delta_inductive_minus_transductive"])
            abs_diffs.append(td["abs_diff"])
            if tag != "openadmet__cyp_tdi":
                non_tdi_dir.append(td["delta_inductive_minus_transductive"])
                non_tdi_raw.append(td["raw_signed_delta_inductive_minus_transductive"])
                non_tdi_abs.append(td["abs_diff"])
            if td["paired_bootstrap_p_two_sided"] < 0.05:
                sig_diffs += 1
            for bk in wins_cnt:
                if td["wins_vs_baselines_inductive"][bk]:
                    wins_cnt[bk] += 1
            if td["win_vs_fold_local_maplight"]:
                wins_fl_ml += 1
        all_res[tag] = {"tag": tag, "elapsed_sec": round(suite_elapsed, 1), "targets": res_targets}

    summary = {
        "protocol_note": (
            "Strictly fold-local tabular sensitivity across all 17 suites (29 endpoints): inside each training "
            "fold k (folds != k; zero validation or test feature peeking), fits 288-d TruncatedSVD (128+96+64), "
            "fingerprint frequency filter keep_fp, optional xTB/Vina block admission gated strictly by "
            "training-fold coverage >= 0.85 (never reading validation or test coverage), and retrains EVERY "
            "tabular base learner across Pillars 1-3 (ponly, ml_cb, ml_lgb, p_cb, p_lgb, p_xgb, p_lin, p_et, "
            "and rbf when n_eff <= 2500; using standard validation-fold eval_set early stopping for "
            "LightGBM/CatBoost/XGBoost tree-count model selection) with ZERO reuse of cached tabular predictions. Pillars 4-5 "
            "(fm_pure_mlp, fm_phys_mlp, dmpnn_pure, dmpnn_phys) are held fixed from data/gpu_out/preds/ "
            "because gpu_foundation_dmpnn.py never uses TruncatedSVD, keep_fp, or optional xTB/Vina gating "
            "and already fits all input/target scalers strictly inside each training fold (folds != k)."
        ),
        "strictly_fold_local_tabular": True,
        "refit_components": [
            "Pillar_Physics_QM_Dock (ponly)",
            "Pillar_MapLight_Phys_GBDT (ml_cb, p_cb, p_lgb, p_xgb)",
            "Pillar_Smooth_Dense (p_lin, p_et, rbf)",
            "Standalone fold-local MapLight_GBDT (ml_cb, ml_lgb)",
            "288-d TruncatedSVD (folds != k)",
            "keep_fp frequency mask (folds != k)",
            "Optional xTB/Vina block admission (training-fold coverage >= 0.85 only)",
        ],
        "held_fixed_components": [
            "Pillar_Foundation_ResMLP (fm_pure_mlp, fm_phys_mlp) — strictly per-fold in gpu_foundation_dmpnn.py; no SVD/keep_fp/optional-block gating",
            "Pillar_CheMeleon_DMPNN (dmpnn_pure, dmpnn_phys) — strictly per-fold in gpu_foundation_dmpnn.py; no SVD/keep_fp/optional-block gating",
        ],
        "delta_sign_convention": "delta_inductive_minus_transductive is direction-normalized (positive = fold-inductive better than transductive); raw_signed_delta_inductive_minus_transductive is raw metric difference (inductive - transductive).",
        "total_endpoints": n_eps,
        "mean_signed_delta_inductive_minus_transductive": round(float(np.mean(dir_deltas)), 5),
        "median_signed_delta": round(float(np.median(dir_deltas)), 5),
        "median_direction_normalized_delta": round(float(np.median(dir_deltas)), 5),
        "median_raw_signed_delta_inductive_minus_transductive": round(float(np.median(raw_deltas)), 5),
        "mean_raw_signed_delta_inductive_minus_transductive": round(float(np.mean(raw_deltas)), 5),
        "n_inductive_ge_transductive": int(sum(d >= 0 for d in dir_deltas)),
        "mean_abs_diff": round(float(np.mean(abs_diffs)), 5),
        "max_abs_diff": round(float(np.max(abs_diffs)), 4),
        "non_tdi_27_median_direction_normalized_delta": round(float(np.median(non_tdi_dir)), 5),
        "non_tdi_27_median_raw_signed_delta": round(float(np.median(non_tdi_raw)), 5),
        "non_tdi_27_mean_abs_diff": round(float(np.mean(non_tdi_abs)), 5),
        "non_tdi_27_max_abs_diff": round(float(np.max(non_tdi_abs)), 4),
        "non_tdi_27_n_inductive_ge_transductive": int(sum(d >= 0 for d in non_tdi_dir)),
        "n_endpoints_p_two_sided_lt_0.05": sig_diffs,
        "wins_vs_baselines_under_fold_inductive_svd": {k: f"{v}/{n_eps}" for k, v in wins_cnt.items()},
        "wins_vs_fold_local_maplight": f"{wins_fl_ml}/{n_eps}",
        "elapsed_sec": round(time.time() - t0, 1),
        "benchmarks": all_res,
    }
    out_p = root / "results" / "fold_inductive_svd_sensitivity.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== ALL 29-ENDPOINT STRICTLY FOLD-LOCAL TABULAR SENSITIVITY SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "benchmarks"}, indent=2))
    print(f"Saved -> {out_p}")


def _resolve_existing(candidates: list[Path], label: str) -> Path:
    for p in candidates:
        if p.exists():
            return p
    tried = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Missing {label}; searched: {tried}")


def run_replay(results_dir: Path, preds_dir: Path, inductive_dir: Path):
    """100% standalone zero-training replay (ZERO openadmet_physics package import needed).

    Works identically inside a flat downloaded GitHub Release directory OR a nested repository checkout.
    Strictly validates schema, physical bounds, and exact cross-archive agreement of all 20 archived
    fold-local Hill fits (raw-data refitting is performed by --part hill_gpu / --part hill_local_stack),
    replays all 4 fold-local CYP .npz archives, and replays all 29 strictly fold-local tabular
    sensitivity .npz archives directly from archived arrays and JSONs.
    """
    import numpy as np

    # 1. Strictly validate 20 archived per-fold Hill fits + replay 4-isoform fold-local CYP Inhibition (.npz -> 0.6655)
    hill_p = _resolve_existing(
        [results_dir / "fold_local_hill_params.json", inductive_dir / "fold_local_hill_params.json"],
        "fold_local_hill_params.json",
    )
    fl_cyp_p = _resolve_existing(
        [
            results_dir / "per_benchmark" / "openadmet__cyp_inhibition_fold_local_inductive.json",
            results_dir / "openadmet__cyp_inhibition_fold_local_inductive.json",
            inductive_dir / "openadmet__cyp_inhibition_fold_local_inductive.json",
        ],
        "openadmet__cyp_inhibition_fold_local_inductive.json",
    )
    hill_j = json.loads(hill_p.read_text())
    fl_cyp = json.loads(fl_cyp_p.read_text())
    max_hill_diff = _validate_archived_hill_fits(hill_j, fl_cyp)

    maes, raes, sps, r2s = [], [], [], []
    max_cyp_diff = 0.0
    for tcol in sorted(EXPECTED_CYP_TARGETS):
        td = fl_cyp["targets"][tcol]
        safe = tcol.replace(" ", "_").replace(">", "to").replace("/", "_")
        fname = f"openadmet__cyp_inhibition_fold_local_inductive__{safe}.npz"
        npz_p = _resolve_existing(
            [preds_dir / fname, results_dir / "preds" / fname, results_dir / fname, inductive_dir / fname],
            f"fold-local CYP archive {fname}",
        )
        z = np.load(npz_p, allow_pickle=False)
        rec = td["models"]["OpenADMET_PhysNet_Full"]
        mae = float(_standalone_compute_metric(z["y_te"], z["te_full"], "MAE"))
        rae = float(_standalone_st_rae(z["y_te"], z["te_full"], z["conf_low"], z["conf_high"]))
        sp = float(_standalone_compute_metric(z["y_te"], z["te_full"], "Spearman"))
        r2 = float(_standalone_compute_metric(z["y_te"], z["te_full"], "R2"))
        got_mae = _require_strict_num(rec.get("test_mae"), f"fl_cyp.{tcol}.test_mae")
        got_rae = _require_strict_num(rec.get("test_st_rae"), f"fl_cyp.{tcol}.test_st_rae")
        got_sp = _require_strict_num(rec.get("test_spearman"), f"fl_cyp.{tcol}.test_spearman")
        got_r2 = _require_strict_num(rec.get("test_r2"), f"fl_cyp.{tcol}.test_r2")
        max_cyp_diff = max(
            max_cyp_diff,
            abs(round(mae, 4) - got_mae),
            abs(round(rae, 4) - got_rae),
            abs(round(sp, 4) - got_sp),
            abs(round(r2, 4) - got_r2),
        )
        maes.append(mae)
        raes.append(rae)
        sps.append(sp)
        r2s.append(r2)

    macro = fl_cyp["macro_summary"]["OpenADMET_PhysNet_Full"]
    live_macro_mae = round(float(np.mean(maes)), 4)
    live_macro_rae = round(float(np.mean(raes)), 4)
    live_macro_sp = round(float(np.mean(sps)), 4)
    live_macro_r2 = round(float(np.mean(r2s)), 4)
    _require(max_cyp_diff == 0.0, f"Fold-local CYP per-isoform replay diff={max_cyp_diff}")
    _require(live_macro_mae == _require_strict_num(macro.get("macro_primary"), "macro.macro_primary") == _require_strict_num(macro.get("macro_mae"), "macro.macro_mae") == 0.6655, 'Check failed: live_macro_mae == macro["macro_mae"] == 0.6655')
    _require(live_macro_rae == _require_strict_num(macro.get("macro_st_rae"), "macro.macro_st_rae") == 0.5666, 'Check failed: live_macro_rae == macro["macro_st_rae"] == 0.5666')
    _require(live_macro_sp == _require_strict_num(macro.get("macro_spearman"), "macro.macro_spearman") == 0.7419, 'Check failed: live_macro_sp == macro["macro_spearman"] == 0.7419')
    _require(live_macro_r2 == _require_strict_num(macro.get("macro_r2"), "macro.macro_r2") == 0.5647, 'Check failed: live_macro_r2 == macro["macro_r2"] == 0.5647')
    print(
        f"[1/2] PASS: Validated schema, physical bounds, and exact cross-archive agreement of 20 archived fold-local Hill fits "
        f"(4 enzymes x folds 0-4; max|Delta|={max_hill_diff:.1f}; raw-data refitting is performed by --part hill_gpu / --part hill_local_stack) "
        f"& replayed 4/4 fold-local CYP NPZs: "
        f"Macro MAE={live_macro_mae:.4f}, MA-ST-RAE={live_macro_rae:.4f}, "
        f"Macro rho={live_macro_sp:.4f}, Macro R2={live_macro_r2:.4f} (max|Delta|={max_cyp_diff:.1f})."
    )

    # 2. Verify all 29/29 strictly fold-local tabular sensitivity .npz archives
    fi_p = _resolve_existing(
        [results_dir / "fold_inductive_svd_sensitivity.json", inductive_dir / "fold_inductive_svd_sensitivity.json"],
        "fold_inductive_svd_sensitivity.json",
    )
    fi = json.loads(fi_p.read_text())
    _require(fi.get("strictly_fold_local_tabular") is True, "fold_inductive_svd_sensitivity.json missing strictly_fold_local_tabular=True provenance flag!")

    n_eps = 0
    max_svd_diff = 0.0
    dir_deltas, raw_deltas = [], []
    for btag, b in fi["benchmarks"].items():
        for tcol, td in b["targets"].items():
            safe = tcol.replace(" ", "_").replace(">", "to").replace("/", "_")
            npz_p = _resolve_existing(
                [
                    inductive_dir / f"fold_inductive__{btag}__{safe}.npz",
                    inductive_dir / f"{btag}__{safe}.npz",
                    results_dir / f"fold_inductive__{btag}__{safe}.npz",
                ],
                f"29-endpoint fold-inductive archive fold_inductive__{btag}__{safe}.npz",
            )
            z = np.load(npz_p, allow_pickle=False)
            _require(np.all(np.isfinite(z["te_full_inductive"])), f"Non-finite preds in {npz_p.name}")
            metric = td["metric"]
            if "oof_threshold" in z.files:
                th = float(z["oof_threshold"][0])
            else:
                th = _require_strict_num(td.get("oof_threshold_inductive", 0.5), f"{btag}.{tcol}.oof_threshold_inductive")
            sc_ind = float(_standalone_compute_metric(z["y_te"], z["te_full_inductive"], metric, threshold=th))
            sc_ind_4 = round(sc_ind, 4)
            rep_ind = _require_strict_num(td.get("fold_inductive_svd_test"), f"{btag}.{tcol}.fold_inductive_svd_test")
            rep_tr = _require_strict_num(td.get("transductive_svd_test"), f"{btag}.{tcol}.transductive_svd_test")
            rep_d_dir = _require_strict_num(td.get("delta_inductive_minus_transductive"), f"{btag}.{tcol}.delta_inductive_minus_transductive")
            rep_d_raw = _require_strict_num(td.get("raw_signed_delta_inductive_minus_transductive"), f"{btag}.{tcol}.raw_signed_delta_inductive_minus_transductive")
            diff = abs(sc_ind_4 - rep_ind)
            max_svd_diff = max(max_svd_diff, diff)
            _require(diff <= 1e-4, f"Fold-inductive replay mismatch on {btag}/{tcol}: live={sc_ind_4:.4f} vs json={rep_ind}")
            higher = _require_strict_bool(td.get("higher_is_better"), f"{btag}.{tcol}.higher_is_better")
            sign = 1.0 if higher else -1.0
            d_dir = round(sign * (sc_ind_4 - rep_tr), 4)
            d_raw = round(sc_ind_4 - rep_tr, 4)
            _require(abs(d_dir - rep_d_dir) <= 1e-4, f"Direction-normalized delta mismatch on {btag}/{tcol}: {d_dir} vs {rep_d_dir}")
            _require(abs(d_raw - rep_d_raw) <= 1e-4, f"Raw signed delta mismatch on {btag}/{tcol}: {d_raw} vs {rep_d_raw}")
            dir_deltas.append(d_dir)
            raw_deltas.append(d_raw)
            n_eps += 1

    _require(n_eps == 29, f"Expected 29 fold-inductive endpoints, verified {n_eps}")
    _require(_require_strict_int(fi.get("total_endpoints"), "fi.total_endpoints") == 29, 'Check failed: fi.get("total_endpoints") == 29')
    med_dir = round(float(np.median(dir_deltas)), 4)
    med_raw = round(float(np.median(raw_deltas)), 4)
    n_ge = int(sum(d >= 0 for d in dir_deltas))
    rep_med_dir = _require_strict_num(fi.get("median_direction_normalized_delta"), "fi.median_direction_normalized_delta")
    rep_med_raw = _require_strict_num(fi.get("median_raw_signed_delta_inductive_minus_transductive"), "fi.median_raw_signed_delta_inductive_minus_transductive")
    rep_n_ge = _require_strict_int(fi.get("n_inductive_ge_transductive"), "fi.n_inductive_ge_transductive")
    _require(abs(med_dir - round(rep_med_dir, 4)) <= 1e-4, f"Direction-normalized median mismatch: live={med_dir} vs json={rep_med_dir}")
    _require(abs(med_raw - round(rep_med_raw, 4)) <= 1e-4, f"Raw signed median mismatch: live={med_raw} vs json={rep_med_raw}")
    _require(n_ge == rep_n_ge, f"inductive>=transductive count mismatch: live={n_ge} vs json={rep_n_ge}")
    print(
        f"[2/2] PASS: All {n_eps}/29 strictly fold-local tabular sensitivity NPZs replayed (max|Delta|={max_svd_diff:.6f}): "
        f"direction-normalized median={med_dir:+.4f} (inductive>=transductive {n_ge}/29), "
        f"raw signed median={med_raw:+.4f}."
    )


def main():
    ap = argparse.ArgumentParser(description="Strictly Fold-Local Hill & Fold-Inductive SVD Training & Replay Driver")
    ap.add_argument("--part", choices=["hill_gpu", "hill_local_stack", "svd_all", "replay"], required=True)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Repository root containing data/ and results/")
    ap.add_argument("--cache-hill", type=Path, default=None, help="Cache directory for fold-local Hill GPU arrays")
    ap.add_argument("--cache-svd", type=Path, default=None, help="Cache/output directory for 29 fold-inductive SVD NPZs")
    ap.add_argument("--workers", type=int, default=0, help="Parallel worker processes for --part svd_all (0 = auto)")
    ap.add_argument("--threads", type=int, default=2, help="Threads per worker for --part svd_all")
    ap.add_argument("--force", action="store_true", help="Recompute targets even if cached in --cache-svd")
    ap.add_argument("--release-dir", "--dir", dest="release_dir", type=Path, default=None, help="Flat downloaded Release directory (replay mode)")
    ap.add_argument("--results-dir", type=Path, default=None, help="Directory containing sensitivity JSONs (replay mode)")
    ap.add_argument("--preds-dir", type=Path, default=None, help="Directory containing fold-local CYP NPZs (replay mode)")
    ap.add_argument("--inductive-dir", type=Path, default=None, help="Directory containing 29 fold_inductive__*.npz archives (replay mode)")
    args = ap.parse_args()

    root = args.root.resolve()
    cache_hill = (args.cache_hill or (root / "scratch" / "cache_fold_local_hill")).resolve()
    cache_svd = (args.cache_svd or (root / "scratch" / "cache_fold_inductive_svd")).resolve()

    if args.part == "hill_gpu":
        run_hill_gpu(root, cache_hill)
    elif args.part == "hill_local_stack":
        run_hill_local_and_stack(root, cache_hill)
    elif args.part == "svd_all":
        run_svd_all(root, cache_svd, workers=args.workers, threads=args.threads, force=args.force)
    else:
        script_dir = Path(__file__).resolve().parent
        cwd = Path.cwd().resolve()
        if args.release_dir is not None:
            rdir = args.release_dir.resolve()
            results_dir = args.results_dir.resolve() if args.results_dir else rdir
            preds_dir = args.preds_dir.resolve() if args.preds_dir else (rdir / "preds" if (rdir / "preds").is_dir() else rdir)
            inductive_dir = args.inductive_dir.resolve() if args.inductive_dir else rdir
        elif args.inductive_dir is not None and args.results_dir is None and args.preds_dir is None:
            idir = args.inductive_dir.resolve()
            if (idir / "fold_inductive_svd_sensitivity.json").exists():
                results_dir = idir
                preds_dir = idir / "preds" if (idir / "preds").is_dir() else idir
                inductive_dir = idir
            else:
                results_dir = (root / "results").resolve()
                preds_dir = (results_dir / "preds").resolve()
                inductive_dir = idir
        elif args.results_dir is None and args.preds_dir is None and args.inductive_dir is None:
            if (cwd / "fold_inductive_svd_sensitivity.json").exists():
                results_dir = preds_dir = inductive_dir = cwd
            elif (script_dir / "fold_inductive_svd_sensitivity.json").exists():
                results_dir = preds_dir = inductive_dir = script_dir
            else:
                results_dir = (root / "results").resolve()
                preds_dir = (results_dir / "preds").resolve()
                inductive_dir = cache_svd
        else:
            results_dir = (args.results_dir or (root / "results")).resolve()
            preds_dir = (args.preds_dir or (results_dir / "preds")).resolve()
            inductive_dir = (args.inductive_dir or cache_svd).resolve()
        run_replay(results_dir, preds_dir, inductive_dir)


if __name__ == "__main__":
    main()
