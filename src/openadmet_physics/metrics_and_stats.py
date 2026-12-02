#!/usr/bin/env python3
"""Rigorous Evaluation Metrics, 5,000-Bootstrap 95% CIs, Paired Bootstrap Significance
Tests, and Published TDC / OpenADMET Baseline Reference Tables.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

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


def st_ae(y_pred: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Official OpenADMET Soft-Threshold Absolute Error (hinge outside 95% CI)."""
    return np.maximum(0.0, lo - y_pred) + np.maximum(0.0, y_pred - hi)


def st_rae(y_true: np.ndarray, y_pred: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Official OpenADMET Soft-Threshold Relative Absolute Error (lower is better; 1.0 = mean baseline)."""
    mask = np.isfinite(y_true) & np.isfinite(y_pred) & np.isfinite(lo) & np.isfinite(hi)
    if mask.sum() < 5:
        return float("nan")
    yt, yp, l, h = y_true[mask], y_pred[mask], lo[mask], hi[mask]
    denom = float(np.sum(st_ae(np.full_like(yt, float(np.mean(yt))), l, h)))
    if denom <= 1e-12:
        return float("nan")
    return float(np.sum(st_ae(yp, l, h)) / denom)


def rae_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[mask], y_pred[mask]
    denom = float(np.sum(np.abs(yt - np.mean(yt))))
    return float(np.sum(np.abs(yt - yp)) / max(denom, 1e-12))


def compute_metric(y_true: np.ndarray, y_pred: np.ndarray, metric: str, threshold: float = 0.5) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() < 5:
        return float("nan")
    yt, yp = y_true[mask], y_pred[mask]
    if metric == "AUPRC":
        if len(np.unique(yt)) < 2:
            return float("nan")
        return float(average_precision_score(yt, yp))
    if metric == "AUROC":
        if len(np.unique(yt)) < 2:
            return float("nan")
        return float(roc_auc_score(yt, yp))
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
        return rae_score(yt, yp)
    if metric == "R2":
        return float(r2_score(yt, yp))
    raise ValueError(f"Unknown metric: {metric}")


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    """Non-parametric 5,000-bootstrap point estimate + percentile 95% CI."""
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[mask], y_pred[mask]
    n = len(yt)
    point = float(metric_fn(yt, yp))
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=np.float64)
    idx_mat = rng.integers(0, n, size=(n_boot, n))
    for b in range(n_boot):
        ii = idx_mat[b]
        vals[b] = metric_fn(yt[ii], yp[ii])
    valid = vals[np.isfinite(vals)]
    if len(valid) < 10:
        return {"point": round(point, 4), "ci_low": round(point, 4), "ci_high": round(point, 4), "boot_std": 0.0}
    lo, hi = np.percentile(valid, [2.5, 97.5])
    return {
        "point": round(point, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "boot_std": round(float(valid.std()), 4),
    }


def paired_bootstrap_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    higher_is_better: bool = True,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap test comparing Model A (ours) vs Model B (baseline) on identical
    bootstrap resamples. Positive delta means Model A beats Model B.
    """
    mask = np.isfinite(y_true) & np.isfinite(pred_a) & np.isfinite(pred_b)
    yt, pa, pb = y_true[mask], pred_a[mask], pred_b[mask]
    n = len(yt)
    sa = float(metric_fn(yt, pa))
    sb = float(metric_fn(yt, pb))
    sign = 1.0 if higher_is_better else -1.0
    delta_obs = sign * (sa - sb)

    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n, size=(n_boot, n))
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ii = idx_mat[b]
        deltas[b] = sign * (metric_fn(yt[ii], pa[ii]) - metric_fn(yt[ii], pb[ii]))
    valid = deltas[np.isfinite(deltas)]
    if len(valid) < 10:
        return {"delta": round(delta_obs, 4), "ci_low": 0.0, "ci_high": 0.0, "p_two_sided": 1.0, "p_one_sided": 0.5}
    lo, hi = np.percentile(valid, [2.5, 97.5])
    # One-sided & two-sided bootstrap p-value for H0: delta <= 0
    p_one = float((np.sum(valid <= 0.0) + 1) / (len(valid) + 1))
    p_two = float(min(1.0, 2.0 * min(p_one, (np.sum(valid >= 0.0) + 1) / (len(valid) + 1))))
    return {
        "delta": round(delta_obs, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "p_one_sided": round(p_one, 5),
        "p_two_sided": round(p_two, 5),
    }


# Official Published TDC ADMET Leaderboard Reference Baselines (scraped directly from tdcommons.ai)
PUBLISHED_TDC_BASELINES: Dict[str, Dict[str, float]] = {
    "tdc__CYP2C9_Veith": {
        "MapLight": 0.783, "MapLight+GNN": 0.859, "Chemprop-RDKit": 0.777, "MiniMol": 0.823, "ContextPred": 0.839,
    },
    "tdc__CYP2D6_Veith": {
        "MapLight": 0.723, "MapLight+GNN": 0.790, "Chemprop-RDKit": 0.673, "MiniMol": 0.719, "ContextPred": 0.739,
    },
    "tdc__CYP3A4_Veith": {
        "MapLight": 0.881, "MapLight+GNN": 0.916, "Chemprop-RDKit": 0.876, "MiniMol": 0.877, "ContextPred": 0.904,
    },
    "tdc__CYP2C9_Substrate_CarbonMangels": {
        "MapLight": 0.415, "MapLight+GNN": 0.437, "Chemprop-RDKit": 0.400, "MiniMol": 0.474, "ZairaChem": 0.441,
    },
    "tdc__CYP2D6_Substrate_CarbonMangels": {
        "MapLight": 0.713, "MapLight+GNN": 0.720, "Chemprop-RDKit": 0.686, "MiniMol": 0.695, "ContextPred": 0.736,
    },
    "tdc__CYP3A4_Substrate_CarbonMangels": {
        "MapLight": 0.650, "MapLight+GNN": 0.647, "RDKit2D+MLP": 0.639, "MiniMol": 0.663, "CFA": 0.667,
    },
    "tdc__hERG": {
        "MapLight": 0.871, "MapLight+GNN": 0.880, "Chemprop-RDKit": 0.840, "MiniMol": 0.846, "CFA": 0.875,
    },
    "tdc__DILI": {
        "MapLight+GNN": 0.917, "Chemprop-RDKit": 0.887, "MiniMol": 0.956, "ZairaChem": 0.925, "CFA": 0.919,
    },
    "tdc__Clearance_Hepatocyte_AZ": {
        "MapLight": 0.466, "MapLight+GNN": 0.498, "Chemprop": 0.431, "MiniMol": 0.446, "CFA": 0.536,
    },
    "tdc__Clearance_Microsome_AZ": {
        "MapLight": 0.626, "MapLight+GNN": 0.630, "Chemprop-RDKit": 0.599, "MiniMol": 0.628, "CFA": 0.625,
    },
}

# Published OpenADMET Blind Challenge Reference Tier-1 Benchmarks (2026)
PUBLISHED_OPENADMET_BASELINES: Dict[str, Dict[str, float]] = {
    "openadmet__cyp_inhibition": {
        "TopTier_Rank8_MA_ST_RAE": 0.391,
        "TopTier_Rank8_Macro_R2": 0.643,
        "TopTier_Rank8_Spearman": 0.795,
    },
    "openadmet__cyp_tdi": {
        "Rank1_MA_MCC": 0.498,
        "Rank1_Macro_F1": 0.529,
    },
    "openadmet__pxr_induction": {
        "Tier1_MAE_best": 0.405,
        "Tier1_MAE_rank9": 0.417,
        "Tier1_Spearman": 0.811,
        "Tier1_R2": 0.617,
    },
}
