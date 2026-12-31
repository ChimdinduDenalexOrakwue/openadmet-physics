#!/usr/bin/env python3
"""Strictly Nested 5x4 Pairwise Cross-Validation & Official Metric Utilities.

Eliminates ALL global OOF reuse in calibration, Platt scaling, Laplace-Mixture
scale estimation, z-averaging, simplex stacking, cross-endpoint residual
selection, and ESL §7.10 1-SE MCC thresholding.

Mathematical Guarantee (10-Subset Pairwise 5x4 Nested CV):
  Given 5 disjoint Bemis-Murcko scaffold folds F_0..F_4, there are C(5, 2) = 10
  unordered fold pairs (a, b) with 0 <= a < b <= 4. Each pairwise base model
  M_{(a, b)} (along with ALL preprocessing: SVD, keep_fp, median imputation,
  scaling, collider filtering, Hill isotherm fitting, and internal 85/15
  early-stopping validation) is fitted STRICTLY on the 3 training folds
  T_{(a, b)} = {0, 1, 2, 3, 4} \\ {a, b}.

  For any outer fold k in {0, 1, 2, 3, 4}:
    1. Its 4-fold inner-OOF on `folds != k` is assembled from the 4 pairwise
       models {(min(k, j), max(k, j)) : j != k} predicting on inner fold j.
       Neither X[folds == k] nor y[folds == k] EVER enters any of those 4 models!
    2. Its outer-fold base prediction on `folds == k` (and on locked blind test)
       is the mean of those exact same 4 pairwise models (which NEVER saw fold k
       even for early stopping!).
    3. ALL calibration, Platt scaling, Laplace scale b_act, z-averaging stats,
       simplex meta-weights, cross-endpoint residual Ridge + alpha selection,
       and 1-SE MCC thresholds for outer fold k are fitted STRICTLY on
       `(inner_oof_k[folds != k], y[folds != k])` and applied unchanged to outer
       fold k (and to locked blind test).

  Corollary: Mutating y[folds == k] to arbitrary values (NaN, flipped labels,
  +1e4) produces EXACT bit-for-bit 0.00e+00 change in outer fold k's inner-OOF,
  base predictions, calibration/stacking parameters, and final predictions.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import kendalltau, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, r2_score

from .metrics_and_stats import compute_metric, rae_score

FOLD_PAIRS: List[Tuple[int, int]] = [(a, b) for a in range(5) for b in range(a + 1, 5)]


def pair_key(a: int, b: int) -> Tuple[int, int]:
    return (a, b) if a < b else (b, a)


def pair_tag(a: int, b: int) -> str:
    lo, hi = pair_key(a, b)
    return f"p{lo}{hi}"


def deterministic_inner_es_split(
    y_sub: np.ndarray,
    task: str,
    seed: int,
    es_frac: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic internal train / early-stopping split strictly inside a 3-fold subset.

    Returns `(fit_loc, es_loc)` indices into `y_sub` (0..len(y_sub)-1). Never touches
    any held-out outer or inner validation fold.
    """
    n = len(y_sub)
    rng = np.random.default_rng(seed)
    if task == "classification":
        y_int = np.asarray(y_sub, dtype=int)
        pos = np.where(y_int == 1)[0]
        neg = np.where(y_int == 0)[0]
        rng.shuffle(pos)
        rng.shuffle(neg)
        n_pos_es = max(2, int(round(len(pos) * es_frac))) if len(pos) >= 6 else max(1, len(pos) // 4)
        n_neg_es = max(2, int(round(len(neg) * es_frac))) if len(neg) >= 6 else max(1, len(neg) // 4)
        n_pos_es = min(n_pos_es, max(0, len(pos) - 2))
        n_neg_es = min(n_neg_es, max(0, len(neg) - 2))
        es_loc = np.sort(np.concatenate([pos[:n_pos_es], neg[:n_neg_es]]))
        fit_loc = np.sort(np.concatenate([pos[n_pos_es:], neg[n_neg_es:]]))
        return fit_loc.astype(int), es_loc.astype(int)

    order = rng.permutation(n)
    n_es = max(10, int(round(n * es_frac)))
    n_es = min(n_es, max(1, n // 4))
    es_loc = np.sort(order[:n_es])
    fit_loc = np.sort(order[n_es:])
    return fit_loc.astype(int), es_loc.astype(int)


def assemble_outer_fold_views(
    pair_preds: Dict[Tuple[int, int], Dict[str, np.ndarray]],
    folds: np.ndarray,
    outer_k: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble strictly fold-k-independent `(inner_oof_k, outer_va_k, outer_te_k)`
    from the 10 pairwise base-model predictions.

    Each `pair_preds[(a, b)]` must contain:
      - `"va_a"`: predictions on `np.where(folds == a)[0]`
      - `"va_b"`: predictions on `np.where(folds == b)[0]`
      - `"te"`:   predictions on locked blind test set
    Works for both 1D `(n,)` and 2D `(n, n_tasks)` arrays.
    """
    sample_te = next(iter(pair_preds.values()))["te"]
    tail_shape = sample_te.shape[1:]
    n_tr = len(folds)
    inner_oof_k = np.full((n_tr,) + tail_shape, np.nan, dtype=np.float64)

    va_list: List[np.ndarray] = []
    te_list: List[np.ndarray] = []
    for j in range(5):
        if j == outer_k:
            continue
        a, b = pair_key(outer_k, j)
        rec = pair_preds[(a, b)]
        j_idx = np.where(folds == j)[0]
        if j == b:
            inner_oof_k[j_idx] = rec["va_b"]
            va_list.append(np.asarray(rec["va_a"], dtype=np.float64))
        else:
            inner_oof_k[j_idx] = rec["va_a"]
            va_list.append(np.asarray(rec["va_b"], dtype=np.float64))
        te_list.append(np.asarray(rec["te"], dtype=np.float64))

    outer_va_k = np.mean(va_list, axis=0)
    outer_te_k = np.mean(te_list, axis=0)
    return inner_oof_k, outer_va_k, outer_te_k


def platt_calibrate_outer_fold(
    inner_oof_k: np.ndarray,
    outer_va_k: np.ndarray,
    outer_te_k: np.ndarray,
    y_tr: np.ndarray,
    folds: np.ndarray,
    outer_k: int,
    C: float = 100.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Strictly nested Platt probability calibration for outer fold `outer_k`.

    - Fits outer-fold Platt LogisticRegression STRICTLY on `folds != outer_k`
      using `inner_oof_k`, and applies to `outer_va_k` and `outer_te_k`.
    - Also produces strictly inner-CV calibrated probabilities on `folds != outer_k`
      (for each inner fold j != outer_k, fit Platt on the 3 folds not in {outer_k, j}
      and predict on j) so downstream stacking/thresholding inside `outer_k` uses
      zero in-sample Platt predictions.
    """
    y_in = np.where(folds != outer_k, y_tr, np.nan)
    y_in_bin = np.where(np.isfinite(y_in), (y_in > 0.5).astype(np.float64), np.nan)
    valid = (folds != outer_k) & np.isfinite(y_in_bin) & np.isfinite(inner_oof_k)
    lo_in = logit(np.clip(np.nan_to_num(inner_oof_k, nan=0.5), 1e-5, 1.0 - 1e-5)).reshape(-1, 1)
    lo_va = logit(np.clip(np.nan_to_num(outer_va_k, nan=0.5), 1e-5, 1.0 - 1e-5)).reshape(-1, 1)
    lo_te = logit(np.clip(np.nan_to_num(outer_te_k, nan=0.5), 1e-5, 1.0 - 1e-5)).reshape(-1, 1)

    cal_inner = np.full(len(y_in_bin), np.nan, dtype=np.float64)
    if valid.sum() < 20 or len(np.unique(y_in_bin[valid])) < 2:
        cal_inner[folds != outer_k] = inner_oof_k[folds != outer_k]
        return cal_inner, outer_va_k.copy(), outer_te_k.copy(), {"coef": 1.0, "intercept": 0.0}

    # Outer-fold Platt model fitted strictly on all 4 inner folds (`folds != outer_k`)
    lr_outer = LogisticRegression(C=C, max_iter=300)
    lr_outer.fit(lo_in[valid], y_in_bin[valid].astype(int))
    cal_va = lr_outer.predict_proba(lo_va)[:, 1]
    cal_te = lr_outer.predict_proba(lo_te)[:, 1]
    params = {
        "coef": float(lr_outer.coef_[0, 0]),
        "intercept": float(lr_outer.intercept_[0]),
    }

    # Strictly inner-out-of-fold calibrated probabilities across the 4 inner folds j != outer_k
    for j in range(5):
        if j == outer_k:
            continue
        tr_j = valid & (folds != j)
        va_j = (folds == j) & np.isfinite(inner_oof_k)
        if not va_j.any():
            continue
        if tr_j.sum() < 15 or len(np.unique(y_in_bin[tr_j])) < 2:
            cal_inner[va_j] = inner_oof_k[va_j]
        else:
            lr_j = LogisticRegression(C=C, max_iter=300)
            lr_j.fit(lo_in[tr_j], y_in_bin[tr_j].astype(int))
            cal_inner[va_j] = lr_j.predict_proba(lo_in[va_j])[:, 1]

    return cal_inner, cal_va, cal_te, params


def z_pillar_outer_fold(
    inner_list_k: List[np.ndarray],
    va_list_k: List[np.ndarray],
    te_list_k: List[np.ndarray],
    y_tr: np.ndarray,
    folds: np.ndarray,
    outer_k: int,
    task: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """Combine base learners within a pillar strictly inside outer fold `outer_k`."""
    y_in = np.where(folds != outer_k, y_tr, np.nan)
    if len(inner_list_k) == 1:
        if task == "classification":
            return platt_calibrate_outer_fold(
                inner_list_k[0], va_list_k[0], te_list_k[0], y_in, folds, outer_k
            )
        return inner_list_k[0].copy(), va_list_k[0].copy(), te_list_k[0].copy(), {}

    if task == "regression":
        return (
            np.mean(inner_list_k, axis=0),
            np.mean(va_list_k, axis=0),
            np.mean(te_list_k, axis=0),
            {},
        )

    # Standardize each member's logits strictly on `folds != outer_k`, average once,
    # then apply ONE unshrunk Platt calibration (eliminating triple L2 probability shrinkage).
    vm = (folds != outer_k) & np.isfinite(y_in)
    z_in_l, z_va_l, z_te_l, member_stats = [], [], [], []
    for arr_in, arr_va, arr_te in zip(inner_list_k, va_list_k, te_list_k):
        li = logit(np.clip(np.nan_to_num(arr_in, nan=0.5), 1e-5, 1.0 - 1e-5))
        lv = logit(np.clip(np.nan_to_num(arr_va, nan=0.5), 1e-5, 1.0 - 1e-5))
        lt = logit(np.clip(np.nan_to_num(arr_te, nan=0.5), 1e-5, 1.0 - 1e-5))
        m_ok = vm & np.isfinite(arr_in)
        mu = float(np.mean(li[m_ok])) if m_ok.any() else 0.0
        sd = max(float(np.std(li[m_ok])), 1e-4) if m_ok.any() else 1.0
        z_in_l.append((li - mu) / sd)
        z_va_l.append((lv - mu) / sd)
        z_te_l.append((lt - mu) / sd)
        member_stats.append({"mu": mu, "sd": sd})

    raw_in = expit(np.mean(z_in_l, axis=0))
    raw_in[folds == outer_k] = np.nan
    raw_va = expit(np.mean(z_va_l, axis=0))
    raw_te = expit(np.mean(z_te_l, axis=0))
    ci_f, cv_f, ct_f, p_f = platt_calibrate_outer_fold(raw_in, raw_va, raw_te, y_in, folds, outer_k, C=100.0)
    return ci_f, cv_f, ct_f, {"members": member_stats, "post": p_f}


def _fast_auprc_auroc(y_true: np.ndarray, scores: np.ndarray) -> Tuple[float, float]:
    """Tie-exact vectorized AUPRC + AUROC matching sklearn to machine precision in one sort."""
    order = np.argsort(-scores, kind="quicksort")
    ps = scores[order]
    ys = y_true[order]
    distinct = np.r_[np.where(ps[:-1] != ps[1:])[0], len(ps) - 1]
    tps = np.cumsum(ys)[distinct]
    fps = (distinct + 1.0) - tps
    n_pos = float(tps[-1])
    n_neg = float(fps[-1])
    if n_pos <= 0.0 or n_neg <= 0.0:
        return float("nan"), float("nan")
    rec_diff = np.diff(np.r_[0.0, tps]) / n_pos
    prec = tps / (distinct + 1.0)
    auprc = float(np.sum(rec_diff * prec))
    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]
    auroc = float(np.sum(np.diff(fpr) * 0.5 * (tpr[:-1] + tpr[1:])))
    return auprc, auroc


def _opt_simplex_weights_dirichlet(
    O_mat: np.ndarray,
    yt: np.ndarray,
    task: str,
    metric: str,
    higher: bool,
    eff_reg: float,
    seed: int = 42,
    n_cand: int = 800,
    n_refine: int = 120,
) -> np.ndarray:
    m = O_mat.shape[1]
    yt_f = np.asarray(yt, dtype=np.float64)
    rng = np.random.default_rng(seed)
    cands = [np.ones(m) / m]
    for i in range(m):
        e = np.zeros(m)
        e[i] = 1.0
        cands.append(e)
    n1 = max(100, int(round(n_cand * 0.67)))
    n2 = max(50, n_cand - n1)
    for _ in range(n1):
        cands.append(rng.dirichlet(np.ones(m) * 1.5))
    for _ in range(n2):
        cands.append(rng.dirichlet(np.ones(m) * 0.7))

    def eval_w(w: np.ndarray) -> float:
        z = O_mat @ w
        if task == "classification" and metric == "MCC":
            ap, roc = _fast_auprc_auroc(yt_f, z)
            sc = 0.6 * ap + 0.4 * roc
        elif task == "classification" and metric == "AUROC":
            _, sc = _fast_auprc_auroc(yt_f, z)
        elif task == "classification" and metric == "AUPRC":
            sc, _ = _fast_auprc_auroc(yt_f, z)
        elif metric == "MAE":
            sc = -float(np.mean(np.abs(yt_f - z)))
        elif metric == "RMSE":
            sc = -float(np.sqrt(np.mean((yt_f - z) ** 2)))
        elif metric == "R2":
            ss_res = float(np.sum((yt_f - z) ** 2))
            ss_tot = float(np.sum((yt_f - np.mean(yt_f)) ** 2))
            sc = 1.0 - ss_res / max(ss_tot, 1e-12)
        else:
            p = expit(z) if task == "classification" else z
            sc = compute_metric(yt_f, p, metric)
            if not higher:
                sc = -sc
        return float(sc - eff_reg * np.sum((w - 1.0 / m) ** 2)) if np.isfinite(sc) else -1e9

    best_w = cands[0]
    best_sc = eval_w(best_w)
    for w in cands[1:]:
        sc = eval_w(w)
        if sc > best_sc:
            best_sc = sc
            best_w = w
    for scale in (0.10, 0.03):
        for _ in range(n_refine):
            w_try = np.clip(best_w + rng.normal(0.0, scale, size=m), 0.0, None)
            if w_try.sum() <= 0:
                continue
            w_try /= w_try.sum()
            sc = eval_w(w_try)
            if sc > best_sc:
                best_sc = sc
                best_w = w_try
    return best_w


def _fast_mcc_curve(y_bin: np.ndarray, probs: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Exact vectorized MCC over threshold grid matching sklearn matthews_corrcoef."""
    yb = (y_bin > 0.5)[:, None]
    pred = probs[:, None] >= grid[None, :]
    tp = np.sum(pred & yb, axis=0, dtype=np.float64)
    fp = np.sum(pred & (~yb), axis=0, dtype=np.float64)
    fn = np.sum((~pred) & yb, axis=0, dtype=np.float64)
    tn = np.sum((~pred) & (~yb), axis=0, dtype=np.float64)
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    out = np.zeros_like(denom)
    nz = denom > 0.0
    out[nz] = (tp[nz] * tn[nz] - fp[nz] * fn[nz]) / denom[nz]
    return out


def select_1se_mcc_threshold_inner(
    y_tr: np.ndarray,
    inner_prob_k: np.ndarray,
    folds: np.ndarray,
    outer_k: int,
) -> float:
    """Strictly outer-fold-isolated ESL §7.10 1-SE high-precision smoothed MCC threshold.

    Uses ONLY the 4 inner folds j != outer_k and `inner_prob_k` (never accesses
    `y_tr[folds == outer_k]` or `inner_prob_k[folds == outer_k]`).
    """
    y_in = np.where(folds != outer_k, y_tr, np.nan)
    y_in_bin = np.where(np.isfinite(y_in), (y_in > 0.5).astype(np.float64), np.nan)
    valid = (folds != outer_k) & np.isfinite(y_in_bin) & np.isfinite(inner_prob_k)
    grid = np.linspace(0.05, 0.85, 81)
    if valid.sum() < 20 or len(np.unique(y_in_bin[valid])) < 2:
        return 0.5
    pi_k = float(np.mean(y_in_bin[valid]))
    curves = []
    for j in range(5):
        if j == outer_k:
            continue
        mj = valid & (folds == j)
        if mj.sum() < 10 or len(np.unique(y_in_bin[mj])) < 2:
            continue
        c = _fast_mcc_curve(y_in_bin[mj], inner_prob_k[mj], grid)
        sm = c.copy()
        sm[1:-1] = 0.25 * c[:-2] + 0.50 * c[1:-1] + 0.25 * c[2:]
        curves.append(sm)
    if len(curves) >= 2:
        C = np.vstack(curves)
        mu = C.mean(axis=0)
        se = C.std(axis=0, ddof=1) / np.sqrt(len(curves))
    else:
        c = _fast_mcc_curve(y_in_bin[valid], inner_prob_k[valid], grid)
        mu = c.copy()
        mu[1:-1] = 0.25 * c[:-2] + 0.50 * c[1:-1] + 0.25 * c[2:]
        se = np.zeros_like(mu)
    ok_idx = np.where(grid >= pi_k)[0]
    if len(ok_idx) == 0:
        return pi_k
    bi = ok_idx[int(np.argmax(mu[ok_idx]))]
    floor_val = float(mu[bi] - se[bi])
    cand = np.where((grid >= grid[bi]) & (mu >= floor_val))[0]
    return float(grid[cand[-1]]) if len(cand) > 0 else float(grid[bi])


def simplex_stack_outer_fold(
    inner_dict_k: Dict[str, np.ndarray],
    va_dict_k: Dict[str, np.ndarray],
    te_dict_k: Dict[str, np.ndarray],
    y_tr: np.ndarray,
    folds: np.ndarray,
    outer_k: int,
    task: str,
    metric: str,
    higher: bool,
    reg_strength: float = 0.04,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """Strictly nested simplex stacking for outer fold `outer_k` (ZERO global OOF reuse).

    Returns `(inner_stacked_k, outer_va_stacked_k, outer_te_stacked_k, meta_k)`.
    For classification, `inner_stacked_k` is built via inner 4-fold holdout across
    j != outer_k and followed by strictly outer-fold-local Platt calibration so
    both probabilities and 1-SE MCC thresholds have 0.00e+00 dependence on outer_k.
    """
    y_in = np.where(folds != outer_k, y_tr, np.nan)
    if task == "classification":
        y_in = np.where(np.isfinite(y_in), (y_in > 0.5).astype(np.float64), np.nan)
    valid_y = (folds != outer_k) & np.isfinite(y_in)
    names = [k for k, v in inner_dict_k.items() if np.isfinite(v[valid_y]).mean() > 0.9]
    mask = valid_y.copy()
    for k in names:
        mask &= np.isfinite(inner_dict_k[k])
    m = len(names)
    if m == 1:
        nm = names[0]
        return (
            inner_dict_k[nm].copy(),
            va_dict_k[nm].copy(),
            te_dict_k[nm].copy(),
            {"weights": {nm: 1.0}, "platt": {}},
        )

    if task == "classification":
        O_in = np.column_stack(
            [logit(np.clip(np.nan_to_num(inner_dict_k[k], nan=0.5), 1e-5, 1.0 - 1e-5)) for k in names]
        )
        O_va = np.column_stack(
            [logit(np.clip(np.nan_to_num(va_dict_k[k], nan=0.5), 1e-5, 1.0 - 1e-5)) for k in names]
        )
        O_te = np.column_stack(
            [logit(np.clip(np.nan_to_num(te_dict_k[k], nan=0.5), 1e-5, 1.0 - 1e-5)) for k in names]
        )
        to_p = expit
    else:
        fill_v = float(np.nanmean(y_in[valid_y]))
        O_in = np.column_stack([np.nan_to_num(inner_dict_k[k], nan=fill_v) for k in names])
        O_va = np.column_stack([np.nan_to_num(va_dict_k[k], nan=fill_v) for k in names])
        O_te = np.column_stack([np.nan_to_num(te_dict_k[k], nan=fill_v) for k in names])
        to_p = lambda z: z

    eff_reg = reg_strength * (1.8 if int(mask.sum()) < 1600 else 0.7)
    w_outer = _opt_simplex_weights_dirichlet(O_in[mask], y_in[mask], task, metric, higher, eff_reg, seed=42 + outer_k)
    va_raw = to_p(O_va @ w_outer)
    te_raw = to_p(O_te @ w_outer)

    # Strictly inner-out-of-fold stacked predictions on `folds != outer_k` (holding out inner fold j)
    inner_raw = np.full(len(y_in), np.nan, dtype=np.float64)
    for j in range(5):
        if j == outer_k:
            continue
        tr_j = mask & (folds != j)
        va_j = (folds == j) & np.all(np.isfinite(O_in), axis=1)
        if not va_j.any():
            continue
        if tr_j.sum() < 20 or (task == "classification" and len(np.unique(y_in[tr_j])) < 2):
            inner_raw[va_j] = to_p(O_in[va_j] @ w_outer)
        else:
            w_j = _opt_simplex_weights_dirichlet(
                O_in[tr_j], y_in[tr_j], task, metric, higher, eff_reg, seed=142 + outer_k * 10 + j
            )
            inner_raw[va_j] = to_p(O_in[va_j] @ w_j)

    platt_params = {}
    if task == "classification":
        inner_cal, va_cal, te_cal, platt_params = platt_calibrate_outer_fold(
            inner_raw, va_raw, te_raw, y_in, folds, outer_k
        )
        return (
            inner_cal,
            va_cal,
            te_cal,
            {"weights": {k: float(w) for k, w in zip(names, w_outer)}, "platt": platt_params},
        )

    return (
        inner_raw,
        va_raw,
        te_raw,
        {"weights": {k: float(w) for k, w in zip(names, w_outer)}, "platt": platt_params},
    )


def fit_weighted_mae_simplex(
    P_tr: np.ndarray,
    y_tr: np.ndarray,
    weights_obs: Optional[np.ndarray] = None,
    l2_reg: float = 0.015,
    seed: int = 42,
) -> np.ndarray:
    """Convex simplex minimizing weighted MAE + L2 shrinkage on strictly inner-fold data."""
    mask = np.isfinite(y_tr) & np.all(np.isfinite(P_tr), axis=1)
    Pm, ym = P_tr[mask], y_tr[mask]
    wm = np.ones(len(ym), dtype=np.float64) if weights_obs is None else weights_obs[mask]
    wm = wm / max(float(wm.sum()), 1e-12)
    m = Pm.shape[1]
    if m == 1:
        return np.ones(1, dtype=np.float64)

    def loss(w: np.ndarray) -> float:
        w = np.maximum(w, 0.0)
        s = w.sum()
        if s <= 1e-12:
            return 1e9
        w = w / s
        mae = float(np.sum(wm * np.abs(ym - Pm @ w)))
        return mae + l2_reg * float(np.sum(w ** 2))

    best_w = np.ones(m, dtype=np.float64) / m
    best_v = loss(best_w)
    rng = np.random.default_rng(seed)
    cands = [best_w] + [np.eye(m)[i] for i in range(m)] + [rng.dirichlet(np.ones(m) * 1.2) for _ in range(1500)]
    for w in cands:
        v = loss(w)
        if v < best_v:
            best_v, best_w = v, w
    res = minimize(loss, best_w, method="Nelder-Mead", options={"maxiter": 800})
    if res.fun < best_v:
        best_w = np.maximum(res.x, 0.0)
        best_w = best_w / max(float(best_w.sum()), 1e-12)
    return best_w


def compute_hf_official_expansionrx_metrics(
    Y_te_eval: np.ndarray,
    Y_pred_eval: np.ndarray,
    targets: Sequence[str],
    log10_targets: set,
    mol_names: Optional[Sequence[str]] = None,
    n_bootstrap: int = 1000,
) -> Dict:
    """Exact verbatim implementation of the official HuggingFace Space
    `openadmet/OpenADMET-ExpansionRx-Challenge` `evaluate.py` + `utils.py` evaluator.

    - Sorts rows by `Molecule Name` when provided.
    - Converts log10(x+1) predictions/targets to raw space and applies
      `clip_and_log_transform(y) = log10(clip(y, 0, None) + 1)` for all endpoints
      except LogD (clipping negative log-space predictions to 0.0).
    - Draws `n_bootstrap=1000` bootstrap resamples via `np.random.default_rng(0)`
      and `rng.choice(size, size=(n_bootstrap, size), replace=True)` per endpoint.
    - Reports BOTH exact clipped point metrics AND official HF Space bootstrap
      means & stds (`ddof=1`, matching pandas `.agg(["mean", "std"])`).
    """
    order = np.argsort(np.asarray(mol_names, dtype=object)) if mol_names is not None else np.arange(len(Y_te_eval))
    per_ep: Dict[str, Dict] = {}
    pt_raes, pt_maes, pt_r2s, pt_sps = [], [], [], []
    b_rae_means, b_rae_stds, b_mae_means, b_r2_means, b_sp_means, b_kt_means = [], [], [], [], [], []

    for j, tname in enumerate(targets):
        yt = np.asarray(Y_te_eval[order, j], dtype=np.float64)
        yp = np.asarray(Y_pred_eval[order, j], dtype=np.float64)
        m = np.isfinite(yt) & np.isfinite(yp)
        yt, yp = yt[m], yp[m]
        if tname in log10_targets:
            # Exact clip_and_log_transform on raw space: log10(clip(y_raw, 0, None) + 1)
            yt = np.log10(np.clip(np.power(10.0, yt) - 1.0, 0.0, None) + 1.0)
            yp = np.log10(np.clip(np.power(10.0, yp) - 1.0, 0.0, None) + 1.0)

        p_mae = float(mean_absolute_error(yt, yp))
        p_rae = float(rae_score(yt, yp))
        p_r2 = float(r2_score(yt, yp))
        p_sp = float(spearmanr(yt, yp).statistic)
        pt_maes.append(p_mae)
        pt_raes.append(p_rae)
        pt_r2s.append(p_r2)
        pt_sps.append(p_sp)

        rng = np.random.default_rng(0)
        idxs = rng.choice(len(yt), size=(n_bootstrap, len(yt)), replace=True)
        b_mae = np.empty(n_bootstrap, dtype=np.float64)
        b_rae = np.empty(n_bootstrap, dtype=np.float64)
        b_r2 = np.empty(n_bootstrap, dtype=np.float64)
        b_sp = np.empty(n_bootstrap, dtype=np.float64)
        b_kt = np.empty(n_bootstrap, dtype=np.float64)
        for bi in range(n_bootstrap):
            ii = idxs[bi]
            tt, pp = yt[ii], yp[ii]
            mae_i = float(np.mean(np.abs(tt - pp)))
            b_mae[bi] = mae_i
            b_rae[bi] = mae_i / max(float(np.mean(np.abs(tt - np.mean(tt)))), 1e-12)
            b_r2[bi] = float(r2_score(tt, pp)) if float(np.std(tt)) > 0 else float("nan")
            if float(np.std(pp)) < 1e-4:
                b_sp[bi] = float("nan")
                b_kt[bi] = float("nan")
            else:
                b_sp[bi] = float(spearmanr(tt, pp).statistic)
                b_kt[bi] = float(kendalltau(tt, pp).statistic)

        per_ep[tname] = {
            "n_test": int(len(yt)),
            "clipped_point_rae": round(p_rae, 4),
            "clipped_point_mae": round(p_mae, 4),
            "clipped_point_r2": round(p_r2, 4),
            "clipped_point_spearman": round(p_sp, 4),
            "hf_boot1000_rae_mean": round(float(np.nanmean(b_rae)), 4),
            "hf_boot1000_rae_std": round(float(np.nanstd(b_rae, ddof=1)), 4),
            "hf_boot1000_mae_mean": round(float(np.nanmean(b_mae)), 4),
            "hf_boot1000_r2_mean": round(float(np.nanmean(b_r2)), 4),
            "hf_boot1000_spearman_mean": round(float(np.nanmean(b_sp)), 4),
            "hf_boot1000_kendall_mean": round(float(np.nanmean(b_kt)), 4),
        }
        b_rae_means.append(float(np.nanmean(b_rae)))
        b_rae_stds.append(float(np.nanstd(b_rae, ddof=1)))
        b_mae_means.append(float(np.nanmean(b_mae)))
        b_r2_means.append(float(np.nanmean(b_r2)))
        b_sp_means.append(float(np.nanmean(b_sp)))
        b_kt_means.append(float(np.nanmean(b_kt)))

    return {
        "protocol": "Official HuggingFace Space openadmet/OpenADMET-ExpansionRx-Challenge (clip_and_log_transform + 1000-bootstrap default_rng(0))",
        "hf_official_clipped_bootstrap_ma_rae_mean": round(float(np.mean(b_rae_means)), 4),
        "hf_official_clipped_bootstrap_ma_rae_std": round(float(np.mean(b_rae_stds)), 4),
        "hf_official_clipped_point_ma_rae": round(float(np.mean(pt_raes)), 4),
        "hf_official_clipped_bootstrap_macro_mae": round(float(np.mean(b_mae_means)), 4),
        "hf_official_clipped_bootstrap_macro_r2": round(float(np.mean(b_r2_means)), 4),
        "hf_official_clipped_bootstrap_macro_spearman": round(float(np.mean(b_sp_means)), 4),
        "hf_official_clipped_bootstrap_macro_kendall": round(float(np.mean(b_kt_means)), 4),
        "per_target": per_ep,
    }
