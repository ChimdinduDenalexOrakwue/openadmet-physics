#!/usr/bin/env python3
"""Hill-Equation Selection-Bias Correction for OpenADMET CYP Inhibition & TDI Training Splits.

Scientific Rationale:
  In `openadmet/cyp-challenge-train-test`, full 8-point dose-response curves
  (`cyp-challenge-TRAIN_inhibition.csv` & `cyp-challenge-TRAIN_TDI.csv`) were primarily
  triggered only for single-concentration hits (e.g., 0 compounds with log2fc >= -0.5
  in CYP2D6 DRC train, vs ~60% inactive compounds in the blind test set).
  OpenADMET officially released `cyp-challenge-single-concentration-TRAIN.csv` (4,376
  training molecules screened at 49.5 uM across all 4 isoforms; 0 overlap with test!)
  specifically so models can observe true single-concentration inactives.

Strictly Zero-Leakage Implementation:
  1. Verifies exact 0 canonical & connectivity SMILES overlap between
     `cyp-challenge-single-concentration-TRAIN.csv` and both blind test splits.
  2. Fits a 3-parameter physical Hill isotherm (`log2fc_estimate -> pIC50`) per enzyme
     STRICTLY on overlapping TRAIN DRC compounds (never touching test labels).
  3. Imputes ONLY missing (`NaN`) training entries in `cyp_inhibition_train.parquet`
     for compounds already present in `cyp_inhibition_train.parquet` with lower
     precision weight (`std = 0.55`), assigning the physical censored assay floor
     (`pIC50 = 2.15`) to FDR-insignificant non-inhibitors (`log2fc_fdr > 0.05` or
     `log2fc_estimate >= -0.15`).
  4. Imputes ONLY missing (`NaN`) training entries in `cyp_tdi_train.parquet` for
     single-concentration direct-inhibition non-binders (`log2fc_fdr > 0.05` or
     `log2fc_estimate >= -0.15`) as putative negatives (`is_TDI = 0.0`; NOT
     experimentally measured TDI labels; see measured-label-only ablation).
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .curate_datasets import canonical_connectivity, canonicalize_smiles, inchi_key14

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "openadmet"
CUR = ROOT / "data" / "curated" / "openadmet"

CONC_M = 49.5049505e-6
PC = float(-np.log10(CONC_M))  # 4.30535
ASSAY_FLOOR_PIC50 = 2.15


def pred_hill(params: np.ndarray, l2fc: np.ndarray) -> np.ndarray:
    b, delta, slope = params
    frac_inh = np.clip(1.0 - 2.0 ** (slope * (l2fc - b)), 0.004, 0.996)
    return np.clip(PC + np.log10(frac_inh / (1.0 - frac_inh)) + delta, ASSAY_FLOOR_PIC50, 7.0)


def main():
    sc_p = RAW / "cyp_single_conc_train.csv"
    if not sc_p.exists():
        url = "https://huggingface.co/datasets/openadmet/cyp-challenge-train-test/resolve/main/cyp-challenge-single-concentration-TRAIN.csv"
        urllib.request.urlretrieve(url, sc_p)

    sc = pd.read_csv(sc_p)
    parsed = [canonicalize_smiles(s) for s in sc["SMILES"]]
    sc["can_smiles"] = [p[0] for p in parsed]
    sc["conn_smiles"] = [canonical_connectivity(s) if s else None for s in sc["can_smiles"]]
    sc = sc[sc["can_smiles"].notna()].copy()

    # Load existing curated train & test splits
    tr_inh = pd.read_parquet(CUR / "cyp_inhibition_train.parquet")
    te_inh = pd.read_parquet(CUR / "cyp_inhibition_test.parquet")
    tr_tdi = pd.read_parquet(CUR / "cyp_tdi_train.parquet")
    te_tdi = pd.read_parquet(CUR / "cyp_tdi_test.parquet")

    # Strict zero-leakage assertion against BOTH blind test sets (can + conn + InChIKey-14)
    te_conn = set(te_inh["conn_smiles"].dropna()) | set(te_tdi["conn_smiles"].dropna())
    te_can = set(te_inh["can_smiles"].dropna()) | set(te_tdi["can_smiles"].dropna())
    te_ik14 = ({inchi_key14(s) for s in te_can} | {inchi_key14(s) for s in te_conn}) - {None}
    sc_ik14 = ({inchi_key14(s) for s in sc["can_smiles"].dropna()} | {inchi_key14(s) for s in sc["conn_smiles"].dropna()}) - {None}
    ov_conn = int(sc["conn_smiles"].isin(te_conn).sum())
    ov_can = int(sc["can_smiles"].isin(te_can).sum())
    ov_ik14 = len(sc_ik14 & te_ik14)
    assert ov_conn == 0 and ov_can == 0 and ov_ik14 == 0, f"Leakage detected between single-conc TRAIN and test: {ov_can}/{ov_conn}/{ov_ik14}"

    # Backup original DRC-only train files if not already backed up
    raw_inh_bak = CUR / "cyp_inhibition_train_drc_only.parquet"
    raw_tdi_bak = CUR / "cyp_tdi_train_drc_only.parquet"
    if not raw_inh_bak.exists():
        tr_inh.to_parquet(raw_inh_bak, index=False)
    else:
        tr_inh = pd.read_parquet(raw_inh_bak)
    if not raw_tdi_bak.exists():
        tr_tdi.to_parquet(raw_tdi_bak, index=False)
    else:
        tr_tdi = pd.read_parquet(raw_tdi_bak)

    report = {
        "source": "openadmet/cyp-challenge-train-test/cyp-challenge-single-concentration-TRAIN.csv",
        "screening_conc_uM": 49.5,
        "test_canonical_overlap": ov_can,
        "test_connectivity_overlap": ov_conn,
        "test_ik14_overlap": ov_ik14,
        "inhibition_calibration": {},
        "tdi_inactive_imputation": {},
    }

    # 1. Calibrate & fill missing training pIC50 entries in cyp_inhibition_train
    for enz in ("CYP1A2", "CYP2C9", "CYP2D6", "CYP3A4"):
        col = f"{enz}_pIC50_direct_inhibition"
        std_col = f"{enz}_pIC50_direct_inhibition_std"
        sub = (
            sc[sc["enzyme"] == enz]
            .groupby("can_smiles", as_index=False)
            .agg({"log2fc_estimate": "median", "log2fc_fdr": "min"})
        )
        m = tr_inh[["can_smiles", col]].dropna().merge(sub, on="can_smiles")
        l2_fit = m["log2fc_estimate"].values.astype(float)
        y_fit = m[col].values.astype(float)
        res = minimize(
            lambda p: float(np.mean(np.abs(y_fit - pred_hill(p, l2_fit)))),
            x0=np.array([0.0, 0.0, 1.0]),
            bounds=[(-0.5, 0.8), (-1.5, 1.5), (0.4, 2.0)],
            method="L-BFGS-B",
        )
        fit_mae = float(np.mean(np.abs(y_fit - pred_hill(res.x, l2_fit))))

        # Build lookup of calibrated single-conc pIC50
        sc_vals = pred_hill(res.x, sub["log2fc_estimate"].values.astype(float))
        # Enforce physical assay detection floor for FDR-insignificant / non-inhibiting compounds
        is_inactive = (sub["log2fc_fdr"].values > 0.05) | (sub["log2fc_estimate"].values >= -0.15)
        sc_vals = np.where(is_inactive, ASSAY_FLOOR_PIC50, sc_vals)
        sc_map = dict(zip(sub["can_smiles"].tolist(), sc_vals.tolist()))

        n_before = int(tr_inh[col].notna().sum())
        miss_mask = tr_inh[col].isna() & tr_inh["can_smiles"].isin(sc_map)
        n_filled = int(miss_mask.sum())
        tr_inh.loc[miss_mask, col] = tr_inh.loc[miss_mask, "can_smiles"].map(sc_map).values
        if std_col in tr_inh.columns:
            # Soft precision downweight (std=0.55 -> w ~ 0.29 vs w ~ 0.90 for sharp DRC curves)
            tr_inh.loc[miss_mask, std_col] = 0.55

        report["inhibition_calibration"][enz] = {
            "n_drc_before": n_before,
            "n_single_conc_imputed": n_filled,
            "n_total_after": int(tr_inh[col].notna().sum()),
            "hill_params_b_delta_slope": [round(float(x), 4) for x in res.x],
            "train_drc_hill_fit_mae": round(fit_mae, 4),
            "post_train_median_pIC50": round(float(tr_inh[col].median()), 3),
        }
        print(
            f"[HILL-CAL] {enz}: DRC={n_before} + SC_imputed={n_filled} -> total={int(tr_inh[col].notna().sum())} | "
            f"fit_MAE={fit_mae:.3f} | new_train_median={tr_inh[col].median():.2f}"
        )

    # 2. Fill missing single-conc direct-inhibition non-binders as putative negatives (is_TDI = 0) in cyp_tdi_train
    for enz in ("CYP2D6", "CYP3A4"):
        col = f"{enz}_is_TDI"
        sub = (
            sc[sc["enzyme"] == enz]
            .groupby("can_smiles", as_index=False)
            .agg({"log2fc_estimate": "median", "log2fc_fdr": "min"})
        )
        inactive_set = set(
            sub.loc[(sub["log2fc_fdr"] > 0.05) | (sub["log2fc_estimate"] >= -0.15), "can_smiles"].tolist()
        )
        n_before = int(tr_tdi[col].notna().sum())
        pos_before = float(tr_tdi[col].mean())
        miss_inact = tr_tdi[col].isna() & tr_tdi["can_smiles"].isin(inactive_set)
        n_filled = int(miss_inact.sum())
        tr_tdi.loc[miss_inact, col] = 0.0
        report["tdi_inactive_imputation"][enz] = {
            "n_before": n_before,
            "pos_rate_before": round(pos_before, 4),
            "n_putative_negative_imputed": n_filled,
            "imputation_label": "putative_negative_from_49.5uM_direct_inhibition_screen",
            "n_after": int(tr_tdi[col].notna().sum()),
            "pos_rate_after": round(float(tr_tdi[col].mean()), 4),
        }
        print(
            f"[TDI-DEBIAS] {enz}: n={n_before} (pos={pos_before:.3f}) + inactive_0={n_filled} -> "
            f"n={int(tr_tdi[col].notna().sum())} (pos={tr_tdi[col].mean():.3f})"
        )

    tr_inh.to_parquet(CUR / "cyp_inhibition_train.parquet", index=False)
    tr_tdi.to_parquet(CUR / "cyp_tdi_train.parquet", index=False)
    out_j = ROOT / "data" / "curated" / "openadmet_cyp_hill_calibration.json"
    out_j.write_text(json.dumps(report, indent=2))
    print(f"Saved Hill calibration audit -> {out_j}")


if __name__ == "__main__":
    main()
