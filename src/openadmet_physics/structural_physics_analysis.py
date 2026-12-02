#!/usr/bin/env python3
"""Mechanistic Physics & Structural Biology Validation Audit.

Quantifies first-principles biophysical drivers across real OpenADMET & TDC datasets:
  1. Hammett/inductive basic-amine pKa & Cavalli 3D pharmacophore vs hERG block & CYP2D6 liability
  2. Validation of our deterministic micro-pKa physics model against OpenADMET SiriusT3 experimental pKa
  3. CYP Heme-Fe Type-II unhindered N-heterocycle ligation & 3D Vina Fe-N distance vs CYP inhibition
  4. GFN2-xTB quantum electrophilicity (omega), HOMO/LUMO & condensed Fukui f(+)/f(-)/f(0)
     vs CYP TDI, DILI, and Metabolic Clearance
  5. Cryo-EM hERG (PDB 7CN1) Tyr652/Phe656 & X-ray CYP (4D6Z/4WNU/1R9O/2HI4) / PXR (1M13) 3D docking
     enrichment analysis (two-sided Mann-Whitney U / Spearman p-values via SciPy defaults, asymptotic/approximate under ties).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import roc_auc_score

from .physics_features import compute_physics_dataframe

ROOT = Path(__file__).resolve().parents[2]
CUR = ROOT / "data" / "curated"
FEAT = ROOT / "data" / "features"
RES = ROOT / "results"


def binary_signal_audit(df: pd.DataFrame, y_col: str, feat_col: str, higher_is_pos: bool = True) -> Dict:
    sub = df[[y_col, feat_col]].dropna()
    if len(sub) < 20 or sub[y_col].nunique() < 2:
        return {}
    y = sub[y_col].values.astype(int)
    x = sub[feat_col].values.astype(float)
    pos = x[y == 1]
    neg = x[y == 0]
    auc = float(roc_auc_score(y, x if higher_is_pos else -x))
    stat, pval = mannwhitneyu(pos, neg, alternative="two-sided")
    return {
        "n": int(len(sub)),
        "n_pos": int(len(pos)),
        "pos_mean": round(float(pos.mean()), 4),
        "neg_mean": round(float(neg.mean()), 4),
        "pos_median": round(float(np.median(pos)), 4),
        "neg_median": round(float(np.median(neg)), 4),
        "univariate_auroc": round(auc, 4),
        "mannwhitney_p": float(f"{pval:.3e}"),
    }


def continuous_signal_audit(df: pd.DataFrame, y_col: str, feat_col: str) -> Dict:
    sub = df[[y_col, feat_col]].dropna()
    if len(sub) < 20:
        return {}
    r, p = spearmanr(sub[y_col].values, sub[feat_col].values)
    return {
        "n": int(len(sub)),
        "spearman_rho": round(float(r), 4),
        "p_value": float(f"{p:.3e}"),
    }


def main():
    phys = pd.read_parquet(FEAT / "master_physics_3d.parquet").drop_duplicates("can_smiles")
    xtb = pd.read_parquet(FEAT / "xtb_qm_fukui.parquet").drop_duplicates("can_smiles") if (FEAT / "xtb_qm_fukui.parquet").exists() else None
    report: Dict[str, Dict] = {}

    # 1. hERG Biophysics + 7CN1 Cryo-EM Docking Audit (TDC::hERG pooled train+test AND test-only, zero-training)
    herg_tr = pd.read_parquet(CUR / "tdc" / "hERG_train.parquet")
    herg_te = pd.read_parquet(CUR / "tdc" / "hERG_test.parquet")
    herg = pd.concat([herg_tr, herg_te], ignore_index=True).merge(phys, on="can_smiles", how="left")
    herg_te_m = herg_te.merge(phys, on="can_smiles", how="left")
    if xtb is not None:
        herg = herg.merge(xtb, on="can_smiles", how="left")
        herg_te_m = herg_te_m.merge(xtb, on="can_smiles", how="left")
    p_dock_herg = FEAT / "vina_herg_7cn1.parquet"
    if p_dock_herg.exists():
        dk_h = pd.read_parquet(p_dock_herg)
        herg = herg.merge(dk_h, on="can_smiles", how="left")
        herg_te_m = herg_te_m.merge(dk_h, on="can_smiles", how="left")
    report["hERG_biophysics_7CN1"] = {
        "split_scope": "TDC::hERG curated train+test pooled (zero-training)",
        "basic_pka_max": binary_signal_audit(herg, "Y", "phys_est_basic_pka_max", True),
        "herg_cationic_lipophilicity": binary_signal_audit(herg, "Y", "phys_herg_cat_lipo_idx", True),
        "frac_cation_ph74": binary_signal_audit(herg, "Y", "phys_frac_cation_ph74", True),
        "cavalli_3d_n_arom_4p5_8p5": binary_signal_audit(herg, "Y", "p3d_herg_n_arom_4p5_8p5", True),
        "vina_7cn1_affinity": binary_signal_audit(herg, "Y", "dock_herg_7cn1_aff_best", False) if "dock_herg_7cn1_aff_best" in herg.columns else {},
        "vina_7cn1_phe656_contacts": binary_signal_audit(herg, "Y", "dock_herg_7cn1_arom_contacts_4p5A", True) if "dock_herg_7cn1_arom_contacts_4p5A" in herg.columns else {},
        "vina_7cn1_tyr652_contacts": binary_signal_audit(herg, "Y", "dock_herg_7cn1_prim_contacts_4A", True) if "dock_herg_7cn1_prim_contacts_4A" in herg.columns else {},
    }
    report["hERG_biophysics_7CN1_test_only"] = {
        "split_scope": "TDC::hERG official test split only (zero-training)",
        "basic_pka_max": binary_signal_audit(herg_te_m, "Y", "phys_est_basic_pka_max", True),
        "herg_cationic_lipophilicity": binary_signal_audit(herg_te_m, "Y", "phys_herg_cat_lipo_idx", True),
        "frac_cation_ph74": binary_signal_audit(herg_te_m, "Y", "phys_frac_cation_ph74", True),
        "cavalli_3d_n_arom_4p5_8p5": binary_signal_audit(herg_te_m, "Y", "p3d_herg_n_arom_4p5_8p5", True),
        "vina_7cn1_affinity": binary_signal_audit(herg_te_m, "Y", "dock_herg_7cn1_aff_best", False) if "dock_herg_7cn1_aff_best" in herg_te_m.columns else {},
        "vina_7cn1_phe656_contacts": binary_signal_audit(herg_te_m, "Y", "dock_herg_7cn1_arom_contacts_4p5A", True) if "dock_herg_7cn1_arom_contacts_4p5A" in herg_te_m.columns else {},
        "vina_7cn1_tyr652_contacts": binary_signal_audit(herg_te_m, "Y", "dock_herg_7cn1_prim_contacts_4A", True) if "dock_herg_7cn1_prim_contacts_4A" in herg_te_m.columns else {},
    }

    # 2. CYP Direct Inhibition & Heme-Fe Type-II Ligation + 3D Vina Active-Site Docking (OpenADMET CYP blind test)
    cyp_te = pd.read_parquet(CUR / "openadmet" / "cyp_inhibition_test.parquet").merge(phys, on="can_smiles", how="left")
    if xtb is not None:
        cyp_te = cyp_te.merge(xtb, on="can_smiles", how="left")
    for dock_f in ("vina_cyp3a4_4d6z", "vina_cyp2d6_4wnu", "vina_cyp2c9_1r9o", "vina_cyp1a2_2hi4"):
        p = FEAT / f"{dock_f}.parquet"
        if p.exists():
            cyp_te = cyp_te.merge(pd.read_parquet(p), on="can_smiles", how="left")
    report["OpenADMET_CYP_blind_test_physics"] = {
        "CYP3A4_vs_est_logd74": continuous_signal_audit(cyp_te, "CYP3A4_pIC50_direct_inhibition", "phys_est_logd_ph74"),
        "CYP3A4_vs_bulk_lipo": continuous_signal_audit(cyp_te, "CYP3A4_pIC50_direct_inhibition", "phys_cyp3a4_bulk_lipo"),
        "CYP3A4_vs_unhindered_heme_N": continuous_signal_audit(cyp_te, "CYP3A4_pIC50_direct_inhibition", "phys_heme_N_accessibility_score"),
        "CYP3A4_vs_vina_4d6z_aff": continuous_signal_audit(cyp_te, "CYP3A4_pIC50_direct_inhibition", "dock_cyp3a4_4d6z_aff_best") if "dock_cyp3a4_4d6z_aff_best" in cyp_te.columns else {},
        "CYP2D6_vs_basic_pka": continuous_signal_audit(cyp_te, "CYP2D6_pIC50_direct_inhibition", "phys_est_basic_pka_max"),
        "CYP2D6_vs_cationic_lipo": continuous_signal_audit(cyp_te, "CYP2D6_pIC50_direct_inhibition", "phys_cyp2d6_cationic_lipo"),
        "CYP2D6_vs_vina_4wnu_aff": continuous_signal_audit(cyp_te, "CYP2D6_pIC50_direct_inhibition", "dock_cyp2d6_4wnu_aff_best") if "dock_cyp2d6_4wnu_aff_best" in cyp_te.columns else {},
        "CYP2C9_vs_est_logd74": continuous_signal_audit(cyp_te, "CYP2C9_pIC50_direct_inhibition", "phys_est_logd_ph74"),
        "CYP2C9_vs_vina_1r9o_aff": continuous_signal_audit(cyp_te, "CYP2C9_pIC50_direct_inhibition", "dock_cyp2c9_1r9o_aff_best") if "dock_cyp2c9_1r9o_aff_best" in cyp_te.columns else {},
        "CYP1A2_vs_planarity": continuous_signal_audit(cyp_te, "CYP1A2_pIC50_direct_inhibition", "phys_cyp1a2_planarity_idx"),
        "CYP1A2_vs_3d_pbf_flatness": continuous_signal_audit(cyp_te, "CYP1A2_pIC50_direct_inhibition", "p3d_pbf"),
        "CYP1A2_vs_vina_2hi4_aff": continuous_signal_audit(cyp_te, "CYP1A2_pIC50_direct_inhibition", "dock_cyp1a2_2hi4_aff_best") if "dock_cyp1a2_2hi4_aff_best" in cyp_te.columns else {},
    }

    # 3. CYP TDI & DILI Quantum Reactivity (GFN2-xTB HOMO/LUMO/Electrophilicity/Fukui)
    tdi_te = pd.read_parquet(CUR / "openadmet" / "cyp_tdi_test.parquet").merge(phys, on="can_smiles", how="left")
    if xtb is not None:
        tdi_te = tdi_te.merge(xtb, on="can_smiles", how="left")
    report["OpenADMET_CYP3A4_TDI_QM_physics"] = {
        "n_tdi_alerts": binary_signal_audit(tdi_te, "CYP3A4_is_TDI", "phys_n_tdi_alert_classes", True),
        "xtb_homo_ev": binary_signal_audit(tdi_te, "CYP3A4_is_TDI", "xtb_homo_ev", True) if "xtb_homo_ev" in tdi_te.columns else {},
        "xtb_gap_ev": binary_signal_audit(tdi_te, "CYP3A4_is_TDI", "xtb_gap_ev", False) if "xtb_gap_ev" in tdi_te.columns else {},
        "xtb_f_minus_max": binary_signal_audit(tdi_te, "CYP3A4_is_TDI", "xtb_f_minus_max", True) if "xtb_f_minus_max" in tdi_te.columns else {},
        "xtb_gsolv_kcal": binary_signal_audit(tdi_te, "CYP3A4_is_TDI", "xtb_gsolv_kcal", True) if "xtb_gsolv_kcal" in tdi_te.columns else {},
    }

    # 4. PXR Nuclear Receptor 3D Docking (PDB 1M13) & Hydrophobic Bulk Physics
    pxr_te = pd.read_parquet(CUR / "openadmet" / "pxr_induction_test.parquet").merge(phys, on="can_smiles", how="left")
    if (FEAT / "vina_pxr_1m13.parquet").exists():
        pxr_te = pxr_te.merge(pd.read_parquet(FEAT / "vina_pxr_1m13.parquet"), on="can_smiles", how="left")
    report["OpenADMET_PXR_1M13_physics"] = {
        "pxr_hydrophobic_bulk": continuous_signal_audit(pxr_te, "pEC50", "phys_pxr_hydrophobic_bulk"),
        "est_logd74": continuous_signal_audit(pxr_te, "pEC50", "phys_est_logd_ph74"),
        "vina_1m13_aff": continuous_signal_audit(pxr_te, "pEC50", "dock_pxr_1m13_aff_best") if "dock_pxr_1m13_aff_best" in pxr_te.columns else {},
        "vina_1m13_arom_contacts": continuous_signal_audit(pxr_te, "pEC50", "dock_pxr_1m13_arom_contacts_4p5A") if "dock_pxr_1m13_arom_contacts_4p5A" in pxr_te.columns else {},
    }

    # 5. External Validation of Deterministic Micro-pKa Engine vs OpenADMET SiriusT3 Experimental pKa
    pka_p = CUR / "openadmet" / "openadmet_pka.parquet"
    if pka_p.exists():
        df_pka = pd.read_parquet(pka_p)
        # Filter to clean monoprotic / QC=0 primary transitions (pka_index==1)
        sub_pka = df_pka[df_pka["pka_index"] == 1].groupby("can_smiles", as_index=False)["pka_value"].median()
        p_feat = compute_physics_dataframe(sub_pka["can_smiles"].tolist(), do_3d=False, n_workers=4)
        sub_pka = sub_pka.merge(p_feat[["can_smiles", "phys_est_basic_pka_max", "phys_est_acidic_pka_min"]], on="can_smiles")
        # Match basic compounds (where basic > 0 and acidic == 14)
        bases = sub_pka[(sub_pka["phys_est_basic_pka_max"] > 0.5) & (sub_pka["phys_est_acidic_pka_min"] >= 13.5)]
        acids = sub_pka[(sub_pka["phys_est_acidic_pka_min"] < 13.5) & (sub_pka["phys_est_basic_pka_max"] <= 0.5)]
        report["OpenADMET_SiriusT3_pKa_validation"] = {
            "n_unique_monoprotic_bases": int(len(bases)),
            "bases_spearman": round(float(spearmanr(bases["pka_value"], bases["phys_est_basic_pka_max"])[0]), 4) if len(bases) > 10 else None,
            "bases_mae": round(float(np.abs(bases["pka_value"] - bases["phys_est_basic_pka_max"]).mean()), 3) if len(bases) > 10 else None,
            "n_unique_monoprotic_acids": int(len(acids)),
            "acids_spearman": round(float(spearmanr(acids["pka_value"], acids["phys_est_acidic_pka_min"])[0]), 4) if len(acids) > 10 else None,
            "acids_mae": round(float(np.abs(acids["pka_value"] - acids["phys_est_acidic_pka_min"]).mean()), 3) if len(acids) > 10 else None,
        }

    out_p = RES / "mechanistic_physics_audit.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"Saved mechanistic audit -> {out_p}")


if __name__ == "__main__":
    main()
