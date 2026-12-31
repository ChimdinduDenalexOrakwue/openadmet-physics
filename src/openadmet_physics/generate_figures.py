#!/usr/bin/env python3
"""Generate publication-grade summary figures for OpenADMET-PhysNet:
  1. results/fig1_tdc_leaderboard_comparison.png — Official TDC ADMET Scaffold Splits
     (10 official endpoints): Morgan_LGBM vs MapLight_GBDT vs Published MapLight+GNN
     vs OpenADMET-PhysNet Full (with 5,000-bootstrap 95% error bars).
  2. results/fig2_openadmet_blind_challenges.png — Official OpenADMET Retrospective (TEST-UNBLINDED)
     Challenges (CYP Inhibition 4-isoform MA-ST-RAE/Spearman/R2, CYP TDI MA-MCC/AUROC,
     PXR Induction MAE/Spearman, ExpansionRx ADME).
  3. results/fig3_mechanistic_physics_docking.png — First-principles biophysical signals
     (hERG basic pKa & 7CN1 cryo-EM Tyr652/Phe656 docking, CYP heme-Fe & Vina isoform
     affinities, GFN2-xTB quantum electrophilicity/Fukui).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"


def plot_tdc_comparison(summary: dict):
    tdc_order = [
        ("tdc__CYP2C9_Veith", "CYP2C9\n(AUPRC)"),
        ("tdc__CYP2D6_Veith", "CYP2D6\n(AUPRC)"),
        ("tdc__CYP3A4_Veith", "CYP3A4\n(AUPRC)"),
        ("tdc__CYP2C9_Substrate_CarbonMangels", "CYP2C9 Sub\n(AUPRC)"),
        ("tdc__CYP2D6_Substrate_CarbonMangels", "CYP2D6 Sub\n(AUPRC)"),
        ("tdc__CYP3A4_Substrate_CarbonMangels", "CYP3A4 Sub\n(AUROC)"),
        ("tdc__hERG", "hERG\n(AUROC)"),
        ("tdc__DILI", "DILI\n(AUROC)"),
        ("tdc__Clearance_Hepatocyte_AZ", "CL Hepa\n(Spearman)"),
        ("tdc__Clearance_Microsome_AZ", "CL Micro\n(Spearman)"),
    ]
    labels, morg_v, map_v, pub_v, phys_v, err_lo, err_hi = [], [], [], [], [], [], []
    for tag, lbl in tdc_order:
        if tag not in summary["benchmarks"]:
            continue
        b = summary["benchmarks"][tag]
        td = b["targets"]["Y"]
        labels.append(lbl)
        morg_v.append(td["models"]["Morgan_LGBM"]["test"])
        map_v.append(td["models"]["MapLight_GBDT"]["test"])
        pub_v.append(b["published_baselines"].get("MapLight+GNN", np.nan))
        full = td["models"]["OpenADMET_PhysNet_Full"]
        phys_v.append(full["test"])
        err_lo.append(max(0.0, full["test"] - full["ci_95"][0]))
        err_hi.append(max(0.0, full["ci_95"][1] - full["test"]))

    x = np.arange(len(labels))
    w = 0.20
    fig, ax = plt.subplots(figsize=(14, 5.8), dpi=180)
    ax.bar(x - 1.5 * w, morg_v, w, label="Morgan ECFP4 + LGBM", color="#94a3b8")
    ax.bar(x - 0.5 * w, map_v, w, label="MapLight Multi-FP GBDT (Local)", color="#60a5fa")
    ax.bar(x + 0.5 * w, pub_v, w, label="Published TDC MapLight+GNN", color="#f59e0b", alpha=0.9)
    ax.bar(
        x + 1.5 * w, phys_v, w,
        yerr=[err_lo, err_hi], capsize=3,
        label="OpenADMET-PhysNet Full (95% Boot CI)", color="#0f766e", edgecolor="#042f2e", linewidth=0.7,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Official TDC Test Metric (Higher = Better)", fontsize=11, fontweight="bold")
    ax.set_title("Official TDC ADMET Strict Scaffold Splits: OpenADMET-PhysNet vs. Baselines (5,000-Bootstrap 95% CIs)", fontsize=12.5, fontweight="bold", pad=28)
    ax.set_ylim(0.24, 1.04)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.08), frameon=True, fontsize=9.2, ncol=4)
    plt.tight_layout()
    out_p = RES / "fig1_tdc_leaderboard_comparison.png"
    fig.savefig(out_p, dpi=180)
    plt.close(fig)
    print(f"Saved {out_p}")


def plot_openadmet_blind(summary: dict):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=180)

    # Panel A: OpenADMET CYP Inhibition 4-isoform Spearman & ST-RAE
    ax = axes[0]
    b = summary["benchmarks"].get("openadmet__cyp_inhibition", {})
    if b:
        isos = [
            ("CYP1A2_pIC50_direct_inhibition", "CYP1A2"),
            ("CYP2C9_pIC50_direct_inhibition", "CYP2C9"),
            ("CYP2D6_pIC50_direct_inhibition", "CYP2D6"),
            ("CYP3A4_pIC50_direct_inhibition", "CYP3A4"),
        ]
        xl = [lbl for _, lbl in isos]
        x = np.arange(len(xl))
        m_mae = [b["targets"][k]["models"]["Morgan_LGBM"]["test_mae"] for k, _ in isos]
        ml_mae = [b["targets"][k]["models"]["MapLight_GBDT"]["test_mae"] for k, _ in isos]
        ph_mae = [b["targets"][k]["models"]["OpenADMET_PhysNet_Full"]["test_mae"] for k, _ in isos]
        ax.bar(x - 0.25, m_mae, 0.24, label="Morgan LGBM", color="#94a3b8")
        ax.bar(x, ml_mae, 0.24, label="MapLight GBDT", color="#60a5fa")
        ax.bar(x + 0.25, ph_mae, 0.24, label="PhysNet Full", color="#0f766e")
        ax.set_xticks(x); ax.set_xticklabels(xl)
        ax.set_ylabel("Blind Test MAE (pIC50, Lower = Better)")
        st = b.get("macro_summary", {}).get("OpenADMET_PhysNet_Full", {}).get("macro_st_rae", 0)
        sp = b.get("macro_summary", {}).get("OpenADMET_PhysNet_Full", {}).get("macro_spearman", 0)
        ax.set_title(f"OpenADMET CYP 4-Isoform Blind Test\n(MA-ST-RAE={st:.3f}, Macro ρ={sp:.3f})", fontsize=10.5, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: OpenADMET CYP TDI (AUROC & MCC)
    ax = axes[1]
    b2 = summary["benchmarks"].get("openadmet__cyp_tdi", {})
    if b2:
        tcols = [("CYP2D6_is_TDI", "CYP2D6 TDI"), ("CYP3A4_is_TDI", "CYP3A4 TDI")]
        xl = [lbl for _, lbl in tcols]
        x = np.arange(len(xl))
        m_auc = [b2["targets"][k]["models"]["Morgan_LGBM"]["test_auroc"] for k, _ in tcols]
        ml_auc = [b2["targets"][k]["models"]["MapLight_GBDT"]["test_auroc"] for k, _ in tcols]
        ph_auc = [b2["targets"][k]["models"]["OpenADMET_PhysNet_Full"]["test_auroc"] for k, _ in tcols]
        ax.bar(x - 0.25, m_auc, 0.24, label="Morgan LGBM", color="#94a3b8")
        ax.bar(x, ml_auc, 0.24, label="MapLight GBDT", color="#60a5fa")
        ax.bar(x + 0.25, ph_auc, 0.24, label="PhysNet Full", color="#0f766e")
        ax.set_xticks(x); ax.set_xticklabels(xl)
        ax.set_ylim(0.5, 1.0)
        ax.set_ylabel("Blind Test AUROC (Higher = Better)")
        mcc = b2.get("macro_summary", {}).get("OpenADMET_PhysNet_Full", {}).get("macro_mcc", 0)
        ax.set_title(f"OpenADMET CYP TDI Blind Test\n(MA-MCC={mcc:.3f})", fontsize=10.5, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: OpenADMET PXR Induction Blind Test (MAE across ablation ladder)
    ax = axes[2]
    b3 = summary["benchmarks"].get("openadmet__pxr_induction", {})
    if b3:
        td = b3["targets"]["pEC50"]["models"]
        order = [k for k in ["Morgan_LGBM", "MapLight_GBDT", "FM_Pure_MLP", "CheMeleon_DMPNN_Pure", "Physics_MapLight_GBDT", "OpenADMET_PhysNet_Full"] if k in td]
        vals = [td[k]["test"] for k in order]
        short = [k.replace("OpenADMET_PhysNet_Full", "PhysNet\nFull").replace("CheMeleon_DMPNN_Pure", "CheMeleon\nD-MPNN").replace("Physics_MapLight_GBDT", "Physics+\nMapLight").replace("MapLight_GBDT", "MapLight\nGBDT").replace("Morgan_LGBM", "Morgan\nLGBM").replace("FM_Pure_MLP", "FM Pure\nMLP") for k in order]
        colors = ["#94a3b8", "#60a5fa", "#a78bfa", "#f59e0b", "#14b8a6", "#0f766e"][:len(order)]
        ax.bar(np.arange(len(order)), vals, color=colors)
        ax.set_xticks(np.arange(len(order))); ax.set_xticklabels(short, fontsize=8)
        ax.set_ylabel("Blind Test MAE (pEC50, Lower = Better)")
        sp = td["OpenADMET_PhysNet_Full"]["test_spearman"]
        ax.set_title(f"OpenADMET PXR Induction Blind Test\n(MAE={td['OpenADMET_PhysNet_Full']['test']:.3f}, ρ={sp:.3f})", fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    out_p = RES / "fig2_openadmet_blind_challenges.png"
    fig.savefig(out_p, dpi=180)
    plt.close(fig)
    print(f"Saved {out_p}")


def plot_mechanistic_physics():
    audit_p = RES / "mechanistic_physics_audit.json"
    if not audit_p.exists():
        return
    aud = json.loads(audit_p.read_text())

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=180)

    # Panel A: Zero-training hERG 7CN1 Cryo-EM & Basic Amine Biophysics (Univariate AUROC)
    ax = axes[0]
    h = aud["hERG_biophysics_7CN1"]
    items = [
        ("Vina 7CN1\nCryo-EM Aff.", h["vina_7cn1_affinity"]["univariate_auroc"], "#0f766e"),
        ("Cationic\nLipophilicity", h["herg_cationic_lipophilicity"]["univariate_auroc"], "#14b8a6"),
        ("3D Cavalli\nPharmacophore", h["cavalli_3d_n_arom_4p5_8p5"]["univariate_auroc"], "#0284c7"),
        ("f(Cation)\npH 7.4", h["frac_cation_ph74"]["univariate_auroc"], "#6366f1"),
        ("Basic pKa\n(max)", h["basic_pka_max"]["univariate_auroc"], "#8b5cf6"),
        ("7CN1 Tyr652\nContacts", h["vina_7cn1_tyr652_contacts"]["univariate_auroc"], "#f59e0b"),
    ]
    y = np.arange(len(items))
    ax.barh(y, [v for _, v, _ in items], color=[c for _, _, c in items], edgecolor="#1e293b", linewidth=0.5)
    ax.axvline(0.5, color="#64748b", linestyle="--", linewidth=1.0)
    ax.set_yticks(y); ax.set_yticklabels([k for k, _, _ in items], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0.45, 0.72)
    n_lo = h["vina_7cn1_affinity"]["n"]
    n_hi = h["basic_pka_max"]["n"]
    ax.set_xlabel(f"Zero-Training Univariate AUROC (Pooled n={n_lo}–{n_hi})")
    ax.set_title("TDC hERG Cardiotoxicity (Train+Test Pooled):\nZero-Training 7CN1 Cryo-EM & pKa Signal", fontsize=10.2, fontweight="bold")
    for idx, (_, v, _) in enumerate(items):
        ax.text(v + 0.005, idx, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel B: OpenADMET CYP 4-Isoform Blind Test Zero-Training Physics (|Spearman rho|)
    ax = axes[1]
    c = aud["OpenADMET_CYP_blind_test_physics"]
    c_items = [
        ("CYP1A2 vs Planarity", abs(c["CYP1A2_vs_planarity"]["spearman_rho"]), "#0f766e"),
        ("CYP3A4 vs Bulk×Lipo", abs(c["CYP3A4_vs_bulk_lipo"]["spearman_rho"]), "#14b8a6"),
        ("CYP2C9 vs LogD7.4", abs(c["CYP2C9_vs_est_logd74"]["spearman_rho"]), "#0284c7"),
        ("CYP2C9 vs Vina 1R9O", abs(c["CYP2C9_vs_vina_1r9o_aff"]["spearman_rho"]), "#2563eb"),
        ("CYP3A4 vs Vina 4D6Z", abs(c["CYP3A4_vs_vina_4d6z_aff"]["spearman_rho"]), "#4f46e5"),
        ("CYP2D6 vs Cat×Lipo", abs(c["CYP2D6_vs_cationic_lipo"]["spearman_rho"]), "#7c3aed"),
        ("CYP3A4 vs Heme-N", abs(c["CYP3A4_vs_unhindered_heme_N"]["spearman_rho"]), "#d97706"),
        ("CYP1A2 vs Vina 2HI4", abs(c["CYP1A2_vs_vina_2hi4_aff"]["spearman_rho"]), "#ea580c"),
    ]
    y = np.arange(len(c_items))
    ax.barh(y, [v for _, v, _ in c_items], color=[col for _, _, col in c_items], edgecolor="#1e293b", linewidth=0.5)
    ax.set_yticks(y); ax.set_yticklabels([k for k, _, _ in c_items], fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 0.68)
    ax.set_xlabel("Zero-Training |Spearman ρ| (Blind Test n=748–750)")
    ax.set_title("OpenADMET CYP 4-Isoform Blind Test:\nIsoform-Specific Physics & Active-Site Docking", fontsize=10.5, fontweight="bold")
    for idx, (_, v, _) in enumerate(c_items):
        ax.text(v + 0.01, idx, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    # Panel C: OpenADMET PXR 1M13 Blind Test Zero-Training Physics (|Spearman rho|)
    ax = axes[2]
    p = aud["OpenADMET_PXR_1M13_physics"]
    p_items = [
        ("Hydrophobic\nBulk Index", abs(p["pxr_hydrophobic_bulk"]["spearman_rho"]), "#0f766e"),
        ("Est. LogD\n(pH 7.4)", abs(p["est_logd74"]["spearman_rho"]), "#14b8a6"),
        ("Vina 1M13\nLBD Affinity", abs(p["vina_1m13_aff"]["spearman_rho"]), "#0284c7"),
        ("1M13 Arom.\nContacts", abs(p["vina_1m13_arom_contacts"]["spearman_rho"]), "#f59e0b"),
    ]
    y = np.arange(len(p_items))
    ax.barh(y, [v for _, v, _ in p_items], color=[col for _, _, col in p_items], edgecolor="#1e293b", linewidth=0.5, height=0.55)
    ax.set_yticks(y); ax.set_yticklabels([k for k, _, _ in p_items], fontsize=9.2)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 0.72)
    ax.set_xlabel("Zero-Training |Spearman ρ| (Blind Test n=513)")
    ax.set_title("OpenADMET PXR Induction Blind Test:\nZero-Training 1M13 LBD Biophysics", fontsize=10.5, fontweight="bold")
    for idx, (_, v, _) in enumerate(p_items):
        ax.text(v + 0.012, idx, f"{v:.3f}", va="center", fontsize=8.8, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()
    out_p = RES / "fig3_mechanistic_physics_docking.png"
    fig.savefig(out_p, dpi=180)
    plt.close(fig)
    print(f"Saved {out_p}")


def main():
    sum_p = RES / "benchmark_summary.json"
    if not sum_p.exists():
        print("benchmark_summary.json not found yet.")
        return
    summary = json.loads(sum_p.read_text())
    plot_tdc_comparison(summary)
    plot_openadmet_blind(summary)
    plot_mechanistic_physics()


if __name__ == "__main__":
    main()
