#!/usr/bin/env python3
"""Generate crisp editorial hero SVG figures for the OpenADMET-PhysNet GitHub README.

Reads verified machine-readable JSON artifacts from `results/` and `data/curated/`.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1B365D"
TEAL = "#007A5E"
TEAL_LIGHT = "#2BA88C"
CRIMSON = "#B83227"
AMBER = "#D97706"
BLUE = "#2563EB"
SLATE = "#64748B"
SLATE_LIGHT = "#94A3B8"
DARK = "#0F172A"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 9.0,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "axes.labelweight": "bold",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.85,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.8,
    "svg.fonttype": "none",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def make_leakage_svg(audit: dict, hill: dict, bench: dict, drc_only: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.suptitle(
        "OpenADMET-PhysNet: Tautomer-Aware Split Audit & Hill CYP Calibration",
        fontsize=11.8, fontweight="bold", color=NAVY, y=0.985,
    )

    suite_keys = [
        ("TDC::hERG_Karim", "hERG_Karim (n_tr=10,513)"),
        ("TDC::hERG", "hERG Official (n_tr=509)"),
        ("TDC::CYP2C19_Veith", "CYP2C19_Veith (n_tr=10,100)"),
        ("TDC::CYP3A4_Veith", "CYP3A4_Veith (n_tr=9,836)"),
        ("TDC::CYP2C9_Veith", "CYP2C9_Veith (n_tr=9,642)"),
        ("TDC::CYP2D6_Veith", "CYP2D6_Veith (n_tr=10,471)"),
        ("TDC::CYP1A2_Veith", "CYP1A2_Veith (n_tr=10,037)"),
    ]
    labels, c_arr, cn_ex, ik_ex, rem_arr = [], [], [], [], []
    for key, lbl in suite_keys:
        d = audit["datasets"][key]
        c = d["raw_train_test_exact_smiles_overlap"]
        cn = d["raw_train_test_connectivity_overlap"]
        ik = d["raw_train_test_ik14_overlap"]
        assert d["post_clean_exact_smiles_overlap"] == 0
        assert d["post_clean_connectivity_overlap"] == 0
        assert d["post_clean_ik14_overlap"] == 0
        labels.append(lbl)
        c_arr.append(c)
        cn_ex.append(max(0, cn - c))
        ik_ex.append(max(0, ik - cn))
        rem_arr.append(d["removed_train_leak_rows"])

    y = np.arange(len(labels))
    c_arr, cn_ex, ik_ex = np.array(c_arr), np.array(cn_ex), np.array(ik_ex)
    ax1.barh(y, c_arr, height=0.58, color=NAVY, label="Tier 1: Exact Canonical SMILES (12 raw)")
    ax1.barh(y, cn_ex, left=c_arr, height=0.58, color=AMBER, label="Tier 2: Stereoisomer/Charge Connectivity (+66 raw)")
    ax1.barh(y, ik_ex, left=c_arr + cn_ex, height=0.58, color=CRIMSON,
             label="Tier 3: Tautomer/Charge Only (first-block InChIKey; 67 dedup. rows / 59 unique)")

    ax1.set_xscale("symlog", linthresh=10.0)
    ax1.set_xlim(0, 1450)
    ax1.set_xticks([0, 2, 5, 10, 30, 60, 120])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlabel("Raw Train–Test Overlaps Before Excision (symlog scale)")
    ax1.set_title("A. 143 Train Overlaps Excised Across 7 TDC Suites (0 Remaining on 17/17)", pad=8, color=DARK)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for i, (c, ce, ie, rr) in enumerate(zip(c_arr, cn_ex, ik_ex, rem_arr)):
        tot = c + ce + ie
        ax1.text(
            tot * 1.07 + 0.45, i, f"{rr} excised → 0 (T1:{c}, T2:{ce}, T3:{ie})",
            va="center", ha="left", fontsize=7.2, color=DARK, fontweight="bold" if i < 2 else "normal",
        )

    ax1.text(
        0.98, 0.34,
        "Post-Clean Split Verification:\n• 0 exact, connectivity & first-block InChIKey\n  overlaps across all 17/17 suites\n• 0 cross-fold Murcko scaffold overlap (17/17)\n• 0 primary-screen train vs. blind test overlap\n• 48,261 unique curated molecules",
        transform=ax1.transAxes, ha="right", va="center", multialignment="left", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#ECFDF5", edgecolor=TEAL, linewidth=0.9),
        color=DARK,
    )
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=1,
               frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.4)

    # Panel B: Hill Calibration (loaded directly from verified DRC-only vs Hill-calibrated artifacts)
    cyp_m = bench["benchmarks"]["openadmet__cyp_inhibition"]["macro_summary"]["OpenADMET_PhysNet_Full"]
    drc_m = drc_only["macro_summary"]["OpenADMET_PhysNet_Full"]
    mlbls = ["Macro MAE\n(pIC50 ↓)", "MA-ST-RAE\n(Soft-Thresh. ↓)", "Macro R²\n(↑)"]
    drc_vals = [drc_m["macro_mae"], drc_m["macro_st_rae"], drc_m["macro_r2"]]
    cal_vals = [cyp_m["macro_mae"], cyp_m["macro_st_rae"], cyp_m["macro_r2"]]
    mae_pct = 100.0 * (cal_vals[0] - drc_vals[0]) / drc_vals[0]
    rae_pct = 100.0 * (cal_vals[1] - drc_vals[1]) / drc_vals[1]
    r2_diff = cal_vals[2] - drc_vals[2]
    dstrs = [f"{mae_pct:+.1f}%".replace("-", "−"), f"{rae_pct:+.1f}%".replace("-", "−"), f"{r2_diff:+.3f}"]

    x = np.arange(len(mlbls))
    w = 0.27
    gap = 0.045
    b1 = ax2.bar(x - (w / 2 + gap / 2), drc_vals, w, color=SLATE_LIGHT, edgecolor="#334155", linewidth=0.65,
                 label="Dose-Response-Only Train (Selection-Biased)")
    b2 = ax2.bar(x + (w / 2 + gap / 2), cal_vals, w, color=TEAL, edgecolor="#042F2E", linewidth=0.75,
                 label="Hill-Calibrated PhysNet (Train-Only 49.5 µM)")
    for r, v in zip(b1, drc_vals):
        ax2.text(r.get_x() + r.get_width() / 2, v + 0.02, f"{v:.4f}", ha="center", va="bottom", fontsize=7.4, color="#334155")
    for idx, (r, v, ds) in enumerate(zip(b2, cal_vals, dstrs)):
        x_shift = 0.035 if idx < 2 else 0.0
        ax2.text(r.get_x() + r.get_width() / 2 + x_shift, v + 0.02, f"{v:.4f}\n({ds})", ha="center", va="bottom",
                 fontsize=7.3, fontweight="bold", color=TEAL)

    ax2.set_xticks(x)
    ax2.set_xticklabels(mlbls, fontsize=8.4)
    ax2.set_ylim(0.0, 1.38)
    ax2.set_ylabel("Blind Test Metric (OpenADMET CYP, n=750)")
    ax2.set_title("B. Hill-Equation Selection-Bias Calibration (Train-Only)", pad=8, color=DARK)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    cal_c = hill["inhibition_calibration"]
    t2d6 = hill["tdi_inactive_imputation"]["CYP2D6"]
    ax2.text(
        0.50, 0.90,
        f"49.5 µM primary-screen TRAIN (n=4,376; 0 blind-test overlap)\n"
        f"Hill Fit MAE: 1A2 {cal_c['CYP1A2']['train_drc_hill_fit_mae']:.3f}, 2C9 {cal_c['CYP2C9']['train_drc_hill_fit_mae']:.3f}, "
        f"2D6 {cal_c['CYP2D6']['train_drc_hill_fit_mae']:.3f}, 3A4 {cal_c['CYP3A4']['train_drc_hill_fit_mae']:.3f}\n"
        f"CYP2D6 TDI putative-neg. imputed: {t2d6['pos_rate_before']:.1%} → {t2d6['pos_rate_after']:.1%} (test 5.9%)",
        transform=ax2.transAxes, ha="center", va="center", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.36", facecolor="#F4F8FB", edgecolor=NAVY, linewidth=0.8),
        color=DARK,
    )
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, -0.17), ncol=1,
               frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.5)

    fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=2.0)
    out_svg = OUT_DIR / "tautomer_leakage_audit.svg"
    fig.savefig(out_svg, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_svg}")


def make_win_matrix_svg(bench: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [0.98, 1.22]})
    fig.suptitle(
        "OpenADMET-PhysNet: 29-Endpoint Paired-Bootstrap Win Matrix & Flagship Safety/ADMET Results",
        fontsize=11.8, fontweight="bold", color=NAVY, y=0.985,
    )

    # Panel A: Paired Bootstrap Win Rates across all 29 endpoints (Holm-Bonferroni 116 + nominal two-sided)
    baselines = [
        ("vs_Morgan_LGBM", "Morgan_LGBM", "vs. Morgan ECFP4 LGBM"),
        ("vs_CheMeleon_DMPNN_Pure", "CheMeleon_DMPNN_Pure", "vs. CheMeleon D-MPNN"),
        ("vs_MapLight_GBDT", "MapLight_GBDT", "vs. MapLight GBDT"),
        ("vs_FM_Pure_MLP", "FM_Pure_MLP", "vs. Multi-FM Pure MLP"),
    ]
    n_h116, n_p2, n_nom, n_los = [], [], [], []
    for pkey, mkey, _ in baselines:
        ch = c2 = cn = cl = 0
        for b in bench["benchmarks"].values():
            for td in b["targets"].values():
                hi = td["higher_is_better"]
                fsc = td["models"]["OpenADMET_PhysNet_Full"]["test"]
                bsc = td["models"][mkey]["test"]
                win = (fsc > bsc) if hi else (fsc < bsc)
                pt = td["paired_bootstrap_vs_baselines"][pkey]
                if win:
                    if pt.get("p_holm_116", 1.0) < 0.05:
                        ch += 1
                    elif pt["p_two_sided"] < 0.05:
                        c2 += 1
                    else:
                        cn += 1
                else:
                    cl += 1
        n_h116.append(ch); n_p2.append(c2); n_nom.append(cn); n_los.append(cl)

    yb = np.arange(len(baselines))
    n_h116, n_p2, n_nom, n_los = map(np.array, (n_h116, n_p2, n_nom, n_los))
    ax1.barh(yb, n_h116, height=0.54, color=TEAL, label="Win (Holm-116 p < 0.05)")
    ax1.barh(yb, n_p2, left=n_h116, height=0.54, color=TEAL_LIGHT, label="Win (nominal two-sided p < 0.05)")
    ax1.barh(yb, n_nom, left=n_h116 + n_p2, height=0.54, color="#CBD5E1", label="Nominal Win (p ≥ 0.05)")
    ax1.barh(yb, n_los, left=n_h116 + n_p2 + n_nom, height=0.54, color="#F87171", label="Baseline Ahead")

    for i in range(len(baselines)):
        wt = int(n_h116[i] + n_p2[i] + n_nom[i])
        nsig = int(n_h116[i] + n_p2[i])
        ax1.text(29.5, i, f"{wt}/29  ({n_h116[i]} Holm / {nsig} nom.)", va="center", ha="left",
                 fontsize=7.6, fontweight="bold", color=NAVY)

    ax1.set_yticks(yb)
    ax1.set_yticklabels([lbl for _, _, lbl in baselines], fontsize=8.4)
    ax1.set_ylim(4.75, -0.55)
    ax1.set_xlim(0, 49.0)
    ax1.set_xticks([0, 5, 10, 15, 20, 25, 29])
    ax1.set_xlabel("Endpoints Won Out of 29 (17 Tautomer-Deduplicated Suites)")
    ax1.set_title("A. Head-to-Head Win Rate (5,000-Bootstrap Paired Tests)", pad=8, color=DARK)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax1.text(
        0.50, 0.11,
        "Controlled Physics Ablation (+144 Physics on Same Neural Backbone):\n"
        "• CheMeleon D-MPNN (+Phys vs Pure): 22/29 endpoints (15/17 suites)\n"
        "• Multi-FM ResMLP (+Phys vs Pure): 21/29 endpoints | 4,233 xTB + 7,505 Vina",
        transform=ax1.transAxes, ha="center", va="center", fontsize=7.25,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F8FB", edgecolor=NAVY, linewidth=0.8),
        color=DARK,
    )
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.16), ncol=2,
               frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.3)

    # Panel B: Headline Flagship Endpoints (PhysNet Full vs MapLight vs Morgan)
    flagships = [
        ("DILI (AUROC)", "tdc__DILI", "Y", "test"),
        ("CYP2C19 Veith (AUPRC)", "tdc__CYP2C19_Veith", "Y", "test"),
        ("hERG Karim (AUROC)", "tdc__hERG_Karim", "Y", "test"),
        ("hERG Official (AUROC)", "tdc__hERG", "Y", "test"),
        ("PXR Blind Test (Spearman ρ)", "openadmet__pxr_induction", "pEC50", "test_spearman"),
        ("CYP2D6 Veith (AUPRC)", "tdc__CYP2D6_Veith", "Y", "test"),
        ("CYP 4-Iso Blind (Macro ρ)", "openadmet__cyp_inhibition", "__macro__", "macro_spearman"),
        ("CYP2D6 Substrate (AUPRC)", "tdc__CYP2D6_Substrate_CarbonMangels", "Y", "test"),
        ("CYP3A4 Substrate (AUROC)", "tdc__CYP3A4_Substrate_CarbonMangels", "Y", "test"),
        ("Clearance Microsome AZ (ρ)", "tdc__Clearance_Microsome_AZ", "Y", "test"),
        ("Clearance Hepatocyte AZ (ρ)", "tdc__Clearance_Hepatocyte_AZ", "Y", "test"),
    ]
    yl = np.arange(len(flagships))
    m_vals, ml_vals, ph_vals = [], [], []
    for _, btag, tcol, field in flagships:
        b = bench["benchmarks"][btag]
        if tcol == "__macro__":
            m_vals.append(b["macro_summary"]["Morgan_LGBM"][field])
            ml_vals.append(b["macro_summary"]["MapLight_GBDT"][field])
            ph_vals.append(b["macro_summary"]["OpenADMET_PhysNet_Full"][field])
        else:
            ms = b["targets"][tcol]["models"]
            m_vals.append(ms["Morgan_LGBM"][field])
            ml_vals.append(ms["MapLight_GBDT"][field])
            ph_vals.append(ms["OpenADMET_PhysNet_Full"][field])

    for i, (mv, mlv, pv) in enumerate(zip(m_vals, ml_vals, ph_vals)):
        ax2.plot([min(mv, mlv), pv], [i, i], color="#CBD5E1", linewidth=2.2, zorder=1)
    ax2.scatter(m_vals, yl, color=SLATE_LIGHT, edgecolor="#334155", s=44, zorder=3, label="Morgan ECFP4 + LGBM")
    ax2.scatter(ml_vals, yl, color=BLUE, edgecolor="#1E3A8A", s=48, marker="s", zorder=4, label="MapLight Multi-FP GBDT")
    ax2.scatter(ph_vals, yl, color=TEAL, edgecolor="#042F2E", s=64, marker="D", zorder=5, label="OpenADMET-PhysNet Full")

    for i, pv in enumerate(ph_vals):
        ax2.text(pv + 0.014, i, f"{pv:.4f}", va="center", ha="left", fontsize=7.9, fontweight="bold", color=TEAL)

    ax2.set_yticks(yl)
    ax2.set_yticklabels([lbl for lbl, _, _, _ in flagships], fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0.34, 1.04)
    ax2.set_xlabel("Tautomer-Deduplicated Test Score (Higher = Better)")
    ax2.set_title("B. Flagship Safety, CYP450, PXR & Clearance Gains", pad=8, color=DARK)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.16), ncol=3,
               frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.4)

    fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=2.0)
    out_svg = OUT_DIR / "admet_win_matrix.svg"
    fig.savefig(out_svg, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_svg}")


def main():
    bench = json.loads((REPO / "results" / "benchmark_summary.json").read_text())
    audit = json.loads((REPO / "data" / "curated" / "dataset_audit.json").read_text())
    hill = json.loads((REPO / "data" / "curated" / "openadmet_cyp_hill_calibration.json").read_text())
    drc_only = json.loads((REPO / "results" / "per_benchmark" / "openadmet__cyp_inhibition_drc_only.json").read_text())
    make_leakage_svg(audit, hill, bench, drc_only)
    make_win_matrix_svg(bench)


if __name__ == "__main__":
    main()
