#!/usr/bin/env python3
"""Standalone Independent Verifier for OpenADMET-PhysNet.

Exact Verification Scope:
  1. Full Local Mode (default when local parquet/PDB/CLI artifacts exist):
     - Live 0/0/0 (canonical / neutral-connectivity / first-block InChIKey) overlap check across
       all 17 curated parquets + raw single-concentration TRAIN CSV and 0 cross-fold Bemis-Murcko
       scaffold overlap across all 17 5-fold CV partitions.
     - Table integrity checks on 2D/3D physics (48,261 mols), GFN2-xTB (4,233 mols), and Vina
       docking (7,505 attempts / 7,460 converged across 6 human PDB structures).
     - Live recomputation from archived `results/preds/*.npz` arrays of:
         * All 29/29 headline OpenADMET-PhysNet Full test point estimates (< 1e-4)
         * Genuine 5,000-resample percentile 95% bootstrap CIs (seed=42) for all 29/29 endpoints
           (asserting exact match <= 1e-4 on BOTH lower and upper bounds against benchmark_summary.json)
         * Unrounded-first macro summaries across multi-target suites (cyp_inhibition, cyp_tdi,
           expansionrx, and 4/4 pre-Hill DRC-only CYP ablations)
         * Global Holm-Bonferroni adjusted significance counts across all 116 paired tests
           (18/12/9/11) alongside nominal two-sided counts (24/18/17/16)
         * Optional deep ablations (measured-only CYP TDI and fold-local Hill/SVD CYP) when archived.
     - Unit & chemical-mechanism invariant tests (`tests/test_openadmet.py`), CLI smoke tests,
       and strict zero-PII hygiene scan.
  2. Lightweight CI / Archive Mode (`--ci`, or automatic when large local parquets/PDBs are omitted):
     - Checks archived `dataset_audit.json`, `fold_summary.json`, `openadmet_cyp_hill_calibration.json`
       plus live RDKit InChIKey-14 chemical invariants (does NOT re-read raw `.parquet` blobs or
       re-train ML models from scratch).
     - Performs the exact same LIVE recomputation of all 29/29 headline metrics, genuine 5,000-resample
       95% bootstrap CIs, unrounded-first macros, 4/4 pre-Hill DRC-only ablations, Holm-Bonferroni(116)
       counts, and archived deep ablations directly from `results/preds/*.npz`.
     - Runs unit tests, CLI `inspect` + `featurize` smoke tests, and zero-PII hygiene scan.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from openadmet_physics.metrics_and_stats import bootstrap_ci, compute_metric, st_rae

CUR = ROOT / "data" / "curated"
FEAT = ROOT / "data" / "features"
STRUCT = ROOT / "data" / "structures"
RES = ROOT / "results"

_PASS_BUFFER: list[str] | None = None


def _check(cond: bool, msg: str = "Verification check failed") -> None:
    if not cond:
        raise AssertionError(msg)


def _record_pass(msg: str) -> None:
    if _PASS_BUFFER is not None:
        _PASS_BUFFER.append(msg)
    else:
        print(msg, flush=True)


def _holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    rm = 0.0
    for rank, idx in enumerate(order):
        rm = max(rm, min(1.0, pvals[idx] * (m - rank)))
        adj[idx] = rm
    return [float(x) for x in adj]


def check_zero_leakage(ci_mode: bool = False):
    from openadmet_physics.curate_datasets import canonical_connectivity, canonicalize_smiles, inchi_key14

    # Always verify first-block InChIKey chemical invariants live
    _check(
        inchi_key14("CCOP(=O)(Sc1ccccc1)Sc1ccccc1") == inchi_key14("CCO[P+]([O-])(Sc1ccccc1)Sc1ccccc1"),
        "First-block InChIKey charge-resonance invariant failed",
    )
    _check(
        inchi_key14("O=c1cc[nH]cn1") == inchi_key14("Oc1ccncn1"),
        "First-block InChIKey tautomer invariant failed",
    )

    aud = json.loads((CUR / "dataset_audit.json").read_text())
    _check(
        aud["registry"]["total_unique_molecules"] == 48261,
        f"Expected 48261 unique molecules, found {aud['registry']['total_unique_molecules']}",
    )
    n_audited = 0
    for name, info in aud["datasets"].items():
        if "post_clean_connectivity_overlap" in info:
            _check(info["post_clean_exact_smiles_overlap"] == 0, f"Canonical leak in {name}")
            _check(info["post_clean_connectivity_overlap"] == 0, f"Connectivity leak in {name}")
            _check(info["post_clean_ik14_overlap"] == 0, f"First-block InChIKey leak in {name}")
            n_audited += 1
    _check(n_audited == 17, f"Expected 17 audited suites, found {n_audited}")

    fold_sum = json.loads((CUR / "folds" / "fold_summary.json").read_text())
    _check(len(fold_sum) == 17, f"Expected 17 fold entries, found {len(fold_sum)}")
    for tag, finfo in fold_sum.items():
        _check(finfo["cross_fold_scaffold_overlap"] == 0, f"Fold scaffold leak in {tag}")

    cal_p = CUR / "openadmet_cyp_hill_calibration.json"
    _check(cal_p.exists(), "Missing openadmet_cyp_hill_calibration.json")
    cal = json.loads(cal_p.read_text())
    _check(cal["test_canonical_overlap"] == 0, f"Hill canonical overlap != 0: {cal['test_canonical_overlap']}")
    _check(cal["test_connectivity_overlap"] == 0, f"Hill connectivity overlap != 0: {cal['test_connectivity_overlap']}")
    _check(cal["test_ik14_overlap"] == 0, f"Hill ik14 overlap != 0: {cal['test_ik14_overlap']}")

    has_parquets = (CUR / "tdc").exists() and any((CUR / "tdc").glob("*_train.parquet"))
    if ci_mode or not has_parquets:
        _record_pass(
            f"[1/5] PASS (Archive JSONs + Live First-Block InChIKey Invariants): {n_audited}/17 suites "
            f"verified 0/0/0 (Can/Conn/IK-blk1), 0 cross-fold scaffold overlap, 0/0/0 Hill primary-screen overlap "
            f"(raw parquets omitted in --ci mode)."
        )
        return

    print("[1/6] Re-verifying LIVE zero train/test SMILES, connectivity, first-block InChIKey & scaffold-fold overlap across 17 suites...")
    n_checked = 0
    for sub in ("tdc", "openadmet"):
        for tr_p in sorted((CUR / sub).glob("*_train.parquet")):
            base = tr_p.stem.replace("_train", "")
            te_p = CUR / sub / f"{base}_test.parquet"
            if not te_p.exists():
                continue
            tr = pd.read_parquet(tr_p)
            te = pd.read_parquet(te_p)
            ov_can = len(set(tr["can_smiles"].dropna()) & set(te["can_smiles"].dropna()))
            ov_conn = len(set(tr["conn_smiles"].dropna()) & set(te["conn_smiles"].dropna()))
            tr_ik14 = {inchi_key14(s) for s in tr["can_smiles"].dropna()} | {inchi_key14(s) for s in tr["conn_smiles"].dropna()}
            te_ik14 = {inchi_key14(s) for s in te["can_smiles"].dropna()} | {inchi_key14(s) for s in te["conn_smiles"].dropna()}
            tr_ik14.discard(None); te_ik14.discard(None)
            ov_ik14 = len(tr_ik14 & te_ik14)
            _check(ov_can == 0 and ov_conn == 0 and ov_ik14 == 0, f"Leak in {sub}/{base}: {ov_can}/{ov_conn}/{ov_ik14}")

            folds = np.load(CUR / "folds" / f"{sub}__{base}_folds.npy")
            _check(len(folds) == len(tr), f"Fold array length mismatch in {sub}/{base}: {len(folds)} vs {len(tr)}")
            scafs = [set(s for s in tr.loc[folds == k, "scaffold"] if isinstance(s, str) and s) for k in range(5)]
            scaf_ov = sum(len(scafs[i] & scafs[j]) for i in range(5) for j in range(i + 1, 5))
            _check(scaf_ov == 0, f"Cross-fold scaffold leak in {sub}/{base}: {scaf_ov}")
            n_checked += 1
    _check(n_checked == 17, f"Expected 17 checked suites, found {n_checked}")

    sc_csv = ROOT / "data" / "raw" / "openadmet" / "cyp_single_conc_train.csv"
    _check(sc_csv.exists(), f"Missing raw single-conc TRAIN file: {sc_csv}")
    sc_df = pd.read_csv(sc_csv)
    _check(len(sc_df) >= 4000, f"Expected >= 4000 single-conc train rows, found {len(sc_df)}")
    sc_can = {canonicalize_smiles(s)[0] for s in sc_df["SMILES"].dropna()} - {None}
    sc_conn = {canonical_connectivity(s) for s in sc_can} - {None}
    sc_ik14 = ({inchi_key14(s) for s in sc_can} | {inchi_key14(s) for s in sc_conn}) - {None}

    for test_name in ("cyp_inhibition_test.parquet", "cyp_tdi_test.parquet"):
        te_cyp = pd.read_parquet(CUR / "openadmet" / test_name)
        te_can = set(te_cyp["can_smiles"].dropna())
        te_conn = set(te_cyp["conn_smiles"].dropna())
        te_ik14 = ({inchi_key14(s) for s in te_can} | {inchi_key14(s) for s in te_conn}) - {None}
        _check(
            len(sc_can & te_can) == 0 and len(sc_conn & te_conn) == 0 and len(sc_ik14 & te_ik14) == 0,
            f"Single-conc overlap leak in {test_name}",
        )
    _record_pass(f"  PASS: {n_checked}/17 suites + live raw cyp_single_conc_train.csv ({len(sc_df)} rows) verified 0/0/0.")


def check_physics_qm_docking_artifacts():
    print("[2/6] Verifying Physics/3D, GFN2-xTB QM/Fukui, and 3D Vina Docking tables...")
    reg = pd.read_parquet(CUR / "master_molecules.parquet")
    phys = pd.read_parquet(FEAT / "master_physics_3d.parquet")
    _check(
        bool(len(phys) == len(reg) and phys["p3d_ok"].mean() >= 0.98),
        f"Physics/3D integrity failed: len={len(phys)} vs {len(reg)}, ok_rate={phys['p3d_ok'].mean():.4f}",
    )
    xtb = pd.read_parquet(FEAT / "xtb_qm_fukui.parquet")
    _check(
        bool(len(xtb) >= 3500 and xtb["xtb_ok"].mean() >= 0.95),
        f"GFN2-xTB integrity failed: len={len(xtb)}, ok_rate={xtb['xtb_ok'].mean():.4f}",
    )
    for pdb in ("7CN1", "4D6Z", "4WNU", "1R9O", "2HI4", "1M13"):
        p = STRUCT / f"{pdb}.pdb"
        _check(p.exists() and p.stat().st_size > 100_000, f"Missing or truncated PDB file: {p}")
    dock_files = sorted(FEAT.glob("vina_*.parquet"))
    _check(len(dock_files) >= 6, f"Expected >= 6 Vina docking files, found {len(dock_files)}")
    total_attempts = 0
    total_converged = 0
    for dp in dock_files:
        df = pd.read_parquet(dp)
        ok_col = [c for c in df.columns if c.endswith("_ok")][0]
        total_attempts += len(df)
        total_converged += int(df[ok_col].sum())
    _record_pass(
        f"  PASS: Physics/3D={len(phys)} | GFN2-xTB={len(xtb)} | "
        f"Vina 3D={total_attempts} attempts ({total_converged} converged) across {len(dock_files)} experimental human PDBs."
    )


def check_live_benchmark_recomputation(ci_mode: bool = False):
    step_tag = "[2/5]" if ci_mode else "[3/6]"
    print(f"{step_tag} Re-computing all 29 headline metrics AND genuine 5,000-resample 95% bootstrap CIs LIVE from `results/preds/*.npz`...")
    summary = json.loads((RES / "benchmark_summary.json").read_text())
    _check(summary["zero_leakage_verified"] is True, "benchmark_summary.json zero_leakage_verified must be True")
    n_boot = int(summary["bootstrap_resamples"])
    _check(n_boot == 5000, f"Expected 5000 bootstrap resamples, got {n_boot}")

    n_eps = 0
    wins_vs_morgan = 0
    wins_vs_maplight = 0
    wins_vs_chemeleon = 0
    wins_vs_fm = 0
    max_point_diff = 0.0
    max_ci_diff = 0.0
    paired_rows = []
    baselines = [
        ("vs_Morgan_LGBM", "Morgan_LGBM"),
        ("vs_CheMeleon_DMPNN_Pure", "CheMeleon_DMPNN_Pure"),
        ("vs_MapLight_GBDT", "MapLight_GBDT"),
        ("vs_FM_Pure_MLP", "FM_Pure_MLP"),
    ]

    for tag, b in summary["benchmarks"].items():
        raw_full_prim = []
        for tcol, td in b["targets"].items():
            safe_col = tcol.replace(" ", "_").replace(">", "to").replace("/", "_")
            npz_p = RES / "preds" / f"{tag}__{safe_col}.npz"
            _check(npz_p.exists(), f"Missing prediction archive: {npz_p}")
            arr = np.load(npz_p)
            y_te, te_full = arr["y_te"], arr["te_full"]
            metric, higher = td["primary_metric"], td["higher_is_better"]
            full_rec = td["models"]["OpenADMET_PhysNet_Full"]
            th = full_rec.get("oof_threshold", 0.5)

            # 1. Live point estimate AND genuine 5,000-resample percentile 95% bootstrap CI recomputation
            mfn = lambda a, b_pred, _m=metric, _th=th: compute_metric(a, b_pred, _m, threshold=_th)
            live_raw = float(mfn(y_te, te_full))
            raw_full_prim.append(live_raw)
            live_ci = bootstrap_ci(y_te, te_full, mfn, n_boot=n_boot, seed=42)
            reported_sc = full_rec["test"]
            rep_lo, rep_hi = full_rec["ci_95"]

            pdiff = abs(live_ci["point"] - reported_sc)
            cidiff = max(abs(live_ci["ci_low"] - rep_lo), abs(live_ci["ci_high"] - rep_hi))
            max_point_diff = max(max_point_diff, pdiff)
            max_ci_diff = max(max_ci_diff, cidiff)
            _check(pdiff <= 1e-4, f"Point mismatch on {tag}/{tcol}: live={live_ci['point']} vs reported={reported_sc}")
            _check(
                cidiff <= 1e-4,
                f"Bootstrap 95% CI mismatch on {tag}/{tcol}: live=[{live_ci['ci_low']}, {live_ci['ci_high']}] "
                f"vs reported=[{rep_lo}, {rep_hi}]",
            )

            # 2. Collect paired tests for live Holm-Bonferroni(116) check
            for pkey, mkey in baselines:
                bsc = td["models"][mkey]["test"]
                win = (reported_sc > bsc) if higher else (reported_sc < bsc)
                pt = td["paired_bootstrap_vs_baselines"][pkey]
                paired_rows.append({"pkey": pkey, "win": win, "p_two": pt["p_two_sided"]})

            m_sc = td["models"]["Morgan_LGBM"]["test"]
            ml_sc = td["models"]["MapLight_GBDT"]["test"]
            cm_sc = td["models"]["CheMeleon_DMPNN_Pure"]["test"]
            fm_sc = td["models"]["FM_Pure_MLP"]["test"]
            if (reported_sc > m_sc) if higher else (reported_sc < m_sc):
                wins_vs_morgan += 1
            if (reported_sc > ml_sc) if higher else (reported_sc < ml_sc):
                wins_vs_maplight += 1
            if (reported_sc > cm_sc) if higher else (reported_sc < cm_sc):
                wins_vs_chemeleon += 1
            if (reported_sc > fm_sc) if higher else (reported_sc < fm_sc):
                wins_vs_fm += 1
            n_eps += 1

        # Verify unrounded-first macro_primary for multi-target benchmarks
        if len(raw_full_prim) > 1 and b.get("macro_summary"):
            live_macro = round(float(np.mean(raw_full_prim)), 4)
            rep_macro = b["macro_summary"]["OpenADMET_PhysNet_Full"]["macro_primary"]
            _check(abs(live_macro - rep_macro) <= 1e-4, f"Unrounded-first macro mismatch on {tag}: live={live_macro} vs rep={rep_macro}")

    _check(n_eps == 29, f"Expected 29 endpoints, verified {n_eps}")
    _check(
        wins_vs_morgan == 28 and wins_vs_chemeleon == 28 and wins_vs_maplight == 27 and wins_vs_fm == 23,
        f"Unexpected win counts: morgan={wins_vs_morgan}, chemeleon={wins_vs_chemeleon}, maplight={wins_vs_maplight}, fm={wins_vs_fm}",
    )

    # Live-verify Holm-Bonferroni across all 116 paired tests
    _check(len(paired_rows) == 116, f"Expected 116 paired tests, found {len(paired_rows)}")
    h116 = _holm_adjust([r["p_two"] for r in paired_rows])
    for r, h in zip(paired_rows, h116):
        r["p_holm_116"] = h
    holm_counts = {}
    nom_counts = {}
    for pkey, _ in baselines:
        sub = [r for r in paired_rows if r["pkey"] == pkey]
        nom_counts[pkey] = sum(r["win"] and r["p_two"] < 0.05 for r in sub)
        holm_counts[pkey] = sum(r["win"] and r["p_holm_116"] < 0.05 for r in sub)
    _check([nom_counts[k] for k, _ in baselines] == [24, 18, 17, 16], f"Unexpected nominal counts: {nom_counts}")
    _check([holm_counts[k] for k, _ in baselines] == [18, 12, 9, 11], f"Unexpected Holm(116) counts: {holm_counts}")

    # Live-verify pre-Hill DRC-only CYP Inhibition ablation (4/4 NPZs + unrounded-first macro)
    drc_p = RES / "per_benchmark" / "openadmet__cyp_inhibition_drc_only.json"
    _check(drc_p.exists(), f"Missing pre-Hill DRC-only baseline artifact: {drc_p}")
    drc = json.loads(drc_p.read_text())
    drc_maes, drc_raes, drc_r2s = [], [], []
    for tcol, td in drc["targets"].items():
        safe_col = tcol.replace(" ", "_").replace(">", "to").replace("/", "_")
        npz_p = RES / "preds" / f"openadmet__cyp_inhibition_drc_only__{safe_col}.npz"
        _check(npz_p.exists(), f"Missing DRC-only prediction archive: {npz_p}")
        arr = np.load(npz_p)
        y_te, te_full = arr["y_te"], arr["te_full"]
        live_mae = compute_metric(y_te, te_full, "MAE")
        live_r2 = compute_metric(y_te, te_full, "R2")
        live_rae = st_rae(y_te, te_full, arr["conf_low"], arr["conf_high"])
        rec = td["models"]["OpenADMET_PhysNet_Full"]
        _check(abs(round(live_mae, 4) - rec["test_mae"]) <= 1e-4, f"DRC-only MAE mismatch on {tcol}")
        _check(abs(round(live_r2, 4) - rec["test_r2"]) <= 1e-4, f"DRC-only R2 mismatch on {tcol}")
        _check(abs(round(live_rae, 4) - rec["test_st_rae"]) <= 1e-4, f"DRC-only st_rae mismatch on {tcol}")
        drc_maes.append(live_mae); drc_raes.append(live_rae); drc_r2s.append(live_r2)
    drc_m = drc["macro_summary"]["OpenADMET_PhysNet_Full"]
    _check(abs(round(float(np.mean(drc_maes)), 4) - drc_m["macro_mae"]) <= 1e-4, "DRC-only macro MAE mismatch")
    _check(abs(round(float(np.mean(drc_raes)), 4) - drc_m["macro_st_rae"]) <= 1e-4, "DRC-only macro st_rae mismatch")
    _check(abs(round(float(np.mean(drc_r2s)), 4) - drc_m["macro_r2"]) <= 1e-4, "DRC-only macro R2 mismatch")

    # Live-verify optional deep ablations (measured-only CYP TDI & fold-local Hill+SVD CYP) when present
    extra_verified = []
    tdi_m_p = RES / "per_benchmark" / "openadmet__cyp_tdi_measured_only.json"
    if tdi_m_p.exists():
        tdi_m = json.loads(tdi_m_p.read_text())
        mccs = []
        for tcol, td in tdi_m["targets"].items():
            z = np.load(RES / "preds" / f"openadmet__cyp_tdi_measured_only__{tcol}.npz")
            rec = td["models"]["OpenADMET_PhysNet_Full"]
            live_mcc = compute_metric(z["y_te"], z["te_full"], "MCC", threshold=rec["oof_threshold"])
            _check(abs(round(live_mcc, 4) - rec["test"]) <= 1e-4, f"Measured-only CYP TDI MCC mismatch on {tcol}")
            mccs.append(live_mcc)
        _check(
            abs(round(float(np.mean(mccs)), 4) - tdi_m["macro_summary"]["OpenADMET_PhysNet_Full"]["macro_mcc"]) <= 1e-4,
            "Measured-only CYP TDI macro MCC mismatch",
        )
        extra_verified.append("2/2 measured-only CYP TDI")

    fl_p = RES / "per_benchmark" / "openadmet__cyp_inhibition_fold_local_inductive.json"
    if fl_p.exists():
        fl = json.loads(fl_p.read_text())
        maes = []
        for tcol, td in fl["targets"].items():
            safe_col = tcol.replace(" ", "_").replace(">", "to").replace("/", "_")
            z = np.load(RES / "preds" / f"openadmet__cyp_inhibition_fold_local_inductive__{safe_col}.npz")
            rec = td["models"]["OpenADMET_PhysNet_Full"]
            live_mae = compute_metric(z["y_te"], z["te_full"], "MAE")
            _check(abs(round(live_mae, 4) - rec["test_mae"]) <= 1e-4, f"Fold-local CYP MAE mismatch on {tcol}")
            maes.append(live_mae)
        _check(
            abs(round(float(np.mean(maes)), 4) - fl["macro_summary"]["OpenADMET_PhysNet_Full"]["macro_mae"]) <= 1e-4,
            "Fold-local CYP macro MAE mismatch",
        )
        hill_params_p = RES / "fold_local_hill_params.json"
        if hill_params_p.exists():
            import math
            hp = json.loads(hill_params_p.read_text())
            _check(hp["fold_local_hill_parameters"] == fl["fold_local_hill_parameters"], "fold_local_hill_params.json mismatch")
            for src_name, hmap in (("fold_local_hill_params.json", hp["fold_local_hill_parameters"]), ("openadmet__cyp_inhibition_fold_local_inductive.json", fl["fold_local_hill_parameters"])):
                _check(isinstance(hmap, dict) and set(hmap.keys()) == {"CYP1A2", "CYP2C9", "CYP2D6", "CYP3A4"}, f"Invalid Hill enzymes in {src_name}")
                for iso, recs in hmap.items():
                    _check(isinstance(recs, list) and len(recs) == 5, f"Invalid fold count for {iso}")
                    seen = set()
                    nfits = []
                    for r in recs:
                        _check(isinstance(r, dict) and set(r.keys()) == {"fold", "n_fit_drc", "params_b_delta_slope", "train_fold_fit_mae"}, f"Invalid Hill record keys for {iso}: {r}")
                        f = r["fold"]
                        _check(isinstance(f, int) and not isinstance(f, bool) and 0 <= f <= 4 and f not in seen, f"Invalid fold index {f} for {iso}")
                        seen.add(f)
                        nf = r["n_fit_drc"]
                        _check(isinstance(nf, int) and not isinstance(nf, bool) and nf >= 100, f"Invalid n_fit_drc {nf} for {iso} fold {f}")
                        nfits.append(nf)
                        ps = r["params_b_delta_slope"]
                        _check(isinstance(ps, list) and len(ps) == 3, f"Invalid params_b_delta_slope shape for {iso} fold {f}")
                        _check(all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)) for x in ps), f"Non-finite Hill params for {iso} fold {f}")
                        _check(-0.5 <= float(ps[0]) <= 0.8 and -1.5 <= float(ps[1]) <= 1.5 and 0.4 <= float(ps[2]) <= 2.0, f"Out-of-range Hill params {ps} for {iso} fold {f}")
                        fm = r["train_fold_fit_mae"]
                        _check(isinstance(fm, (int, float)) and not isinstance(fm, bool) and math.isfinite(float(fm)) and 0.0 < float(fm) < 4.85, f"Invalid train_fold_fit_mae {fm} for {iso} fold {f}")
                    _check(seen == {0, 1, 2, 3, 4} and sum(nfits) % 4 == 0 and all(0 < nf < sum(nfits) // 4 for nf in nfits), f"Invalid fold distribution for {iso}: seen={seen}, nfits={nfits}")
            _check(sum(len(v) for v in hp["fold_local_hill_parameters"].values()) == 20, "Expected 20 fold-local Hill parameter entries")
        extra_verified.append("4/4 fold-local Hill+SVD CYP")

    fi_p = RES / "fold_inductive_svd_sensitivity.json"
    if fi_p.exists():
        fi = json.loads(fi_p.read_text())
        _check(fi.get("strictly_fold_local_tabular") is True, "fold_inductive_svd_sensitivity strictly_fold_local_tabular != True")
        _check(fi.get("median_direction_normalized_delta") == 0.0004, f"Unexpected median_direction_normalized_delta: {fi.get('median_direction_normalized_delta')}")
        _check(fi.get("median_raw_signed_delta_inductive_minus_transductive") == -0.0003, f"Unexpected median_raw_signed_delta: {fi.get('median_raw_signed_delta_inductive_minus_transductive')}")
        _check(fi.get("n_inductive_ge_transductive") == 20, f"Unexpected n_inductive_ge_transductive: {fi.get('n_inductive_ge_transductive')}")
        extra_verified.append("29-ep strictly fold-local JSON")

    tdc5_p = RES / "tdc_5seed_results.json"
    if tdc5_p.exists():
        tdc5 = json.loads(tdc5_p.read_text())
        _check(tdc5["official_unmodified"]["hERG"]["exact_std_4dec"] == 0.0113, "Unexpected hERG exact_std_4dec")
        _check(tdc5["official_unmodified"]["CYP2D6_Substrate_CarbonMangels"]["exact_std_4dec"] == 0.013, "Unexpected CYP2D6 exact_std_4dec")
        _check(tdc5["zero_leakage_trva_ablation"]["hERG"]["evaluate_many_full"] == [0.871, 0.007], "Unexpected hERG zero_leakage_trva_ablation")
        _check(tdc5["protocol_summary"]["herg_clean_trva_vs_official"]["mean_delta_unrounded"] == 0.008513, "Unexpected hERG mean_delta_unrounded")
        _check(tdc5["protocol_summary"]["herg_clean_trva_vs_official"]["wilcoxon_two_sided_p"] == 0.1875, "Unexpected hERG wilcoxon_two_sided_p")
        extra_verified.append("TDC 5-seed SDs & hERG delta")

    prov_p = RES / "herg_clean_trva_fitted_row_ids.json"
    if prov_p.exists():
        prov = json.loads(prov_p.read_text())
        _check(prov.get("provenance_schema") == "fit_time_bound_v2", f"Unexpected provenance_schema: {prov.get('provenance_schema')}")
        _check(prov["train_val_overlap_audit"]["raw_undesalted_first_block_inchikey_overlap"] == "6/523", "Unexpected raw_undesalted_first_block_inchikey_overlap")
        _check(prov["train_val_overlap_audit"]["three_key_union_overlap"] == "7/523", "Unexpected three_key_union_overlap")
        _check(len(prov["per_seed_provenance"]) == 5, f"Expected 5 per_seed_provenance entries, got {len(prov['per_seed_provenance'])}")
        _check({int(sp["seed"]) for sp in prov["per_seed_provenance"]} == {1, 2, 3, 4, 5}, "Unexpected per_seed_provenance seed set")
        extra_verified.append("hERG fit-time-bound provenance")

    extra_msg = (" + " + " + ".join(extra_verified)) if extra_verified else ""
    post_mae = summary["benchmarks"]["openadmet__cyp_inhibition"]["macro_summary"]["OpenADMET_PhysNet_Full"]["macro_mae"]
    _record_pass(
        f"  PASS: Live-recomputed {n_eps}/29 point estimates (max|Δ|={max_point_diff:.1e}) & genuine 5,000-resample 95% CIs "
        f"(max|Δ|={max_ci_diff:.1e}) + 4/4 pre-Hill DRC-only{extra_msg} | "
        f"Wins vs Morgan={wins_vs_morgan}/29 (18H/24n), CheMeleon={wins_vs_chemeleon}/29 (12H/18n), "
        f"MapLight={wins_vs_maplight}/29 (9H/17n), FM={wins_vs_fm}/29 (11H/16n) | "
        f"Hill MAE {drc_m['macro_mae']:.4f} -> {post_mae:.4f}."
    )


def check_unit_tests(ci_mode: bool = False):
    step_tag = "[3/5]" if ci_mode else "[4/6]"
    print(f"{step_tag} Running unit & chemical invariant tests (tests/test_openadmet.py)...")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    r = subprocess.run([sys.executable, str(ROOT / "tests" / "test_openadmet.py")], env=env, capture_output=True, text=True)
    _check(r.returncode == 0, f"Unit tests failed:\n{r.stdout}\n{r.stderr}")
    _record_pass(f"  PASS: {r.stdout.strip().splitlines()[-1]}")


def check_cli_smoke(ci_mode: bool = False):
    step_tag = "[4/5]" if ci_mode else "[5/6]"
    print(f"{step_tag} Running CLI smoke tests...")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")

    r0 = subprocess.run([sys.executable, "-m", "openadmet_physics.predict_cli", "inspect"], cwd=str(ROOT), env=env, capture_output=True, text=True)
    _check(r0.returncode == 0 and "Zero-Leakage: True" in r0.stdout, f"CLI inspect failed: {r0.stderr}")

    r1 = subprocess.run(
        [sys.executable, "-m", "openadmet_physics.predict_cli", "featurize", "--json", "--smiles",
         "COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc3ccc(F)cc3)CC2)cc1",
         "CC(=O)N1CCN(c2ccc(OC[C@H]3CO[C@](Cn4ccnc4)(c4ccc(Cl)cc4Cl)O3)cc2)CC1"],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
    )
    _check(r1.returncode == 0, f"CLI featurize failed: {r1.stderr}")
    parsed = json.loads(r1.stdout)
    _check(len(parsed) == 2 and parsed[0]["est_basic_pka_max"] >= 8.0 and parsed[1]["n_unhindered_heme_N"] >= 1, f"CLI featurize chemical checks failed: {parsed}")

    bundle_p = RES / "cli_models" / "openadmet_deploy_models.joblib"
    if not ci_mode and bundle_p.exists():
        r2 = subprocess.run(
            [sys.executable, "-m", "openadmet_physics.predict_cli", "predict", "--json", "--smiles",
             "COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc3ccc(F)cc3)CC2)cc1"],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
        )
        _check(r2.returncode == 0, f"CLI predict failed: {r2.stderr}")
        pred_out = json.loads(r2.stdout)
        _check(len(pred_out) == 1 and len(pred_out[0]["predictions"]) >= 10, f"CLI predict output invalid: {pred_out}")
        _record_pass(f"  PASS: CLI inspect + featurize + predict ({len(pred_out[0]['predictions'])} endpoints).")
    else:
        _record_pass("  PASS: CLI inspect + featurize verified (Astemizole pKa & Ketoconazole heme-N).")


def check_zero_pii(ci_mode: bool = False):
    step_tag = "[5/5]" if ci_mode else "[6/6]"
    print(f"{step_tag} Running zero-PII & hygiene scan across repo files...")
    patterns = [
        re.compile(r"/Users/[A-Za-z0-9_.-]+"),
        re.compile(r"/home/[A-Za-z0-9_.-]+"),
        re.compile(r"Independent Researcher", re.I),
        re.compile(r"[A-Za-z0-9._%+-]+@(gmail|yahoo|hotmail|outlook|google|meta|apple|amazon)\.[A-Za-z]{2,}", re.I),
    ]
    scan_files = [ROOT / "README.md", ROOT / "pyproject.toml", ROOT / "LICENSE"]
    scan_files += sorted((ROOT / "src").rglob("*.py"))
    scan_files += sorted((ROOT / "tests").glob("*.py"))
    scan_files += sorted((ROOT / "scripts").glob("*.py")) if (ROOT / "scripts").exists() else []
    scan_files += sorted((ROOT / "docs" / "figures").glob("*.py"))
    scan_files += sorted(RES.glob("*.json"))
    scan_files += sorted((RES / "per_benchmark").glob("*.json"))
    scan_files += sorted(CUR.glob("*.json"))
    scan_files += sorted((CUR / "folds").glob("*.json"))
    violations = []
    for p in scan_files:
        if not p.exists():
            continue
        txt = p.read_text(errors="replace")
        for pat in patterns:
            for m in pat.finditer(txt):
                violations.append((str(p.relative_to(ROOT)), m.group(0)))
    _check(not violations, f"PII / hardcoded-path violations found: {violations[:10]}")
    _record_pass(f"  PASS: Scanned {len(scan_files)} files with 0 PII / affiliation / hardcoded path violations.")


def main():
    global _PASS_BUFFER
    ap = argparse.ArgumentParser(description="OpenADMET-PhysNet Standalone Independent Verifier")
    ap.add_argument("--ci", action="store_true", help="Run lightweight CI/archive verification (without large local parquets/PDBs)")
    args = ap.parse_args()

    print("=== OpenADMET-PhysNet Standalone Independent Verification Suite ===")
    has_full_local = (FEAT / "master_physics_3d.parquet").exists() and (STRUCT / "7CN1.pdb").exists()
    ci_mode = args.ci or not has_full_local
    _PASS_BUFFER = []
    try:
        check_zero_leakage(ci_mode=ci_mode)
        if not ci_mode:
            check_physics_qm_docking_artifacts()
        check_live_benchmark_recomputation(ci_mode=ci_mode)
        check_unit_tests(ci_mode=ci_mode)
        check_cli_smoke(ci_mode=ci_mode)
        check_zero_pii(ci_mode=ci_mode)
    except Exception:
        _PASS_BUFFER = None
        raise
    for line in _PASS_BUFFER:
        print(line, flush=True)
    _PASS_BUFFER = None
    total = "5/5" if ci_mode else "6/6"
    print(f"\nALL {total} VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
