#!/usr/bin/env python3
"""Standalone Independent Verifier for OpenADMET-PhysNet.

Supports two execution modes:
  1. Full Local Mode (default when local parquet/PDB/CLI artifacts exist):
     Re-verifies live 0/0/0 (canonical / connectivity / InChIKey-14) overlap across all 17 curated
     parquets + raw single-concentration TRAIN CSV, 0 cross-fold scaffold overlap, 3D/xTB/Vina tables,
     live recomputation of all 29/29 headline metrics from `results/preds/*.npz`, unit tests,
     CLI smoke checks, and zero-PII hygiene scan.
  2. Lightweight CI / Archive Mode (`--ci`, or automatic when full parquet blobs are omitted):
     Verifies archived `dataset_audit.json` (0/0/0 across 17/17 suites), `fold_summary.json`
     (0 cross-fold scaffold overlap across 17/17 suites), `openadmet_cyp_hill_calibration.json`
     (0/0/0 blind-test overlap), LIVE recomputation of all 29/29 headline metrics & 95% CI validity
     directly from `results/preds/*.npz` against `results/benchmark_summary.json`, unit tests,
     CLI `featurize` + `inspect` smoke checks, and strict zero-PII hygiene scan.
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

from openadmet_physics.metrics_and_stats import compute_metric, st_rae

CUR = ROOT / "data" / "curated"
FEAT = ROOT / "data" / "features"
STRUCT = ROOT / "data" / "structures"
RES = ROOT / "results"


def check_zero_leakage(ci_mode: bool = False):
    from openadmet_physics.curate_datasets import canonical_connectivity, canonicalize_smiles, inchi_key14

    # Always verify InChIKey-14 chemical invariants live
    assert inchi_key14("CCOP(=O)(Sc1ccccc1)Sc1ccccc1") == inchi_key14("CCO[P+]([O-])(Sc1ccccc1)Sc1ccccc1")
    assert inchi_key14("O=c1cc[nH]cn1") == inchi_key14("Oc1ccncn1")

    # Always verify archived 17-suite audit JSON, fold summary, and Hill calibration JSON
    aud = json.loads((CUR / "dataset_audit.json").read_text())
    assert aud["registry"]["total_unique_molecules"] == 48261
    n_audited = 0
    for name, info in aud["datasets"].items():
        if "post_clean_connectivity_overlap" in info:
            assert info["post_clean_exact_smiles_overlap"] == 0, f"Canonical leak in {name}"
            assert info["post_clean_connectivity_overlap"] == 0, f"Connectivity leak in {name}"
            assert info["post_clean_ik14_overlap"] == 0, f"InChIKey-14 leak in {name}"
            n_audited += 1
    assert n_audited == 17, f"Expected 17 audited suites, found {n_audited}"

    fold_sum = json.loads((CUR / "folds" / "fold_summary.json").read_text())
    assert len(fold_sum) == 17, f"Expected 17 fold entries, found {len(fold_sum)}"
    for tag, finfo in fold_sum.items():
        assert finfo["cross_fold_scaffold_overlap"] == 0, f"Fold scaffold leak in {tag}"

    cal_p = CUR / "openadmet_cyp_hill_calibration.json"
    assert cal_p.exists(), "Missing openadmet_cyp_hill_calibration.json"
    cal = json.loads(cal_p.read_text())
    assert cal["test_canonical_overlap"] == 0
    assert cal["test_connectivity_overlap"] == 0
    assert cal["test_ik14_overlap"] == 0

    has_parquets = (CUR / "tdc").exists() and any((CUR / "tdc").glob("*_train.parquet"))
    if ci_mode or not has_parquets:
        print(
            f"[1/5] PASS (Archive + Live InChIKey-14 Invariants): {n_audited}/17 suites verified 0/0/0 "
            f"(Can/Conn/IK14), 0 cross-fold scaffold overlap, 0/0/0 Hill calibration overlap."
        )
        return

    print("[1/6] Re-verifying LIVE zero train/test SMILES, connectivity, InChIKey-14 & scaffold-fold leakage across all 17 suites...")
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
            assert ov_can == 0 and ov_conn == 0 and ov_ik14 == 0, f"Leak in {sub}/{base}: {ov_can}/{ov_conn}/{ov_ik14}"

            folds = np.load(CUR / "folds" / f"{sub}__{base}_folds.npy")
            assert len(folds) == len(tr)
            scafs = [set(s for s in tr.loc[folds == k, "scaffold"] if isinstance(s, str) and s) for k in range(5)]
            scaf_ov = sum(len(scafs[i] & scafs[j]) for i in range(5) for j in range(i + 1, 5))
            assert scaf_ov == 0, f"Cross-fold scaffold leak in {sub}/{base}: {scaf_ov}"
            n_checked += 1
    assert n_checked == 17

    sc_csv = ROOT / "data" / "raw" / "openadmet" / "cyp_single_conc_train.csv"
    assert sc_csv.exists(), f"Missing raw single-conc TRAIN file: {sc_csv}"
    sc_df = pd.read_csv(sc_csv)
    assert len(sc_df) >= 4000
    sc_can = {canonicalize_smiles(s)[0] for s in sc_df["SMILES"].dropna()} - {None}
    sc_conn = {canonical_connectivity(s) for s in sc_can} - {None}
    sc_ik14 = ({inchi_key14(s) for s in sc_can} | {inchi_key14(s) for s in sc_conn}) - {None}

    for test_name in ("cyp_inhibition_test.parquet", "cyp_tdi_test.parquet"):
        te_cyp = pd.read_parquet(CUR / "openadmet" / test_name)
        te_can = set(te_cyp["can_smiles"].dropna())
        te_conn = set(te_cyp["conn_smiles"].dropna())
        te_ik14 = ({inchi_key14(s) for s in te_can} | {inchi_key14(s) for s in te_conn}) - {None}
        assert len(sc_can & te_can) == 0 and len(sc_conn & te_conn) == 0 and len(sc_ik14 & te_ik14) == 0
    print(f"  PASS: {n_checked}/17 suites + live raw cyp_single_conc_train.csv ({len(sc_df)} rows) verified 0/0/0.")


def check_physics_qm_docking_artifacts():
    print("[2/6] Verifying Physics/3D, GFN2-xTB QM/Fukui, and 3D Vina Cryo-EM/Crystal Docking tables...")
    reg = pd.read_parquet(CUR / "master_molecules.parquet")
    phys = pd.read_parquet(FEAT / "master_physics_3d.parquet")
    assert len(phys) == len(reg) and phys["p3d_ok"].mean() >= 0.98
    xtb = pd.read_parquet(FEAT / "xtb_qm_fukui.parquet")
    assert len(xtb) >= 3500 and xtb["xtb_ok"].mean() >= 0.95
    for pdb in ("7CN1", "4D6Z", "4WNU", "1R9O", "2HI4", "1M13"):
        p = STRUCT / f"{pdb}.pdb"
        assert p.exists() and p.stat().st_size > 100_000
    dock_files = sorted(FEAT.glob("vina_*.parquet"))
    assert len(dock_files) >= 6
    total_docked = sum(int(pd.read_parquet(dp)[[c for c in pd.read_parquet(dp).columns if c.endswith("_ok")][0]].sum()) for dp in dock_files)
    print(f"  PASS: Physics/3D={len(phys)} | GFN2-xTB={len(xtb)} | Vina 3D={total_docked} docks across {len(dock_files)} PDBs.")


def check_live_benchmark_recomputation(ci_mode: bool = False):
    step_tag = "[2/5]" if ci_mode else "[3/6]"
    print(f"{step_tag} Re-computing all 29 headline metrics LIVE from saved `results/preds/*.npz`...")
    summary = json.loads((RES / "benchmark_summary.json").read_text())
    assert summary["zero_leakage_verified"] is True
    assert summary["bootstrap_resamples"] == 5000

    n_eps = 0
    wins_vs_morgan = 0
    wins_vs_maplight = 0
    wins_vs_chemeleon = 0
    max_abs_diff = 0.0
    for tag, b in summary["benchmarks"].items():
        for tcol, td in b["targets"].items():
            safe_col = tcol.replace(" ", "_").replace(">", "to").replace("/", "_")
            npz_p = RES / "preds" / f"{tag}__{safe_col}.npz"
            assert npz_p.exists(), f"Missing prediction archive: {npz_p}"
            arr = np.load(npz_p)
            y_te, te_full = arr["y_te"], arr["te_full"]
            metric, higher = td["primary_metric"], td["higher_is_better"]
            full_rec = td["models"]["OpenADMET_PhysNet_Full"]
            th = full_rec.get("oof_threshold", 0.5)
            live_sc = compute_metric(y_te, te_full, metric, threshold=th)
            reported_sc = full_rec["test"]
            diff = abs(live_sc - reported_sc)
            max_abs_diff = max(max_abs_diff, diff)
            assert diff < 1e-3, f"Metric mismatch on {tag}/{tcol}: live={live_sc} vs reported={reported_sc}"
            lo, hi = full_rec["ci_95"]
            assert lo <= reported_sc + 1e-3 and reported_sc <= hi + 1e-3

            m_sc = td["models"]["Morgan_LGBM"]["test"]
            ml_sc = td["models"]["MapLight_GBDT"]["test"]
            cm_sc = td["models"]["CheMeleon_DMPNN_Pure"]["test"]
            if (reported_sc > m_sc) if higher else (reported_sc < m_sc):
                wins_vs_morgan += 1
            if (reported_sc > ml_sc) if higher else (reported_sc < ml_sc):
                wins_vs_maplight += 1
            if (reported_sc > cm_sc) if higher else (reported_sc < cm_sc):
                wins_vs_chemeleon += 1
            n_eps += 1

    assert n_eps == 29
    assert wins_vs_morgan == 28 and wins_vs_maplight == 27 and wins_vs_chemeleon == 28

    # Also live-verify the pre-Hill DRC-only CYP Inhibition ablation artifact against its 4 NPZ archives
    drc_p = RES / "per_benchmark" / "openadmet__cyp_inhibition_drc_only.json"
    assert drc_p.exists(), f"Missing pre-Hill DRC-only baseline artifact: {drc_p}"
    drc = json.loads(drc_p.read_text())
    drc_maes, drc_raes, drc_r2s = [], [], []
    drc_max_diff = 0.0
    for tcol, td in drc["targets"].items():
        safe_col = tcol.replace(" ", "_").replace(">", "to").replace("/", "_")
        npz_p = RES / "preds" / f"openadmet__cyp_inhibition_drc_only__{safe_col}.npz"
        assert npz_p.exists(), f"Missing DRC-only prediction archive: {npz_p}"
        arr = np.load(npz_p)
        y_te, te_full = arr["y_te"], arr["te_full"]
        live_mae = compute_metric(y_te, te_full, "MAE")
        live_r2 = compute_metric(y_te, te_full, "R2")
        live_rae = st_rae(y_te, te_full, arr["conf_low"], arr["conf_high"])
        rec = td["models"]["OpenADMET_PhysNet_Full"]
        drc_max_diff = max(
            drc_max_diff,
            abs(live_mae - rec["test_mae"]),
            abs(live_r2 - rec["test_r2"]),
            abs(live_rae - rec["test_st_rae"]),
        )
        assert abs(live_mae - rec["test_mae"]) < 1e-3, f"DRC-only MAE mismatch on {tcol}"
        assert abs(live_r2 - rec["test_r2"]) < 1e-3, f"DRC-only R2 mismatch on {tcol}"
        assert abs(live_rae - rec["test_st_rae"]) < 1e-3, f"DRC-only ST-RAE mismatch on {tcol}"
        drc_maes.append(live_mae)
        drc_raes.append(live_rae)
        drc_r2s.append(live_r2)
    drc_m = drc["macro_summary"]["OpenADMET_PhysNet_Full"]
    assert abs(float(np.mean(drc_maes)) - drc_m["macro_mae"]) < 1e-3
    assert abs(float(np.mean(drc_raes)) - drc_m["macro_st_rae"]) < 1e-3
    assert abs(float(np.mean(drc_r2s)) - drc_m["macro_r2"]) < 1e-3
    max_abs_diff = max(max_abs_diff, drc_max_diff)
    print(
        f"  PASS: Live-verified {n_eps}/29 endpoints + 4/4 pre-Hill DRC-only CYP ablations (max|Δ|={max_abs_diff:.2e}) | "
        f"Wins vs Morgan={wins_vs_morgan}/29 | MapLight={wins_vs_maplight}/29 | CheMeleon={wins_vs_chemeleon}/29 | "
        f"Hill MAE {drc_m['macro_mae']:.4f} -> {summary['benchmarks']['openadmet__cyp_inhibition']['macro_summary']['OpenADMET_PhysNet_Full']['macro_mae']:.4f}."
    )


def check_unit_tests(ci_mode: bool = False):
    step_tag = "[3/5]" if ci_mode else "[4/6]"
    print(f"{step_tag} Running unit & chemical invariant tests (tests/test_openadmet.py)...")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    r = subprocess.run([sys.executable, str(ROOT / "tests" / "test_openadmet.py")], env=env, capture_output=True, text=True)
    assert r.returncode == 0, f"Unit tests failed:\n{r.stdout}\n{r.stderr}"
    print("  PASS:", r.stdout.strip().splitlines()[-1])


def check_cli_smoke(ci_mode: bool = False):
    step_tag = "[4/5]" if ci_mode else "[5/6]"
    print(f"{step_tag} Running CLI smoke tests...")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")

    r0 = subprocess.run([sys.executable, "-m", "openadmet_physics.predict_cli", "inspect"], cwd=str(ROOT), env=env, capture_output=True, text=True)
    assert r0.returncode == 0 and "Zero-Leakage: True" in r0.stdout, f"CLI inspect failed: {r0.stderr}"

    r1 = subprocess.run(
        [sys.executable, "-m", "openadmet_physics.predict_cli", "featurize", "--json", "--smiles",
         "COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc3ccc(F)cc3)CC2)cc1",
         "CC(=O)N1CCN(c2ccc(OC[C@H]3CO[C@](Cn4ccnc4)(c4ccc(Cl)cc4Cl)O3)cc2)CC1"],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
    )
    assert r1.returncode == 0, f"CLI featurize failed: {r1.stderr}"
    parsed = json.loads(r1.stdout)
    assert len(parsed) == 2 and parsed[0]["est_basic_pka_max"] >= 8.0 and parsed[1]["n_unhindered_heme_N"] >= 1

    bundle_p = RES / "cli_models" / "openadmet_deploy_models.joblib"
    if not ci_mode and bundle_p.exists():
        r2 = subprocess.run(
            [sys.executable, "-m", "openadmet_physics.predict_cli", "predict", "--json", "--smiles",
             "COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc3ccc(F)cc3)CC2)cc1"],
            cwd=str(ROOT), env=env, capture_output=True, text=True,
        )
        assert r2.returncode == 0, f"CLI predict failed: {r2.stderr}"
        pred_out = json.loads(r2.stdout)
        assert len(pred_out) == 1 and len(pred_out[0]["predictions"]) >= 10
        print(f"  PASS: CLI inspect + featurize + predict ({len(pred_out[0]['predictions'])} endpoints).")
    else:
        print("  PASS: CLI inspect + featurize verified (Astemizole pKa & Ketoconazole heme-N).")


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
    assert not violations, f"PII / hardcoded-path violations found: {violations[:10]}"
    print(f"  PASS: Scanned {len(scan_files)} files with 0 PII / affiliation / hardcoded path violations.")


def main():
    ap = argparse.ArgumentParser(description="OpenADMET-PhysNet Standalone Independent Verifier")
    ap.add_argument("--ci", action="store_true", help="Run lightweight CI/archive verification (without large local parquets/PDBs)")
    args = ap.parse_args()

    print("=== OpenADMET-PhysNet Independent Verification Suite ===")
    has_full_local = (FEAT / "master_physics_3d.parquet").exists() and (STRUCT / "7CN1.pdb").exists()
    ci_mode = args.ci or not has_full_local
    check_zero_leakage(ci_mode=ci_mode)
    if not ci_mode:
        check_physics_qm_docking_artifacts()
    check_live_benchmark_recomputation(ci_mode=ci_mode)
    check_unit_tests(ci_mode=ci_mode)
    check_cli_smoke(ci_mode=ci_mode)
    check_zero_pii(ci_mode=ci_mode)
    total = "5/5" if ci_mode else "6/6"
    print(f"\nALL {total} VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
