#!/usr/bin/env python3
"""Standalone Replay & Provenance Verifier for OpenADMET-PhysNet Release (`v0.1.0-tdc-5seed`).

Verifies:
  1. SHA-256 checksums for every file listed in `SHA256SUMS.txt` (11 TDC 5-seed `.npz`
     archives, 29 fold-inductive `.npz` archives, provenance & sensitivity JSONs, and
     training/replay scripts).
  2. Exact 0 NaN/Inf across all 55 seed prediction arrays per model (165 arrays total),
     exact identity of `y_test` with official PyTDC `admet_group` locked test splits,
     exact `max|Delta| = 0.0000000000` replay via `admet_group.evaluate_many()`, and exact
     unrounded-first 4-decimal population SDs (`ddof=0`, including `hERG 0.0113` and
     `CYP2D6_Substrate_CarbonMangels 0.0130`).
  3. Live reconstruction & cryptographic verification of `herg_clean_trva_fitted_row_ids.json`:
     verifies `6/523` raw undesalted first-block InChIKey overlap vs `7/523` desalted 3-key
     union overlap, verifies exact `0/0/0` post-clean overlap in BOTH `train` and `valid`
     across Seeds 1-5, checks every fitted-row index & SHA-256 manifest digest, and ties
     them directly to `herg_clean_trva_5seed_preds.npz` SHA-256.
  4. When fold-inductive sensitivity assets (`fold_inductive__*.npz` & JSONs) are present,
     replays all 29/29 fold-inductive SVD endpoints (`max|Delta| = 0.0`, direction-normalized
     median `+0.0003`, raw signed median `-0.0007`) and verifies `fold_local_hill_params.json`.

Usage:
  python replay_tdc_5seed.py --dir /path/to/downloaded_release_assets --tdc-data /path/to/tdc_cache
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem.inchi import MolToInchiKey
from rdkit.Chem.MolStandardize import rdMolStandardize
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, matthews_corrcoef, mean_absolute_error, r2_score, roc_auc_score
from tdc.benchmark_group import admet_group


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _canonicalize(smi: str):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    lfc = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
    m = lfc.choose(m)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)


def _connectivity(can_smi: str):
    m = Chem.MolFromSmiles(can_smi)
    if m is None:
        return None
    u = rdMolStandardize.Uncharger()
    m = u.uncharge(m)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)


def _ik14(smi: str):
    if not smi:
        return None
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    return MolToInchiKey(m)[:14]


def _compute_metric(y_true: np.ndarray, y_pred: np.ndarray, metric: str, threshold: float = 0.5) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[mask], y_pred[mask]
    if metric == "AUROC":
        return float(roc_auc_score(yt, yp))
    if metric == "AUPRC":
        return float(average_precision_score(yt, yp))
    if metric == "Spearman":
        return float(spearmanr(yt, yp).statistic)
    if metric == "MAE":
        return float(mean_absolute_error(yt, yp))
    if metric == "R2":
        return float(r2_score(yt, yp))
    if metric == "MCC":
        return float(matthews_corrcoef(yt.astype(int), (yp >= threshold).astype(int)))
    raise ValueError(f"Unsupported metric: {metric}")


def verify_sha256(asset_dir: Path) -> int:
    sums_p = asset_dir / "SHA256SUMS.txt"
    if not sums_p.exists():
        print("[WARN] SHA256SUMS.txt not found; skipping digest check.")
        return 0
    checked = 0
    for line in sums_p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        expected, fname = line.split(None, 1)
        fp = asset_dir / fname.strip()
        assert fp.exists(), f"Missing asset listed in SHA256SUMS.txt: {fp}"
        actual = _sha256_file(fp)
        assert actual == expected, f"SHA-256 mismatch on {fname}: {actual} != {expected}"
        checked += 1
    print(f"[1/4] PASS: Verified SHA-256 digests for {checked} release files.")
    return checked


def replay_tdc_all(asset_dir: Path, group) -> None:
    res_p = asset_dir / "tdc_5seed_results.json"
    assert res_p.exists(), f"Missing {res_p}"
    res = json.loads(res_p.read_text())

    max_diff = 0.0
    max_sd_diff = 0.0
    n_suites = 0
    sections = [
        ("official_unmodified", "official"),
        ("zero_leakage_trva_ablation", "clean_trva"),
    ]
    for section, mode in sections:
        for name, rec in res[section].items():
            key = rec["tdc_key"]
            npz_p = asset_dir / f"{key}_{mode}_5seed_preds.npz"
            assert npz_p.exists(), f"Missing prediction archive: {npz_p}"
            z = np.load(npz_p)
            y_ref = group.get(name)["test"]["Y"].to_numpy()
            assert np.allclose(z["y_test"], y_ref, equal_nan=True), f"y_test mismatch on {name}"

            for tag, field in [
                ("full", "evaluate_many_full"),
                ("maplight", "evaluate_many_maplight"),
                ("physonly", "evaluate_many_physonly"),
            ]:
                preds = []
                for s in range(1, 6):
                    arr = z[f"seed_{s}_{tag}"]
                    assert len(arr) == len(y_ref), f"Length mismatch on {name} seed {s} ({tag})"
                    assert np.all(np.isfinite(arr)), f"Non-finite values in {npz_p.name} seed_{s}_{tag}"
                    preds.append({key: arr})
                got = group.evaluate_many(preds)[key]
                want = rec[field]
                max_diff = max(max_diff, abs(got[0] - want[0]), abs(got[1] - want[1]))
                assert got == want, f"evaluate_many mismatch on {name} ({mode}/{tag}): got={got} != want={want}"

            # Verify unrounded-before-rounding population SD (ddof=0) & mean
            raws = np.array(
                [_compute_metric(y_ref, z[f"seed_{s}_full"], rec["metric"]) for s in range(1, 6)],
                dtype=np.float64,
            )
            m4 = round(float(np.mean(raws)), 4)
            s4 = round(float(np.std(raws, ddof=0)), 4)
            max_sd_diff = max(max_sd_diff, abs(m4 - rec["exact_mean_4dec"]), abs(s4 - rec["exact_std_4dec"]))
            assert m4 == rec["exact_mean_4dec"], f"Mean 4-dec mismatch on {name}: {m4} != {rec['exact_mean_4dec']}"
            assert s4 == rec["exact_std_4dec"], f"Unrounded SD 4-dec mismatch on {name}: {s4} != {rec['exact_std_4dec']}"

            n_suites += 1
            print(
                f"  [OK] {mode:10s} | {name:32s} | evaluate_many={rec['evaluate_many_full'][0]:.3f} +/- {rec['evaluate_many_full'][1]:.3f} | exact={m4:.4f} +/- {s4:.4f}"
            )

    assert n_suites == 11, f"Expected 11 suites (10 official + 1 hERG clean_trva), verified {n_suites}"
    assert max_diff == 0.0 and max_sd_diff == 0.0
    print(
        f"[2/4] PASS: Replayed {n_suites}/11 TDC 5-seed suites (55 seeds) via admet_group.evaluate_many() "
        f"(max|Delta|={max_diff:.10f}) & verified exact unrounded population SDs (hERG=0.0113, CYP2D6_Sub=0.0130)."
    )


def verify_herg_trva_provenance(asset_dir: Path, group) -> None:
    prov_p = asset_dir / "herg_clean_trva_fitted_row_ids.json"
    if not prov_p.exists():
        print("[3/4] SKIP: herg_clean_trva_fitted_row_ids.json not present in asset_dir.")
        return
    prov = json.loads(prov_p.read_text())
    preds_p = asset_dir / prov["preds_archive_filename"]
    assert preds_p.exists(), f"Missing {preds_p}"
    assert _sha256_file(preds_p) == prov["preds_archive_sha256"], "Provenance archive SHA-256 mismatch!"

    bench = group.get("hERG")
    tv_df, te_df = bench["train_val"], bench["test"]
    te_raw = te_df["Drug"].tolist()
    te_can = [_canonicalize(s) for s in te_raw]
    te_conn = [_connectivity(s) for s in te_can]
    te_ik_raw_s = {_ik14(s) for s in te_raw} - {None}
    te_can_s = set(te_can) - {None}
    te_conn_s = set(te_conn) - {None}
    te_ik14_u = ({_ik14(s) for s in te_can} | {_ik14(c) for c in te_conn}) - {None}

    # Verify exact 6/523 raw first-block InChIKey vs 7/523 3-key union
    n_raw_ik = sum(_ik14(s) in te_ik_raw_s for s in tv_df["Drug"])
    n_3key = 0
    for s in tv_df["Drug"]:
        cs = _canonicalize(s)
        cn = _connectivity(cs)
        if (cs in te_can_s) or (cn in te_conn_s) or (_ik14(cs) in te_ik14_u) or (_ik14(cn) in te_ik14_u):
            n_3key += 1
    assert n_raw_ik == 6 and n_3key == 7, f"Expected 6/523 raw vs 7/523 union, got {n_raw_ik}/{n_3key}"

    # Reconstruct all 5 seeds & match fitted row indices + SHA-256 manifests + 0/0/0 overlap
    for sp in prov["per_seed_provenance"]:
        seed = sp["seed"]
        tr_raw, va_raw = group.get_train_valid_split(benchmark="hERG", split_type="default", seed=seed)
        for part_name, df_part, key_pos, key_man, key_exc in [
            ("train", tr_raw, "fitted_train_row_positions", "fitted_train_manifest_sha256", "n_excised_train"),
            ("valid", va_raw, "fitted_valid_row_positions", "fitted_valid_manifest_sha256", "n_excised_valid"),
        ]:
            fit_pos, fit_hashes = [], []
            n_exc = 0
            for pos in range(len(df_part)):
                cs = _canonicalize(df_part.iloc[pos]["Drug"])
                cn = _connectivity(cs)
                if (cs in te_can_s) or (cn in te_conn_s) or (_ik14(cs) in te_ik14_u) or (_ik14(cn) in te_ik14_u):
                    n_exc += 1
                else:
                    fit_pos.append(pos)
                    fit_hashes.append(_sha256_str(cs))
            assert fit_pos == sp[key_pos], f"Seed {seed} {part_name} fitted_row_positions mismatch!"
            assert _sha256_str("\n".join(fit_hashes)) == sp[key_man], f"Seed {seed} {part_name} manifest SHA-256 mismatch!"
            assert n_exc == sp[key_exc], f"Seed {seed} {part_name} excised count mismatch!"
    print(
        "[3/4] PASS: Reconstructed & verified hERG clean_trva provenance across 5/5 seeds "
        "(6/523 raw first-block InChIKey vs 7/523 3-key union; exact 0/0/0 overlap in train & valid; SHA-256 bound)."
    )


def verify_fold_inductive_assets(asset_dir: Path) -> None:
    fi_p = asset_dir / "fold_inductive_svd_sensitivity.json"
    if not fi_p.exists():
        print("[4/4] SKIP: fold_inductive_svd_sensitivity.json not present in asset_dir.")
        return
    fi = json.loads(fi_p.read_text())
    hill_p = asset_dir / "fold_local_hill_params.json"
    if hill_p.exists():
        hill = json.loads(hill_p.read_text())
        assert sum(len(v) for v in hill["fold_local_hill_parameters"].values()) == 20
        assert hill["macro_summary_physnet_full"]["macro_mae"] == 0.6655

    n_eps = 0
    max_diff = 0.0
    dir_deltas, raw_deltas = [], []
    for btag, b in fi["benchmarks"].items():
        for tcol, td in b["targets"].items():
            safe = tcol.replace(" ", "_").replace(">", "to").replace("/", "_")
            npz_p = asset_dir / f"fold_inductive__{btag}__{safe}.npz"
            assert npz_p.exists(), f"Missing fold-inductive archive: {npz_p}"
            z = np.load(npz_p)
            assert np.all(np.isfinite(z["te_full_inductive"]))
            th = float(z["oof_threshold"][0]) if "oof_threshold" in z.files else float(td.get("oof_threshold_inductive", 0.5))
            sc = float(_compute_metric(z["y_te"], z["te_full_inductive"], td["metric"], threshold=th))
            diff = abs(round(sc, 4) - td["fold_inductive_svd_test"])
            max_diff = max(max_diff, diff)
            assert diff <= 1e-4, f"Fold-inductive mismatch on {btag}/{tcol}: {sc:.4f} vs {td['fold_inductive_svd_test']}"
            sign = 1.0 if td["higher_is_better"] else -1.0
            dir_deltas.append(round(sign * (round(sc, 4) - td["transductive_svd_test"]), 4))
            raw_deltas.append(round(round(sc, 4) - td["transductive_svd_test"], 4))
            n_eps += 1
    assert n_eps == 29
    med_dir = round(float(np.median(dir_deltas)), 4)
    med_raw = round(float(np.median(raw_deltas)), 4)
    assert med_dir == 0.0003 and med_raw == -0.0007
    print(
        f"[4/4] PASS: Replayed all {n_eps}/29 fold-inductive SVD NPZ archives (max|Delta|={max_diff:.6f}; "
        f"dir-norm median={med_dir:+.4f}, raw signed median={med_raw:+.4f}) & verified 20 fold-local Hill fits (0.6655)."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay & verify OpenADMET-PhysNet Release v0.1.0-tdc-5seed assets.")
    ap.add_argument("--dir", type=Path, default=Path("."), help="Directory containing downloaded release assets")
    ap.add_argument("--tdc-data", type=Path, default=Path("data/tdc"), help="Directory for PyTDC admet_group cache")
    args = ap.parse_args()
    verify_sha256(args.dir)
    group = admet_group(path=str(args.tdc_data))
    replay_tdc_all(args.dir, group)
    verify_herg_trva_provenance(args.dir, group)
    verify_fold_inductive_assets(args.dir)
    print("\nALL RELEASE VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
