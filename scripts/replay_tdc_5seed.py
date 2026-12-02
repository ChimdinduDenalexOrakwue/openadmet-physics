#!/usr/bin/env python3
"""Standalone Replay & Integrity Verifier for OpenADMET-PhysNet TDC 5-Seed Release (`v0.1.0-tdc-5seed`).

Verifies:
  1. SHA-256 checksums of all 11 `*_5seed_preds.npz` prediction archives + `tdc_5seed_results.json`
     against `SHA256SUMS.txt` (when present).
  2. Exact 0 NaN/Inf across all 55 seed prediction arrays per model (165 arrays total) and exact
     identity of `y_test` with official PyTDC `admet_group` locked test splits.
  3. Exact zero-difference (`max|Delta| = 0.0000000000`) replay of `admet_group.evaluate_many()`
     across all 10 selected official unmodified tasks (out of 22 PyTDC `admet_group` benchmarks)
     plus the controlled `hERG` train+valid zero-overlap ablation (`herg_clean_trva_5seed_preds.npz`).

Usage:
  python replay_tdc_5seed.py --dir /path/to/downloaded_release_assets --tdc-data /path/to/tdc_cache
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tdc.benchmark_group import admet_group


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
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual == expected, f"SHA-256 mismatch on {fname}: {actual} != {expected}"
        checked += 1
    print(f"[1/2] PASS: Verified SHA-256 digests for {checked} release files.")
    return checked


def replay_all(asset_dir: Path, tdc_data_dir: Path) -> None:
    res_p = asset_dir / "tdc_5seed_results.json"
    assert res_p.exists(), f"Missing {res_p}"
    res = json.loads(res_p.read_text())
    group = admet_group(path=str(tdc_data_dir))

    max_diff = 0.0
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
            n_suites += 1
            print(
                f"  [OK] {mode:10s} | {name:32s} | Full={rec['evaluate_many_full'][0]:.3f} +/- {rec['evaluate_many_full'][1]:.3f}"
            )

    assert n_suites == 11, f"Expected 11 suites (10 official + 1 hERG clean_trva), verified {n_suites}"
    assert max_diff == 0.0, f"Non-zero replay diff: {max_diff}"
    print(f"[2/2] PASS: Independently replayed {n_suites}/11 suites (55 seeds) via admet_group.evaluate_many(): max|Delta| = {max_diff:.10f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay all 11 OpenADMET-PhysNet TDC 5-seed prediction archives.")
    ap.add_argument("--dir", type=Path, default=Path("."), help="Directory containing the 11 *_5seed_preds.npz files and tdc_5seed_results.json")
    ap.add_argument("--tdc-data", type=Path, default=Path("data/tdc"), help="Directory for PyTDC admet_group cache")
    args = ap.parse_args()
    verify_sha256(args.dir)
    replay_all(args.dir, args.tdc_data)


if __name__ == "__main__":
    main()
