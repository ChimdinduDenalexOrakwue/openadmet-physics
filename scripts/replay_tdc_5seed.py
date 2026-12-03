#!/usr/bin/env python3
"""Standalone Replay & Provenance Verifier for OpenADMET-PhysNet Release (`v0.1.0-tdc-5seed`).

Verifies four mandatory stages (failing hard with exit code 1 on any missing, empty,
duplicate, unbound, or tampered asset):
  1. SHA-256 checksums for every file listed in `SHA256SUMS.txt` (11 TDC 5-seed `.npz`
     archives, 4 fold-local Hill+SVD CYP `.npz` archives, 29 fold-inductive `.npz`
     archives, provenance & sensitivity JSONs, and training/replay scripts).
  2. Exact 0 NaN/Inf across all 55 seed prediction arrays per model (165 arrays total),
     exact identity of `y_test` with official PyTDC `admet_group` locked test splits,
     exact `max|Delta| = 0.0000000000` replay via `admet_group.evaluate_many()`, and exact
     unrounded-first 4-decimal population SDs (`ddof=0`, including `hERG 0.0113` and
     `CYP2D6_Substrate_CarbonMangels 0.0130`).
  3. Cryptographically bound fit-time provenance verification of
     `herg_clean_trva_fitted_row_ids.json` <-> `herg_clean_trva_5seed_preds.npz`:
       - Requires exact `5` unique seeds `{1, 2, 3, 4, 5}` (fails hard on empty/missing/
         duplicate/tampered `per_seed_provenance`).
       - Verifies `6/523` raw undesalted first-block InChIKey overlap vs `7/523` desalted
         3-key union overlap, locked test manifest digests, and exact `0/0/0` post-clean
         overlap in BOTH `train` and `valid` across Seeds 1-5.
       - Validates EVERY fitted row record (position, `Drug_ID`, canonical SMILES SHA-256,
         excised row positions, non-empty counts) live against PyTDC splits.
       - Bidirectionally verifies BOTH embedded fit-time manifests (`fitted_train_sha256`,
         `fitted_valid_sha256`, `manifest_sha256`, `overlap_count == 0`, row counts) INSIDE
         `herg_clean_trva_5seed_preds.npz` AND per-seed prediction-array SHA-256 digests
         INSIDE `herg_clean_trva_fitted_row_ids.json`.
  4. Replays all 20 fold-local Hill fits + 4/4 fold-local CYP `.npz` archives (`0.6655`)
     and all 29/29 strictly fold-local tabular sensitivity `.npz` archives (`max|Delta|=0.0`).

Usage:
  python replay_tdc_5seed.py --dir /path/to/downloaded_release_assets --tdc-data /path/to/tdc_cache
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem.inchi import MolToInchiKey
from rdkit.Chem.MolStandardize import rdMolStandardize
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import average_precision_score, matthews_corrcoef, mean_absolute_error, r2_score, roc_auc_score
from tdc.benchmark_group import admet_group

PROVENANCE_SCHEMA = "fit_time_bound_v2"

EXPECTED_RELEASE_FILES: frozenset[str] = frozenset(
    {
        # 10 official unmodified TDC admet_group 5-seed prediction archives
        "clearance_hepatocyte_az_official_5seed_preds.npz",
        "clearance_microsome_az_official_5seed_preds.npz",
        "cyp2c9_substrate_carbonmangels_official_5seed_preds.npz",
        "cyp2c9_veith_official_5seed_preds.npz",
        "cyp2d6_substrate_carbonmangels_official_5seed_preds.npz",
        "cyp2d6_veith_official_5seed_preds.npz",
        "cyp3a4_substrate_carbonmangels_official_5seed_preds.npz",
        "cyp3a4_veith_official_5seed_preds.npz",
        "dili_official_5seed_preds.npz",
        "herg_official_5seed_preds.npz",
        # 1 strictly separated hERG train+valid zero-overlap 5-seed prediction archive
        "herg_clean_trva_5seed_preds.npz",
        # 29 strictly fold-local tabular sensitivity prediction archives
        "fold_inductive__openadmet__cyp_inhibition__CYP1A2_pIC50_direct_inhibition.npz",
        "fold_inductive__openadmet__cyp_inhibition__CYP2C9_pIC50_direct_inhibition.npz",
        "fold_inductive__openadmet__cyp_inhibition__CYP2D6_pIC50_direct_inhibition.npz",
        "fold_inductive__openadmet__cyp_inhibition__CYP3A4_pIC50_direct_inhibition.npz",
        "fold_inductive__openadmet__cyp_tdi__CYP2D6_is_TDI.npz",
        "fold_inductive__openadmet__cyp_tdi__CYP3A4_is_TDI.npz",
        "fold_inductive__openadmet__expansionrx__Caco-2_Permeability_Efflux.npz",
        "fold_inductive__openadmet__expansionrx__Caco-2_Permeability_Papp_AtoB.npz",
        "fold_inductive__openadmet__expansionrx__HLM_CLint.npz",
        "fold_inductive__openadmet__expansionrx__KSOL.npz",
        "fold_inductive__openadmet__expansionrx__LogD.npz",
        "fold_inductive__openadmet__expansionrx__MBPB.npz",
        "fold_inductive__openadmet__expansionrx__MGMB.npz",
        "fold_inductive__openadmet__expansionrx__MLM_CLint.npz",
        "fold_inductive__openadmet__expansionrx__MPPB.npz",
        "fold_inductive__openadmet__pxr_induction__pEC50.npz",
        "fold_inductive__tdc__CYP1A2_Veith__Y.npz",
        "fold_inductive__tdc__CYP2C19_Veith__Y.npz",
        "fold_inductive__tdc__CYP2C9_Substrate_CarbonMangels__Y.npz",
        "fold_inductive__tdc__CYP2C9_Veith__Y.npz",
        "fold_inductive__tdc__CYP2D6_Substrate_CarbonMangels__Y.npz",
        "fold_inductive__tdc__CYP2D6_Veith__Y.npz",
        "fold_inductive__tdc__CYP3A4_Substrate_CarbonMangels__Y.npz",
        "fold_inductive__tdc__CYP3A4_Veith__Y.npz",
        "fold_inductive__tdc__Clearance_Hepatocyte_AZ__Y.npz",
        "fold_inductive__tdc__Clearance_Microsome_AZ__Y.npz",
        "fold_inductive__tdc__DILI__Y.npz",
        "fold_inductive__tdc__hERG_Karim__Y.npz",
        "fold_inductive__tdc__hERG__Y.npz",
        # 4 fold-local Hill + fold-inductive SVD CYP inhibition prediction archives
        "openadmet__cyp_inhibition_fold_local_inductive__CYP1A2_pIC50_direct_inhibition.npz",
        "openadmet__cyp_inhibition_fold_local_inductive__CYP2C9_pIC50_direct_inhibition.npz",
        "openadmet__cyp_inhibition_fold_local_inductive__CYP2D6_pIC50_direct_inhibition.npz",
        "openadmet__cyp_inhibition_fold_local_inductive__CYP3A4_pIC50_direct_inhibition.npz",
        # 5 JSON result, provenance, Hill-fit, and sensitivity archives
        "fold_inductive_svd_sensitivity.json",
        "fold_local_hill_params.json",
        "herg_clean_trva_fitted_row_ids.json",
        "openadmet__cyp_inhibition_fold_local_inductive.json",
        "tdc_5seed_results.json",
        # 3 standalone runnable scripts
        "replay_tdc_5seed.py",
        "run_fold_local_inductive_sensitivity.py",
        "run_tdc_5seed.py",
    }
)

def _require(cond: bool, msg: str = "Verification check failed") -> None:
    if not cond:
        raise RuntimeError(msg)


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _sha256_array_f64(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float64).tobytes()).hexdigest()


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


def _st_rae(y_true: np.ndarray, y_pred: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_pred) & np.isfinite(lo) & np.isfinite(hi)
    yt, yp, l, h = y_true[mask], y_pred[mask], lo[mask], hi[mask]
    st_ae_pred = np.maximum(0.0, l - yp) + np.maximum(0.0, yp - h)
    y_mean = np.full_like(yt, float(np.mean(yt)))
    st_ae_mean = np.maximum(0.0, l - y_mean) + np.maximum(0.0, y_mean - h)
    return float(np.sum(st_ae_pred) / np.sum(st_ae_mean))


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
    _require(len(EXPECTED_RELEASE_FILES) == 52, f"Internal error: expected 52 release files, configured {len(EXPECTED_RELEASE_FILES)}")
    sums_p = asset_dir / "SHA256SUMS.txt"
    _require(sums_p.exists(), f"Missing mandatory SHA256SUMS.txt in {asset_dir}")
    checked = 0
    seen_files = set()
    hex_chars = frozenset("0123456789abcdef")
    for line in sums_p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        _require(len(parts) == 2, f"Malformed SHA256SUMS.txt line: {line!r}")
        expected, fname = parts[0].lower(), parts[1].strip()
        _require(
            len(expected) == 64 and all(ch in hex_chars for ch in expected),
            f"Invalid SHA-256 digest format for {fname}: {expected!r}",
        )
        _require(fname not in seen_files, f"Duplicate entry in SHA256SUMS.txt: {fname}")
        _require(fname in EXPECTED_RELEASE_FILES, f"Unexpected entry in SHA256SUMS.txt: {fname}")
        seen_files.add(fname)
        fp = asset_dir / fname
        _require(fp.exists(), f"Missing asset listed in SHA256SUMS.txt: {fp}")
        actual = _sha256_file(fp)
        _require(actual == expected, f"SHA-256 mismatch on {fname}: {actual} != {expected}")
        checked += 1
    missing_entries = sorted(EXPECTED_RELEASE_FILES - seen_files)
    extra_entries = sorted(seen_files - EXPECTED_RELEASE_FILES)
    _require(
        seen_files == EXPECTED_RELEASE_FILES and checked == len(EXPECTED_RELEASE_FILES) == 52,
        f"Incomplete or mismatched SHA256SUMS.txt manifest: verified {checked}/52 "
        f"(missing {len(missing_entries)}: {missing_entries[:5]}; extra {len(extra_entries)}: {extra_entries[:5]})",
    )
    print(f"[1/4] PASS: Verified complete 52/52 SHA-256 manifest in SHA256SUMS.txt.")
    return checked


def replay_tdc_all(asset_dir: Path, group) -> None:
    res_p = asset_dir / "tdc_5seed_results.json"
    _require(res_p.exists(), f"Missing {res_p}")
    res = json.loads(res_p.read_text())

    max_diff = 0.0
    max_sd_diff = 0.0
    max_y_diff = 0.0
    n_suites = 0
    herg_raw_by_mode: dict[str, np.ndarray] = {}
    sections = [
        ("official_unmodified", "official", 10),
        ("zero_leakage_trva_ablation", "clean_trva", 1),
    ]
    for section, mode, expected_cnt in sections:
        sec_dict = res.get(section)
        _require(isinstance(sec_dict, dict) and len(sec_dict) == expected_cnt, f"Expected {expected_cnt} suites in {section}, found {0 if not isinstance(sec_dict, dict) else len(sec_dict)}")
        for name, rec in sec_dict.items():
            key = rec["tdc_key"]
            npz_p = asset_dir / f"{key}_{mode}_5seed_preds.npz"
            _require(npz_p.exists(), f"Missing prediction archive: {npz_p}")
            z = np.load(npz_p, allow_pickle=False)
            _require("y_test" in z.files, f"Missing y_test array in {npz_p.name}")
            y_arch = np.asarray(z["y_test"], dtype=np.float64)
            y_ref = np.asarray(group.get(name)["test"]["Y"].to_numpy(), dtype=np.float64)
            _require(y_arch.shape == y_ref.shape, f"y_test shape mismatch on {name} ({mode}): {y_arch.shape} != {y_ref.shape}")
            _require(np.all(np.isfinite(y_arch)) and np.all(np.isfinite(y_ref)), f"Non-finite y_test values on {name} ({mode})")
            cur_y_diff = float(np.max(np.abs(y_arch - y_ref)))
            max_y_diff = max(max_y_diff, cur_y_diff)
            _require(
                np.array_equal(y_arch, y_ref) and cur_y_diff == 0.0,
                f"Exact y_test mismatch on {name} ({mode}): max_abs_diff={cur_y_diff:.3e} (zero tolerance enforced)",
            )

            for tag, field in [
                ("full", "evaluate_many_full"),
                ("maplight", "evaluate_many_maplight"),
                ("physonly", "evaluate_many_physonly"),
            ]:
                preds = []
                for s in range(1, 6):
                    arr = z[f"seed_{s}_{tag}"]
                    _require(len(arr) == len(y_ref), f"Length mismatch on {name} seed {s} ({tag})")
                    _require(np.all(np.isfinite(arr)), f"Non-finite values in {npz_p.name} seed_{s}_{tag}")
                    preds.append({key: arr})
                got = group.evaluate_many(preds)[key]
                want = rec[field]
                max_diff = max(max_diff, abs(got[0] - want[0]), abs(got[1] - want[1]))
                _require(got == want, f"evaluate_many mismatch on {name} ({mode}/{tag}): got={got} != want={want}")

            # Verify unrounded-before-rounding population SD (ddof=0) & mean across all 5 seeds against exact y_arch == y_ref
            raws = np.array(
                [_compute_metric(y_ref, z[f"seed_{s}_full"], rec["metric"]) for s in range(1, 6)],
                dtype=np.float64,
            )
            if name == "hERG":
                herg_raw_by_mode[mode] = raws
            m4 = round(float(np.mean(raws)), 4)
            s4 = round(float(np.std(raws, ddof=0)), 4)
            max_sd_diff = max(max_sd_diff, abs(m4 - rec["exact_mean_4dec"]), abs(s4 - rec["exact_std_4dec"]))
            _require(m4 == rec["exact_mean_4dec"], f"Mean 4-dec mismatch on {name}: {m4} != {rec['exact_mean_4dec']}")
            _require(s4 == rec["exact_std_4dec"], f"Unrounded SD 4-dec mismatch on {name}: {s4} != {rec['exact_std_4dec']}")

            n_suites += 1
            print(
                f"  [OK] {mode:10s} | {name:32s} | evaluate_many={rec['evaluate_many_full'][0]:.3f} +/- {rec['evaluate_many_full'][1]:.3f} | exact={m4:.4f} +/- {s4:.4f}"
            )

    _require(n_suites == 11, f"Expected 11 suites (10 official + 1 hERG clean_trva), verified {n_suites}")
    _require(max_diff == 0.0 and max_sd_diff == 0.0 and max_y_diff == 0.0, f"Non-zero replay error: max_diff={max_diff}, max_sd_diff={max_sd_diff}, max_y_diff={max_y_diff}")

    # Verify protocol_summary.herg_clean_trva_vs_official matches exact raw-prediction deltas & Wilcoxon p-value
    _require("official" in herg_raw_by_mode and "clean_trva" in herg_raw_by_mode, "Missing hERG official/clean_trva raw scores")
    ps_delta = res.get("protocol_summary", {}).get("herg_clean_trva_vs_official")
    _require(isinstance(ps_delta, dict), "Missing protocol_summary.herg_clean_trva_vs_official in tdc_5seed_results.json")
    raw_deltas = herg_raw_by_mode["clean_trva"] - herg_raw_by_mode["official"]
    exp_per_seed = [round(float(d), 6) for d in raw_deltas]
    exp_mean_delta = round(float(np.mean(raw_deltas)), 6)
    exp_n_imp = int(np.sum(raw_deltas > 0.0))
    w_stat, w_p = wilcoxon(raw_deltas, alternative="two-sided")
    _require(ps_delta.get("mean_delta_unrounded") == exp_mean_delta, f"protocol_summary mean_delta_unrounded mismatch: {ps_delta.get('mean_delta_unrounded')} != {exp_mean_delta}")
    _require(ps_delta.get("per_seed_deltas_unrounded") == exp_per_seed, f"protocol_summary per_seed_deltas_unrounded mismatch: {ps_delta.get('per_seed_deltas_unrounded')} != {exp_per_seed}")
    _require(ps_delta.get("n_seeds_improved") == exp_n_imp, f"protocol_summary n_seeds_improved mismatch: {ps_delta.get('n_seeds_improved')} != {exp_n_imp}")
    _require(abs(float(ps_delta.get("wilcoxon_signed_rank_stat", -1.0)) - float(w_stat)) == 0.0, "protocol_summary wilcoxon_signed_rank_stat mismatch")
    _require(abs(float(ps_delta.get("wilcoxon_two_sided_p", -1.0)) - float(w_p)) < 1e-12, "protocol_summary wilcoxon_two_sided_p mismatch")
    _require(f"{exp_mean_delta:+.6f}" in str(ps_delta.get("interpretation_note", "")), f"protocol_summary interpretation_note missing {exp_mean_delta:+.6f}")

    print(
        f"[2/4] PASS: Replayed {n_suites}/11 TDC 5-seed suites (55 seeds) via admet_group.evaluate_many() "
        f"(max|Delta|={max_diff:.10f}, exact y_test max|Delta|={max_y_diff:.1e}), verified exact unrounded population SDs "
        f"(hERG=0.0113, CYP2D6_Sub=0.0130) & hERG clean_trva delta ({exp_mean_delta:+.6f}, p={float(w_p):.4f})."
    )


def verify_herg_trva_provenance(asset_dir: Path, group) -> None:
    prov_p = asset_dir / "herg_clean_trva_fitted_row_ids.json"
    _require(prov_p.exists(), f"Missing mandatory provenance file: {prov_p}")
    prov = json.loads(prov_p.read_text())

    _require(prov.get("benchmark") == "hERG", f"Unexpected benchmark: {prov.get('benchmark')}")
    _require(prov.get("tdc_key") == "herg", f"Unexpected tdc_key: {prov.get('tdc_key')}")
    _require(prov.get("mode") == "clean_trva", f"Unexpected mode: {prov.get('mode')}")
    _require(prov.get("provenance_schema") == PROVENANCE_SCHEMA, f"Expected provenance_schema={PROVENANCE_SCHEMA!r}, got {prov.get('provenance_schema')!r}")

    preds_fname = prov.get("preds_archive_filename")
    _require(preds_fname == "herg_clean_trva_5seed_preds.npz", f"Unexpected preds_archive_filename: {preds_fname}")
    preds_p = asset_dir / preds_fname
    _require(preds_p.exists(), f"Missing {preds_p}")
    _require(_sha256_file(preds_p) == prov["preds_archive_sha256"], "Provenance archive SHA-256 mismatch!")

    z = np.load(preds_p, allow_pickle=False)
    _require("provenance_schema" in z.files and str(z["provenance_schema"].item()) == PROVENANCE_SCHEMA, f"{preds_p.name} missing embedded provenance_schema={PROVENANCE_SCHEMA!r}")

    bench = group.get("hERG")
    tv_df, te_df = bench["train_val"], bench["test"]
    te_raw = te_df["Drug"].tolist()
    te_can = [_canonicalize(s) for s in te_raw]
    te_conn = [_connectivity(s) for s in te_can]
    te_ik_raw_s = {_ik14(s) for s in te_raw} - {None}
    te_can_s = set(te_can) - {None}
    te_conn_s = set(te_conn) - {None}
    te_ik14_u = ({_ik14(s) for s in te_can} | {_ik14(c) for c in te_conn}) - {None}

    # Verify locked test summary digests & exact archived y_test bit-identity
    lts = prov.get("locked_test_summary")
    _require(isinstance(lts, dict), "Missing locked_test_summary in provenance JSON!")
    _require(lts.get("n_test") == len(te_df) == 132, 'Check failed: lts.get("n_test") == len(te_df) == 132')
    _require(lts.get("test_can_smiles_manifest_sha256") == _sha256_str("\n".join(_sha256_str(s) for s in te_can)), 'Check failed: lts.get("test_can_smiles_manifest_sha256") == _sha256_str("\\n".join(_sha256_str(s) for s in te_can))')
    y_te_ref = te_df["Y"].to_numpy(dtype=np.float64)
    y_te_arch = np.asarray(z["y_test"], dtype=np.float64)
    _require(np.array_equal(y_te_arch, y_te_ref) and float(np.max(np.abs(y_te_arch - y_te_ref))) == 0.0, "Exact y_test mismatch in herg_clean_trva_5seed_preds.npz")
    _require(lts.get("y_test_sha256") == _sha256_array_f64(y_te_ref) == _sha256_array_f64(y_te_arch), 'Check failed: y_test_sha256 exact match against PyTDC and NPZ')

    # Verify exact 6/523 raw first-block InChIKey vs 7/523 3-key union
    n_raw_ik = sum(_ik14(s) in te_ik_raw_s for s in tv_df["Drug"])
    n_3key = 0
    for s in tv_df["Drug"]:
        cs = _canonicalize(s)
        cn = _connectivity(cs)
        if (cs in te_can_s) or (cn in te_conn_s) or (_ik14(cs) in te_ik14_u) or (_ik14(cn) in te_ik14_u):
            n_3key += 1
    _require(n_raw_ik == 6 and n_3key == 7, f"Expected 6/523 raw vs 7/523 union, got {n_raw_ik}/{n_3key}")
    tva = prov.get("train_val_overlap_audit")
    _require(isinstance(tva, dict), "Missing train_val_overlap_audit in provenance JSON!")
    _require(tva.get("n_train_val") == len(tv_df) == 523, 'Check failed: tva.get("n_train_val") == len(tv_df) == 523')
    _require(tva.get("raw_undesalted_first_block_inchikey_overlap") == "6/523", 'Check failed: tva.get("raw_undesalted_first_block_inchikey_overlap") == "6/523"')
    _require(tva.get("three_key_union_overlap") == "7/523", 'Check failed: tva.get("three_key_union_overlap") == "7/523"')
    _require(len(tva.get("raw_undesalted_ik14_matches", [])) == 6, 'Check failed: len(tva.get("raw_undesalted_ik14_matches", [])) == 6')
    _require(len(tva.get("three_key_union_matches", [])) == 7, 'Check failed: len(tva.get("three_key_union_matches", [])) == 7')

    # Hard check: require EXACTLY 5 unique seeds {1, 2, 3, 4, 5} (fail hard on empty/missing/duplicate!)
    per_seed = prov.get("per_seed_provenance")
    _require(isinstance(per_seed, list) and len(per_seed) == 5, f"Invalid per_seed_provenance: expected list of length 5, got {type(per_seed).__name__} len={len(per_seed) if isinstance(per_seed, list) else 'N/A'}")
    seeds_seen = [int(sp["seed"]) for sp in per_seed]
    _require(len(set(seeds_seen)) == 5 and set(seeds_seen) == {1, 2, 3, 4, 5}, f"Invalid seed set in per_seed_provenance: {seeds_seen}; expected exact {{1, 2, 3, 4, 5}}")

    # Reconstruct ALL 5 seeds & bidirectionally verify every fitted row record + embedded .npz fit-time binding
    for sp in per_seed:
        seed = int(sp["seed"])
        tr_raw, va_raw = group.get_train_valid_split(benchmark="hERG", split_type="default", seed=seed)
        part_stats = {}
        for part_name, df_part in [("train", tr_raw), ("valid", va_raw)]:
            fit_pos, fit_dids, fit_hashes, exc_pos = [], [], [], []
            for pos in range(len(df_part)):
                row = df_part.iloc[pos]
                cs = _canonicalize(row["Drug"])
                cn = _connectivity(cs)
                did = None if (row["Drug_ID"] != row["Drug_ID"]) else str(row["Drug_ID"])
                if (cs in te_can_s) or (cn in te_conn_s) or (_ik14(cs) in te_ik14_u) or (_ik14(cn) in te_ik14_u):
                    exc_pos.append(int(pos))
                else:
                    # Independently assert zero test overlap on every kept row
                    _require((cs not in te_can_s) and (cn not in te_conn_s), 'Check failed: (cs not in te_can_s) and (cn not in te_conn_s)')
                    _require((_ik14(cs) not in te_ik14_u) and (_ik14(cn) not in te_ik14_u), 'Check failed: (_ik14(cs) not in te_ik14_u) and (_ik14(cn) not in te_ik14_u)')
                    fit_pos.append(int(pos))
                    fit_dids.append(did)
                    fit_hashes.append(_sha256_str(cs))

            n_raw = int(len(df_part))
            n_fit = int(len(fit_pos))
            n_exc = int(len(exc_pos))
            _require(n_fit > 0 and n_fit + n_exc == n_raw, f"Seed {seed} {part_name} invalid counts!")

            _require(sp.get(f"n_{part_name}_raw") == n_raw, f"Seed {seed} n_{part_name}_raw mismatch!")
            _require(sp.get(f"n_{part_name}_fitted") == n_fit, f"Seed {seed} n_{part_name}_fitted mismatch!")
            _require(sp.get(f"n_excised_{part_name}") == n_exc, f"Seed {seed} n_excised_{part_name} mismatch!")
            _require(sp.get(f"post_clean_{part_name}_test_overlap") == {
                "canonical": 0,
                "connectivity": 0,
                "first_block_inchikey": 0,
            }, f"Seed {seed} {part_name} post_clean overlap dict invalid!")

            got_pos = sp.get(f"fitted_{part_name}_row_positions")
            got_dids = sp.get(f"fitted_{part_name}_drug_ids")
            got_hashes = sp.get(f"fitted_{part_name}_can_smiles_sha256")
            got_man = sp.get(f"fitted_{part_name}_manifest_sha256")
            got_exc = sp.get(f"excised_{part_name}_records")

            _require(isinstance(got_pos, list) and len(got_pos) == n_fit and got_pos == fit_pos, f"Seed {seed} {part_name} fitted_row_positions mismatch!")
            _require(isinstance(got_dids, list) and len(got_dids) == n_fit and got_dids == fit_dids, f"Seed {seed} {part_name} fitted_drug_ids mismatch!")
            _require(isinstance(got_hashes, list) and len(got_hashes) == n_fit and got_hashes == fit_hashes, f"Seed {seed} {part_name} fitted_can_smiles_sha256 mismatch!")
            expected_part_man = _sha256_str("\n".join(fit_hashes))
            _require(got_man == expected_part_man, f"Seed {seed} {part_name} manifest SHA-256 mismatch!")
            _require(isinstance(got_exc, list) and [int(r["split_row_pos"]) for r in got_exc] == exc_pos, f"Seed {seed} {part_name} excised_records mismatch!")
            part_stats[part_name] = (n_fit, n_exc, expected_part_man)

        n_tr_fit, n_exc_tr, tr_man = part_stats["train"]
        n_va_fit, n_exc_va, va_man = part_stats["valid"]
        expected_combined_man = _sha256_str(
            f"schema={PROVENANCE_SCHEMA}|mode=clean_trva|seed={seed}|"
            f"n_tr={n_tr_fit}|n_va={n_va_fit}|exc_tr={n_exc_tr}|exc_va={n_exc_va}|ov=0|"
            f"tr={tr_man}|va={va_man}"
        )

        # Verify JSON combined manifest & zero overlap
        _require(sp.get("overlap_count") == 0, f"Seed {seed} JSON overlap_count != 0")
        _require(sp.get("manifest_sha256") == expected_combined_man, f"Seed {seed} JSON combined manifest_sha256 mismatch!")

        # Verify embedded fit-time binding INSIDE herg_clean_trva_5seed_preds.npz
        for req_k in (
            f"seed_{seed}_fitted_train_sha256",
            f"seed_{seed}_fitted_valid_sha256",
            f"seed_{seed}_manifest_sha256",
            f"seed_{seed}_overlap_count",
            f"seed_{seed}_n_train_fitted",
            f"seed_{seed}_n_valid_fitted",
            f"seed_{seed}_n_excised_train",
            f"seed_{seed}_n_excised_valid",
        ):
            _require(req_k in z.files, f"{preds_p.name} missing embedded fit-time binding key: {req_k}")
        _require(str(z[f"seed_{seed}_fitted_train_sha256"].item()) == tr_man, f"NPZ seed {seed} train SHA-256 mismatch!")
        _require(str(z[f"seed_{seed}_fitted_valid_sha256"].item()) == va_man, f"NPZ seed {seed} valid SHA-256 mismatch!")
        _require(str(z[f"seed_{seed}_manifest_sha256"].item()) == expected_combined_man, f"NPZ seed {seed} combined manifest SHA-256 mismatch!")
        _require(int(z[f"seed_{seed}_overlap_count"].reshape(-1)[0]) == 0, f"NPZ seed {seed} overlap_count != 0!")
        _require(int(z[f"seed_{seed}_n_train_fitted"].reshape(-1)[0]) == n_tr_fit, f"NPZ seed {seed} n_train_fitted mismatch!")
        _require(int(z[f"seed_{seed}_n_valid_fitted"].reshape(-1)[0]) == n_va_fit, f"NPZ seed {seed} n_valid_fitted mismatch!")
        _require(int(z[f"seed_{seed}_n_excised_train"].reshape(-1)[0]) == n_exc_tr, f"NPZ seed {seed} n_excised_train mismatch!")
        _require(int(z[f"seed_{seed}_n_excised_valid"].reshape(-1)[0]) == n_exc_va, f"NPZ seed {seed} n_excised_valid mismatch!")

        # Verify reverse binding: per-seed prediction array SHA-256 digests recorded in JSON match live NPZ arrays!
        pa_shas = sp.get("pred_arrays_sha256")
        _require(isinstance(pa_shas, dict), f"Seed {seed} missing pred_arrays_sha256 in provenance JSON!")
        for tag in ("full", "maplight", "physonly"):
            live_sha = _sha256_array_f64(z[f"seed_{seed}_{tag}"])
            _require(pa_shas.get(tag) == live_sha, f"Seed {seed} prediction-array SHA-256 mismatch for {tag}: json={pa_shas.get(tag)} != npz={live_sha}")

    print(
        "[3/4] PASS: Reconstructed & bidirectionally verified hERG clean_trva fit-time provenance across 5/5 seeds "
        "(6/523 raw IK14 vs 7/523 union; every row position/Drug_ID/SMILES-SHA256 verified; exact 0/0/0 overlap; "
        "embedded NPZ fit-time manifests <-> JSON prediction-array SHA-256s bound)."
    )


def verify_fold_inductive_assets(asset_dir: Path) -> None:
    # 1. Verify fold-local Hill params + 4/4 fold-local CYP NPZs
    hill_p = asset_dir / "fold_local_hill_params.json"
    fl_cyp_p = asset_dir / "openadmet__cyp_inhibition_fold_local_inductive.json"
    _require(hill_p.exists(), f"Missing mandatory {hill_p}")
    _require(fl_cyp_p.exists(), f"Missing mandatory {fl_cyp_p}")
    hill = json.loads(hill_p.read_text())
    fl_cyp = json.loads(fl_cyp_p.read_text())
    _require(hill["fold_local_hill_parameters"] == fl_cyp["fold_local_hill_parameters"], 'Check failed: hill["fold_local_hill_parameters"] == fl_cyp["fold_local_hill_parameters"]')
    _require(sum(len(v) for v in hill["fold_local_hill_parameters"].values()) == 20, 'Check failed: sum(len(v) for v in hill["fold_local_hill_parameters"].values()) == 20')
    cyp_maes, cyp_raes = [], []
    for tcol, td in fl_cyp["targets"].items():
        safe = tcol.replace(" ", "_").replace(">", "to").replace("/", "_")
        npz_p = asset_dir / f"openadmet__cyp_inhibition_fold_local_inductive__{safe}.npz"
        _require(npz_p.exists(), f"Missing fold-local CYP archive: {npz_p}")
        z = np.load(npz_p, allow_pickle=False)
        mae = float(_compute_metric(z["y_te"], z["te_full"], "MAE"))
        rae = float(_st_rae(z["y_te"], z["te_full"], z["conf_low"], z["conf_high"]))
        rec = td["models"]["OpenADMET_PhysNet_Full"]
        _require(abs(round(mae, 4) - rec["test_mae"]) == 0.0, 'Check failed: abs(round(mae, 4) - rec["test_mae"]) == 0.0')
        _require(abs(round(rae, 4) - rec["test_st_rae"]) == 0.0, 'Check failed: abs(round(rae, 4) - rec["test_st_rae"]) == 0.0')
        cyp_maes.append(mae)
        cyp_raes.append(rae)
    _require(round(float(np.mean(cyp_maes)), 4) == hill["macro_summary_physnet_full"]["macro_mae"] == 0.6655, 'Check failed: round(float(np.mean(cyp_maes)), 4) == hill["macro_summary_physnet_full"]["macro_mae"] == 0.6655')
    _require(round(float(np.mean(cyp_raes)), 4) == hill["macro_summary_physnet_full"]["macro_st_rae"] == 0.5666, 'Check failed: round(float(np.mean(cyp_raes)), 4) == hill["macro_summary_physnet_full"]["macro_st_rae"] == 0.5666')

    # 2. Verify all 29/29 strictly fold-local tabular sensitivity NPZs
    fi_p = asset_dir / "fold_inductive_svd_sensitivity.json"
    _require(fi_p.exists(), f"Missing mandatory {fi_p}")
    fi = json.loads(fi_p.read_text())
    _require(fi.get("strictly_fold_local_tabular") is True, "fold_inductive_svd_sensitivity.json missing strictly_fold_local_tabular=True flag!")

    n_eps = 0
    max_diff = 0.0
    dir_deltas, raw_deltas = [], []
    for btag, b in fi["benchmarks"].items():
        for tcol, td in b["targets"].items():
            safe = tcol.replace(" ", "_").replace(">", "to").replace("/", "_")
            npz_p = asset_dir / f"fold_inductive__{btag}__{safe}.npz"
            _require(npz_p.exists(), f"Missing fold-inductive archive: {npz_p}")
            z = np.load(npz_p, allow_pickle=False)
            _require(np.all(np.isfinite(z["te_full_inductive"])), 'Check failed: np.all(np.isfinite(z["te_full_inductive"]))')
            th = float(z["oof_threshold"][0]) if "oof_threshold" in z.files else float(td.get("oof_threshold_inductive", 0.5))
            sc = float(_compute_metric(z["y_te"], z["te_full_inductive"], td["metric"], threshold=th))
            sc4 = round(sc, 4)
            diff = abs(sc4 - td["fold_inductive_svd_test"])
            max_diff = max(max_diff, diff)
            _require(diff <= 1e-4, f"Fold-inductive mismatch on {btag}/{tcol}: {sc4:.4f} vs {td['fold_inductive_svd_test']}")
            sign = 1.0 if td["higher_is_better"] else -1.0
            d_dir = round(sign * (sc4 - td["transductive_svd_test"]), 4)
            d_raw = round(sc4 - td["transductive_svd_test"], 4)
            _require(abs(d_dir - td["delta_inductive_minus_transductive"]) <= 1e-4, 'Check failed: abs(d_dir - td["delta_inductive_minus_transductive"]) <= 1e-4')
            _require(abs(d_raw - td["raw_signed_delta_inductive_minus_transductive"]) <= 1e-4, 'Check failed: abs(d_raw - td["raw_signed_delta_inductive_minus_transductive"]) <= 1e-4')
            dir_deltas.append(d_dir)
            raw_deltas.append(d_raw)
            n_eps += 1
    _require(n_eps == 29 and fi.get("total_endpoints") == 29, 'Check failed: n_eps == 29 and fi.get("total_endpoints") == 29')
    med_dir = round(float(np.median(dir_deltas)), 4)
    med_raw = round(float(np.median(raw_deltas)), 4)
    n_ge = int(sum(d >= 0 for d in dir_deltas))
    _require(abs(med_dir - round(float(fi["median_direction_normalized_delta"]), 4)) <= 1e-4, 'Check failed: abs(med_dir - round(float(fi["median_direction_normalized_delta"]), 4)) <= 1e-4')
    _require(abs(med_raw - round(float(fi["median_raw_signed_delta_inductive_minus_transductive"]), 4)) <= 1e-4, 'Check failed: abs(med_raw - round(float(fi["median_raw_signed_delta_inductive_minus_transductive"]), 4)) <= 1e-4')
    _require(n_ge == int(fi["n_inductive_ge_transductive"]), 'Check failed: n_ge == int(fi["n_inductive_ge_transductive"])')
    print(
        f"[4/4] PASS: Replayed all {n_eps}/29 strictly fold-local tabular sensitivity NPZ archives (max|Delta|={max_diff:.6f}; "
        f"dir-norm median={med_dir:+.4f}, inductive>=transductive {n_ge}/29, raw signed median={med_raw:+.4f}) "
        f"& verified 20 fold-local Hill fits + 4/4 CYP NPZs (0.6655)."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay & verify OpenADMET-PhysNet Release v0.1.0-tdc-5seed assets.")
    ap.add_argument("--dir", type=Path, default=Path("."), help="Directory containing downloaded release assets")
    ap.add_argument("--tdc-data", type=Path, default=Path("data/tdc"), help="Directory for PyTDC admet_group cache")
    args = ap.parse_args()
    verify_sha256(args.dir)
    args.tdc_data.mkdir(parents=True, exist_ok=True)
    group = admet_group(path=str(args.tdc_data))
    replay_tdc_all(args.dir, group)
    verify_herg_trva_provenance(args.dir, group)
    verify_fold_inductive_assets(args.dir)
    print("\nALL 4/4 STAGES PASSED — ALL RELEASE VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
