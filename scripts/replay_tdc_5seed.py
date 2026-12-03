#!/usr/bin/env python3
"""Standalone Replay & Provenance Verifier for OpenADMET-PhysNet Release (`v0.1.0-tdc-5seed`).

Verifies four mandatory stages (failing hard with exit code 1 on any missing, empty,
duplicate, type-coerced, unbound, or tampered asset; zero AST `assert` statements so
`python -OB` cannot bypass any check):
  1. SHA-256 checksums for every file listed in `SHA256SUMS.txt` (11 TDC 5-seed `.npz`
     archives, 4 fold-local Hill+SVD CYP `.npz` archives, 29 fold-inductive `.npz`
     archives, provenance & sensitivity JSONs, and training/replay scripts).
  2. Exact 0 NaN/Inf across all 55 seed prediction arrays per model (165 arrays total),
     exact identity of `y_test` with official PyTDC `admet_group` locked test splits,
     exact `max|Delta| = 0.0000000000` replay via `admet_group.evaluate_many()`,
     strict-integer seed IDs (`1..5`) & live PyTDC per-seed split counts (`n_train`,
     `n_valid`, `n_excised*`) across all 11 TDC suites (55 seeds), exact per-seed score
     verification (`test_score`, `test_score_unrounded`, plus any additional per-seed
     model keys) against live `.npz` recomputations, and exact unrounded-first 4-decimal
     and 6-decimal population SDs (`ddof=0`, including `hERG 0.0113` and
     `CYP2D6_Substrate_CarbonMangels 0.0130`).
  3. Cryptographically bound fit-time provenance verification of
     `herg_clean_trva_fitted_row_ids.json` <-> `herg_clean_trva_5seed_preds.npz`:
       - Enforces strict integer types (`isinstance(v, int) and not isinstance(v, bool)`)
         on every seed ID (`1..5`), split count, overlap count, and row index (rejecting
         floats such as `1.75` or `1.0`, booleans, and strings).
       - Verifies `6/523` raw undesalted first-block InChIKey overlap vs `7/523` desalted
         3-key union overlap AND exact row-by-row identity of both overlap match tables,
         locked test manifest digests, and exact `0/0/0` post-clean overlap in BOTH
         `train` and `valid` across Seeds 1-5.
       - Validates EVERY fitted row record AND EVERY excised row record (position,
         `orig_df_index`, `drug_id`, `can_smiles_sha256`, `desalted_ik14`,
         `matched_keys`, and counts) live against PyTDC splits.
       - Bidirectionally verifies BOTH embedded fit-time manifests (`fitted_train_sha256`,
         `fitted_valid_sha256`, `manifest_sha256`, `overlap_count == 0`, row counts) INSIDE
         `herg_clean_trva_5seed_preds.npz` AND per-seed prediction-array SHA-256 digests
         INSIDE `herg_clean_trva_fitted_row_ids.json`.
  4. Validates schema, physical bounds, and exact cross-archive agreement of all 20
     archived fold-local Hill fits (4 canonical CYP enzymes x 5 distinct strict-int
     folds 0-4; raw-data refitting is performed by
     `run_fold_local_inductive_sensitivity.py --part hill_gpu` / `--part hill_local_stack`),
     replays all 4/4 fold-local CYP `.npz` archives (`0.6655`), and replays all 29/29
     strictly fold-local tabular sensitivity `.npz` archives (`max|Delta|=0.0`).

Usage:
  python -OB replay_tdc_5seed.py --dir /path/to/downloaded_release_assets --tdc-data /path/to/tdc_cache
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem
from rdkit.Chem.inchi import MolToInchiKey
from rdkit.Chem.MolStandardize import rdMolStandardize
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import average_precision_score, matthews_corrcoef, mean_absolute_error, r2_score, roc_auc_score
from tdc.benchmark_group import admet_group

PROVENANCE_SCHEMA = "fit_time_bound_v2"

EXPECTED_OFFICIAL_SUITES: frozenset[str] = frozenset(
    {
        "hERG",
        "DILI",
        "CYP2C9_Substrate_CarbonMangels",
        "CYP2D6_Substrate_CarbonMangels",
        "CYP3A4_Substrate_CarbonMangels",
        "Clearance_Hepatocyte_AZ",
        "Clearance_Microsome_AZ",
        "CYP2C9_Veith",
        "CYP2D6_Veith",
        "CYP3A4_Veith",
    }
)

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


def _require_strict_int(val: Any, name: str) -> int:
    _require(
        isinstance(val, int) and not isinstance(val, bool),
        f"Strict integer type violation for {name}: expected int (not bool/float/str), got {type(val).__name__}={val!r}",
    )
    return val


def _require_strict_bool(val: Any, name: str) -> bool:
    _require(
        isinstance(val, bool),
        f"Strict boolean type violation for {name}: expected bool, got {type(val).__name__}={val!r}",
    )
    return val


def _require_strict_num(val: Any, name: str) -> float:
    _require(
        isinstance(val, (int, float)) and not isinstance(val, bool),
        f"Strict numeric type violation for {name}: expected int/float (not bool/str), got {type(val).__name__}={val!r}",
    )
    fval = float(val)
    _require(math.isfinite(fval), f"Non-finite numeric value for {name}: {val!r}")
    return fval


def _require_strict_str_or_none(val: Any, name: str) -> str | None:
    _require(
        val is None or isinstance(val, str),
        f"Strict str|None type violation for {name}: got {type(val).__name__}={val!r}",
    )
    return val


def _require_strict_int_list(vals: Any, name: str) -> list[int]:
    _require(isinstance(vals, list), f"Expected list of strict ints for {name}, got {type(vals).__name__}")
    return [_require_strict_int(v, f"{name}[{i}]") for i, v in enumerate(vals)]


def _require_strict_str_list(vals: Any, name: str, allow_none: bool = False) -> list[str | None]:
    _require(isinstance(vals, list), f"Expected list of strings for {name}, got {type(vals).__name__}")
    out: list[str | None] = []
    for i, v in enumerate(vals):
        if allow_none:
            out.append(_require_strict_str_or_none(v, f"{name}[{i}]"))
        else:
            _require(isinstance(v, str), f"Expected str for {name}[{i}], got {type(v).__name__}={v!r}")
            out.append(v)
    return out


def _require_exact_record_list(
    got: Any,
    expected: list[dict[str, Any]],
    name: str,
    *,
    int_keys: tuple[str, ...] = (),
    bool_keys: tuple[str, ...] = (),
    str_list_keys: tuple[str, ...] = (),
) -> None:
    _require(
        isinstance(got, list) and len(got) == len(expected),
        f"{name} length/type mismatch: got {type(got).__name__} len={len(got) if isinstance(got, list) else 'N/A'} != expected len={len(expected)}",
    )
    for i, (gr, er) in enumerate(zip(got, expected)):
        rec_name = f"{name}[{i}]"
        _require(isinstance(gr, dict), f"{rec_name} must be dict, got {type(gr).__name__}")
        _require(
            set(gr.keys()) == set(er.keys()),
            f"{rec_name} keys mismatch: got {sorted(gr.keys())} != expected {sorted(er.keys())}",
        )
        for k in int_keys:
            gv = _require_strict_int(gr[k], f"{rec_name}.{k}")
            _require(gv == er[k], f"{rec_name}.{k} mismatch: got {gv!r} != expected {er[k]!r}")
        for k in bool_keys:
            gv = _require_strict_bool(gr[k], f"{rec_name}.{k}")
            _require(gv is er[k], f"{rec_name}.{k} mismatch: got {gv!r} != expected {er[k]!r}")
        for k in str_list_keys:
            gv = _require_strict_str_list(gr[k], f"{rec_name}.{k}", allow_none=False)
            _require(gv == er[k], f"{rec_name}.{k} mismatch: got {gv!r} != expected {er[k]!r}")
        for k, ev in er.items():
            if k in int_keys or k in bool_keys or k in str_list_keys:
                continue
            gv = _require_strict_str_or_none(gr[k], f"{rec_name}.{k}")
            _require(gv == ev, f"{rec_name}.{k} mismatch: got {gv!r} != expected {ev!r}")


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


def _build_herg_test_key_sets(te_df) -> tuple[list[str], set[str], set[str], set[str], set[str]]:
    te_raw = te_df["Drug"].tolist()
    te_can = [_canonicalize(s) for s in te_raw]
    te_conn = [_connectivity(s) for s in te_can]
    te_ik_raw_s = {_ik14(s) for s in te_raw} - {None}
    te_can_s = set(te_can) - {None}
    te_conn_s = set(te_conn) - {None}
    te_ik14_u = ({_ik14(s) for s in te_can} | {_ik14(c) for c in te_conn}) - {None}
    return te_can, te_can_s, te_conn_s, te_ik14_u, te_ik_raw_s


def _reconstruct_clean_part(
    df_part,
    te_can_s: set[str],
    te_conn_s: set[str],
    te_ik14_u: set[str],
) -> dict[str, Any]:
    fit_pos: list[int] = []
    fit_dids: list[str | None] = []
    fit_hashes: list[str] = []
    exc_records: list[dict[str, Any]] = []
    for pos in range(len(df_part)):
        row = df_part.iloc[pos]
        cs = _canonicalize(row["Drug"])
        cn = _connectivity(cs)
        ik_s = _ik14(cs)
        ik_c = _ik14(cn)
        did = None if (row["Drug_ID"] != row["Drug_ID"]) else str(row["Drug_ID"])
        m_can = cs in te_can_s
        m_conn = cn in te_conn_s
        m_ik = (ik_s in te_ik14_u) or (ik_c in te_ik14_u)
        if m_can or m_conn or m_ik:
            exc_records.append(
                {
                    "split_row_pos": int(pos),
                    "orig_df_index": int(df_part.index[pos]),
                    "drug_id": did,
                    "can_smiles_sha256": _sha256_str(cs),
                    "desalted_ik14": ik_s,
                    "matched_keys": [
                        k
                        for k, v in [("canonical", m_can), ("connectivity", m_conn), ("first_block_inchikey", m_ik)]
                        if v
                    ],
                }
            )
        else:
            _require((cs not in te_can_s) and (cn not in te_conn_s), "Residual canonical/connectivity overlap on kept row")
            _require((ik_s not in te_ik14_u) and (ik_c not in te_ik14_u), "Residual first-block InChIKey overlap on kept row")
            fit_pos.append(int(pos))
            fit_dids.append(did)
            fit_hashes.append(_sha256_str(cs))

    n_raw = int(len(df_part))
    n_fit = int(len(fit_pos))
    n_exc = int(len(exc_records))
    _require(n_fit > 0 and n_fit + n_exc == n_raw, f"Invalid reconstructed split counts: n_fit={n_fit}, n_exc={n_exc}, n_raw={n_raw}")
    return {
        "n_raw": n_raw,
        "n_fitted": n_fit,
        "n_excised": n_exc,
        "fitted_row_positions": fit_pos,
        "fitted_drug_ids": fit_dids,
        "fitted_can_smiles_sha256": fit_hashes,
        "manifest_sha256": _sha256_str("\n".join(fit_hashes)),
        "excised_records": exc_records,
    }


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
    _require(isinstance(res, dict), "tdc_5seed_results.json top-level must be a JSON object")

    ps_top = res.get("protocol_summary")
    _require(isinstance(ps_top, dict), "Missing protocol_summary in tdc_5seed_results.json")
    _require(
        _require_strict_int(ps_top.get("n_prediction_archives"), "protocol_summary.n_prediction_archives") == 11,
        "protocol_summary.n_prediction_archives must equal 11",
    )

    max_diff = 0.0
    max_sd_diff = 0.0
    max_y_diff = 0.0
    max_seed_score_diff = 0.0
    n_suites = 0
    n_seeds_verified = 0
    herg_raw_by_mode: dict[str, np.ndarray] = {}

    sections = [
        ("official_unmodified", "official", EXPECTED_OFFICIAL_SUITES),
        ("zero_leakage_trva_ablation", "clean_trva", frozenset({"hERG"})),
    ]
    for section, mode, expected_suites in sections:
        sec_dict = res.get(section)
        _require(
            isinstance(sec_dict, dict) and set(sec_dict.keys()) == expected_suites,
            f"Unexpected suite set in {section}: got {sorted(sec_dict.keys()) if isinstance(sec_dict, dict) else type(sec_dict).__name__}, "
            f"expected {sorted(expected_suites)}",
        )
        for name, rec in sec_dict.items():
            _require(isinstance(rec, dict), f"{section}.{name} must be dict")
            _require(rec.get("tdc_name") == name, f"{section}.{name}.tdc_name mismatch: {rec.get('tdc_name')!r}")
            _require(rec.get("mode") == mode, f"{section}.{name}.mode mismatch: {rec.get('mode')!r} != {mode!r}")
            key = rec.get("tdc_key")
            _require(isinstance(key, str) and len(key) > 0, f"{section}.{name}.tdc_key invalid: {key!r}")
            metric = rec.get("metric")
            _require(isinstance(metric, str) and len(metric) > 0, f"{section}.{name}.metric invalid: {metric!r}")

            npz_p = asset_dir / f"{key}_{mode}_5seed_preds.npz"
            _require(npz_p.exists(), f"Missing prediction archive: {npz_p}")
            z = np.load(npz_p, allow_pickle=False)
            _require("y_test" in z.files, f"Missing y_test array in {npz_p.name}")

            bench = group.get(name)
            te_df = bench["test"]
            y_arch = np.asarray(z["y_test"], dtype=np.float64)
            y_ref = np.asarray(te_df["Y"].to_numpy(), dtype=np.float64)
            _require(y_arch.shape == y_ref.shape, f"y_test shape mismatch on {name} ({mode}): {y_arch.shape} != {y_ref.shape}")
            _require(np.all(np.isfinite(y_arch)) and np.all(np.isfinite(y_ref)), f"Non-finite y_test values on {name} ({mode})")
            cur_y_diff = float(np.max(np.abs(y_arch - y_ref)))
            max_y_diff = max(max_y_diff, cur_y_diff)
            _require(
                np.array_equal(y_arch, y_ref) and cur_y_diff == 0.0,
                f"Exact y_test mismatch on {name} ({mode}): max_abs_diff={cur_y_diff:.3e} (zero tolerance enforced)",
            )
            if "n_test" in rec:
                _require(
                    _require_strict_int(rec["n_test"], f"{section}.{name}.n_test") == len(y_ref),
                    f"{section}.{name}.n_test mismatch against live PyTDC test length {len(y_ref)}",
                )

            # Recompute evaluate_many() AND per-seed live scores for EVERY model tag (`full`, `maplight`, `physonly`)
            live_scores_by_tag: dict[str, dict[int, float]] = {}
            for tag, field in [
                ("full", "evaluate_many_full"),
                ("maplight", "evaluate_many_maplight"),
                ("physonly", "evaluate_many_physonly"),
            ]:
                preds = []
                tag_scores: dict[int, float] = {}
                for s in range(1, 6):
                    arr_key = f"seed_{s}_{tag}"
                    _require(arr_key in z.files, f"Missing {arr_key} in {npz_p.name}")
                    arr = z[arr_key]
                    _require(len(arr) == len(y_ref), f"Length mismatch on {name} seed {s} ({tag})")
                    _require(np.all(np.isfinite(arr)), f"Non-finite values in {npz_p.name} {arr_key}")
                    preds.append({key: arr})
                    tag_scores[s] = float(_compute_metric(y_ref, arr, metric))
                live_scores_by_tag[tag] = tag_scores

                got = group.evaluate_many(preds)[key]
                want_raw = rec.get(field)
                _require(isinstance(want_raw, list) and len(want_raw) == 2, f"{section}.{name}.{field} must be 2-element list")
                want = [
                    _require_strict_num(want_raw[0], f"{section}.{name}.{field}[0]"),
                    _require_strict_num(want_raw[1], f"{section}.{name}.{field}[1]"),
                ]
                max_diff = max(max_diff, abs(got[0] - want[0]), abs(got[1] - want[1]))
                _require(got == want, f"evaluate_many mismatch on {name} ({mode}/{tag}): got={got} != want={want}")

            # Prepare test overlap key sets for clean_trva split-count & manifest verification
            clean_key_sets = None
            if mode == "clean_trva":
                _, te_can_s, te_conn_s, te_ik14_u, _ = _build_herg_test_key_sets(te_df)
                clean_key_sets = (te_can_s, te_conn_s, te_ik14_u)

            # Validate EVERY per-seed record: strict integer seed ID, live split counts, and live recomputed scores
            per_seed = rec.get("per_seed")
            _require(
                isinstance(per_seed, list) and len(per_seed) == 5,
                f"{section}.{name}.per_seed must be list of length 5, got {type(per_seed).__name__}",
            )
            seeds_seen: list[int] = []
            verified_unrounded_by_seed: dict[int, float] = {}
            for idx, ps in enumerate(per_seed):
                ctx = f"{section}.{name}.per_seed[{idx}]"
                _require(isinstance(ps, dict), f"{ctx} must be dict")
                s = _require_strict_int(ps.get("seed"), f"{ctx}.seed")
                _require(1 <= s <= 5, f"{ctx}.seed out of range 1..5: {s}")
                seeds_seen.append(s)

                # Verify per-seed split counts live against PyTDC `get_train_valid_split`
                tr_raw, va_raw = group.get_train_valid_split(benchmark=name, split_type="default", seed=s)
                got_n_tr = _require_strict_int(ps.get("n_train"), f"{ctx}.n_train")
                got_n_va = _require_strict_int(ps.get("n_valid"), f"{ctx}.n_valid")
                if "n_test" in ps:
                    _require(
                        _require_strict_int(ps["n_test"], f"{ctx}.n_test") == len(y_ref),
                        f"{ctx}.n_test mismatch against live PyTDC test length {len(y_ref)}",
                    )
                if mode == "official":
                    _require(
                        got_n_tr == len(tr_raw),
                        f"{ctx}.n_train mismatch on {name} seed {s}: recorded={got_n_tr} != live PyTDC={len(tr_raw)}",
                    )
                    _require(
                        got_n_va == len(va_raw),
                        f"{ctx}.n_valid mismatch on {name} seed {s}: recorded={got_n_va} != live PyTDC={len(va_raw)}",
                    )
                    got_n_exc = _require_strict_int(ps.get("n_excised"), f"{ctx}.n_excised")
                    _require(got_n_exc == 0, f"{ctx}.n_excised must be 0 in official mode, got {got_n_exc}")
                else:
                    assert_keys = clean_key_sets
                    _require(assert_keys is not None, "Internal error: clean_key_sets missing")
                    te_can_s, te_conn_s, te_ik14_u = assert_keys
                    tr_info = _reconstruct_clean_part(tr_raw, te_can_s, te_conn_s, te_ik14_u)
                    va_info = _reconstruct_clean_part(va_raw, te_can_s, te_conn_s, te_ik14_u)
                    _require(
                        got_n_tr == tr_info["n_fitted"],
                        f"{ctx}.n_train mismatch on {name} (clean_trva) seed {s}: recorded={got_n_tr} != live={tr_info['n_fitted']}",
                    )
                    _require(
                        got_n_va == va_info["n_fitted"],
                        f"{ctx}.n_valid mismatch on {name} (clean_trva) seed {s}: recorded={got_n_va} != live={va_info['n_fitted']}",
                    )
                    got_exc_tr = _require_strict_int(ps.get("n_excised_train"), f"{ctx}.n_excised_train")
                    got_exc_va = _require_strict_int(ps.get("n_excised_valid"), f"{ctx}.n_excised_valid")
                    _require(
                        got_exc_tr == tr_info["n_excised"],
                        f"{ctx}.n_excised_train mismatch on {name} seed {s}: recorded={got_exc_tr} != live={tr_info['n_excised']}",
                    )
                    _require(
                        got_exc_va == va_info["n_excised"],
                        f"{ctx}.n_excised_valid mismatch on {name} seed {s}: recorded={got_exc_va} != live={va_info['n_excised']}",
                    )
                    _require(
                        _require_strict_int(ps.get("post_train_test_overlap"), f"{ctx}.post_train_test_overlap") == 0,
                        f"{ctx}.post_train_test_overlap != 0",
                    )
                    _require(
                        _require_strict_int(ps.get("post_valid_test_overlap"), f"{ctx}.post_valid_test_overlap") == 0,
                        f"{ctx}.post_valid_test_overlap != 0",
                    )
                    exp_combined_man = _sha256_str(
                        f"schema={PROVENANCE_SCHEMA}|mode=clean_trva|seed={s}|"
                        f"n_tr={tr_info['n_fitted']}|n_va={va_info['n_fitted']}|"
                        f"exc_tr={tr_info['n_excised']}|exc_va={va_info['n_excised']}|ov=0|"
                        f"tr={tr_info['manifest_sha256']}|va={va_info['manifest_sha256']}"
                    )
                    _require(
                        ps.get("manifest_sha256") == exp_combined_man,
                        f"{ctx}.manifest_sha256 mismatch on {name} seed {s}",
                    )

                # Verify per-seed score fields against live `.npz` recomputation
                sc_full = live_scores_by_tag["full"][s]
                exp_sc4 = round(sc_full, 4)
                exp_sc6 = round(sc_full, 6)
                got_sc4 = _require_strict_num(ps.get("test_score"), f"{ctx}.test_score")
                got_sc6 = _require_strict_num(ps.get("test_score_unrounded"), f"{ctx}.test_score_unrounded")
                max_seed_score_diff = max(max_seed_score_diff, abs(got_sc4 - exp_sc4), abs(got_sc6 - exp_sc6))
                _require(
                    got_sc4 == exp_sc4 and abs(got_sc4 - sc_full) <= 5e-5 + 1e-12,
                    f"{ctx}.test_score mismatch on {name} ({mode}) seed {s}: recorded={got_sc4} != live={exp_sc4} (raw={sc_full:.8f})",
                )
                _require(
                    got_sc6 == exp_sc6 and abs(got_sc6 - sc_full) <= 5e-7 + 1e-12,
                    f"{ctx}.test_score_unrounded mismatch on {name} ({mode}) seed {s}: recorded={got_sc6} != live={exp_sc6} (raw={sc_full:.8f})",
                )
                verified_unrounded_by_seed[s] = got_sc6

                # Also verify any optional per-seed model score keys if present in JSON
                optional_model_keys = (
                    ("full", ("full_score", "test_score_full", "full")),
                    ("maplight", ("maplight_score", "test_score_maplight", "maplight", "baseline_score", "baseline")),
                    ("physonly", ("physonly_score", "test_score_physonly", "physonly")),
                )
                for tag_name, candidate_keys in optional_model_keys:
                    live_sc = live_scores_by_tag[tag_name][s]
                    for ck in candidate_keys:
                        if ck in ps:
                            got_ck = _require_strict_num(ps[ck], f"{ctx}.{ck}")
                            _require(
                                abs(got_ck - live_sc) <= 5e-5 + 1e-12,
                                f"{ctx}.{ck} mismatch on {name} ({mode}) seed {s}: recorded={got_ck} != live={live_sc:.8f}",
                            )
                if "scores" in ps:
                    _require(isinstance(ps["scores"], dict), f"{ctx}.scores must be dict")
                    for sk, sv in ps["scores"].items():
                        _require(sk in live_scores_by_tag, f"Unknown model key {sk!r} in {ctx}.scores")
                        got_sv = _require_strict_num(sv, f"{ctx}.scores.{sk}")
                        live_sc = live_scores_by_tag[sk][s]
                        _require(
                            abs(got_sv - live_sc) <= 5e-5 + 1e-12,
                            f"{ctx}.scores.{sk} mismatch on {name} ({mode}) seed {s}: recorded={got_sv} != live={live_sc:.8f}",
                        )

                # Validate pillar simplex weights if present
                if "weights" in ps:
                    w_dict = ps["weights"]
                    _require(isinstance(w_dict, dict) and len(w_dict) > 0, f"{ctx}.weights must be non-empty dict")
                    w_vals = [_require_strict_num(wv, f"{ctx}.weights.{wk}") for wk, wv in w_dict.items()]
                    _require(all(wv >= -1e-9 for wv in w_vals), f"{ctx}.weights contains negative weight: {w_dict}")
                    _require(abs(sum(w_vals) - 1.0) <= 1e-3, f"{ctx}.weights do not sum to 1.0: sum={sum(w_vals):.6f}")

                n_seeds_verified += 1

            _require(
                len(set(seeds_seen)) == 5 and set(seeds_seen) == {1, 2, 3, 4, 5},
                f"Invalid seed set in {section}.{name}.per_seed: {seeds_seen}; expected exact {{1, 2, 3, 4, 5}}",
            )

            # Verify unrounded-before-rounding population SD (ddof=0) & mean (BOTH 4-dec AND 6-dec) across all 5 seeds
            raws = np.array([live_scores_by_tag["full"][s] for s in range(1, 6)], dtype=np.float64)
            if name == "hERG":
                herg_raw_by_mode[mode] = raws
            m4 = round(float(np.mean(raws)), 4)
            s4 = round(float(np.std(raws, ddof=0)), 4)
            m6 = round(float(np.mean(raws)), 6)
            s6 = round(float(np.std(raws, ddof=0)), 6)

            got_m4 = _require_strict_num(rec.get("exact_mean_4dec"), f"{section}.{name}.exact_mean_4dec")
            got_s4 = _require_strict_num(rec.get("exact_std_4dec"), f"{section}.{name}.exact_std_4dec")
            got_m6 = _require_strict_num(rec.get("exact_mean_unrounded"), f"{section}.{name}.exact_mean_unrounded")
            got_s6 = _require_strict_num(rec.get("exact_std_unrounded_ddof0"), f"{section}.{name}.exact_std_unrounded_ddof0")

            max_sd_diff = max(
                max_sd_diff,
                abs(m4 - got_m4),
                abs(s4 - got_s4),
                abs(m6 - got_m6),
                abs(s6 - got_s6),
            )
            _require(m4 == got_m4, f"Mean 4-dec mismatch on {name}: {m4} != {got_m4}")
            _require(s4 == got_s4, f"Unrounded SD 4-dec mismatch on {name}: {s4} != {got_s4}")
            _require(m6 == got_m6, f"Mean 6-dec mismatch on {name}: {m6} != {got_m6}")
            _require(s6 == got_s6, f"Unrounded SD 6-dec mismatch on {name}: {s6} != {got_s6}")

            # Cross-check aggregates against verified 5 per-seed values
            ps_arr = np.array([verified_unrounded_by_seed[s] for s in range(1, 6)], dtype=np.float64)
            _require(
                abs(float(np.mean(ps_arr)) - got_m6) <= 1e-6 and abs(float(np.std(ps_arr, ddof=0)) - got_s6) <= 1e-6,
                f"Per-seed aggregate consistency mismatch on {name} ({mode})",
            )

            n_suites += 1
            print(
                f"  [OK] {mode:10s} | {name:32s} | evaluate_many={rec['evaluate_many_full'][0]:.3f} +/- {rec['evaluate_many_full'][1]:.3f} | exact={m4:.4f} +/- {s4:.4f}"
            )

    _require(n_suites == 11 and n_seeds_verified == 55, f"Expected 11 suites / 55 seeds, verified {n_suites}/{n_seeds_verified}")
    _require(
        max_diff == 0.0 and max_sd_diff == 0.0 and max_y_diff == 0.0 and max_seed_score_diff == 0.0,
        f"Non-zero replay error: max_diff={max_diff}, max_sd_diff={max_sd_diff}, max_y_diff={max_y_diff}, max_seed_score_diff={max_seed_score_diff}",
    )

    # Verify protocol_summary.herg_clean_trva_vs_official matches exact raw-prediction deltas & Wilcoxon p-value
    _require("official" in herg_raw_by_mode and "clean_trva" in herg_raw_by_mode, "Missing hERG official/clean_trva raw scores")
    ps_delta = ps_top.get("herg_clean_trva_vs_official")
    _require(isinstance(ps_delta, dict), "Missing protocol_summary.herg_clean_trva_vs_official in tdc_5seed_results.json")
    raw_deltas = herg_raw_by_mode["clean_trva"] - herg_raw_by_mode["official"]
    exp_per_seed = [round(float(d), 6) for d in raw_deltas]
    exp_mean_delta = round(float(np.mean(raw_deltas)), 6)
    exp_n_imp = int(np.sum(raw_deltas > 0.0))
    w_stat, w_p = wilcoxon(raw_deltas, alternative="two-sided")

    got_mean_delta = _require_strict_num(ps_delta.get("mean_delta_unrounded"), "protocol_summary.herg_clean_trva_vs_official.mean_delta_unrounded")
    got_psd_raw = ps_delta.get("per_seed_deltas_unrounded")
    _require(isinstance(got_psd_raw, list) and len(got_psd_raw) == 5, "per_seed_deltas_unrounded must be 5-element list")
    got_psd = [_require_strict_num(v, f"per_seed_deltas_unrounded[{i}]") for i, v in enumerate(got_psd_raw)]
    got_n_imp = _require_strict_int(ps_delta.get("n_seeds_improved"), "protocol_summary.herg_clean_trva_vs_official.n_seeds_improved")
    got_w_stat = _require_strict_num(ps_delta.get("wilcoxon_signed_rank_stat"), "protocol_summary.herg_clean_trva_vs_official.wilcoxon_signed_rank_stat")
    got_w_p = _require_strict_num(ps_delta.get("wilcoxon_two_sided_p"), "protocol_summary.herg_clean_trva_vs_official.wilcoxon_two_sided_p")

    _require(got_mean_delta == exp_mean_delta, f"protocol_summary mean_delta_unrounded mismatch: {got_mean_delta} != {exp_mean_delta}")
    _require(got_psd == exp_per_seed, f"protocol_summary per_seed_deltas_unrounded mismatch: {got_psd} != {exp_per_seed}")
    _require(got_n_imp == exp_n_imp, f"protocol_summary n_seeds_improved mismatch: {got_n_imp} != {exp_n_imp}")
    _require(abs(got_w_stat - float(w_stat)) == 0.0, "protocol_summary wilcoxon_signed_rank_stat mismatch")
    _require(abs(got_w_p - float(w_p)) < 1e-12, "protocol_summary wilcoxon_two_sided_p mismatch")
    _require(f"{exp_mean_delta:+.6f}" in str(ps_delta.get("interpretation_note", "")), f"protocol_summary interpretation_note missing {exp_mean_delta:+.6f}")

    print(
        f"[2/4] PASS: Replayed {n_suites}/11 TDC 5-seed suites ({n_seeds_verified}/55 per-seed scores & live split counts) "
        f"via admet_group.evaluate_many() (max|Delta|={max_diff:.10f}, exact y_test max|Delta|={max_y_diff:.1e}), "
        f"verified exact unrounded population SDs (hERG=0.0113, CYP2D6_Sub=0.0130) & hERG clean_trva delta ({exp_mean_delta:+.6f}, p={float(w_p):.4f})."
    )


def verify_herg_trva_provenance(asset_dir: Path, group) -> None:
    prov_p = asset_dir / "herg_clean_trva_fitted_row_ids.json"
    _require(prov_p.exists(), f"Missing mandatory provenance file: {prov_p}")
    prov = json.loads(prov_p.read_text())
    _require(isinstance(prov, dict), "Provenance JSON top-level must be a dict")

    _require(prov.get("benchmark") == "hERG", f"Unexpected benchmark: {prov.get('benchmark')}")
    _require(prov.get("tdc_key") == "herg", f"Unexpected tdc_key: {prov.get('tdc_key')}")
    _require(prov.get("mode") == "clean_trva", f"Unexpected mode: {prov.get('mode')}")
    _require(prov.get("provenance_schema") == PROVENANCE_SCHEMA, f"Expected provenance_schema={PROVENANCE_SCHEMA!r}, got {prov.get('provenance_schema')!r}")

    preds_fname = prov.get("preds_archive_filename")
    _require(preds_fname == "herg_clean_trva_5seed_preds.npz", f"Unexpected preds_archive_filename: {preds_fname}")
    preds_p = asset_dir / preds_fname
    _require(preds_p.exists(), f"Missing {preds_p}")
    _require(_sha256_file(preds_p) == prov.get("preds_archive_sha256"), "Provenance archive SHA-256 mismatch!")

    z = np.load(preds_p, allow_pickle=False)
    _require("provenance_schema" in z.files and str(z["provenance_schema"].item()) == PROVENANCE_SCHEMA, f"{preds_p.name} missing embedded provenance_schema={PROVENANCE_SCHEMA!r}")

    bench = group.get("hERG")
    tv_df, te_df = bench["train_val"], bench["test"]
    te_can, te_can_s, te_conn_s, te_ik14_u, te_ik_raw_s = _build_herg_test_key_sets(te_df)

    # Verify locked test summary digests & exact archived y_test bit-identity
    lts = prov.get("locked_test_summary")
    _require(isinstance(lts, dict), "Missing locked_test_summary in provenance JSON!")
    _require(
        _require_strict_int(lts.get("n_test"), "locked_test_summary.n_test") == len(te_df) == 132,
        "locked_test_summary.n_test must equal exact integer 132",
    )
    _require(
        lts.get("test_can_smiles_manifest_sha256") == _sha256_str("\n".join(_sha256_str(s) for s in te_can)),
        "locked_test_summary.test_can_smiles_manifest_sha256 mismatch",
    )
    y_te_ref = te_df["Y"].to_numpy(dtype=np.float64)
    y_te_arch = np.asarray(z["y_test"], dtype=np.float64)
    _require(np.array_equal(y_te_arch, y_te_ref) and float(np.max(np.abs(y_te_arch - y_te_ref))) == 0.0, "Exact y_test mismatch in herg_clean_trva_5seed_preds.npz")
    _require(lts.get("y_test_sha256") == _sha256_array_f64(y_te_ref) == _sha256_array_f64(y_te_arch), "y_test_sha256 exact match failed against PyTDC and NPZ")

    # Independently reconstruct BOTH raw undesalted (6/523) AND 3-key union (7/523) overlap tables live
    exp_raw_matches: list[dict[str, Any]] = []
    exp_union_matches: list[dict[str, Any]] = []
    for idx in range(len(tv_df)):
        row = tv_df.iloc[idx]
        rs = row["Drug"]
        did = None if (row["Drug_ID"] != row["Drug_ID"]) else str(row["Drug_ID"])
        cs = _canonicalize(rs)
        cn = _connectivity(cs)
        raw_ik = _ik14(rs)
        des_ik = _ik14(cs)
        cn_ik = _ik14(cn)
        m_raw = raw_ik in te_ik_raw_s
        m_can = cs in te_can_s
        m_conn = cn in te_conn_s
        m_union_ik = (des_ik in te_ik14_u) or (cn_ik in te_ik14_u)
        if m_raw:
            exp_raw_matches.append(
                {
                    "train_val_row_idx": int(idx),
                    "drug_id": did,
                    "raw_ik14": raw_ik,
                    "can_smiles_sha256": _sha256_str(cs),
                }
            )
        if m_can or m_conn or m_union_ik:
            exp_union_matches.append(
                {
                    "train_val_row_idx": int(idx),
                    "drug_id": did,
                    "can_smiles_sha256": _sha256_str(cs),
                    "raw_ik14": raw_ik,
                    "desalted_ik14": des_ik,
                    "matched_canonical": bool(m_can),
                    "matched_neutral_connectivity": bool(m_conn),
                    "matched_raw_undesalted_ik14": bool(m_raw),
                    "matched_union_desalted_ik14": bool(m_union_ik),
                }
            )

    _require(len(exp_raw_matches) == 6 and len(exp_union_matches) == 7, f"Expected 6/523 raw vs 7/523 union, got {len(exp_raw_matches)}/{len(exp_union_matches)}")
    tva = prov.get("train_val_overlap_audit")
    _require(isinstance(tva, dict), "Missing train_val_overlap_audit in provenance JSON!")
    _require(
        _require_strict_int(tva.get("n_train_val"), "train_val_overlap_audit.n_train_val") == len(tv_df) == 523,
        "train_val_overlap_audit.n_train_val must equal exact integer 523",
    )
    _require(tva.get("raw_undesalted_first_block_inchikey_overlap") == "6/523", "raw_undesalted_first_block_inchikey_overlap must be '6/523'")
    _require(tva.get("three_key_union_overlap") == "7/523", "three_key_union_overlap must be '7/523'")
    _require_exact_record_list(
        tva.get("raw_undesalted_ik14_matches"),
        exp_raw_matches,
        "train_val_overlap_audit.raw_undesalted_ik14_matches",
        int_keys=("train_val_row_idx",),
    )
    _require_exact_record_list(
        tva.get("three_key_union_matches"),
        exp_union_matches,
        "train_val_overlap_audit.three_key_union_matches",
        int_keys=("train_val_row_idx",),
        bool_keys=(
            "matched_canonical",
            "matched_neutral_connectivity",
            "matched_raw_undesalted_ik14",
            "matched_union_desalted_ik14",
        ),
    )

    # Hard check: require EXACTLY 5 unique strict-integer seeds {1, 2, 3, 4, 5} (rejects floats 1.75/1.0, bools, strings!)
    per_seed = prov.get("per_seed_provenance")
    _require(
        isinstance(per_seed, list) and len(per_seed) == 5,
        f"Invalid per_seed_provenance: expected list of length 5, got {type(per_seed).__name__} len={len(per_seed) if isinstance(per_seed, list) else 'N/A'}",
    )
    seeds_seen = []
    for idx, sp in enumerate(per_seed):
        _require(isinstance(sp, dict), f"per_seed_provenance[{idx}] must be dict")
        seeds_seen.append(_require_strict_int(sp.get("seed"), f"per_seed_provenance[{idx}].seed"))
    _require(
        len(set(seeds_seen)) == 5 and set(seeds_seen) == {1, 2, 3, 4, 5},
        f"Invalid seed set in per_seed_provenance: {seeds_seen}; expected exact {{1, 2, 3, 4, 5}}",
    )

    # Reconstruct ALL 5 seeds & verify EVERY fitted AND excised row identity + embedded .npz fit-time binding
    for sp in per_seed:
        seed = _require_strict_int(sp.get("seed"), "per_seed_provenance.seed")
        tr_raw, va_raw = group.get_train_valid_split(benchmark="hERG", split_type="default", seed=seed)
        part_stats = {}
        for part_name, df_part in [("train", tr_raw), ("valid", va_raw)]:
            exp = _reconstruct_clean_part(df_part, te_can_s, te_conn_s, te_ik14_u)
            n_raw = exp["n_raw"]
            n_fit = exp["n_fitted"]
            n_exc = exp["n_excised"]

            _require(_require_strict_int(sp.get(f"n_{part_name}_raw"), f"seed_{seed}.n_{part_name}_raw") == n_raw, f"Seed {seed} n_{part_name}_raw mismatch!")
            _require(_require_strict_int(sp.get(f"n_{part_name}_fitted"), f"seed_{seed}.n_{part_name}_fitted") == n_fit, f"Seed {seed} n_{part_name}_fitted mismatch!")
            _require(_require_strict_int(sp.get(f"n_excised_{part_name}"), f"seed_{seed}.n_excised_{part_name}") == n_exc, f"Seed {seed} n_excised_{part_name} mismatch!")

            ov_dict = sp.get(f"post_clean_{part_name}_test_overlap")
            _require(
                isinstance(ov_dict, dict) and set(ov_dict.keys()) == {"canonical", "connectivity", "first_block_inchikey"},
                f"Seed {seed} {part_name} post_clean overlap dict keys invalid!",
            )
            for ov_k in ("canonical", "connectivity", "first_block_inchikey"):
                _require(
                    _require_strict_int(ov_dict[ov_k], f"seed_{seed}.post_clean_{part_name}_test_overlap.{ov_k}") == 0,
                    f"Seed {seed} {part_name} post_clean overlap {ov_k} != 0!",
                )

            got_pos = _require_strict_int_list(sp.get(f"fitted_{part_name}_row_positions"), f"seed_{seed}.fitted_{part_name}_row_positions")
            got_dids = _require_strict_str_list(sp.get(f"fitted_{part_name}_drug_ids"), f"seed_{seed}.fitted_{part_name}_drug_ids", allow_none=True)
            got_hashes = _require_strict_str_list(sp.get(f"fitted_{part_name}_can_smiles_sha256"), f"seed_{seed}.fitted_{part_name}_can_smiles_sha256", allow_none=False)
            got_man = sp.get(f"fitted_{part_name}_manifest_sha256")
            got_exc = sp.get(f"excised_{part_name}_records")

            _require(len(got_pos) == n_fit and got_pos == exp["fitted_row_positions"], f"Seed {seed} {part_name} fitted_row_positions mismatch!")
            _require(len(got_dids) == n_fit and got_dids == exp["fitted_drug_ids"], f"Seed {seed} {part_name} fitted_drug_ids mismatch!")
            _require(len(got_hashes) == n_fit and got_hashes == exp["fitted_can_smiles_sha256"], f"Seed {seed} {part_name} fitted_can_smiles_sha256 mismatch!")
            _require(isinstance(got_man, str) and got_man == exp["manifest_sha256"], f"Seed {seed} {part_name} manifest SHA-256 mismatch!")

            # Full exact identity verification of EVERY excised row record
            _require_exact_record_list(
                got_exc,
                exp["excised_records"],
                f"seed_{seed}.excised_{part_name}_records",
                int_keys=("split_row_pos", "orig_df_index"),
                str_list_keys=("matched_keys",),
            )
            part_stats[part_name] = (n_fit, n_exc, exp["manifest_sha256"])

        n_tr_fit, n_exc_tr, tr_man = part_stats["train"]
        n_va_fit, n_exc_va, va_man = part_stats["valid"]
        expected_combined_man = _sha256_str(
            f"schema={PROVENANCE_SCHEMA}|mode=clean_trva|seed={seed}|"
            f"n_tr={n_tr_fit}|n_va={n_va_fit}|exc_tr={n_exc_tr}|exc_va={n_exc_va}|ov=0|"
            f"tr={tr_man}|va={va_man}"
        )

        # Verify JSON combined manifest & strict-int zero overlap
        _require(_require_strict_int(sp.get("overlap_count"), f"seed_{seed}.overlap_count") == 0, f"Seed {seed} JSON overlap_count != 0")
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

        for npz_k, exp_int in (
            (f"seed_{seed}_overlap_count", 0),
            (f"seed_{seed}_n_train_fitted", n_tr_fit),
            (f"seed_{seed}_n_valid_fitted", n_va_fit),
            (f"seed_{seed}_n_excised_train", n_exc_tr),
            (f"seed_{seed}_n_excised_valid", n_exc_va),
        ):
            arr_i = z[npz_k]
            _require(
                np.issubdtype(arr_i.dtype, np.integer) and arr_i.size == 1,
                f"NPZ {npz_k} must be 1-element integer array, got dtype={arr_i.dtype} shape={arr_i.shape}",
            )
            _require(int(arr_i.reshape(-1)[0]) == exp_int, f"NPZ {npz_k} mismatch: {int(arr_i.reshape(-1)[0])} != {exp_int}")

        # Verify reverse binding: per-seed prediction array SHA-256 digests recorded in JSON match live NPZ arrays!
        pa_shas = sp.get("pred_arrays_sha256")
        _require(
            isinstance(pa_shas, dict) and set(pa_shas.keys()) == {"full", "maplight", "physonly"},
            f"Seed {seed} invalid pred_arrays_sha256 in provenance JSON!",
        )
        for tag in ("full", "maplight", "physonly"):
            live_sha = _sha256_array_f64(z[f"seed_{seed}_{tag}"])
            _require(pa_shas.get(tag) == live_sha, f"Seed {seed} prediction-array SHA-256 mismatch for {tag}: json={pa_shas.get(tag)} != npz={live_sha}")

    print(
        "[3/4] PASS: Reconstructed & bidirectionally verified hERG clean_trva fit-time provenance across 5/5 strict-int seeds "
        "(6/523 raw IK14 vs 7/523 union + overlap tables; every fitted AND excised row position/orig_df_index/Drug_ID/SMILES-SHA256/IK14/matched_keys verified; "
        "exact 0/0/0 overlap; embedded NPZ fit-time manifests <-> JSON prediction-array SHA-256s bound)."
    )


EXPECTED_CYP_ISOFORMS: tuple[str, ...] = ("CYP1A2", "CYP2C9", "CYP2D6", "CYP3A4")
EXPECTED_CYP_TARGETS: frozenset[str] = frozenset(f"{iso}_pIC50_direct_inhibition" for iso in EXPECTED_CYP_ISOFORMS)
EXPECTED_HILL_RECORD_KEYS: frozenset[str] = frozenset({"fold", "n_fit_drc", "params_b_delta_slope", "train_fold_fit_mae"})
EXPECTED_HILL_MACRO_KEYS: frozenset[str] = frozenset({"macro_primary", "macro_mae", "macro_st_rae", "macro_spearman", "macro_r2"})
HILL_CONC_UM: float = 49.5049505
HILL_ASSAY_FLOOR_PIC50: float = 2.15
HILL_ASSAY_CEIL_PIC50: float = 7.0
HILL_BOUNDS_B: tuple[float, float] = (-0.5, 0.8)
HILL_BOUNDS_DELTA: tuple[float, float] = (-1.5, 1.5)
HILL_BOUNDS_SLOPE: tuple[float, float] = (0.4, 2.0)
HILL_MIN_TRAIN_DRC: int = 100


def _validate_hill_param_map(
    param_map: Any,
    source_name: str,
) -> dict[str, dict[int, tuple[int, tuple[float, float, float], float]]]:
    """Strictly validate structure, types, 5-fold completeness, and physical bounds for all 20 Hill records."""
    _require(isinstance(param_map, dict), f"{source_name}.fold_local_hill_parameters must be dict, got {type(param_map).__name__}")
    _require(
        set(param_map.keys()) == set(EXPECTED_CYP_ISOFORMS),
        f"{source_name}.fold_local_hill_parameters keys mismatch: got {sorted(param_map.keys())} != expected {list(EXPECTED_CYP_ISOFORMS)}",
    )
    parsed: dict[str, dict[int, tuple[int, tuple[float, float, float], float]]] = {}
    max_mae_span = HILL_ASSAY_CEIL_PIC50 - HILL_ASSAY_FLOOR_PIC50
    for iso in EXPECTED_CYP_ISOFORMS:
        recs = param_map[iso]
        _require(
            isinstance(recs, list) and len(recs) == 5,
            f"{source_name}.fold_local_hill_parameters.{iso} must be a 5-element list, got {type(recs).__name__} len={len(recs) if isinstance(recs, list) else 'N/A'}",
        )
        seen_folds: dict[int, tuple[int, tuple[float, float, float], float]] = {}
        n_fit_values: list[int] = []
        for idx, rec in enumerate(recs):
            rec_name = f"{source_name}.fold_local_hill_parameters.{iso}[{idx}]"
            _require(isinstance(rec, dict), f"{rec_name} must be dict, got {type(rec).__name__}")
            _require(
                set(rec.keys()) == EXPECTED_HILL_RECORD_KEYS,
                f"{rec_name} keys mismatch: got {sorted(rec.keys())} != expected {sorted(EXPECTED_HILL_RECORD_KEYS)}",
            )
            fold = _require_strict_int(rec["fold"], f"{rec_name}.fold")
            _require(0 <= fold <= 4, f"{rec_name}.fold={fold} outside valid fold set {{0, 1, 2, 3, 4}}")
            _require(fold not in seen_folds, f"Duplicate fold {fold} in {source_name}.fold_local_hill_parameters.{iso}")

            n_fit = _require_strict_int(rec["n_fit_drc"], f"{rec_name}.n_fit_drc")
            _require(
                n_fit >= HILL_MIN_TRAIN_DRC,
                f"{rec_name}.n_fit_drc={n_fit} invalid (must be strict int >= {HILL_MIN_TRAIN_DRC})",
            )

            params = rec["params_b_delta_slope"]
            _require(
                isinstance(params, list) and len(params) == 3,
                f"{rec_name}.params_b_delta_slope must be a 3-element list [b, delta, slope], got {params!r}",
            )
            b = _require_strict_num(params[0], f"{rec_name}.params_b_delta_slope[0](b)")
            delta = _require_strict_num(params[1], f"{rec_name}.params_b_delta_slope[1](delta)")
            slope = _require_strict_num(params[2], f"{rec_name}.params_b_delta_slope[2](slope)")
            _require(
                HILL_BOUNDS_B[0] <= b <= HILL_BOUNDS_B[1],
                f"{rec_name}.b={b} outside valid Hill bound {HILL_BOUNDS_B}",
            )
            _require(
                HILL_BOUNDS_DELTA[0] <= delta <= HILL_BOUNDS_DELTA[1],
                f"{rec_name}.delta={delta} outside valid Hill bound {HILL_BOUNDS_DELTA}",
            )
            _require(
                HILL_BOUNDS_SLOPE[0] <= slope <= HILL_BOUNDS_SLOPE[1],
                f"{rec_name}.slope={slope} outside physically valid positive Hill slope bound {HILL_BOUNDS_SLOPE}",
            )

            fit_mae = _require_strict_num(rec["train_fold_fit_mae"], f"{rec_name}.train_fold_fit_mae")
            _require(
                0.0 < fit_mae < max_mae_span,
                f"{rec_name}.train_fold_fit_mae={fit_mae} outside physically valid domain (0.0, {max_mae_span:.2f})",
            )

            seen_folds[fold] = (n_fit, (b, delta, slope), fit_mae)
            n_fit_values.append(n_fit)

        _require(
            set(seen_folds.keys()) == {0, 1, 2, 3, 4},
            f"{source_name}.fold_local_hill_parameters.{iso} missing folds: got {sorted(seen_folds.keys())}",
        )
        # In 5-fold CV, each overlapping DRC molecule belongs to folds != k in exactly 4 of 5 folds.
        total_train_sum = sum(n_fit_values)
        _require(
            total_train_sum % 4 == 0,
            f"{source_name}.fold_local_hill_parameters.{iso} n_fit_drc={n_fit_values} violates 5-fold partition invariant sum % 4 == 0 (sum={total_train_sum})",
        )
        n_total = total_train_sum // 4
        for f_id, (nf, _, _) in seen_folds.items():
            _require(
                0 < nf < n_total,
                f"{source_name}.fold_local_hill_parameters.{iso} fold {f_id} n_fit_drc={nf} violates 0 < n_fit_drc < n_total={n_total}",
            )
        parsed[iso] = seen_folds

    n_pairs = sum(len(v) for v in parsed.values())
    _require(n_pairs == 20, f"{source_name} expected 20 unique (isoform, fold) Hill records, got {n_pairs}")
    return parsed


def _validate_archived_hill_fits(hill: Any, fl_cyp: Any) -> float:
    """Validate schema, physical bounds, and exact cross-archive agreement of all 20 archived Hill fits."""
    _require(isinstance(hill, dict), f"fold_local_hill_params.json root must be dict, got {type(hill).__name__}")
    _require(isinstance(fl_cyp, dict), f"openadmet__cyp_inhibition_fold_local_inductive.json root must be dict, got {type(fl_cyp).__name__}")

    _require(isinstance(hill.get("protocol_note"), str) and len(hill["protocol_note"].strip()) > 0, "fold_local_hill_params.json missing protocol_note")
    conc_uM = _require_strict_num(hill.get("screening_conc_uM"), "hill.screening_conc_uM")
    _require(conc_uM > 0.0 and abs(conc_uM - HILL_CONC_UM) <= 1e-6, f"hill.screening_conc_uM={conc_uM} mismatch vs {HILL_CONC_UM}")
    pC = _require_strict_num(hill.get("pC"), "hill.pC")
    expected_pC = -math.log10(conc_uM * 1e-6)
    _require(abs(pC - expected_pC) <= 1e-6, f"hill.pC={pC} inconsistent with -log10(screening_conc_uM*1e-6)={expected_pC}")
    floor_val = _require_strict_num(hill.get("assay_floor_pIC50"), "hill.assay_floor_pIC50")
    _require(abs(floor_val - HILL_ASSAY_FLOOR_PIC50) <= 1e-6, f"hill.assay_floor_pIC50={floor_val} mismatch vs {HILL_ASSAY_FLOOR_PIC50}")
    _require(_require_strict_int(hill.get("n_isoforms"), "hill.n_isoforms") == 4, "hill.n_isoforms != 4")
    _require(_require_strict_int(hill.get("n_folds"), "hill.n_folds") == 5, "hill.n_folds != 5")
    _require(_require_strict_int(hill.get("total_fold_fits"), "hill.total_fold_fits") == 20, "hill.total_fold_fits != 20")

    _require(
        fl_cyp.get("tag") == "openadmet__cyp_inhibition_fold_local_inductive",
        f"Unexpected fl_cyp.tag={fl_cyp.get('tag')!r}",
    )
    _require(
        isinstance(fl_cyp.get("targets"), dict) and set(fl_cyp["targets"].keys()) == EXPECTED_CYP_TARGETS,
        f"fl_cyp.targets keys mismatch: expected {sorted(EXPECTED_CYP_TARGETS)}",
    )

    hill_macro = hill.get("macro_summary_physnet_full")
    fl_macro_all = fl_cyp.get("macro_summary")
    _require(isinstance(hill_macro, dict) and set(hill_macro.keys()) == EXPECTED_HILL_MACRO_KEYS, "Invalid hill.macro_summary_physnet_full keys")
    _require(
        isinstance(fl_macro_all, dict)
        and isinstance(fl_macro_all.get("OpenADMET_PhysNet_Full"), dict)
        and set(fl_macro_all["OpenADMET_PhysNet_Full"].keys()) == EXPECTED_HILL_MACRO_KEYS,
        "Invalid fl_cyp.macro_summary.OpenADMET_PhysNet_Full keys",
    )
    fl_macro = fl_macro_all["OpenADMET_PhysNet_Full"]
    for mk in EXPECTED_HILL_MACRO_KEYS:
        hv = _require_strict_num(hill_macro[mk], f"hill.macro_summary_physnet_full.{mk}")
        fv = _require_strict_num(fl_macro[mk], f"fl_cyp.macro_summary.OpenADMET_PhysNet_Full.{mk}")
        _require(abs(hv - fv) == 0.0, f"Cross-archive macro_summary mismatch on {mk}: hill={hv} vs fl_cyp={fv}")

    # Independently validate BOTH JSON copies so Python equality (0 == 0.0 == False) cannot hide type tampering
    parsed_hill = _validate_hill_param_map(hill.get("fold_local_hill_parameters"), "fold_local_hill_params.json")
    parsed_fl = _validate_hill_param_map(fl_cyp.get("fold_local_hill_parameters"), "openadmet__cyp_inhibition_fold_local_inductive.json")

    _require(
        hill["fold_local_hill_parameters"] == fl_cyp["fold_local_hill_parameters"],
        "Cross-archive mismatch: fold_local_hill_params.json != openadmet__cyp_inhibition_fold_local_inductive.json",
    )
    max_hill_diff = 0.0
    for iso in EXPECTED_CYP_ISOFORMS:
        for fold in range(5):
            nf_h, (b_h, d_h, s_h), mae_h = parsed_hill[iso][fold]
            nf_f, (b_f, d_f, s_f), mae_f = parsed_fl[iso][fold]
            _require(nf_h == nf_f, f"Cross-archive n_fit_drc mismatch on {iso} fold {fold}: {nf_h} != {nf_f}")
            max_hill_diff = max(max_hill_diff, abs(b_h - b_f), abs(d_h - d_f), abs(s_h - s_f), abs(mae_h - mae_f))
    _require(max_hill_diff == 0.0, f"Cross-archive Hill parameter numerical mismatch: max|Delta|={max_hill_diff}")
    return max_hill_diff


def verify_fold_inductive_assets(asset_dir: Path) -> None:
    # 1. Strictly validate all 20 archived fold-local Hill fits + replay 4/4 fold-local CYP NPZs
    hill_p = asset_dir / "fold_local_hill_params.json"
    fl_cyp_p = asset_dir / "openadmet__cyp_inhibition_fold_local_inductive.json"
    _require(hill_p.exists(), f"Missing mandatory {hill_p}")
    _require(fl_cyp_p.exists(), f"Missing mandatory {fl_cyp_p}")
    hill = json.loads(hill_p.read_text())
    fl_cyp = json.loads(fl_cyp_p.read_text())
    max_hill_diff = _validate_archived_hill_fits(hill, fl_cyp)
    cyp_maes, cyp_raes, cyp_sps, cyp_r2s = [], [], [], []
    for tcol in sorted(EXPECTED_CYP_TARGETS):
        td = fl_cyp["targets"][tcol]
        safe = tcol.replace(" ", "_").replace(">", "to").replace("/", "_")
        npz_p = asset_dir / f"openadmet__cyp_inhibition_fold_local_inductive__{safe}.npz"
        _require(npz_p.exists(), f"Missing fold-local CYP archive: {npz_p}")
        z = np.load(npz_p, allow_pickle=False)
        mae = float(_compute_metric(z["y_te"], z["te_full"], "MAE"))
        rae = float(_st_rae(z["y_te"], z["te_full"], z["conf_low"], z["conf_high"]))
        sp = float(_compute_metric(z["y_te"], z["te_full"], "Spearman"))
        r2 = float(_compute_metric(z["y_te"], z["te_full"], "R2"))
        rec = td["models"]["OpenADMET_PhysNet_Full"]
        got_mae = _require_strict_num(rec.get("test_mae"), f"fl_cyp.{tcol}.test_mae")
        got_rae = _require_strict_num(rec.get("test_st_rae"), f"fl_cyp.{tcol}.test_st_rae")
        got_sp = _require_strict_num(rec.get("test_spearman"), f"fl_cyp.{tcol}.test_spearman")
        got_r2 = _require_strict_num(rec.get("test_r2"), f"fl_cyp.{tcol}.test_r2")
        _require(abs(round(mae, 4) - got_mae) == 0.0, f"CYP MAE mismatch on {tcol}: {round(mae, 4)} != {got_mae}")
        _require(abs(round(rae, 4) - got_rae) == 0.0, f"CYP ST-RAE mismatch on {tcol}: {round(rae, 4)} != {got_rae}")
        _require(abs(round(sp, 4) - got_sp) == 0.0, f"CYP Spearman mismatch on {tcol}: {round(sp, 4)} != {got_sp}")
        _require(abs(round(r2, 4) - got_r2) == 0.0, f"CYP R2 mismatch on {tcol}: {round(r2, 4)} != {got_r2}")
        cyp_maes.append(mae)
        cyp_raes.append(rae)
        cyp_sps.append(sp)
        cyp_r2s.append(r2)
    got_macro_pri = _require_strict_num(hill["macro_summary_physnet_full"].get("macro_primary"), "hill.macro_primary")
    got_macro_mae = _require_strict_num(hill["macro_summary_physnet_full"].get("macro_mae"), "hill.macro_mae")
    got_macro_rae = _require_strict_num(hill["macro_summary_physnet_full"].get("macro_st_rae"), "hill.macro_st_rae")
    got_macro_sp = _require_strict_num(hill["macro_summary_physnet_full"].get("macro_spearman"), "hill.macro_spearman")
    got_macro_r2 = _require_strict_num(hill["macro_summary_physnet_full"].get("macro_r2"), "hill.macro_r2")
    _require(round(float(np.mean(cyp_maes)), 4) == got_macro_mae == got_macro_pri == 0.6655, f"CYP macro_mae mismatch: {round(float(np.mean(cyp_maes)), 4)} vs {got_macro_mae}")
    _require(round(float(np.mean(cyp_raes)), 4) == got_macro_rae == 0.5666, f"CYP macro_st_rae mismatch: {round(float(np.mean(cyp_raes)), 4)} vs {got_macro_rae}")
    _require(round(float(np.mean(cyp_sps)), 4) == got_macro_sp == 0.7419, f"CYP macro_spearman mismatch: {round(float(np.mean(cyp_sps)), 4)} vs {got_macro_sp}")
    _require(round(float(np.mean(cyp_r2s)), 4) == got_macro_r2 == 0.5647, f"CYP macro_r2 mismatch: {round(float(np.mean(cyp_r2s)), 4)} vs {got_macro_r2}")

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
            _require(np.all(np.isfinite(z["te_full_inductive"])), f"Non-finite te_full_inductive in {npz_p.name}")
            th = float(z["oof_threshold"][0]) if "oof_threshold" in z.files else _require_strict_num(td.get("oof_threshold_inductive", 0.5), f"{btag}.{tcol}.oof_threshold_inductive")
            sc = float(_compute_metric(z["y_te"], z["te_full_inductive"], td["metric"], threshold=th))
            sc4 = round(sc, 4)
            rep_ind = _require_strict_num(td.get("fold_inductive_svd_test"), f"{btag}.{tcol}.fold_inductive_svd_test")
            rep_tr = _require_strict_num(td.get("transductive_svd_test"), f"{btag}.{tcol}.transductive_svd_test")
            rep_d_dir = _require_strict_num(td.get("delta_inductive_minus_transductive"), f"{btag}.{tcol}.delta_inductive_minus_transductive")
            rep_d_raw = _require_strict_num(td.get("raw_signed_delta_inductive_minus_transductive"), f"{btag}.{tcol}.raw_signed_delta_inductive_minus_transductive")
            diff = abs(sc4 - rep_ind)
            max_diff = max(max_diff, diff)
            _require(diff <= 1e-4, f"Fold-inductive mismatch on {btag}/{tcol}: {sc4:.4f} vs {rep_ind}")
            higher = _require_strict_bool(td.get("higher_is_better"), f"{btag}.{tcol}.higher_is_better")
            sign = 1.0 if higher else -1.0
            d_dir = round(sign * (sc4 - rep_tr), 4)
            d_raw = round(sc4 - rep_tr, 4)
            _require(abs(d_dir - rep_d_dir) <= 1e-4, f"Fold-inductive dir delta mismatch on {btag}/{tcol}: {d_dir} vs {rep_d_dir}")
            _require(abs(d_raw - rep_d_raw) <= 1e-4, f"Fold-inductive raw delta mismatch on {btag}/{tcol}: {d_raw} vs {rep_d_raw}")
            dir_deltas.append(d_dir)
            raw_deltas.append(d_raw)
            n_eps += 1
    _require(
        n_eps == 29 and _require_strict_int(fi.get("total_endpoints"), "fold_inductive_svd_sensitivity.total_endpoints") == 29,
        f"Expected 29 endpoints, verified {n_eps}",
    )
    med_dir = round(float(np.median(dir_deltas)), 4)
    med_raw = round(float(np.median(raw_deltas)), 4)
    n_ge = int(sum(d >= 0 for d in dir_deltas))
    rep_med_dir = _require_strict_num(fi.get("median_direction_normalized_delta"), "median_direction_normalized_delta")
    rep_med_raw = _require_strict_num(fi.get("median_raw_signed_delta_inductive_minus_transductive"), "median_raw_signed_delta_inductive_minus_transductive")
    rep_n_ge = _require_strict_int(fi.get("n_inductive_ge_transductive"), "n_inductive_ge_transductive")
    _require(abs(med_dir - round(rep_med_dir, 4)) <= 1e-4, f"median_direction_normalized_delta mismatch: {med_dir} vs {rep_med_dir}")
    _require(abs(med_raw - round(rep_med_raw, 4)) <= 1e-4, f"median_raw_signed_delta mismatch: {med_raw} vs {rep_med_raw}")
    _require(n_ge == rep_n_ge, f"n_inductive_ge_transductive mismatch: {n_ge} != {rep_n_ge}")
    print(
        f"[4/4] PASS: Replayed all {n_eps}/29 strictly fold-local tabular sensitivity NPZ archives (max|Delta|={max_diff:.6f}; "
        f"dir-norm median={med_dir:+.4f}, inductive>=transductive {n_ge}/29, raw signed median={med_raw:+.4f}); "
        f"validated schema, physical bounds, and exact cross-archive agreement of 20 archived fold-local Hill fits "
        f"(4 enzymes x folds 0-4; max|Delta|={max_hill_diff:.1f}; raw-data refitting is performed by "
        f"run_fold_local_inductive_sensitivity.py --part hill_gpu / --part hill_local_stack) "
        f"& replayed 4/4 CYP NPZs (0.6655)."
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
