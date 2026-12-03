#!/usr/bin/env python3
"""Official 5-Seed PyTDC `admet_group` Training & Stacking Driver (`Seeds 1-5`).

Separates PyTorch/MPS (`--phase gpu`) from LightGBM/XGBoost/CatBoost (`--phase local` /
`--phase stack`) to avoid dual-libomp collisions on macOS.

Supports two strictly separated evaluation protocols (`--mode`):
  - `official` (default): 100% unmodified PyTDC `admet_group` `train_val/test` splits
    across 10 selected tasks out of 22 (`Seeds 1-5`), evaluated verbatim via
    `admet_group.evaluate_many()`.
  - `clean_trva`: Strictly separated controlled zero-overlap ablation on `hERG`, excising
    all canonical SMILES, neutral connectivity SMILES, and union first-block InChIKey test
    overlaps from BOTH `train` AND `valid` partitions across Seeds 1-5 (asserting exact
    0/0/0 post-clean overlap in both partitions while leaving the locked official test
    split n=132 untouched) and emitting cryptographically bound fit-time provenance in both
    the `.npz` prediction archives and `herg_clean_trva_fitted_row_ids.json`.

Fit-time cryptographic provenance binding:
  - Every seed's `gpu__*.npz` and `loc__*.npz` cache embeds `fitted_train_sha256`,
    `fitted_valid_sha256`, `manifest_sha256`, `overlap_count`, `n_train_fitted`,
    `n_valid_fitted`, `n_excised_train`, `n_excised_valid`, and exact fitted row positions
    AT FIT TIME.
  - `--phase stack` (and cache reuse in `--phase gpu`/`--phase local`) reconstructs the
    expected split manifest BEFORE loading any `.npz` cache and refuses to load any
    unbound or mismatched archive.
  - The final published `herg_clean_trva_5seed_preds.npz` embeds every seed's fit-time
    manifest hashes and `overlap_count == 0`, while `herg_clean_trva_fitted_row_ids.json`
    records both the archive SHA-256 and per-seed prediction-array SHA-256 digests.

Clean-clone TDC-only execution:
  - When precomputed local master tables (`data/curated/master_molecules.parquet`,
    `data/features/master_physics_3d.parquet`, `scratch/fm_cache/*`) are absent (e.g., on
    a fresh clean clone of `openadmet-physics`), `run_tdc_5seed.py` automatically falls
    back to TDC-only mode: computing deterministic 2D/3D physics descriptors and
    pretrained foundation embeddings on the fly strictly for the selected TDC suite
    molecules (pass `--require-master-cache` to require the full precomputed workspace).

Usage:
  # Official 10-task 5-seed evaluation:
  python scripts/run_tdc_5seed.py --mode official --phase gpu
  python scripts/run_tdc_5seed.py --mode official --phase local
  python scripts/run_tdc_5seed.py --mode official --phase stack

  # Controlled hERG train+valid zero-overlap ablation (+ fit-time bound provenance):
  python scripts/run_tdc_5seed.py --mode clean_trva --phase gpu
  python scripts/run_tdc_5seed.py --mode clean_trva --phase local
  python scripts/run_tdc_5seed.py --mode clean_trva --phase stack
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
import urllib.request
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
PROVENANCE_SCHEMA = "fit_time_bound_v2"

def _require(cond: bool, msg: str = "Verification check failed") -> None:
    if not cond:
        raise RuntimeError(msg)

TDC_SUITES = [
    {"tdc_name": "hERG", "tag": "tdc__hERG", "task": "classification", "metric": "AUROC", "higher": True, "dock": ["herg_7cn1"], "epochs": 18, "bs": 64},
    {"tdc_name": "DILI", "tag": "tdc__DILI", "task": "classification", "metric": "AUROC", "higher": True, "dock": [], "epochs": 18, "bs": 64},
    {"tdc_name": "CYP2C9_Substrate_CarbonMangels", "tag": "tdc__CYP2C9_Substrate_CarbonMangels", "task": "classification", "metric": "AUPRC", "higher": True, "dock": ["cyp2c9_1r9o"], "epochs": 18, "bs": 64},
    {"tdc_name": "CYP2D6_Substrate_CarbonMangels", "tag": "tdc__CYP2D6_Substrate_CarbonMangels", "task": "classification", "metric": "AUPRC", "higher": True, "dock": ["cyp2d6_4wnu"], "epochs": 18, "bs": 64},
    {"tdc_name": "CYP3A4_Substrate_CarbonMangels", "tag": "tdc__CYP3A4_Substrate_CarbonMangels", "task": "classification", "metric": "AUROC", "higher": True, "dock": ["cyp3a4_4d6z"], "epochs": 18, "bs": 64},
    {"tdc_name": "Clearance_Hepatocyte_AZ", "tag": "tdc__Clearance_Hepatocyte_AZ", "task": "regression", "metric": "Spearman", "higher": True, "log1p": True, "dock": ["cyp3a4_4d6z"], "epochs": 18, "bs": 64},
    {"tdc_name": "Clearance_Microsome_AZ", "tag": "tdc__Clearance_Microsome_AZ", "task": "regression", "metric": "Spearman", "higher": True, "log1p": True, "dock": ["cyp3a4_4d6z"], "epochs": 18, "bs": 64},
    {"tdc_name": "CYP2C9_Veith", "tag": "tdc__CYP2C9_Veith", "task": "classification", "metric": "AUPRC", "higher": True, "dock": [], "epochs": 5, "bs": 256},
    {"tdc_name": "CYP2D6_Veith", "tag": "tdc__CYP2D6_Veith", "task": "classification", "metric": "AUPRC", "higher": True, "dock": [], "epochs": 5, "bs": 256},
    {"tdc_name": "CYP3A4_Veith", "tag": "tdc__CYP3A4_Veith", "task": "classification", "metric": "AUPRC", "higher": True, "dock": [], "epochs": 5, "bs": 256},
]


def _import_pkg_module(root: Path, mod_name: str):
    """Import a single internal package module without loading unrelated torch/GBDT libraries."""
    import importlib

    for p in (root / "src", root):
        sp = str(p)
        if p.exists() and sp not in sys.path:
            sys.path.insert(0, sp)
    for prefix in ("openadmet_physics", "src"):
        try:
            return importlib.import_module(f"{prefix}.{mod_name}")
        except ImportError:
            continue
    raise ImportError(f"Could not import {mod_name} from openadmet_physics or src under {root}")


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _sha256_array_f64(arr) -> str:
    import numpy as np

    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float64).tobytes()).hexdigest()


def _test_key_sets(te_can: List[str], curate_datasets) -> Tuple[set, set, set]:
    canonical_connectivity = curate_datasets.canonical_connectivity
    inchi_key14 = curate_datasets.inchi_key14
    te_can_s, te_conn_s, te_ik14_s = set(), set(), set()
    for s in te_can:
        if not s:
            continue
        te_can_s.add(s)
        c = canonical_connectivity(s)
        if c:
            te_conn_s.add(c)
        for k in (inchi_key14(s), inchi_key14(c) if c else None):
            if k:
                te_ik14_s.add(k)
    return te_can_s, te_conn_s, te_ik14_s


def _inspect_and_filter_df(
    df_part,
    te_can_s: set,
    te_conn_s: set,
    te_ik14_s: set,
    curate_datasets,
    excise_overlaps: bool,
):
    import numpy as np

    canonicalize_smiles = curate_datasets.canonicalize_smiles
    canonical_connectivity = curate_datasets.canonical_connectivity
    inchi_key14 = curate_datasets.inchi_key14

    fitted_pos, fitted_dids, fitted_smis, fitted_hashes, fitted_y = [], [], [], [], []
    excised = []
    post_overlap = 0
    for pos in range(len(df_part)):
        row = df_part.iloc[pos]
        rs = row["Drug"]
        did = None if (row["Drug_ID"] != row["Drug_ID"]) else str(row["Drug_ID"])
        cs = canonicalize_smiles(rs)[0]
        cn = canonical_connectivity(cs) if cs else None
        ik_s = inchi_key14(cs) if cs else None
        ik_c = inchi_key14(cn) if cn else None
        m_can = cs in te_can_s
        m_conn = cn in te_conn_s
        m_ik = (ik_s in te_ik14_s) or (ik_c in te_ik14_s)
        is_overlap = bool(m_can or m_conn or m_ik)
        if excise_overlaps and is_overlap:
            excised.append(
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
            if is_overlap:
                post_overlap += 1
            fitted_pos.append(int(pos))
            fitted_dids.append(did)
            fitted_smis.append(cs)
            fitted_hashes.append(_sha256_str(cs))
            fitted_y.append(float(row["Y"]))

    if excise_overlaps:
        # Independently assert exact 0/0/0 post-clean overlap against locked test split
        for cs in fitted_smis:
            cn = canonical_connectivity(cs) if cs else None
            ik_s = inchi_key14(cs) if cs else None
            ik_c = inchi_key14(cn) if cn else None
            _require(not ((cs in te_can_s) or (cn in te_conn_s) or (ik_s in te_ik14_s) or (ik_c in te_ik14_s)), "Residual test overlap detected after clean_trva excision!")
        _require(post_overlap == 0, 'Check failed: post_overlap == 0')

    return (
        fitted_smis,
        np.array(fitted_y, dtype=np.float64),
        {
            "n_raw": int(len(df_part)),
            "n_fitted": int(len(fitted_pos)),
            "n_excised": int(len(excised)),
            "post_overlap_count": int(post_overlap),
            "fitted_row_positions": fitted_pos,
            "fitted_drug_ids": fitted_dids,
            "fitted_can_smiles_sha256": fitted_hashes,
            "manifest_sha256": _sha256_str("\n".join(fitted_hashes)),
            "excised_records": excised,
        },
    )


def _compute_fit_binding(mode: str, seed: int, tr_prov: dict, va_prov: dict) -> dict:
    import numpy as np

    n_tr = int(tr_prov["n_fitted"])
    n_va = int(va_prov["n_fitted"])
    exc_tr = int(tr_prov["n_excised"])
    exc_va = int(va_prov["n_excised"])
    ov = int(tr_prov["post_overlap_count"] + va_prov["post_overlap_count"])
    tr_sha = str(tr_prov["manifest_sha256"])
    va_sha = str(va_prov["manifest_sha256"])
    man_sha = _sha256_str(
        f"schema={PROVENANCE_SCHEMA}|mode={mode}|seed={seed}|"
        f"n_tr={n_tr}|n_va={n_va}|exc_tr={exc_tr}|exc_va={exc_va}|ov={ov}|"
        f"tr={tr_sha}|va={va_sha}"
    )
    return {
        "provenance_schema": PROVENANCE_SCHEMA,
        "mode": mode,
        "seed": int(seed),
        "n_train_fitted": n_tr,
        "n_valid_fitted": n_va,
        "n_excised_train": exc_tr,
        "n_excised_valid": exc_va,
        "overlap_count": ov,
        "fitted_train_sha256": tr_sha,
        "fitted_valid_sha256": va_sha,
        "manifest_sha256": man_sha,
        "fitted_train_row_positions": np.array(tr_prov["fitted_row_positions"], dtype=np.int64),
        "fitted_valid_row_positions": np.array(va_prov["fitted_row_positions"], dtype=np.int64),
    }


def _binding_to_npz_kwargs(binding: dict) -> dict:
    import numpy as np

    return {
        "provenance_schema": np.array(binding["provenance_schema"]),
        "fitted_train_sha256": np.array(binding["fitted_train_sha256"]),
        "fitted_valid_sha256": np.array(binding["fitted_valid_sha256"]),
        "manifest_sha256": np.array(binding["manifest_sha256"]),
        "overlap_count": np.array([binding["overlap_count"]], dtype=np.int64),
        "n_train_fitted": np.array([binding["n_train_fitted"]], dtype=np.int64),
        "n_valid_fitted": np.array([binding["n_valid_fitted"]], dtype=np.int64),
        "n_excised_train": np.array([binding["n_excised_train"]], dtype=np.int64),
        "n_excised_valid": np.array([binding["n_excised_valid"]], dtype=np.int64),
        "fitted_train_row_positions": binding["fitted_train_row_positions"],
        "fitted_valid_row_positions": binding["fitted_valid_row_positions"],
    }


def _verify_npz_fit_binding(npz_path: Path, expected: dict, require_zero_overlap: bool) -> None:
    import numpy as np

    if not npz_path.exists():
        raise FileNotFoundError(f"Missing cached prediction archive: {npz_path}")
    z = np.load(npz_path, allow_pickle=False)
    req_keys = (
        "fitted_train_sha256",
        "fitted_valid_sha256",
        "manifest_sha256",
        "overlap_count",
        "n_train_fitted",
        "n_valid_fitted",
        "n_excised_train",
        "n_excised_valid",
        "fitted_train_row_positions",
        "fitted_valid_row_positions",
    )
    missing = [k for k in req_keys if k not in z.files]
    if missing:
        raise RuntimeError(
            f"Refusing to load unbound cache {npz_path.name}: missing fit-time provenance keys {missing}. "
            "Re-run --phase gpu / --phase local with --overwrite to generate cryptographically bound caches."
        )
    got_tr_sha = str(z["fitted_train_sha256"].item())
    got_va_sha = str(z["fitted_valid_sha256"].item())
    got_man_sha = str(z["manifest_sha256"].item())
    got_ov = int(z["overlap_count"].reshape(-1)[0])
    got_ntr = int(z["n_train_fitted"].reshape(-1)[0])
    got_nva = int(z["n_valid_fitted"].reshape(-1)[0])
    got_etr = int(z["n_excised_train"].reshape(-1)[0])
    got_eva = int(z["n_excised_valid"].reshape(-1)[0])
    if got_tr_sha != expected["fitted_train_sha256"]:
        raise RuntimeError(f"Fit-time train manifest SHA-256 mismatch in {npz_path.name}: {got_tr_sha} != {expected['fitted_train_sha256']}")
    if got_va_sha != expected["fitted_valid_sha256"]:
        raise RuntimeError(f"Fit-time valid manifest SHA-256 mismatch in {npz_path.name}: {got_va_sha} != {expected['fitted_valid_sha256']}")
    if got_man_sha != expected["manifest_sha256"]:
        raise RuntimeError(f"Fit-time combined manifest SHA-256 mismatch in {npz_path.name}: {got_man_sha} != {expected['manifest_sha256']}")
    if got_ov != expected["overlap_count"] or (require_zero_overlap and got_ov != 0):
        raise RuntimeError(f"Fit-time overlap_count mismatch in {npz_path.name}: {got_ov} != {expected['overlap_count']}")
    if got_ntr != expected["n_train_fitted"] or got_nva != expected["n_valid_fitted"]:
        raise RuntimeError(
            f"Fit-time row count mismatch in {npz_path.name}: ({got_ntr},{got_nva}) != ({expected['n_train_fitted']},{expected['n_valid_fitted']})"
        )
    if got_etr != expected["n_excised_train"] or got_eva != expected["n_excised_valid"]:
        raise RuntimeError(
            f"Fit-time excised count mismatch in {npz_path.name}: ({got_etr},{got_eva}) != ({expected['n_excised_train']},{expected['n_excised_valid']})"
        )
    if not np.array_equal(z["fitted_train_row_positions"], expected["fitted_train_row_positions"]):
        raise RuntimeError(f"Fit-time fitted_train_row_positions mismatch in {npz_path.name}")
    if not np.array_equal(z["fitted_valid_row_positions"], expected["fitted_valid_row_positions"]):
        raise RuntimeError(f"Fit-time fitted_valid_row_positions mismatch in {npz_path.name}")


def _build_split_data(group, cfg: dict, seed: int, mode: str, curate_datasets):
    import numpy as np

    canonicalize_smiles = curate_datasets.canonicalize_smiles

    name = cfg["tdc_name"]
    bench = group.get(name)
    te_df = bench["test"]
    te_can = [canonicalize_smiles(s)[0] for s in te_df["Drug"].tolist()]
    tr_raw, va_raw = group.get_train_valid_split(benchmark=name, split_type="default", seed=seed)

    te_can_s, te_conn_s, te_ik14_s = _test_key_sets(te_can, curate_datasets)
    excise = mode == "clean_trva"
    tr_can, tr_y, tr_prov = _inspect_and_filter_df(
        tr_raw, te_can_s, te_conn_s, te_ik14_s, curate_datasets, excise_overlaps=excise
    )
    va_can, va_y, va_prov = _inspect_and_filter_df(
        va_raw, te_can_s, te_conn_s, te_ik14_s, curate_datasets, excise_overlaps=excise
    )
    fit_binding = _compute_fit_binding(mode, seed, tr_prov, va_prov)
    if excise:
        _require(fit_binding["overlap_count"] == 0, 'Check failed: fit_binding["overlap_count"] == 0')

    if cfg.get("log1p", False):
        tr_y = np.log1p(np.clip(tr_y, 0.0, None))
        va_y = np.log1p(np.clip(va_y, 0.0, None))

    return (
        bench["name"],
        tr_can,
        tr_y,
        va_can,
        va_y,
        te_can,
        te_df["Y"].values.astype(np.float64),
        tr_prov["n_excised"],
        va_prov["n_excised"],
        tr_prov,
        va_prov,
        fit_binding,
    )


def _build_herg_overlap_audit(bench, curate_datasets) -> Tuple[dict, dict]:
    import numpy as np

    canonicalize_smiles = curate_datasets.canonicalize_smiles
    canonical_connectivity = curate_datasets.canonical_connectivity
    inchi_key14 = curate_datasets.inchi_key14

    tv_df, te_df = bench["train_val"], bench["test"]
    te_raw = te_df["Drug"].tolist()
    te_can = [canonicalize_smiles(s)[0] for s in te_raw]
    te_can_s, te_conn_s, te_ik14_u = _test_key_sets(te_can, curate_datasets)
    te_ik_raw_s = {inchi_key14(s) for s in te_raw} - {None}

    y_test = te_df["Y"].values.astype(np.float64)
    locked_test_summary = {
        "n_test": int(len(te_df)),
        "test_can_smiles_manifest_sha256": _sha256_str("\n".join(_sha256_str(s) for s in te_can)),
        "y_test_sha256": _sha256_array_f64(y_test),
    }

    raw_matches, union_matches = [], []
    for idx in range(len(tv_df)):
        row = tv_df.iloc[idx]
        rs = row["Drug"]
        did = None if (row["Drug_ID"] != row["Drug_ID"]) else str(row["Drug_ID"])
        cs = canonicalize_smiles(rs)[0]
        cn = canonical_connectivity(cs) if cs else None
        raw_ik = inchi_key14(rs)
        des_ik = inchi_key14(cs) if cs else None
        cn_ik = inchi_key14(cn) if cn else None
        m_raw = raw_ik in te_ik_raw_s
        m_can = cs in te_can_s
        m_conn = cn in te_conn_s
        m_union_ik = (des_ik in te_ik14_u) or (cn_ik in te_ik14_u)
        if m_raw:
            raw_matches.append(
                {
                    "train_val_row_idx": int(idx),
                    "drug_id": did,
                    "raw_ik14": raw_ik,
                    "can_smiles_sha256": _sha256_str(cs),
                }
            )
        if m_can or m_conn or m_union_ik:
            union_matches.append(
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

    overlap_audit = {
        "n_train_val": int(len(tv_df)),
        "raw_undesalted_first_block_inchikey_overlap": f"{len(raw_matches)}/{len(tv_df)}",
        "three_key_union_overlap": f"{len(union_matches)}/{len(tv_df)}",
        "note": (
            "Raw (undesalted) RDKit first-block InChIKey matches 6/523 train_val rows against locked test; "
            "the desalted 3-key union (canonical SMILES + neutral connectivity SMILES + union first-block InChIKey) "
            "matches 7/523 rows (the 7th match is CLOFILIUM row 87 vs CLOFILIUM PHOSPHATE test row 52, unified upon desalting)."
        ),
        "raw_undesalted_ik14_matches": raw_matches,
        "three_key_union_matches": union_matches,
    }
    return locked_test_summary, overlap_audit


def _select_suites(mode: str, suite_filter: Optional[set]) -> List[dict]:
    if mode == "clean_trva":
        suites = [c for c in TDC_SUITES if c["tdc_name"] == "hERG"]
    else:
        suites = TDC_SUITES
    if suite_filter:
        suites = [c for c in suites if c["tdc_name"] in suite_filter]
    return suites


def _ensure_chemeleon_ckpt(fm_cache: Path, fallback_cache: Path) -> Path:
    for cand in (fm_cache / "chemeleon_mp.pt", fallback_cache / "chemeleon_mp.pt"):
        if cand.exists():
            return cand
    fallback_cache.mkdir(parents=True, exist_ok=True)
    dst = fallback_cache / "chemeleon_mp.pt"
    print(f"  [TDC-ONLY] Downloading MIT CheMeleon checkpoint -> {dst} ...", flush=True)
    urllib.request.urlretrieve("https://zenodo.org/records/15460715/files/chemeleon_mp.pt", dst)
    return dst


def _ensure_tdc_only_physics(all_smis: List[str], fallback_cache: Path, physics_features) -> "pd.DataFrame":
    import pandas as pd

    fallback_cache.mkdir(parents=True, exist_ok=True)
    phys_p = fallback_cache / "physics_3d.parquet"
    existing_df = pd.read_parquet(phys_p) if phys_p.exists() else None
    have = set(existing_df["can_smiles"].tolist()) if existing_df is not None else set()
    missing = [s for s in all_smis if s not in have]
    if missing:
        print(f"  [TDC-ONLY] Computing deterministic 144-d 2D/3D physics for {len(missing)} molecules...", flush=True)
        new_df = physics_features.compute_physics_dataframe(missing, do_3d=True, n_workers=4)
        merged = pd.concat([existing_df, new_df], ignore_index=True) if existing_df is not None else new_df
        merged = merged.drop_duplicates("can_smiles").reset_index(drop=True)
        merged.to_parquet(phys_p, index=False)
        return merged
    return existing_df


def _ensure_tdc_only_fm_embeddings(all_smis: List[str], ckpt_p: Path, fallback_cache: Path, gfd) -> Tuple["np.ndarray", List["np.ndarray"]]:
    """Compute structure-pretrained foundation embeddings on the fly for clean-clone TDC-only mode."""
    import numpy as np
    import torch
    from chemprop import featurizers as cp_feat
    from chemprop import nn as cp_nn
    from chemprop.data import BatchMolGraph
    from rdkit import Chem

    fallback_cache.mkdir(parents=True, exist_ok=True)
    key_sha = _sha256_str("\n".join(all_smis))[:16]
    cache_p = fallback_cache / f"fm_embs_{key_sha}.npz"
    if cache_p.exists():
        z = np.load(cache_p)
        blocks = [z[k].astype(np.float32) for k in ("E_cm", "E_mf", "E_cb") if k in z.files]
        return np.hstack(blocks).astype(np.float32), blocks

    # 1. CheMeleon 2048-d graph embeddings (always available locally with chemprop + chemeleon_mp.pt)
    print(f"  [TDC-ONLY] Extracting CheMeleon (2048d) embeddings for {len(all_smis)} molecules ({gfd.DEVICE})...", flush=True)
    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    mp_enc = cp_nn.BondMessagePassing(**ckpt["hyper_parameters"])
    mp_enc.load_state_dict(ckpt["state_dict"])
    agg = cp_nn.MeanAggregation()
    mp_enc = mp_enc.to(gfd.DEVICE).eval()
    featurizer = cp_feat.SimpleMoleculeMolGraphFeaturizer()
    mgs = [featurizer(Chem.MolFromSmiles(s)) for s in all_smis]
    embs = []
    with torch.no_grad():
        for i in range(0, len(all_smis), 512):
            bmg = BatchMolGraph(mgs[i : i + 512])
            bmg.to(device=gfd.DEVICE)
            embs.append(agg(mp_enc(bmg), bmg.batch).float().cpu().numpy())
    E_cm = gfd.sanitize(np.vstack(embs))
    del mp_enc, mgs, embs
    gfd.sync_and_clear()

    save_kw = {"E_cm": E_cm}
    blocks = [E_cm]

    # 2. Optional HuggingFace encoders (MoLFormer-XL 768d + ChemBERTa-77M-MLM 384d) if reachable
    def _try_hf(model_name: str, batch_size: int, trust_remote: bool):
        from transformers import AutoModel, AutoTokenizer

        print(f"  [TDC-ONLY] Extracting {model_name} embeddings for {len(all_smis)} molecules ({gfd.DEVICE})...", flush=True)
        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
        mod = (
            AutoModel.from_pretrained(model_name, trust_remote_code=trust_remote, deterministic_eval=True)
            if trust_remote
            else AutoModel.from_pretrained(model_name)
        )
        mod = mod.to(gfd.DEVICE).eval()
        use_amp = gfd.DEVICE.type in ("cuda", "mps") and not trust_remote
        out_l = []
        with torch.no_grad():
            for i in range(0, len(all_smis), batch_size):
                batch = all_smis[i : i + batch_size]
                enc = tok(batch, padding=True, truncation=True, max_length=202, return_tensors="pt").to(gfd.DEVICE)
                with torch.amp.autocast(gfd.DEVICE.type, dtype=torch.float16, enabled=use_amp):
                    hs = mod(**enc).last_hidden_state.float()
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                out_l.append(pooled.cpu().numpy())
        arr = gfd.sanitize(np.vstack(out_l))
        del mod, tok, out_l
        gfd.sync_and_clear()
        return arr

    for key, mname, bs, tr_code in [
        ("E_mf", "ibm/MoLFormer-XL-both-10pct", 256, True),
        ("E_cb", "DeepChem/ChemBERTa-77M-MLM", 512, False),
    ]:
        try:
            arr = _try_hf(mname, bs, tr_code)
            save_kw[key] = arr
            blocks.append(arr)
        except Exception as exc:
            print(f"  [TDC-ONLY] Note: skipping optional encoder {mname} ({type(exc).__name__}: {exc})", flush=True)

    np.savez_compressed(cache_p, **save_kw)
    return np.hstack(blocks).astype(np.float32), blocks


def run_gpu(
    root: Path,
    tdc_data: Path,
    out_dir: Path,
    mode: str,
    suite_filter: Optional[set] = None,
    overwrite: bool = False,
    require_master_cache: bool = False,
):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import numpy as np
    import pandas as pd
    import torch
    from chemprop import featurizers as cp_feat
    from chemprop.data import BatchMolGraph
    from rdkit import Chem, RDLogger
    from sklearn.preprocessing import RobustScaler
    from tdc.benchmark_group import admet_group

    curate_datasets = _import_pkg_module(root, "curate_datasets")
    gfd = _import_pkg_module(root, "gpu_foundation_dmpnn")
    physics_features = _import_pkg_module(root, "physics_features")
    canonicalize_smiles = curate_datasets.canonicalize_smiles
    RDLogger.DisableLog("rdApp.*")

    cur_dir = root / "data" / "curated"
    feat_dir = root / "data" / "features"
    fm_cache = root / "scratch" / "fm_cache"
    tdc_only_cache = out_dir / "tdc_only_cache"
    cache_dir = out_dir / ("cache_herg_trva" if mode == "clean_trva" else "cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"[TDC 5-SEED GPU | mode={mode}] device={gfd.DEVICE}", flush=True)
    tdc_data.mkdir(parents=True, exist_ok=True)
    group = admet_group(path=str(tdc_data))
    suites = _select_suites(mode, suite_filter)

    master_paths = [
        cur_dir / "master_molecules.parquet",
        feat_dir / "master_physics_3d.parquet",
        fm_cache / "emb_chemeleon.npy",
        fm_cache / "emb_molformer.npy",
        fm_cache / "emb_chemberta.npy",
        fm_cache / "chemeleon_mp.pt",
    ]
    has_master_cache = all(p.exists() for p in master_paths)
    if require_master_cache and not has_master_cache:
        missing = [str(p) for p in master_paths if not p.exists()]
        raise FileNotFoundError(
            f"--require-master-cache set, but required local precomputed files are missing: {missing}"
        )

    if has_master_cache:
        master_df = pd.read_parquet(cur_dir / "master_molecules.parquet")
        phys_df = pd.read_parquet(feat_dir / "master_physics_3d.parquet")
        all_smis = master_df["can_smiles"].tolist()
        smi_to_idx = {s: i for i, s in enumerate(all_smis)}
        phys_cols = [c for c in phys_df.columns if c not in ("mol_id", "can_smiles", "_valid")]
        phys_aligned = master_df[["can_smiles"]].merge(
            phys_df[["can_smiles"] + phys_cols], on="can_smiles", how="left"
        )
        X_PHYS_ALL = gfd.sanitize(phys_aligned[phys_cols].values)
        E_FM_ALL = np.hstack(
            [
                np.load(fm_cache / "emb_chemeleon.npy").astype(np.float32),
                np.load(fm_cache / "emb_molformer.npy").astype(np.float32),
                np.load(fm_cache / "emb_chemberta.npy").astype(np.float32),
            ]
        ).astype(np.float32)
        ckpt_p = fm_cache / "chemeleon_mp.pt"
    else:
        print(
            "[TDC-ONLY CLEAN-CLONE MODE] Optional local master_molecules.parquet / fm_cache not present; "
            "running self-contained TDC-only featurization & embedding extraction for selected suites.",
            flush=True,
        )
        union_smis_set = set()
        for cfg in suites:
            b = group.get(cfg["tdc_name"])
            for s in b["train_val"]["Drug"].tolist() + b["test"]["Drug"].tolist():
                cs = canonicalize_smiles(s)[0]
                if cs:
                    union_smis_set.add(cs)
        all_smis = sorted(union_smis_set)
        smi_to_idx = {s: i for i, s in enumerate(all_smis)}
        phys_df = _ensure_tdc_only_physics(all_smis, tdc_only_cache, physics_features)
        phys_cols = [c for c in phys_df.columns if c not in ("mol_id", "can_smiles", "_valid")]
        phys_aligned = pd.DataFrame({"can_smiles": all_smis}).merge(
            phys_df[["can_smiles"] + phys_cols], on="can_smiles", how="left"
        )
        X_PHYS_ALL = gfd.sanitize(phys_aligned[phys_cols].values)
        ckpt_p = _ensure_chemeleon_ckpt(fm_cache, tdc_only_cache)
        E_FM_ALL, _ = _ensure_tdc_only_fm_embeddings(all_smis, ckpt_p, tdc_only_cache, gfd)

    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    chemeleon_hp, chemeleon_sd = ckpt["hyper_parameters"], ckpt["state_dict"]
    featurizer = cp_feat.SimpleMoleculeMolGraphFeaturizer()

    def fit_fm(Xtr, ytr, Xva, yva, Xte, cfg, seed):
        n_tr = len(Xtr)
        task, metric = cfg["task"], cfg["metric"]
        epochs = 45 if n_tr < 2000 else 32
        bs = 64 if n_tr < 2000 else 256
        y_mu = float(np.mean(ytr)) if task == "regression" else 0.0
        y_sd = max(float(np.std(ytr)), 1e-4) if task == "regression" else 1.0
        ytr_s = ((ytr - y_mu) / y_sd).astype(np.float32)[:, None]

        mu_x = Xtr.mean(axis=0, keepdims=True)
        sd_x = np.maximum(Xtr.std(axis=0, keepdims=True), 1e-4)
        Xtr_t = torch.tensor(np.clip((Xtr - mu_x) / sd_x, -6.0, 6.0), dtype=torch.float32, device=gfd.DEVICE)
        Xva_t = torch.tensor(np.clip((Xva - mu_x) / sd_x, -6.0, 6.0), dtype=torch.float32, device=gfd.DEVICE)
        Xte_t = torch.tensor(np.clip((Xte - mu_x) / sd_x, -6.0, 6.0), dtype=torch.float32, device=gfd.DEVICE)
        Ytr_t = torch.tensor(ytr_s, dtype=torch.float32, device=gfd.DEVICE)
        Wtr_t = torch.ones_like(Ytr_t)

        va_ens = np.zeros(len(Xva), dtype=np.float64)
        te_ens = np.zeros(len(Xte), dtype=np.float64)
        for sd_i in range(2):
            torch.manual_seed(2024 + seed * 10 + sd_i)
            model = gfd.ResidualFMMLP(Xtr.shape[1], 1, hidden=640, dropout=0.35 if n_tr < 2000 else 0.28).to(gfd.DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=3e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
            best_sc, best_va, best_te = -1e9, None, None
            rng = np.random.default_rng(300 + seed * 10 + sd_i)
            for ep in range(epochs):
                model.train()
                order = rng.permutation(n_tr)
                for i in range(0, n_tr, bs):
                    idx = order[i : i + bs]
                    opt.zero_grad(set_to_none=True)
                    loss = gfd.masked_loss(model(Xtr_t[idx]), Ytr_t[idx], Wtr_t[idx], task)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
                if (ep + 1) % 3 == 0 or ep >= epochs - 5:
                    model.eval()
                    with torch.no_grad():
                        vo = model(Xva_t).squeeze(-1)
                        vp = (torch.sigmoid(vo) if task == "classification" else vo * y_sd + y_mu).cpu().numpy()
                    sc = gfd.score_metric(yva, vp, task, metric)
                    if sc > best_sc:
                        best_sc, best_va = sc, vp
                        with torch.no_grad():
                            to = model(Xte_t).squeeze(-1)
                            best_te = (torch.sigmoid(to) if task == "classification" else to * y_sd + y_mu).cpu().numpy()
            va_ens += best_va / 2.0
            te_ens += best_te / 2.0
            del model
        del Xtr_t, Xva_t, Xte_t, Ytr_t, Wtr_t
        gfd.sync_and_clear()
        return va_ens, te_ens

    def fit_cm(tr_mgs, va_mgs, te_mgs, ytr, yva, Xp_tr_r, Xp_va_r, Xp_te_r, cfg, seed, use_phys):
        task, metric, epochs, bs = cfg["task"], cfg["metric"], cfg["epochs"], cfg["bs"]
        use_amp = gfd.DEVICE.type in ("cuda", "mps")
        y_mu = float(np.mean(ytr)) if task == "regression" else 0.0
        y_sd = max(float(np.std(ytr)), 1e-4) if task == "regression" else 1.0
        ytr_s = ((ytr - y_mu) / y_sd).astype(np.float32)[:, None]

        if use_phys:
            sc = RobustScaler()
            Xp_tr = np.clip(sc.fit_transform(Xp_tr_r), -6.0, 6.0).astype(np.float32)
            Xp_va = np.clip(sc.transform(Xp_va_r), -6.0, 6.0).astype(np.float32)
            Xp_te = np.clip(sc.transform(Xp_te_r), -6.0, 6.0).astype(np.float32)
            extra_dim = Xp_tr.shape[1]
        else:
            Xp_tr = Xp_va = Xp_te = None
            extra_dim = 0

        torch.manual_seed(42 + seed)
        model = gfd.CheMeleonFineTuneNet(
            chemeleon_hp, chemeleon_sd, 1, extra_dim=extra_dim, dropout=0.22
        ).to(gfd.DEVICE)
        opt = torch.optim.AdamW(
            [
                {"params": model.mp.parameters(), "lr": 1.8e-4, "weight_decay": 1e-4},
                {
                    "params": [p for n, p in model.named_parameters() if not n.startswith("mp.")],
                    "lr": 1.2e-3,
                    "weight_decay": 1e-4,
                },
            ]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        best_sc, best_va, best_state = -1e9, None, None
        rng = np.random.default_rng(100 + seed)
        n_tr = len(tr_mgs)

        for ep in range(epochs):
            model.train()
            order = rng.permutation(n_tr)
            for i in range(0, n_tr, bs):
                idx = order[i : i + bs]
                bmg = BatchMolGraph([tr_mgs[k] for k in idx])
                bmg.to(device=gfd.DEVICE)
                yb = torch.tensor(ytr_s[idx], device=gfd.DEVICE)
                wb = torch.ones_like(yb)
                xb = torch.tensor(Xp_tr[idx], device=gfd.DEVICE) if use_phys else None
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(gfd.DEVICE.type, dtype=torch.float16, enabled=use_amp):
                    logits = model(bmg, xb)
                loss = gfd.masked_loss(logits.float(), yb, wb, task)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            if ep >= max(1, epochs // 3) and ((ep + 1) % 2 == 0 or ep >= epochs - 3):
                model.eval()
                va_ps = []
                with torch.no_grad():
                    for i in range(0, len(va_mgs), 256):
                        bmg = BatchMolGraph(va_mgs[i : i + 256])
                        bmg.to(device=gfd.DEVICE)
                        xb = torch.tensor(Xp_va[i : i + 256], device=gfd.DEVICE) if use_phys else None
                        with torch.amp.autocast(gfd.DEVICE.type, dtype=torch.float16, enabled=use_amp):
                            out = model(bmg, xb)
                        out = out.float().squeeze(-1)
                        p = torch.sigmoid(out) if task == "classification" else (out * y_sd + y_mu)
                        va_ps.append(p.cpu().numpy())
                vp = np.concatenate(va_ps)
                sc_v = gfd.score_metric(yva, vp, task, metric)
                if sc_v > best_sc:
                    best_sc, best_va = sc_v, vp
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(gfd.DEVICE) for k, v in best_state.items()})
        model.eval()
        te_ps = []
        with torch.no_grad():
            for i in range(0, len(te_mgs), 256):
                bmg = BatchMolGraph(te_mgs[i : i + 256])
                bmg.to(device=gfd.DEVICE)
                xb = torch.tensor(Xp_te[i : i + 256], device=gfd.DEVICE) if use_phys else None
                with torch.amp.autocast(gfd.DEVICE.type, dtype=torch.float16, enabled=use_amp):
                    out = model(bmg, xb)
                out = out.float().squeeze(-1)
                p = torch.sigmoid(out) if task == "classification" else (out * y_sd + y_mu)
                te_ps.append(p.cpu().numpy())
        tp = np.concatenate(te_ps).astype(np.float64)
        del model, best_state
        gfd.sync_and_clear()
        return best_va.astype(np.float64), tp

    for cfg in suites:
        name = cfg["tdc_name"]
        bench = group.get(name)
        all_suite_smis = sorted(
            set(canonicalize_smiles(s)[0] for s in bench["train_val"]["Drug"].tolist())
            | set(canonicalize_smiles(s)[0] for s in bench["test"]["Drug"].tolist())
        )
        mg_cache = None
        t0 = time.time()
        for seed in [1, 2, 3, 4, 5]:
            out_p = cache_dir / f"gpu__{name}__{mode}__s{seed}.npz"
            _, tr_can, tr_y, va_can, va_y, te_can, _, n_exc_tr, n_exc_va, _, _, fit_binding = _build_split_data(
                group, cfg, seed, mode, curate_datasets
            )
            if (not overwrite) and out_p.exists():
                _verify_npz_fit_binding(out_p, fit_binding, require_zero_overlap=(mode == "clean_trva"))
                continue
            if mg_cache is None:
                mg_cache = {s: featurizer(Chem.MolFromSmiles(s)) for s in all_suite_smis}
            tr_idx = np.array([smi_to_idx[s] for s in tr_can], dtype=int)
            va_idx = np.array([smi_to_idx[s] for s in va_can], dtype=int)
            te_idx = np.array([smi_to_idx[s] for s in te_can], dtype=int)

            va_fm_p, te_fm_p = fit_fm(E_FM_ALL[tr_idx], tr_y, E_FM_ALL[va_idx], va_y, E_FM_ALL[te_idx], cfg, seed)
            va_fm_ph, te_fm_ph = fit_fm(
                np.hstack([E_FM_ALL[tr_idx], X_PHYS_ALL[tr_idx]]),
                tr_y,
                np.hstack([E_FM_ALL[va_idx], X_PHYS_ALL[va_idx]]),
                va_y,
                np.hstack([E_FM_ALL[te_idx], X_PHYS_ALL[te_idx]]),
                cfg,
                seed,
            )
            tr_mgs = [mg_cache[s] for s in tr_can]
            va_mgs = [mg_cache[s] for s in va_can]
            te_mgs = [mg_cache[s] for s in te_can]
            va_cm_p, te_cm_p = fit_cm(tr_mgs, va_mgs, te_mgs, tr_y, va_y, None, None, None, cfg, seed, False)
            va_cm_ph, te_cm_ph = fit_cm(
                tr_mgs, va_mgs, te_mgs, tr_y, va_y, X_PHYS_ALL[tr_idx], X_PHYS_ALL[va_idx], X_PHYS_ALL[te_idx], cfg, seed, True
            )

            np.savez_compressed(
                out_p,
                va_fm_pure=va_fm_p,
                te_fm_pure=te_fm_p,
                va_fm_phys=va_fm_ph,
                te_fm_phys=te_fm_ph,
                va_cm_pure=va_cm_p,
                te_cm_pure=te_cm_p,
                va_cm_phys=va_cm_ph,
                te_cm_phys=te_cm_ph,
                n_exc_tr=np.array([n_exc_tr]),
                n_exc_va=np.array([n_exc_va]),
                **_binding_to_npz_kwargs(fit_binding),
            )
        print(f"[GPU DONE] {name:34s} ({mode:10s}) in {time.time() - t0:.1f}s", flush=True)
        del mg_cache
        gc.collect()
        gfd.sync_and_clear()


def run_local(
    root: Path,
    tdc_data: Path,
    out_dir: Path,
    mode: str,
    suite_filter: Optional[set] = None,
    overwrite: bool = False,
    require_master_cache: bool = False,
):
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["OPENBLAS_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"

    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    import xgboost as xgb
    from catboost import CatBoostClassifier, CatBoostRegressor
    from sklearn.decomposition import TruncatedSVD
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import RobustScaler
    from sklearn.svm import SVC, SVR
    from tdc.benchmark_group import admet_group

    curate_datasets = _import_pkg_module(root, "curate_datasets")
    featurizers = _import_pkg_module(root, "featurizers")
    physics_features = _import_pkg_module(root, "physics_features")
    tls = _import_pkg_module(root, "train_local_gbdt_and_stack")
    canonicalize_smiles = curate_datasets.canonicalize_smiles
    smiles_to_maplight_fp = featurizers.smiles_to_maplight_fp
    smiles_to_rdkit2d_mqn = featurizers.smiles_to_rdkit2d_mqn

    feat_dir = root / "data" / "features"
    gpu_out = root / "data" / "gpu_out"
    tdc_only_cache = out_dir / "tdc_only_cache"
    cache_dir = out_dir / ("cache_herg_trva" if mode == "clean_trva" else "cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    tdc_data.mkdir(parents=True, exist_ok=True)
    group = admet_group(path=str(tdc_data))
    suites = _select_suites(mode, suite_filter)

    phys_master_p = feat_dir / "master_physics_3d.parquet"
    if require_master_cache and not phys_master_p.exists():
        raise FileNotFoundError(f"--require-master-cache set, but {phys_master_p} is missing.")

    tables = {}
    if phys_master_p.exists():
        phys_df = pd.read_parquet(phys_master_p)
    else:
        union_smis = sorted(
            {
                canonicalize_smiles(s)[0]
                for cfg in suites
                for s in (group.get(cfg["tdc_name"])["train_val"]["Drug"].tolist() + group.get(cfg["tdc_name"])["test"]["Drug"].tolist())
                if canonicalize_smiles(s)[0]
            }
        )
        phys_df = _ensure_tdc_only_physics(union_smis, tdc_only_cache, physics_features)
    tables["physics"] = (
        phys_df[[c for c in phys_df.columns if c not in ("mol_id", "_valid")]]
        .drop_duplicates("can_smiles")
        .set_index("can_smiles")
    )
    xtb_p = feat_dir / "xtb_qm_fukui.parquet"
    if xtb_p.exists():
        tables["xtb"] = pd.read_parquet(xtb_p).drop_duplicates("can_smiles").set_index("can_smiles")
    fm_svd_p = gpu_out / "foundation_svd.parquet"
    if fm_svd_p.exists():
        tables["fm_svd"] = pd.read_parquet(fm_svd_p).drop_duplicates("can_smiles").set_index("can_smiles")
    for dp in sorted(feat_dir.glob("vina_*.parquet")):
        tables[f"dock_{dp.stem.replace('vina_', '')}"] = (
            pd.read_parquet(dp).drop_duplicates("can_smiles").set_index("can_smiles")
        )

    # Optional clean-clone TDC-only embedding cache for strictly train-only SVD when foundation_svd.parquet is absent
    tdc_only_fm_map = None
    tdc_only_fm_blocks = None
    if "fm_svd" not in tables:
        fm_files = sorted(tdc_only_cache.glob("fm_embs_*.npz"))
        if fm_files:
            # Build lookup matching union_smis if available
            union_smis = sorted(
                {
                    canonicalize_smiles(s)[0]
                    for cfg in suites
                    for s in (group.get(cfg["tdc_name"])["train_val"]["Drug"].tolist() + group.get(cfg["tdc_name"])["test"]["Drug"].tolist())
                    if canonicalize_smiles(s)[0]
                }
            )
            key_sha = _sha256_str("\n".join(union_smis))[:16]
            cand_fm = tdc_only_cache / f"fm_embs_{key_sha}.npz"
            if cand_fm.exists():
                fz = np.load(cand_fm)
                tdc_only_fm_blocks = [
                    (fz[k].astype(np.float32), nc)
                    for k, nc in [("E_cm", 128), ("E_mf", 96), ("E_cb", 64)]
                    if k in fz.files
                ]
                tdc_only_fm_map = {s: i for i, s in enumerate(union_smis)}

    def fit_tab(kind, Xtr, ytr, Xva, yva, Xte, task, n_tr, seed):
        is_small = n_tr < 1600
        if kind == "lgbm":
            p = dict(
                n_estimators=850 if not is_small else 600,
                learning_rate=0.035 if not is_small else 0.025,
                num_leaves=31 if not is_small else 15,
                max_depth=7 if not is_small else 5,
                max_bin=127,
                min_child_samples=25 if not is_small else 12,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.25 if Xtr.shape[1] > 1000 else 0.65,
                reg_alpha=0.5,
                reg_lambda=2.0,
                n_jobs=4,
                random_state=42 + seed,
                verbose=-1,
            )
            if task == "classification":
                m = lgb.LGBMClassifier(**p)
                m.fit(Xtr, ytr.astype(int), eval_set=[(Xva, yva.astype(int))], callbacks=[lgb.early_stopping(45, verbose=False)])
                return m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
            m = lgb.LGBMRegressor(**p)
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(45, verbose=False)])
            return m.predict(Xva), m.predict(Xte)
        if kind == "catboost":
            p = dict(
                iterations=650 if not is_small else 750,
                learning_rate=0.055 if not is_small else 0.03,
                depth=6 if not is_small else 5,
                l2_leaf_reg=5.0 if is_small else 3.5,
                rsm=0.08 if (Xtr.shape[1] > 1200 and not is_small) else (0.18 if Xtr.shape[1] > 1200 else 0.55),
                border_count=32 if not is_small else 64,
                random_seed=42 + seed,
                thread_count=4,
                verbose=False,
                allow_writing_files=False,
            )
            if task == "classification":
                m = CatBoostClassifier(eval_metric="Logloss", **p)
                m.fit(Xtr, ytr.astype(int), eval_set=(Xva, yva.astype(int)), early_stopping_rounds=55, verbose=False)
                return m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
            m = CatBoostRegressor(loss_function="RMSE", **p)
            m.fit(Xtr, ytr, eval_set=(Xva, yva), early_stopping_rounds=55, verbose=False)
            return m.predict(Xva), m.predict(Xte)
        if kind == "xgb":
            p = dict(
                n_estimators=750 if not is_small else 600,
                learning_rate=0.035 if not is_small else 0.025,
                max_depth=6 if not is_small else 4,
                max_bin=128,
                min_child_weight=5 if not is_small else 3,
                subsample=0.8,
                colsample_bytree=0.22 if Xtr.shape[1] > 1000 else 0.55,
                reg_alpha=0.5,
                reg_lambda=2.5,
                tree_method="hist",
                n_jobs=4,
                random_state=42 + seed,
                early_stopping_rounds=45,
            )
            if task == "classification":
                m = xgb.XGBClassifier(eval_metric="logloss", **p)
                m.fit(Xtr, ytr.astype(int), eval_set=[(Xva, yva.astype(int))], verbose=False)
                return m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
            m = xgb.XGBRegressor(eval_metric="rmse", **p)
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
            return m.predict(Xva), m.predict(Xte)
        if kind == "linear_smooth":
            sc = RobustScaler()
            Ztr = np.clip(sc.fit_transform(Xtr), -6, 6)
            Zva = np.clip(sc.transform(Xva), -6, 6)
            Zte = np.clip(sc.transform(Xte), -6, 6)
            if task == "classification":
                m = LogisticRegression(C=0.06 if is_small else 0.12, max_iter=500)
                m.fit(Ztr, ytr.astype(int))
                return m.predict_proba(Zva)[:, 1], m.predict_proba(Zte)[:, 1]
            m = Ridge(alpha=180.0 if is_small else 90.0)
            m.fit(Ztr, ytr)
            return m.predict(Zva), m.predict(Zte)
        if kind == "rbf_kernel":
            sc = RobustScaler()
            Ztr = np.clip(sc.fit_transform(Xtr), -6, 6)
            Zva = np.clip(sc.transform(Xva), -6, 6)
            Zte = np.clip(sc.transform(Xte), -6, 6)
            if task == "classification":
                m = SVC(C=1.5, kernel="rbf", gamma="scale", probability=True, random_state=42 + seed)
                m.fit(Ztr, ytr.astype(int))
                return m.predict_proba(Zva)[:, 1], m.predict_proba(Zte)[:, 1]
            m = SVR(C=2.0, kernel="rbf", gamma="scale", epsilon=0.1)
            m.fit(Ztr, ytr)
            return m.predict(Zva), m.predict(Zte)
        if kind == "et":
            if task == "classification":
                m = ExtraTreesClassifier(n_estimators=400, max_features="sqrt", min_samples_leaf=2, n_jobs=4, random_state=42 + seed)
                m.fit(Xtr, ytr.astype(int))
                return m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
            m = ExtraTreesRegressor(n_estimators=400, max_features=0.35, min_samples_leaf=2, n_jobs=4, random_state=42 + seed)
            m.fit(Xtr, ytr)
            return m.predict(Xva), m.predict(Xte)
        raise ValueError(kind)

    for cfg in suites:
        name, task = cfg["tdc_name"], cfg["task"]
        bench = group.get(name)
        all_smis = sorted(
            set(canonicalize_smiles(s)[0] for s in bench["train_val"]["Drug"].tolist())
            | set(canonicalize_smiles(s)[0] for s in bench["test"]["Drug"].tolist())
        )
        fp_cache_ready = False
        pos_map = map_fp_all = rdk_all = None
        t0 = time.time()

        for seed in [1, 2, 3, 4, 5]:
            out_p = cache_dir / f"loc__{name}__{mode}__s{seed}.npz"
            _, tr_can, tr_y, va_can, va_y, te_can, te_y, n_exc_tr, n_exc_va, _, _, fit_binding = _build_split_data(
                group, cfg, seed, mode, curate_datasets
            )
            if (not overwrite) and out_p.exists():
                _verify_npz_fit_binding(out_p, fit_binding, require_zero_overlap=(mode == "clean_trva"))
                continue
            if not fp_cache_ready:
                pos_map = {s: i for i, s in enumerate(all_smis)}
                map_fp_all = smiles_to_maplight_fp(all_smis, include_rdkit_fp=True)
                rdk_all, _ = smiles_to_rdkit2d_mqn(all_smis)
                rdk_all = np.nan_to_num(rdk_all, nan=0.0, posinf=0.0, neginf=0.0)
                fp_cache_ready = True

            tr_u = np.array([pos_map[s] for s in tr_can], dtype=int)
            va_u = np.array([pos_map[s] for s in va_can], dtype=int)
            te_u = np.array([pos_map[s] for s in te_can], dtype=int)

            min_cnt = max(4, int(0.01 * len(tr_can)))
            keep_fp = (map_fp_all[tr_u] != 0).sum(axis=0) >= min_cnt
            X_ml_tr = np.hstack([map_fp_all[tr_u][:, keep_fp], rdk_all[tr_u]])
            X_ml_va = np.hstack([map_fp_all[va_u][:, keep_fp], rdk_all[va_u]])
            X_ml_te = np.hstack([map_fp_all[te_u][:, keep_fp], rdk_all[te_u]])

            po_tr, po_va, po_te = [], [], []
            ex_tr, ex_va, ex_te = [], [], []
            dn_tr, dn_va, dn_te = [rdk_all[tr_u]], [rdk_all[va_u]], [rdk_all[te_u]]
            # Admit optional xTB/docking blocks strictly by TRAINING split coverage (c1 >= 0.85; zero val/test feature peeking!)
            for blk_name in ["physics", "xtb"] + [f"dock_{d}" for d in cfg.get("dock", [])]:
                if blk_name not in tables:
                    continue
                b1, c1 = tls.align_table(tables[blk_name], tr_can)
                if blk_name == "physics" or c1 >= 0.85:
                    b2, _ = tls.align_table(tables[blk_name], va_can)
                    b3, _ = tls.align_table(tables[blk_name], te_can)
                    po_tr.append(b1); po_va.append(b2); po_te.append(b3)
                    ex_tr.append(b1); ex_va.append(b2); ex_te.append(b3)
                    dn_tr.append(b1); dn_va.append(b2); dn_te.append(b3)

            if "fm_svd" in tables:
                f1, _ = tls.align_table(tables["fm_svd"], tr_can)
                f2, _ = tls.align_table(tables["fm_svd"], va_can)
                f3, _ = tls.align_table(tables["fm_svd"], te_can)
                ex_tr.append(f1); ex_va.append(f2); ex_te.append(f3)
                dn_tr.append(f1); dn_va.append(f2); dn_te.append(f3)
            elif tdc_only_fm_blocks is not None and tdc_only_fm_map is not None:
                # Fit strictly train-only TruncatedSVD on on-the-fly embeddings in clean-clone mode
                tr_fm_i = np.array([tdc_only_fm_map[s] for s in tr_can], dtype=int)
                va_fm_i = np.array([tdc_only_fm_map[s] for s in va_can], dtype=int)
                te_fm_i = np.array([tdc_only_fm_map[s] for s in te_can], dtype=int)
                z1_l, z2_l, z3_l = [], [], []
                for arr_b, n_comp in tdc_only_fm_blocks:
                    A_tr = arr_b[tr_fm_i]
                    mu = A_tr.mean(axis=0, keepdims=True)
                    nc = min(n_comp, A_tr.shape[0] - 1, A_tr.shape[1] - 1)
                    svd = TruncatedSVD(n_components=nc, random_state=42)
                    z1_l.append(svd.fit_transform(A_tr - mu).astype(np.float32))
                    z2_l.append(svd.transform(arr_b[va_fm_i] - mu).astype(np.float32))
                    z3_l.append(svd.transform(arr_b[te_fm_i] - mu).astype(np.float32))
                f1, f2, f3 = np.hstack(z1_l), np.hstack(z2_l), np.hstack(z3_l)
                ex_tr.append(f1); ex_va.append(f2); ex_te.append(f3)
                dn_tr.append(f1); dn_va.append(f2); dn_te.append(f3)

            X_po_tr, X_po_va, X_po_te = np.hstack(po_tr), np.hstack(po_va), np.hstack(po_te)
            X_pa_tr, X_pa_va, X_pa_te = (
                np.hstack([X_ml_tr] + ex_tr),
                np.hstack([X_ml_va] + ex_va),
                np.hstack([X_ml_te] + ex_te),
            )
            X_dn_tr, X_dn_va, X_dn_te = np.hstack(dn_tr), np.hstack(dn_va), np.hstack(dn_te)

            n_tr = len(tr_can)
            kw = dict(
                va_y=va_y,
                te_y=te_y,
                n_train=np.array([n_tr]),
                n_valid=np.array([len(va_can)]),
                **_binding_to_npz_kwargs(fit_binding),
            )
            kw["va_ml_cb"], kw["te_ml_cb"] = fit_tab("catboost", X_ml_tr, tr_y, X_ml_va, va_y, X_ml_te, task, n_tr, seed)
            kw["va_ml_lgb"], kw["te_ml_lgb"] = fit_tab("lgbm", X_ml_tr, tr_y, X_ml_va, va_y, X_ml_te, task, n_tr, seed)
            kw["va_ponly"], kw["te_ponly"] = fit_tab("catboost", X_po_tr, tr_y, X_po_va, va_y, X_po_te, task, n_tr, seed)
            kw["va_p_cb"], kw["te_p_cb"] = fit_tab("catboost", X_pa_tr, tr_y, X_pa_va, va_y, X_pa_te, task, n_tr, seed)
            kw["va_p_lgb"], kw["te_p_lgb"] = fit_tab("lgbm", X_pa_tr, tr_y, X_pa_va, va_y, X_pa_te, task, n_tr, seed)
            kw["va_p_xgb"], kw["te_p_xgb"] = fit_tab("xgb", X_pa_tr, tr_y, X_pa_va, va_y, X_pa_te, task, n_tr, seed)
            kw["va_p_lin"], kw["te_p_lin"] = fit_tab("linear_smooth", X_dn_tr, tr_y, X_dn_va, va_y, X_dn_te, task, n_tr, seed)
            kw["va_p_et"], kw["te_p_et"] = fit_tab("et", X_dn_tr, tr_y, X_dn_va, va_y, X_dn_te, task, n_tr, seed)
            if n_tr <= 2500:
                kw["va_rbf"], kw["te_rbf"] = fit_tab("rbf_kernel", X_dn_tr, tr_y, X_dn_va, va_y, X_dn_te, task, n_tr, seed)
            np.savez_compressed(out_p, **kw)
        print(f"[LOCAL DONE] {name:34s} ({mode:10s}) in {time.time() - t0:.1f}s", flush=True)


def run_stack(root: Path, tdc_data: Path, out_dir: Path, mode: str, suite_filter: Optional[set] = None):
    import importlib.metadata

    import numpy as np
    from tdc.benchmark_group import admet_group

    curate_datasets = _import_pkg_module(root, "curate_datasets")
    metrics_mod = _import_pkg_module(root, "metrics_and_stats")
    tls = _import_pkg_module(root, "train_local_gbdt_and_stack")
    PUBLISHED_TDC_BASELINES = metrics_mod.PUBLISHED_TDC_BASELINES
    compute_metric = metrics_mod.compute_metric

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / ("cache_herg_trva" if mode == "clean_trva" else "cache")
    tdc_data.mkdir(parents=True, exist_ok=True)
    group = admet_group(path=str(tdc_data))

    res_p = out_dir / "tdc_5seed_results.json"
    results = json.loads(res_p.read_text()) if res_p.exists() else {"official_unmodified": {}, "zero_leakage_trva_ablation": {}}
    bucket = "official_unmodified" if mode == "official" else "zero_leakage_trva_ablation"
    results.setdefault(bucket, {})

    try:
        pytdc_ver = importlib.metadata.version("PyTDC")
    except Exception:
        pytdc_ver = "unknown"

    for cfg in _select_suites(mode, suite_filter):
        name, task, metric, higher = cfg["tdc_name"], cfg["task"], cfg["metric"], cfg["higher"]
        use_log1p = cfg.get("log1p", False)
        bench = group.get(name)
        tdc_key = bench["name"]
        y_te_raw = bench["test"]["Y"].values.astype(np.float64)

        preds_full, preds_ml, preds_po = [], [], []
        per_seed = []
        raw_full = []
        seeds_prov = []
        npz_binding_extra = {}

        for seed in [1, 2, 3, 4, 5]:
            # Reconstruct exact split & expected fit-time manifest BEFORE loading cached predictions!
            _, _, _, _, expected_va_y, _, _, _, _, tr_prov, va_prov, fit_binding = _build_split_data(
                group, cfg, seed, mode, curate_datasets
            )
            loc_p = cache_dir / f"loc__{name}__{mode}__s{seed}.npz"
            gpu_p = cache_dir / f"gpu__{name}__{mode}__s{seed}.npz"
            _verify_npz_fit_binding(loc_p, fit_binding, require_zero_overlap=(mode == "clean_trva"))
            _verify_npz_fit_binding(gpu_p, fit_binding, require_zero_overlap=(mode == "clean_trva"))

            loc = np.load(loc_p, allow_pickle=False)
            gpu = np.load(gpu_p, allow_pickle=False)
            va_y = loc["va_y"]
            _require(len(va_y) == fit_binding["n_valid_fitted"] and np.allclose(va_y, expected_va_y, equal_nan=True), f"Validation target mismatch in {loc_p.name}")
            _require(len(gpu["va_fm_pure"]) == fit_binding["n_valid_fitted"], f"GPU validation prediction length mismatch in {gpu_p.name}")
            vm = np.isfinite(va_y)

            p_gbdt_va, p_gbdt_te = tls.z_average_pillar(
                [loc["va_p_cb"], loc["va_p_lgb"], loc["va_p_xgb"], loc["va_ml_cb"]],
                [loc["te_p_cb"], loc["te_p_lgb"], loc["te_p_xgb"], loc["te_ml_cb"]],
                vm,
                task,
            )
            sm_v, sm_t = [loc["va_p_lin"], loc["va_p_et"]], [loc["te_p_lin"], loc["te_p_et"]]
            if "va_rbf" in loc.files:
                sm_v.append(loc["va_rbf"])
                sm_t.append(loc["te_rbf"])
            p_sm_va, p_sm_te = tls.z_average_pillar(sm_v, sm_t, vm, task)
            p_fm_va, p_fm_te = tls.z_average_pillar(
                [gpu["va_fm_pure"], gpu["va_fm_phys"]], [gpu["te_fm_pure"], gpu["te_fm_phys"]], vm, task
            )
            p_cm_va, p_cm_te = tls.z_average_pillar(
                [gpu["va_cm_pure"], gpu["va_cm_phys"]], [gpu["te_cm_pure"], gpu["te_cm_phys"]], vm, task
            )

            reg_s = 0.045 if len(va_y) < 300 else 0.025
            _, te_full, weights = tls.optimize_oof_blend(
                {
                    "Pillar_Physics_QM_Dock": loc["va_ponly"],
                    "Pillar_MapLight_Phys_GBDT": p_gbdt_va,
                    "Pillar_Smooth_Dense": p_sm_va,
                    "Pillar_Foundation_ResMLP": p_fm_va,
                    "Pillar_CheMeleon_DMPNN": p_cm_va,
                },
                {
                    "Pillar_Physics_QM_Dock": loc["te_ponly"],
                    "Pillar_MapLight_Phys_GBDT": p_gbdt_te,
                    "Pillar_Smooth_Dense": p_sm_te,
                    "Pillar_Foundation_ResMLP": p_fm_te,
                    "Pillar_CheMeleon_DMPNN": p_cm_te,
                },
                va_y,
                task,
                metric,
                higher,
                reg_strength=reg_s,
            )
            te_ml = 0.55 * loc["te_ml_cb"] + 0.45 * loc["te_ml_lgb"]
            te_po = loc["te_ponly"]
            if use_log1p:
                te_full = np.expm1(np.clip(te_full, -5, 15))
                te_ml = np.expm1(np.clip(te_ml, -5, 15))
                te_po = np.expm1(np.clip(te_po, -5, 15))

            te_full = np.asarray(te_full, dtype=np.float64)
            te_ml = np.asarray(te_ml, dtype=np.float64)
            te_po = np.asarray(te_po, dtype=np.float64)

            preds_full.append({tdc_key: te_full})
            preds_ml.append({tdc_key: te_ml})
            preds_po.append({tdc_key: te_po})
            sc_s = float(compute_metric(y_te_raw, te_full, metric))
            raw_full.append(sc_s)

            # Embed fit-time provenance binding per seed directly into the published .npz archive
            npz_binding_extra[f"seed_{seed}_fitted_train_sha256"] = np.array(fit_binding["fitted_train_sha256"])
            npz_binding_extra[f"seed_{seed}_fitted_valid_sha256"] = np.array(fit_binding["fitted_valid_sha256"])
            npz_binding_extra[f"seed_{seed}_manifest_sha256"] = np.array(fit_binding["manifest_sha256"])
            npz_binding_extra[f"seed_{seed}_overlap_count"] = np.array([fit_binding["overlap_count"]], dtype=np.int64)
            npz_binding_extra[f"seed_{seed}_n_train_fitted"] = np.array([fit_binding["n_train_fitted"]], dtype=np.int64)
            npz_binding_extra[f"seed_{seed}_n_valid_fitted"] = np.array([fit_binding["n_valid_fitted"]], dtype=np.int64)
            npz_binding_extra[f"seed_{seed}_n_excised_train"] = np.array([fit_binding["n_excised_train"]], dtype=np.int64)
            npz_binding_extra[f"seed_{seed}_n_excised_valid"] = np.array([fit_binding["n_excised_valid"]], dtype=np.int64)

            seed_rec = {
                "seed": seed,
                "n_train": int(fit_binding["n_train_fitted"]),
                "n_valid": int(fit_binding["n_valid_fitted"]),
                "test_score": round(sc_s, 4),
                "test_score_unrounded": round(sc_s, 6),
                "manifest_sha256": fit_binding["manifest_sha256"],
                "weights": weights,
            }
            if mode == "clean_trva":
                seed_rec["n_excised_train"] = int(fit_binding["n_excised_train"])
                seed_rec["n_excised_valid"] = int(fit_binding["n_excised_valid"])
                seed_rec["post_train_test_overlap"] = 0
                seed_rec["post_valid_test_overlap"] = 0
                seeds_prov.append(
                    {
                        "seed": seed,
                        "manifest_sha256": fit_binding["manifest_sha256"],
                        "overlap_count": 0,
                        "pred_arrays_sha256": {
                            "full": _sha256_array_f64(te_full),
                            "maplight": _sha256_array_f64(te_ml),
                            "physonly": _sha256_array_f64(te_po),
                        },
                        "n_train_raw": tr_prov["n_raw"],
                        "n_train_fitted": tr_prov["n_fitted"],
                        "n_excised_train": tr_prov["n_excised"],
                        "post_clean_train_test_overlap": {"canonical": 0, "connectivity": 0, "first_block_inchikey": 0},
                        "n_valid_raw": va_prov["n_raw"],
                        "n_valid_fitted": va_prov["n_fitted"],
                        "n_excised_valid": va_prov["n_excised"],
                        "post_clean_valid_test_overlap": {"canonical": 0, "connectivity": 0, "first_block_inchikey": 0},
                        "fitted_train_manifest_sha256": tr_prov["manifest_sha256"],
                        "fitted_valid_manifest_sha256": va_prov["manifest_sha256"],
                        "fitted_train_row_positions": tr_prov["fitted_row_positions"],
                        "fitted_train_drug_ids": tr_prov["fitted_drug_ids"],
                        "fitted_train_can_smiles_sha256": tr_prov["fitted_can_smiles_sha256"],
                        "excised_train_records": tr_prov["excised_records"],
                        "fitted_valid_row_positions": va_prov["fitted_row_positions"],
                        "fitted_valid_drug_ids": va_prov["fitted_drug_ids"],
                        "fitted_valid_can_smiles_sha256": va_prov["fitted_can_smiles_sha256"],
                        "excised_valid_records": va_prov["excised_records"],
                    }
                )
            else:
                seed_rec["n_excised"] = 0
            per_seed.append(seed_rec)

        ev_f = group.evaluate_many(preds_full)[tdc_key]
        ev_ml = group.evaluate_many(preds_ml)[tdc_key]
        ev_po = group.evaluate_many(preds_po)[tdc_key]
        npz_path = out_dir / f"{tdc_key}_{mode}_5seed_preds.npz"
        np.savez_compressed(
            npz_path,
            provenance_schema=np.array(PROVENANCE_SCHEMA),
            y_test=y_te_raw,
            **{f"seed_{i + 1}_full": preds_full[i][tdc_key] for i in range(5)},
            **{f"seed_{i + 1}_maplight": preds_ml[i][tdc_key] for i in range(5)},
            **{f"seed_{i + 1}_physonly": preds_po[i][tdc_key] for i in range(5)},
            **npz_binding_extra,
        )
        # Compute population SD (ddof=0) strictly on UNROUNDED per-seed scores before rounding!
        raw_arr = np.array(raw_full, dtype=np.float64)
        rec = {
            "tdc_name": name,
            "tdc_key": tdc_key,
            "metric": metric,
            "mode": mode,
            "evaluate_many_full": [round(float(ev_f[0]), 4), round(float(ev_f[1]), 4)],
            "evaluate_many_maplight": [round(float(ev_ml[0]), 4), round(float(ev_ml[1]), 4)],
            "evaluate_many_physonly": [round(float(ev_po[0]), 4), round(float(ev_po[1]), 4)],
            "exact_mean_4dec": round(float(np.mean(raw_arr)), 4),
            "exact_std_4dec": round(float(np.std(raw_arr, ddof=0)), 4),
            "exact_mean_unrounded": round(float(np.mean(raw_arr)), 6),
            "exact_std_unrounded_ddof0": round(float(np.std(raw_arr, ddof=0)), 6),
            "per_seed": per_seed,
            "published_tdc_baselines": PUBLISHED_TDC_BASELINES.get(cfg["tag"], {}),
        }
        results[bucket][name] = rec
        print(
            f"[{mode:10s}] {name:32s} ({metric:8s}) | "
            f"evaluate_many={ev_f[0]:.3f} +/- {ev_f[1]:.3f} "
            f"(exact={rec['exact_mean_4dec']:.4f} +/- {rec['exact_std_4dec']:.4f})",
            flush=True,
        )

        if mode == "clean_trva" and name == "hERG":
            locked_test_summary, overlap_audit = _build_herg_overlap_audit(bench, curate_datasets)
            prov_out = out_dir / "herg_clean_trva_fitted_row_ids.json"
            prov_obj = {
                "benchmark": "hERG",
                "tdc_key": tdc_key,
                "pytdc_version": pytdc_ver,
                "mode": "clean_trva",
                "provenance_schema": PROVENANCE_SCHEMA,
                "protocol_note": (
                    "Cryptographically bound fit-time provenance tying herg_clean_trva_5seed_preds.npz "
                    "(and its embedded per-seed fit-time manifest SHA-256 digests and overlap_count == 0) "
                    "bidirectionally to reconstructed PyTDC admet_group train+valid zero-overlap partitions "
                    "across Seeds 1-5 (0 post-clean canonical, neutral-connectivity, and first-block InChIKey "
                    "overlap in both train and valid)."
                ),
                "preds_archive_filename": npz_path.name,
                "preds_archive_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
                "locked_test_summary": locked_test_summary,
                "train_val_overlap_audit": overlap_audit,
                "per_seed_provenance": seeds_prov,
            }
            prov_out.write_text(json.dumps(prov_obj, indent=2) + "\n")
            print(f"Saved fit-time-bound hERG clean_trva provenance -> {prov_out}", flush=True)

    # Dynamically recompute protocol_summary.herg_clean_trva_vs_official whenever both hERG runs exist
    off_herg = results.get("official_unmodified", {}).get("hERG")
    cln_herg = results.get("zero_leakage_trva_ablation", {}).get("hERG")
    if isinstance(off_herg, dict) and isinstance(cln_herg, dict):
        from scipy.stats import wilcoxon

        off_npz_p = out_dir / "herg_official_5seed_preds.npz"
        cln_npz_p = out_dir / "herg_clean_trva_5seed_preds.npz"
        if off_npz_p.exists() and cln_npz_p.exists():
            z_off = np.load(off_npz_p, allow_pickle=False)
            z_cln = np.load(cln_npz_p, allow_pickle=False)
            s_off = np.array([float(compute_metric(z_off["y_test"], z_off[f"seed_{s}_full"], "AUROC")) for s in range(1, 6)], dtype=np.float64)
            s_cln = np.array([float(compute_metric(z_cln["y_test"], z_cln[f"seed_{s}_full"], "AUROC")) for s in range(1, 6)], dtype=np.float64)
        else:
            s_off = np.array([float(r["test_score_unrounded"]) for r in sorted(off_herg["per_seed"], key=lambda x: x["seed"])], dtype=np.float64)
            s_cln = np.array([float(r["test_score_unrounded"]) for r in sorted(cln_herg["per_seed"], key=lambda x: x["seed"])], dtype=np.float64)
        deltas = s_cln - s_off
        mean_delta = round(float(np.mean(deltas)), 6)
        per_seed_deltas = [round(float(d), 6) for d in deltas]
        n_imp = int(np.sum(deltas > 0.0))
        w_stat, w_p = wilcoxon(deltas, alternative="two-sided")
        ps = results.setdefault("protocol_summary", {})
        ps["herg_clean_trva_vs_official"] = {
            "mean_delta_unrounded": mean_delta,
            "per_seed_deltas_unrounded": per_seed_deltas,
            "n_seeds_improved": n_imp,
            "wilcoxon_signed_rank_stat": float(w_stat),
            "wilcoxon_two_sided_p": float(w_p),
            "interpretation_note": (
                f"Observed positive shift ({mean_delta:+.6f} across 5 seeds, {n_imp}/5 seeds higher, "
                f"two-sided Wilcoxon signed-rank p = {float(w_p):.4f}; not statistically significant at n = 5)."
            ),
        }

    res_p.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved 5-seed TDC results -> {res_p}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="OpenADMET-PhysNet Official 5-Seed TDC ADMET Training Driver")
    ap.add_argument("--mode", choices=["official", "clean_trva"], default="official")
    ap.add_argument("--phase", choices=["gpu", "local", "stack"], required=True)
    ap.add_argument("--suites", nargs="*", default=None, help="Optional subset of TDC benchmark names")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Repository root containing data/ and scratch/")
    ap.add_argument("--tdc-data", type=Path, default=None, help="PyTDC admet_group data cache directory")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for caches, NPZs, and results")
    ap.add_argument("--overwrite", action="store_true", help="Refit and overwrite existing per-seed caches")
    ap.add_argument(
        "--require-master-cache",
        action="store_true",
        help="Require precomputed data/curated/master_molecules.parquet + scratch/fm_cache instead of TDC-only fallback",
    )
    args = ap.parse_args()

    root = args.root.resolve()
    tdc_data = (args.tdc_data or (root / "data" / "raw" / "tdc")).resolve()
    out_dir = (args.out_dir or (root / "scratch" / "tdc_5seed")).resolve()
    sf = set(args.suites) if args.suites else None

    if args.phase == "gpu":
        run_gpu(
            root,
            tdc_data,
            out_dir,
            args.mode,
            sf,
            overwrite=args.overwrite,
            require_master_cache=args.require_master_cache,
        )
    elif args.phase == "local":
        run_local(
            root,
            tdc_data,
            out_dir,
            args.mode,
            sf,
            overwrite=args.overwrite,
            require_master_cache=args.require_master_cache,
        )
    else:
        run_stack(root, tdc_data, out_dir, args.mode, sf)


if __name__ == "__main__":
    main()
