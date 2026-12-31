#!/usr/bin/env python3
"""Download, curate, deduplicate, and zero-leakage audit all real public
OpenADMET (Hugging Face blind challenge splits) and TDC ADMET (official scaffold splits)
datasets strictly inside open_problems/openadmet/data/.
"""
from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
CUR = ROOT / "data" / "curated"

MFPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
LFC = rdMolStandardize.LargestFragmentChooser()
UNCH = rdMolStandardize.Uncharger()


def _murcko_scaffold_smiles(mol: Chem.Mol) -> str:
    """Return canonical non-isomeric Bemis-Murcko scaffold SMILES.

    Uses RDKit's native MurckoScaffold.GetScaffoldForMol and falls back to an
    equivalent graph-pruning implementation if an RDKit build raises RuntimeError
    in Chem.MurckoDecompose.
    """
    try:
        scaf_mol = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(scaf_mol, canonical=True, isomericSmiles=False) if scaf_mol else ""
    except RuntimeError:
        rw = Chem.RWMol(mol)
        Chem.RemoveStereochemistry(rw)
        Chem.FastFindRings(rw)
        n = rw.GetNumAtoms()
        in_ring = [rw.GetAtomWithIdx(i).IsInRing() for i in range(n)]
        adj = {i: {nb.GetIdx() for nb in rw.GetAtomWithIdx(i).GetNeighbors()} for i in range(n)}
        core = set(range(n))
        changed = True
        while changed:
            changed = False
            for i in list(core):
                if not in_ring[i] and len(adj[i] & core) <= 1:
                    core.remove(i)
                    changed = True
        keep = set(core)
        for i in range(n):
            if i in core:
                continue
            bonds = rw.GetAtomWithIdx(i).GetBonds()
            if len(bonds) == 1 and bonds[0].GetBondType() == Chem.BondType.DOUBLE:
                if bonds[0].GetOtherAtomIdx(i) in core:
                    keep.add(i)
        if not keep:
            return ""
        to_remove = sorted(set(range(n)) - keep, reverse=True)
        for idx in to_remove:
            atom = rw.GetAtomWithIdx(idx)
            for bond in atom.GetBonds():
                if bond.GetBondType() != Chem.BondType.SINGLE:
                    continue
                nb = bond.GetOtherAtom(atom)
                if nb.GetIdx() in keep and nb.GetIsAromatic() and nb.GetAtomicNum() in (7, 15, 16):
                    nb.SetNumExplicitHs(nb.GetNumExplicitHs() + 1)
        for idx in to_remove:
            rw.RemoveAtom(idx)
        out = rw.GetMol()
        Chem.SanitizeMol(out)
        return Chem.MolToSmiles(out, canonical=True, isomericSmiles=False)


def canonicalize_smiles(smi: str) -> Tuple[str | None, str | None]:
    """Return (canonical_isomeric_smiles, bemis_murcko_scaffold_smiles)."""
    if not isinstance(smi, str) or not smi.strip():
        return None, None
    s = smi.strip().split()[0]  # strip CXSMILES extensions if present
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        return None, None
    try:
        mol = LFC.choose(mol)
        Chem.SanitizeMol(mol)
        can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        # Neutralized parent for scaffold & leakage audit
        mol_u = UNCH.uncharge(mol)
        scaf = _murcko_scaffold_smiles(mol_u)
        return can, scaf
    except Exception:
        return None, None


def canonical_connectivity(smi: str) -> str | None:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    try:
        mol = UNCH.uncharge(LFC.choose(mol))
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    except Exception:
        return None


def inchi_key14(smi: str) -> str | None:
    """Return 14-character InChIKey connectivity layer (tautomer/charge-invariant)."""
    if not isinstance(smi, str) or not smi:
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    try:
        ik = Chem.MolToInchiKey(mol)
        return ik[:14] if ik and len(ik) >= 14 else None
    except Exception:
        return None


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "OpenADMET-Research/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
        f.write(r.read())
    return dest


def tanimoto_nn_stats(train_smiles: List[str], test_smiles: List[str], max_ref: int = 12000) -> Dict[str, float]:
    """Compute test-to-train nearest-neighbor ECFP4 Tanimoto distribution."""
    tr_fps = []
    for s in train_smiles[:max_ref]:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            tr_fps.append(MFPGEN.GetFingerprint(m))
    nn_sims = []
    for s in test_smiles:
        m = Chem.MolFromSmiles(s)
        if m is None or not tr_fps:
            continue
        fp = MFPGEN.GetFingerprint(m)
        sims = DataStructs.BulkTanimotoSimilarity(fp, tr_fps)
        nn_sims.append(max(sims))
    arr = np.array(nn_sims, dtype=float)
    if len(arr) == 0:
        return {}
    return {
        "n_test_eval": int(len(arr)),
        "mean_nn_tanimoto": round(float(arr.mean()), 4),
        "median_nn_tanimoto": round(float(np.median(arr)), 4),
        "p90_nn_tanimoto": round(float(np.percentile(arr, 90)), 4),
        "max_nn_tanimoto": round(float(arr.max()), 4),
        "frac_gt_0.85": round(float((arr > 0.85).mean()), 4),
        "frac_exact_1.0": round(float((arr >= 0.999999).mean()), 4),
    }


def audit_and_clean_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    smiles_col: str,
    target_cols: List[str],
    task_type: str,
    preserve_official_test: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Canonicalize SMILES, deduplicate train_df, audit train/test SMILES & scaffold overlap,
    and remove any train rows that exactly match a test molecule (zero-leakage guarantee)
    while NEVER altering the official test benchmark rows when preserve_official_test=True.
    """
    tr = train_df.copy()
    te = test_df.copy()

    tr_parsed = [canonicalize_smiles(s) for s in tr[smiles_col]]
    tr["can_smiles"] = [p[0] for p in tr_parsed]
    tr["scaffold"] = [p[1] for p in tr_parsed]
    tr["conn_smiles"] = [canonical_connectivity(s) if s else None for s in tr["can_smiles"]]
    tr["ik14_can"] = [inchi_key14(s) if s else None for s in tr["can_smiles"]]
    tr["ik14_conn"] = [inchi_key14(s) if s else None for s in tr["conn_smiles"]]

    te_parsed = [canonicalize_smiles(s) for s in te[smiles_col]]
    te["can_smiles"] = [p[0] for p in te_parsed]
    te["scaffold"] = [p[1] for p in te_parsed]
    te["conn_smiles"] = [canonical_connectivity(s) if s else None for s in te["can_smiles"]]
    te["ik14_can"] = [inchi_key14(s) if s else None for s in te["can_smiles"]]
    te["ik14_conn"] = [inchi_key14(s) if s else None for s in te["conn_smiles"]]

    raw_n_train = len(tr)
    raw_n_test = len(te)

    # Drop invalid SMILES in train
    tr = tr[tr["can_smiles"].notna()].copy()
    if not preserve_official_test:
        te = te[te["can_smiles"].notna()].copy()

    # Check exact, connectivity & InChIKey-14 (tautomer/charge) overlap BEFORE cleaning
    test_can_set = set(te["can_smiles"].dropna())
    test_conn_set = set(te["conn_smiles"].dropna())
    test_ik14_set = set(te["ik14_can"].dropna()) | set(te["ik14_conn"].dropna())
    test_scaf_set = set(s for s in te["scaffold"].dropna() if s)

    raw_exact_overlap = int(tr["can_smiles"].isin(test_can_set).sum())
    raw_conn_overlap = int(tr["conn_smiles"].isin(test_conn_set).sum())
    raw_ik14_overlap = int((tr["ik14_can"].isin(test_ik14_set) | tr["ik14_conn"].isin(test_ik14_set)).sum())
    raw_scaf_overlap = int(tr["scaffold"].isin(test_scaf_set).sum())

    # Deduplicate train by canonical SMILES (aggregate targets: median for reg, majority for cls)
    dup_train_before = int(tr.duplicated(subset=["can_smiles"]).sum())
    if dup_train_before > 0:
        agg_dict = {"scaffold": "first", "conn_smiles": "first", "ik14_can": "first", "ik14_conn": "first", smiles_col: "first"}
        for tc in target_cols:
            if task_type == "classification":
                agg_dict[tc] = lambda x: float(np.round(np.nanmean(x))) if np.isfinite(np.nanmean(x)) else np.nan
            else:
                agg_dict[tc] = "median"
        for c in tr.columns:
            if c not in agg_dict and c != "can_smiles":
                agg_dict[c] = "first"
        tr = tr.groupby("can_smiles", as_index=False).agg(agg_dict)

    # Zero-leakage enforcement: remove any train molecule matching test by canonical, connectivity, or InChIKey-14
    leak_mask = (
        tr["can_smiles"].isin(test_can_set)
        | tr["conn_smiles"].isin(test_conn_set)
        | tr["ik14_can"].isin(test_ik14_set)
        | tr["ik14_conn"].isin(test_ik14_set)
    )
    removed_leak = int(leak_mask.sum())
    if removed_leak > 0:
        tr = tr[~leak_mask].copy()

    post_exact_overlap = int(tr["can_smiles"].isin(test_can_set).sum())
    post_conn_overlap = int(tr["conn_smiles"].isin(test_conn_set).sum())
    post_ik14_overlap = int((tr["ik14_can"].isin(test_ik14_set) | tr["ik14_conn"].isin(test_ik14_set)).sum())
    if not (post_exact_overlap == 0 and post_conn_overlap == 0 and post_ik14_overlap == 0):
        raise AssertionError(
            f"Post-clean overlap remains: exact={post_exact_overlap}, conn={post_conn_overlap}, ik14={post_ik14_overlap}"
        )
    post_scaf_overlap_mols = int(tr["scaffold"].isin(test_scaf_set).sum())
    tr_scaf_set = set(s for s in tr["scaffold"].dropna() if s)
    shared_scaffolds = len(tr_scaf_set & test_scaf_set)

    # Tanimoto nearest neighbor stats
    tan = tanimoto_nn_stats(
        tr["can_smiles"].dropna().unique().tolist(),
        te["can_smiles"].dropna().unique().tolist(),
    )

    audit = {
        "raw_n_train": raw_n_train,
        "raw_n_test": raw_n_test,
        "clean_n_train": int(len(tr)),
        "clean_n_test": int(len(te)),
        "train_duplicates_merged": dup_train_before,
        "raw_train_test_exact_smiles_overlap": raw_exact_overlap,
        "raw_train_test_connectivity_overlap": raw_conn_overlap,
        "raw_train_test_ik14_overlap": raw_ik14_overlap,
        "removed_train_leak_rows": removed_leak,
        "post_clean_exact_smiles_overlap": post_exact_overlap,
        "post_clean_connectivity_overlap": post_conn_overlap,
        "post_clean_ik14_overlap": post_ik14_overlap,
        "n_train_scaffolds": len(tr_scaf_set),
        "n_test_scaffolds": len(test_scaf_set),
        "shared_nonempty_scaffolds": shared_scaffolds,
        "train_rows_with_shared_scaffold": post_scaf_overlap_mols,
        "tanimoto_nn": tan,
    }
    return tr.reset_index(drop=True), te.reset_index(drop=True), audit


def curate_tdc_official() -> Dict:
    from tdc.benchmark_group import admet_group
    from tdc.single_pred import ADME, Tox

    group = admet_group(path=str(RAW / "tdc"))
    tdc_specs = [
        ("CYP2C9_Veith", "classification", "AUPRC"),
        ("CYP2D6_Veith", "classification", "AUPRC"),
        ("CYP3A4_Veith", "classification", "AUPRC"),
        ("CYP2C9_Substrate_CarbonMangels", "classification", "AUPRC"),
        ("CYP2D6_Substrate_CarbonMangels", "classification", "AUPRC"),
        ("CYP3A4_Substrate_CarbonMangels", "classification", "AUROC"),
        ("hERG", "classification", "AUROC"),
        ("DILI", "classification", "AUROC"),
        ("Clearance_Hepatocyte_AZ", "regression", "Spearman"),
        ("Clearance_Microsome_AZ", "regression", "Spearman"),
    ]
    audits = {}
    tdc_out = CUR / "tdc"
    tdc_out.mkdir(parents=True, exist_ok=True)

    for name, task_type, metric in tdc_specs:
        b = group.get(name)
        tr_raw = b["train_val"].rename(columns={"Drug": "SMILES"})
        te_raw = b["test"].rename(columns={"Drug": "SMILES"})
        tr, te, audit = audit_and_clean_split(
            tr_raw, te_raw, "SMILES", ["Y"], task_type, preserve_official_test=True
        )
        audit["source"] = "TDC_admet_group_official_scaffold_split"
        audit["task_type"] = task_type
        audit["official_metric"] = metric
        if task_type == "classification":
            audit["train_pos_rate"] = round(float(tr["Y"].mean()), 4)
            audit["test_pos_rate"] = round(float(te["Y"].mean()), 4)
        else:
            audit["train_y_median"] = round(float(tr["Y"].median()), 3)
            audit["test_y_median"] = round(float(te["Y"].median()), 3)
        tr.to_parquet(tdc_out / f"{name}_train.parquet", index=False)
        te.to_parquet(tdc_out / f"{name}_test.parquet", index=False)
        audits[f"TDC::{name}"] = audit
        print(
            f"[TDC] {name:32s} | tr={len(tr):5d} te={len(te):4d} | "
            f"leak_post={audit['post_clean_connectivity_overlap']} | "
            f"shared_scaf={audit['shared_nonempty_scaffolds']:3d} | "
            f"med_tan={audit['tanimoto_nn'].get('median_nn_tanimoto')}"
        )

    # Also download CYP2C19_Veith, CYP1A2_Veith (if available), and hERG_Karim with strict scaffold split
    extra_specs = [
        ("CYP2C19_Veith", ADME, "classification", "AUPRC"),
        ("CYP1A2_Veith", ADME, "classification", "AUPRC"),
        ("hERG_Karim", Tox, "classification", "AUROC"),
    ]
    for name, cls, task_type, metric in extra_specs:
        try:
            d = cls(name=name, path=str(RAW / "tdc_extra"))
            sp = d.get_split(method="scaffold", seed=42, frac=[0.7, 0.1, 0.2])
            tr_raw = pd.concat([sp["train"], sp["valid"]], ignore_index=True).rename(columns={"Drug": "SMILES"})
            te_raw = sp["test"].rename(columns={"Drug": "SMILES"})
            tr, te, audit = audit_and_clean_split(
                tr_raw, te_raw, "SMILES", ["Y"], task_type, preserve_official_test=False
            )
            audit["source"] = "TDC_single_pred_strict_scaffold_split_seed42"
            audit["task_type"] = task_type
            audit["official_metric"] = metric
            audit["train_pos_rate"] = round(float(tr["Y"].mean()), 4)
            audit["test_pos_rate"] = round(float(te["Y"].mean()), 4)
            tr.to_parquet(tdc_out / f"{name}_train.parquet", index=False)
            te.to_parquet(tdc_out / f"{name}_test.parquet", index=False)
            audits[f"TDC::{name}"] = audit
            print(
                f"[TDC-Extra] {name:26s} | tr={len(tr):5d} te={len(te):4d} | "
                f"leak_post={audit['post_clean_connectivity_overlap']} | "
                f"shared_scaf={audit['shared_nonempty_scaffolds']:3d} | "
                f"med_tan={audit['tanimoto_nn'].get('median_nn_tanimoto')}"
            )
        except Exception as e:
            print(f"[TDC-Extra] {name} skipped: {e}")

    return audits


def curate_openadmet_hf() -> Dict:
    oa_raw = RAW / "openadmet"
    oa_out = CUR / "openadmet"
    oa_raw.mkdir(parents=True, exist_ok=True)
    oa_out.mkdir(parents=True, exist_ok=True)
    audits = {}

    # 1. OpenADMET CYP Inhibition Blind Challenge (Direct pIC50 across CYP1A2, CYP2C9, CYP2D6, CYP3A4)
    cyp_base = "https://huggingface.co/datasets/openadmet/cyp-challenge-train-test/resolve/main"
    tr_inh_p = download_file(f"{cyp_base}/cyp-challenge-TRAIN_inhibition.csv", oa_raw / "cyp_train_inhibition.csv")
    te_inh_p = download_file(f"{cyp_base}/cyp-challenge-TEST-UNBLINDED_inhibition.csv", oa_raw / "cyp_test_inhibition.csv")
    cyp_targets = [
        "CYP1A2_pIC50_direct_inhibition",
        "CYP2C9_pIC50_direct_inhibition",
        "CYP2D6_pIC50_direct_inhibition",
        "CYP3A4_pIC50_direct_inhibition",
    ]
    tr_inh, te_inh, aud_inh = audit_and_clean_split(
        pd.read_csv(tr_inh_p), pd.read_csv(te_inh_p), "SMILES", cyp_targets, "regression", preserve_official_test=True
    )
    aud_inh["source"] = "openadmet/cyp-challenge-train-test (official blind test unblinded)"
    aud_inh["task_type"] = "multitask_regression"
    aud_inh["official_metric"] = "MA-ST-RAE / MAE / Spearman / R2"
    aud_inh["per_target_counts"] = {
        t: {"train": int(tr_inh[t].notna().sum()), "test": int(te_inh[t].notna().sum())} for t in cyp_targets
    }
    tr_inh.to_parquet(oa_out / "cyp_inhibition_train.parquet", index=False)
    te_inh.to_parquet(oa_out / "cyp_inhibition_test.parquet", index=False)
    audits["OpenADMET::CYP_Inhibition_4iso"] = aud_inh
    print(f"[OpenADMET] CYP_Inhibition_4iso | tr={len(tr_inh):5d} te={len(te_inh):4d} | leak_post={aud_inh['post_clean_connectivity_overlap']} | med_tan={aud_inh['tanimoto_nn'].get('median_nn_tanimoto')}")

    # 2. OpenADMET CYP Time-Dependent Inhibition (TDI) Blind Challenge (CYP2D6_is_TDI, CYP3A4_is_TDI)
    tr_tdi_p = download_file(f"{cyp_base}/cyp-challenge-TRAIN_TDI.csv", oa_raw / "cyp_train_tdi.csv")
    te_tdi_p = download_file(f"{cyp_base}/cyp-challenge-TEST-UNBLINDED_TDI.csv", oa_raw / "cyp_test_tdi.csv")
    tdi_targets = ["CYP2D6_is_TDI", "CYP3A4_is_TDI"]
    tr_tdi_df = pd.read_csv(tr_tdi_p)
    te_tdi_df = pd.read_csv(te_tdi_p)
    for t in tdi_targets:
        tr_tdi_df[t] = tr_tdi_df[t].map(lambda x: float(x) if pd.notna(x) else np.nan)
        te_tdi_df[t] = te_tdi_df[t].map(lambda x: float(x) if pd.notna(x) else np.nan)
    tr_tdi, te_tdi, aud_tdi = audit_and_clean_split(
        tr_tdi_df, te_tdi_df, "SMILES", tdi_targets, "classification", preserve_official_test=True
    )
    aud_tdi["source"] = "openadmet/cyp-challenge-train-test (official TDI blind test unblinded)"
    aud_tdi["task_type"] = "multitask_classification"
    aud_tdi["official_metric"] = "MA-MCC / AUROC / AUPRC"
    aud_tdi["per_target_counts"] = {
        t: {
            "train": int(tr_tdi[t].notna().sum()),
            "train_pos": int((tr_tdi[t] == 1).sum()),
            "test": int(te_tdi[t].notna().sum()),
            "test_pos": int((te_tdi[t] == 1).sum()),
        }
        for t in tdi_targets
    }
    tr_tdi.to_parquet(oa_out / "cyp_tdi_train.parquet", index=False)
    te_tdi.to_parquet(oa_out / "cyp_tdi_test.parquet", index=False)
    audits["OpenADMET::CYP_TDI_2iso"] = aud_tdi
    print(f"[OpenADMET] CYP_TDI_2iso        | tr={len(tr_tdi):5d} te={len(te_tdi):4d} | leak_post={aud_tdi['post_clean_connectivity_overlap']} | pos_test={ {t: aud_tdi['per_target_counts'][t]['test_pos'] for t in tdi_targets} }")

    # 3. OpenADMET PXR Induction Blind Challenge (Phase 1 & Phase 2 unblinded)
    pxr_base = "https://huggingface.co/datasets/openadmet/pxr-challenge-train-test/resolve/main"
    tr_pxr_p = download_file(f"{pxr_base}/pxr-challenge_TRAIN.csv", oa_raw / "pxr_train.csv")
    te_pxr1_p = download_file(f"{pxr_base}/pxr-challenge_TEST_PHASE_1_UNBLINDED.csv", oa_raw / "pxr_test_p1.csv")
    te_pxr2_p = download_file(f"{pxr_base}/pxr-challenge_TEST_PHASE_2_UNBLINDED.csv", oa_raw / "pxr_test_p2.csv")
    df_pxr_tr = pd.read_csv(tr_pxr_p)
    df_pxr_p1 = pd.read_csv(te_pxr1_p)
    df_pxr_p2 = pd.read_csv(te_pxr2_p)
    df_pxr_p1["phase_tag"] = "phase_1"
    df_pxr_p2["phase_tag"] = "phase_2"
    df_pxr_te = pd.concat([df_pxr_p1, df_pxr_p2], ignore_index=True)
    tr_pxr, te_pxr, aud_pxr = audit_and_clean_split(
        df_pxr_tr, df_pxr_te, "SMILES", ["pEC50"], "regression", preserve_official_test=True
    )
    aud_pxr["source"] = "openadmet/pxr-challenge-train-test (official Phase 1 + Phase 2 blind tests)"
    aud_pxr["task_type"] = "regression"
    aud_pxr["official_metric"] = "MAE / RAE / Spearman / R2"
    aud_pxr["test_phase_counts"] = {
        "phase_1": int((te_pxr["phase_tag"] == "phase_1").sum()),
        "phase_2": int((te_pxr["phase_tag"] == "phase_2").sum()),
    }
    tr_pxr.to_parquet(oa_out / "pxr_induction_train.parquet", index=False)
    te_pxr.to_parquet(oa_out / "pxr_induction_test.parquet", index=False)
    audits["OpenADMET::PXR_Induction"] = aud_pxr
    print(f"[OpenADMET] PXR_Induction       | tr={len(tr_pxr):5d} te={len(te_pxr):4d} | leak_post={aud_pxr['post_clean_connectivity_overlap']} | med_tan={aud_pxr['tanimoto_nn'].get('median_nn_tanimoto')}")

    # 4. OpenADMET-ExpansionRx Blind Challenge (temporal/series split: HLM CLint, MLM CLint, LogD, KSOL, etc.)
    exp_base = "https://huggingface.co/datasets/openadmet/openadmet-expansionrx-challenge-data/resolve/main"
    tr_exp_p = download_file(f"{exp_base}/expansion_data_train.csv", oa_raw / "expansion_train.csv")
    te_exp_p = download_file(f"{exp_base}/expansion_data_test.csv", oa_raw / "expansion_test.csv")
    exp_targets = ["LogD", "KSOL", "HLM CLint", "MLM CLint", "Caco-2 Permeability Papp A>B", "Caco-2 Permeability Efflux", "MPPB", "MBPB", "MGMB"]
    tr_exp, te_exp, aud_exp = audit_and_clean_split(
        pd.read_csv(tr_exp_p), pd.read_csv(te_exp_p), "SMILES", exp_targets, "regression", preserve_official_test=True
    )
    aud_exp["source"] = "openadmet/openadmet-expansionrx-challenge-data (official temporal/campaign split)"
    aud_exp["task_type"] = "multitask_regression"
    aud_exp["official_metric"] = "MAE / Spearman / R2 (log10(x+1) for CLint)"
    aud_exp["per_target_counts"] = {
        t: {"train": int(tr_exp[t].notna().sum()), "test": int(te_exp[t].notna().sum())} for t in exp_targets
    }
    tr_exp.to_parquet(oa_out / "expansionrx_train.parquet", index=False)
    te_exp.to_parquet(oa_out / "expansionrx_test.parquet", index=False)
    audits["OpenADMET::ExpansionRx_9ADME"] = aud_exp
    print(f"[OpenADMET] ExpansionRx_9ADME   | tr={len(tr_exp):5d} te={len(te_exp):4d} | leak_post={aud_exp['post_clean_connectivity_overlap']} | med_tan={aud_exp['tanimoto_nn'].get('median_nn_tanimoto')}")

    # 5. OpenADMET SiriusT3 Experimental pKa (for calibrating zero-leakage physics pKa auxiliary model)
    pka_url = "https://huggingface.co/datasets/openadmet/pka-modeling-data/resolve/main/pka_measurements.csv"
    pka_p = download_file(pka_url, oa_raw / "openadmet_pka.csv")
    df_pka = pd.read_csv(pka_p)
    pka_parsed = [canonicalize_smiles(s) for s in df_pka["SMILES"]]
    df_pka["can_smiles"] = [p[0] for p in pka_parsed]
    df_pka["conn_smiles"] = [canonical_connectivity(s) if s else None for s in df_pka["can_smiles"]]
    df_pka = df_pka[df_pka["can_smiles"].notna() & df_pka["pka_value"].notna()].copy()
    df_pka.to_parquet(oa_out / "openadmet_pka.parquet", index=False)
    audits["OpenADMET::SiriusT3_pKa_Aux"] = {
        "source": "openadmet/pka-modeling-data",
        "n_rows": int(len(df_pka)),
        "n_unique_smiles": int(df_pka["can_smiles"].nunique()),
    }
    print(f"[OpenADMET] SiriusT3_pKa_Aux    | rows={len(df_pka):4d} unique={df_pka['can_smiles'].nunique():4d}")

    return audits


def build_master_molecule_registry() -> Dict:
    """Build a unified, deduplicated registry of all unique canonical molecules across all
    curated datasets so 2D/3D physics, xTB, and GPU foundation embeddings are computed ONCE
    per unique canonical SMILES (purely structural, zero experimental target leakage!).
    """
    rows = []
    for p in sorted((CUR / "tdc").glob("*.parquet")) + sorted((CUR / "openadmet").glob("*.parquet")):
        if "pka" in p.name:
            continue
        df = pd.read_parquet(p)
        if "can_smiles" not in df.columns:
            continue
        sub = df[["can_smiles", "conn_smiles", "scaffold"]].dropna(subset=["can_smiles"]).drop_duplicates("can_smiles")
        sub["dataset_file"] = p.name
        rows.append(sub)

    all_mols = pd.concat(rows, ignore_index=True)
    reg = (
        all_mols.groupby("can_smiles", as_index=False)
        .agg({"conn_smiles": "first", "scaffold": "first", "dataset_file": lambda x: ",".join(sorted(set(x)))})
        .reset_index(drop=True)
    )
    reg.insert(0, "mol_id", [f"OADMET_{i:06d}" for i in range(len(reg))])
    reg.to_parquet(CUR / "master_molecules.parquet", index=False)
    print(f"\n[REGISTRY] Total unique canonical molecules across all benchmarks: {len(reg)}")
    return {"total_unique_molecules": int(len(reg))}


def main():
    os.environ["OMP_NUM_THREADS"] = "4"
    RAW.mkdir(parents=True, exist_ok=True)
    CUR.mkdir(parents=True, exist_ok=True)
    audits = {}
    audits.update(curate_tdc_official())
    audits.update(curate_openadmet_hf())
    reg_info = build_master_molecule_registry()
    summary = {"registry": reg_info, "datasets": audits}
    out_p = CUR / "dataset_audit.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote zero-leakage dataset audit to {out_p}")


if __name__ == "__main__":
    main()
