#!/usr/bin/env python3
"""Leak-Free Supervised Multi-Task ADME GNN & Foundation Transfer Feature Module.

Implements:
  1. Multi-key tautomer-clean chemical identity & strict zero-leakage exclusion:
       - Exact canonical isomeric SMILES (desalted)
       - Desalted neutralized connectivity SMILES
       - Union 14-char InChIKey (raw, desalted, connectivity)
       - RDKit TautomerEnumerator canonical tautomer SMILES
       - RDKit canonical tautomer 14-char InChIKey
     Hard runtime verification (`_require`) asserts exact 0 overlap against target
     test sets and saves full training manifests for independent audit.
  2. Unified zero-label feature store seamlessly combining master_molecules.parquet
     (48,261 mols) with tdc22_new_* caches (25,922 new TDC mols).
  3. Tautomer-clean public ADME multi-task corpus loader (strictly TRAIN / TRAIN_VAL
     splits only — NEVER any test split; excludes target suite/task AND every
     molecule matching target test set on any chemical/tautomer/IK14 key).
  4. Supervised Multi-Task ADME-Pretrained CheMeleon D-MPNN (`MultiTaskADMECheMeleon`)
     and Multi-Task Multi-FM Residual MLP (`MultiTaskADMEFMMLP`), producing:
       - 512-d supervised ADME graph embeddings (`z_gnn`)
       - 256-d supervised ADME FM embeddings (`z_fm_adme`)
       - K-d calibrated public ADME property predictions (`y_hat_gnn`, `y_hat_fm_adme`)
       - ADME-adapted CheMeleon BondMessagePassing encoder weights for downstream
         fine-tuning on Clearance_Microsome_AZ and ExpansionRx.
"""
from __future__ import annotations

import gc
import gzip
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
warnings.filterwarnings("ignore")

_THIS = Path(__file__).resolve()
ROOT = _THIS.parents[2] if _THIS.parent.name == "openadmet_physics" else _THIS.parents[1]

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score
from sklearn.preprocessing import RobustScaler

from .curate_datasets import canonical_connectivity, canonicalize_smiles, inchi_key14
from .featurizers import smiles_to_rdkit2d_mqn

RDLogger.DisableLog("rdApp.*")

_TAUT_ENUM = rdMolStandardize.TautomerEnumerator()
_TAUT_ENUM.SetMaxTautomers(64)
_TAUT_ENUM.SetMaxTransforms(64)
_TAUT_ENUM.SetReassignStereo(False)

_LFC = rdMolStandardize.LargestFragmentChooser()
_UNCH = rdMolStandardize.Uncharger()

_KEY_CACHE: Dict[str, Dict[str, Optional[str]]] = {}
_DISK_KEY_CACHE_LOADED = False


def _load_disk_key_cache(root: Path = ROOT) -> None:
    """Warm _KEY_CACHE from previously verified manifests/key caches on disk (pure deterministic
    chemical structure keys: can_smiles, conn_smiles, ik14, taut_smiles, taut_ik14).
    """
    global _DISK_KEY_CACHE_LOADED
    if _DISK_KEY_CACHE_LOADED:
        return
    _DISK_KEY_CACHE_LOADED = True
    gnn_dir = root / "results" / "gnn_multitask"
    cand_files = [
        gnn_dir / "cache" / "chem_id_keys_cache.parquet",
        gnn_dir / "clearance_microsome_az_corpus_manifest.csv.gz",
        gnn_dir / "expansionrx_corpus_manifest.csv.gz",
    ]
    n_loaded = 0
    for p in cand_files:
        if not p.exists():
            continue
        try:
            df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
            for row in df.itertuples(index=False):
                cs = getattr(row, "can_smiles", None)
                if not isinstance(cs, str) or not cs:
                    continue
                if cs in _KEY_CACHE:
                    continue
                cn = getattr(row, "conn_smiles", None)
                ik = getattr(row, "ik14_can", None)
                ts = getattr(row, "taut_smiles", None)
                tik = getattr(row, "taut_ik14", None)
                rec = {
                    "can_smiles": cs,
                    "conn_smiles": cn if isinstance(cn, str) and cn else None,
                    "ik14_raw": ik if isinstance(ik, str) and ik else None,
                    "ik14_can": ik if isinstance(ik, str) and ik else None,
                    "ik14_conn": ik if isinstance(ik, str) and ik else None,
                    "taut_smiles": ts if isinstance(ts, str) and ts else None,
                    "taut_ik14": tik if isinstance(tik, str) and tik else None,
                }
                _KEY_CACHE[cs] = rec
                n_loaded += 1
        except Exception:
            continue
    if n_loaded > 0:
        print(f"[KEY-CACHE] Preloaded {n_loaded} canonical tautomer/IK14 identity records from disk", flush=True)


def _save_disk_key_cache(root: Path = ROOT) -> None:
    cache_p = root / "results" / "gnn_multitask" / "cache" / "chem_id_keys_cache.parquet"
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    seen = {}
    for k_rec in _KEY_CACHE.values():
        cs = k_rec.get("can_smiles")
        if cs and cs not in seen:
            seen[cs] = {
                "can_smiles": cs,
                "conn_smiles": k_rec.get("conn_smiles") or "",
                "ik14_can": k_rec.get("ik14_can") or "",
                "taut_smiles": k_rec.get("taut_smiles") or "",
                "taut_ik14": k_rec.get("taut_ik14") or "",
            }
    if seen:
        pd.DataFrame(list(seen.values())).to_parquet(cache_p, index=False)


def _rel_path(p: Optional[Path], root: Path = ROOT) -> Optional[str]:
    if p is None:
        return None
    try:
        return str(p.resolve().relative_to(root.resolve()))
    except Exception:
        return p.name


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def safe_mol_from_smiles(smi: Optional[str]) -> Optional[Chem.Mol]:
    """Parse SMILES safely, with sanitize=False valence-skip fallback for rare malformed
    records (e.g. two pentavalent pyridine N-oxide rows in TDC Solubility_AqSolDB test).
    """
    if not isinstance(smi, str) or not smi.strip():
        return None
    s = smi.strip().split()[0]
    m = Chem.MolFromSmiles(s)
    if m is not None:
        return m
    try:
        m = Chem.MolFromSmiles(s, sanitize=False)
        if m is not None:
            flags = Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES
            Chem.SanitizeMol(m, sanitizeOps=flags)
            m.UpdatePropertyCache(strict=False)
            return m
    except Exception:
        return None
    return None


def safe_canonicalize(smi: Optional[str]) -> Optional[str]:
    """Return canonical isomeric SMILES using curate_datasets.canonicalize_smiles,
    falling back to safe non-strict SMILES if strict sanitization fails.
    """
    cs = canonicalize_smiles(smi)[0] if isinstance(smi, str) else None
    if cs is not None:
        return cs
    m = safe_mol_from_smiles(smi)
    if m is None:
        return None
    try:
        return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
    except Exception:
        return None


def chemical_identity_keys(smi: Optional[str]) -> Dict[str, Optional[str]]:
    """Compute all chemical & tautomer identity keys for strict zero-leakage filtering."""
    if not isinstance(smi, str) or not smi.strip():
        return {
            "can_smiles": None,
            "conn_smiles": None,
            "ik14_raw": None,
            "ik14_can": None,
            "ik14_conn": None,
            "taut_smiles": None,
            "taut_ik14": None,
        }
    if smi in _KEY_CACHE:
        return _KEY_CACHE[smi]

    cs = canonicalize_smiles(smi)[0]
    if cs and cs in _KEY_CACHE:
        base = _KEY_CACHE[cs]
        ik_raw = base["ik14_can"] if smi == cs else inchi_key14(smi)
        rec = dict(base)
        rec["ik14_raw"] = ik_raw or base["ik14_can"]
        _KEY_CACHE[smi] = rec
        return rec

    cn = canonical_connectivity(cs) if cs else None
    ik_raw = inchi_key14(smi)
    ik_can = inchi_key14(cs) if cs else None
    ik_conn = inchi_key14(cn) if cn else None
    taut_s = None
    taut_ik = None

    mol_for_taut = Chem.MolFromSmiles(cn) if cn else safe_mol_from_smiles(smi)
    if mol_for_taut is not None:
        try:
            tm = _TAUT_ENUM.Canonicalize(mol_for_taut)
            taut_s = Chem.MolToSmiles(tm, canonical=True, isomericSmiles=False)
            tik = Chem.MolToInchiKey(tm)
            taut_ik = tik[:14] if tik and len(tik) >= 14 else None
        except Exception:
            taut_s = cn
            taut_ik = ik_conn or ik_can or ik_raw

    rec = {
        "can_smiles": cs,
        "conn_smiles": cn,
        "ik14_raw": ik_raw,
        "ik14_can": ik_can,
        "ik14_conn": ik_conn,
        "taut_smiles": taut_s,
        "taut_ik14": taut_ik,
    }
    _KEY_CACHE[smi] = rec
    return rec


def build_exclusion_index(test_smiles: Sequence[str]) -> Dict[str, Set[str]]:
    """Build union sets of all canonical, connectivity, InChIKey-14, and canonical
    tautomer keys for a target test set.
    """
    can_s: Set[str] = set()
    conn_s: Set[str] = set()
    taut_s: Set[str] = set()
    ik14_s: Set[str] = set()
    taut_ik_s: Set[str] = set()
    for s in test_smiles:
        k = chemical_identity_keys(s)
        if k["can_smiles"]:
            can_s.add(k["can_smiles"])
        if k["conn_smiles"]:
            conn_s.add(k["conn_smiles"])
        if k["taut_smiles"]:
            taut_s.add(k["taut_smiles"])
        for ik_field in ("ik14_raw", "ik14_can", "ik14_conn", "taut_ik14"):
            if k[ik_field]:
                ik14_s.add(k[ik_field])
        if k["taut_ik14"]:
            taut_ik_s.add(k["taut_ik14"])
    return {
        "can_smiles": can_s,
        "conn_smiles": conn_s,
        "taut_smiles": taut_s,
        "ik14_union": ik14_s,
        "taut_ik14": taut_ik_s,
    }


def matches_exclusion(keys: Dict[str, Optional[str]], excl: Dict[str, Set[str]]) -> List[str]:
    """Return non-empty list of matched exclusion keys if molecule collides with test set."""
    hits = []
    if keys["can_smiles"] and keys["can_smiles"] in excl["can_smiles"]:
        hits.append("can_smiles")
    if keys["conn_smiles"] and keys["conn_smiles"] in excl["conn_smiles"]:
        hits.append("conn_smiles")
    if keys["taut_smiles"] and keys["taut_smiles"] in excl["taut_smiles"]:
        hits.append("taut_smiles")
    if any(keys[f] and keys[f] in excl["ik14_union"] for f in ("ik14_raw", "ik14_can", "ik14_conn", "taut_ik14")):
        hits.append("ik14_union")
    if keys["taut_ik14"] and keys["taut_ik14"] in excl["taut_ik14"]:
        hits.append("taut_ik14")
    return hits


def verify_zero_overlap(
    train_smiles: Sequence[str],
    excl: Dict[str, Set[str]],
    context: str = "",
) -> Dict[str, int]:
    """Independently verify exact zero overlap between training molecules and test exclusion sets."""
    ov = {"can_smiles": 0, "conn_smiles": 0, "taut_smiles": 0, "ik14_union": 0, "taut_ik14": 0}
    for s in train_smiles:
        k = chemical_identity_keys(s)
        for h in matches_exclusion(k, excl):
            ov[h] += 1
    total = sum(ov.values())
    _require(total == 0, f"LEAKAGE DETECTED ({context}): non-zero test overlap {ov}")
    return ov


class UnifiedFeatureStore:
    """Zero-label structure feature store merging master_molecules (48,261 mols) and
    tdc22_new_* caches (25,922 new TDC mols) into fast contiguous numpy arrays.
    """

    def __init__(self, root: Path = ROOT):
        self.root = root
        cur_dir = root / "data" / "curated"
        feat_dir = root / "data" / "features"
        fm_dir = root / "scratch" / "fm_cache"
        tdc_cache = root / "results" / "tdc_22" / "cache"

        master_df = pd.read_parquet(cur_dir / "master_molecules.parquet")
        m_smis = master_df["can_smiles"].tolist()

        phys_master = pd.read_parquet(feat_dir / "master_physics_3d.parquet")
        phys_cols = [c for c in phys_master.columns if c not in ("mol_id", "can_smiles", "_valid")]
        self.phys_cols = phys_cols
        phys_aligned = master_df[["can_smiles"]].merge(
            phys_master[["can_smiles"] + phys_cols], on="can_smiles", how="left"
        )
        X_phys_m = np.nan_to_num(phys_aligned[phys_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        E_cm_m = np.load(fm_dir / "emb_chemeleon.npy").astype(np.float16)
        E_mf_m = np.load(fm_dir / "emb_molformer.npy").astype(np.float16)
        E_cb_m = np.load(fm_dir / "emb_chemberta.npy").astype(np.float16)

        new_phys_p = tdc_cache / "tdc22_new_physics_3d.parquet"
        new_fm_p = tdc_cache / "tdc22_new_fm_embs_fp16.npz"
        if new_phys_p.exists() and new_fm_p.exists():
            z = np.load(new_fm_p, allow_pickle=False)
            n_smis = [str(s) for s in z["can_smiles"].tolist()]
            df_np = pd.read_parquet(new_phys_p)
            for c in phys_cols:
                if c not in df_np.columns:
                    df_np[c] = 0.0
            np_aligned = pd.DataFrame({"can_smiles": n_smis}).merge(
                df_np[["can_smiles"] + phys_cols], on="can_smiles", how="left"
            )
            X_phys_n = np.nan_to_num(np_aligned[phys_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            self.all_smis = m_smis + n_smis
            self.X_phys = np.vstack([X_phys_m, X_phys_n]).astype(np.float32)
            self.E_cm = np.vstack([E_cm_m, z["E_cm"].astype(np.float16)])
            self.E_mf = np.vstack([E_mf_m, z["E_mf"].astype(np.float16)])
            self.E_cb = np.vstack([E_cb_m, z["E_cb"].astype(np.float16)])
        else:
            self.all_smis = m_smis
            self.X_phys = X_phys_m
            self.E_cm = E_cm_m
            self.E_mf = E_mf_m
            self.E_cb = E_cb_m

        self.smi_to_idx: Dict[str, int] = {s: i for i, s in enumerate(self.all_smis)}

    def lookup_arrays(
        self, smiles_list: Sequence[Optional[str]]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Return (X_phys, E_cm, E_mf, E_cb, coverage) as float32 arrays aligned to smiles_list.
        Any unmapped/invalid molecule receives a safe zero vector.
        """
        n = len(smiles_list)
        Xp = np.zeros((n, self.X_phys.shape[1]), dtype=np.float32)
        Ecm = np.zeros((n, self.E_cm.shape[1]), dtype=np.float32)
        Emf = np.zeros((n, self.E_mf.shape[1]), dtype=np.float32)
        Ecb = np.zeros((n, self.E_cb.shape[1]), dtype=np.float32)
        hit_pos, hit_idx = [], []
        for i, s in enumerate(smiles_list):
            if s is not None and s in self.smi_to_idx:
                hit_pos.append(i)
                hit_idx.append(self.smi_to_idx[s])
        if hit_pos:
            hp = np.array(hit_pos, dtype=int)
            hi = np.array(hit_idx, dtype=int)
            Xp[hp] = self.X_phys[hi]
            Ecm[hp] = self.E_cm[hi].astype(np.float32)
            Emf[hp] = self.E_mf[hi].astype(np.float32)
            Ecb[hp] = self.E_cb[hi].astype(np.float32)
        cov = float(len(hit_pos) / max(n, 1))
        return Xp, Ecm, Emf, Ecb, cov


# External public ADME/Tox task catalog (strictly TRAIN / TRAIN_VAL splits ONLY!)
TDC_CORPUS_SPECS = [
    ("Caco2_Wang", "reg", "raw"),
    ("HIA_Hou", "cls", "raw"),
    ("Pgp_Broccatelli", "cls", "raw"),
    ("Bioavailability_Ma", "cls", "raw"),
    ("Lipophilicity_AstraZeneca", "reg", "raw"),
    ("Solubility_AqSolDB", "reg", "raw"),
    ("BBB_Martins", "cls", "raw"),
    ("PPBR_AZ", "reg", "logit_pct"),
    ("VDss_Lombardo", "reg", "log"),
    ("Half_Life_Obach", "reg", "log"),
    ("Clearance_Hepatocyte_AZ", "reg", "log1p"),
    ("Clearance_Microsome_AZ", "reg", "log1p"),
    ("CYP2C9_Veith", "cls", "raw"),
    ("CYP2D6_Veith", "cls", "raw"),
    ("CYP3A4_Veith", "cls", "raw"),
    ("CYP2C9_Substrate_CarbonMangels", "cls", "raw"),
    ("CYP2D6_Substrate_CarbonMangels", "cls", "raw"),
    ("CYP3A4_Substrate_CarbonMangels", "cls", "raw"),
    ("hERG", "cls", "raw"),
    ("DILI", "cls", "raw"),
    ("AMES", "cls", "raw"),
    ("LD50_Zhu", "reg", "raw"),
]


def _transform_aux_y(y: float, tfm: str) -> float:
    if not np.isfinite(y):
        return np.nan
    if tfm == "raw":
        return float(y)
    if tfm == "log1p":
        return float(np.log1p(max(y, 0.0)))
    if tfm == "log10p1":
        return float(np.log10(max(y, 0.0) + 1.0))
    if tfm == "log":
        return float(np.log(max(y, 1e-2)))
    if tfm == "logit_pct":
        p = float(np.clip(y / 100.0, 0.005, 0.995))
        return float(logit(p))
    raise ValueError(tfm)


def build_tautomer_clean_adme_corpus(
    root: Path,
    target_test_smiles: Sequence[str],
    exclude_tasks: Set[str],
    include_expansionrx_train: bool = False,
    extra_exclude_smiles: Optional[Sequence[str]] = None,
    manifest_out_path: Optional[Path] = None,
) -> Tuple[List[str], np.ndarray, List[Dict], Dict]:
    """Assemble tautomer-clean multi-task public ADME training matrix strictly from
    public TRAIN/TRAIN_VAL partitions, excising EVERY molecule overlapping target_test_smiles
    (and optional extra_exclude_smiles) on canonical, connectivity, InChIKey-14,
    canonical tautomer SMILES, or canonical tautomer InChIKey-14.
    """
    from tdc.benchmark_group import admet_group

    _load_disk_key_cache(root)
    excl_smiles = list(target_test_smiles) + (list(extra_exclude_smiles) if extra_exclude_smiles else [])
    test_excl = build_exclusion_index(target_test_smiles)
    full_excl = build_exclusion_index(excl_smiles)

    group = admet_group(path=str(root / "data" / "raw" / "tdc"))
    cur_tdc = root / "data" / "curated" / "tdc"
    cur_oa = root / "data" / "curated" / "openadmet"

    # Collect per-task (smiles, y_transformed) lists strictly from TRAIN / TRAIN_VAL
    task_meta: List[Dict] = []
    mol_labels: Dict[str, Dict[int, List[float]]] = {}
    mol_sources: Dict[str, Set[str]] = {}
    audit_per_source: Dict[str, Dict] = {}

    def ingest_task(task_id: str, task_type: str, raw_smis: Sequence[str], raw_ys: Sequence[float], tfm: str):
        if task_id in exclude_tasks:
            return
        t_idx = len(task_meta)
        n_raw = 0
        n_excl = 0
        n_kept = 0
        kept_vals = []
        for rs, ry in zip(raw_smis, raw_ys):
            if ry is None or not np.isfinite(float(ry)):
                continue
            n_raw += 1
            k = chemical_identity_keys(rs)
            cs = k["can_smiles"]
            if not cs:
                continue
            if matches_exclusion(k, full_excl):
                n_excl += 1
                continue
            val = _transform_aux_y(float(ry), tfm)
            if not np.isfinite(val):
                continue
            mol_labels.setdefault(cs, {}).setdefault(t_idx, []).append(val)
            mol_sources.setdefault(cs, set()).add(task_id)
            kept_vals.append(val)
            n_kept += 1
        task_meta.append(
            {
                "task_id": task_id,
                "task_type": task_type,
                "transform": tfm,
                "n_raw": n_raw,
                "n_excluded_overlap": n_excl,
                "n_kept": n_kept,
            }
        )
        audit_per_source[task_id] = {
            "n_raw_valid_labels": n_raw,
            "n_excluded_test_overlap": n_excl,
            "n_kept": n_kept,
        }

    # 1. All 22 PyTDC admet_group TRAIN_VAL splits (NEVER test!)
    for name, ttype, tfm in TDC_CORPUS_SPECS:
        tid = f"tdc__{name}"
        if tid in exclude_tasks or name in exclude_tasks:
            continue
        b = group.get(name)
        tv = b["train_val"]
        ingest_task(tid, ttype, tv["Drug"].tolist(), tv["Y"].values, tfm)

    # 2. Extra curated TDC train splits (CYP1A2_Veith, CYP2C19_Veith, hERG_Karim)
    for name in ("CYP1A2_Veith", "CYP2C19_Veith", "hERG_Karim"):
        tid = f"tdc_extra__{name}"
        p = cur_tdc / f"{name}_train.parquet"
        if tid in exclude_tasks or not p.exists():
            continue
        df = pd.read_parquet(p)
        ingest_task(tid, "cls", df["SMILES"].tolist(), df["Y"].values, "raw")

    # 3. OpenADMET CYP Inhibition DRC-only train (4 isoforms)
    cyp_inh_p = cur_oa / "cyp_inhibition_train_drc_only.parquet"
    if cyp_inh_p.exists() and "openadmet__cyp_inhibition" not in exclude_tasks:
        df = pd.read_parquet(cyp_inh_p)
        for iso in ("CYP1A2", "CYP2C9", "CYP2D6", "CYP3A4"):
            col = f"{iso}_pIC50_direct_inhibition"
            tid = f"oa_cyp__{iso}_pIC50"
            if col in df.columns and tid not in exclude_tasks:
                ingest_task(tid, "reg", df["SMILES"].tolist(), df[col].values, "raw")

    # 4. OpenADMET CYP TDI DRC-only train (2 isoforms)
    cyp_tdi_p = cur_oa / "cyp_tdi_train_drc_only.parquet"
    if cyp_tdi_p.exists() and "openadmet__cyp_tdi" not in exclude_tasks:
        df = pd.read_parquet(cyp_tdi_p)
        for iso in ("CYP2D6", "CYP3A4"):
            col = f"{iso}_is_TDI"
            tid = f"oa_tdi__{iso}"
            if col in df.columns and tid not in exclude_tasks:
                ingest_task(tid, "cls", df["SMILES"].tolist(), df[col].values, "raw")

    # 5. OpenADMET PXR Induction train
    pxr_p = cur_oa / "pxr_induction_train.parquet"
    if pxr_p.exists() and "openadmet__pxr_induction" not in exclude_tasks:
        df = pd.read_parquet(pxr_p)
        ingest_task("oa_pxr__pEC50", "reg", df["SMILES"].tolist(), df["pEC50"].values, "raw")

    # 6. OpenADMET ExpansionRx train (ONLY when explicitly enabled, e.g. for Clearance_Microsome_AZ!)
    if include_expansionrx_train and "openadmet__expansionrx" not in exclude_tasks:
        exp_p = cur_oa / "expansionrx_train.parquet"
        if exp_p.exists():
            df = pd.read_parquet(exp_p)
            exp_specs = [
                ("LogD", "raw"),
                ("KSOL", "log10p1"),
                ("HLM CLint", "log10p1"),
                ("MLM CLint", "log10p1"),
                ("Caco-2 Permeability Papp A>B", "log10p1"),
                ("Caco-2 Permeability Efflux", "log10p1"),
                ("MPPB", "log10p1"),
                ("MBPB", "log10p1"),
                ("MGMB", "log10p1"),
            ]
            for col, tfm in exp_specs:
                safe = col.replace(" ", "_").replace(">", "to")
                tid = f"oa_exp__{safe}"
                if col in df.columns and tid not in exclude_tasks:
                    ingest_task(tid, "reg", df["SMILES"].tolist(), df[col].values, tfm)

    # Assemble deduplicated multi-task matrix
    corp_smis = sorted(mol_labels.keys())
    n_mols = len(corp_smis)
    n_tasks = len(task_meta)
    Y = np.full((n_mols, n_tasks), np.nan, dtype=np.float32)
    for i, s in enumerate(corp_smis):
        for t_idx, vals in mol_labels[s].items():
            if task_meta[t_idx]["task_type"] == "cls":
                Y[i, t_idx] = float(np.round(np.mean(vals)))
            else:
                Y[i, t_idx] = float(np.median(vals))

    # Persist canonical tautomer/IK14 lookup cache so subsequent runs skip recomputation
    _save_disk_key_cache(root)

    # Strict independent zero-leakage assertion against target test set
    post_ov_test = verify_zero_overlap(corp_smis, test_excl, context="adme_corpus_vs_target_test")
    post_ov_full = verify_zero_overlap(corp_smis, full_excl, context="adme_corpus_vs_full_excl")

    # Compute per-task stats strictly on corpus
    for j, tm in enumerate(task_meta):
        v = Y[:, j]
        v = v[np.isfinite(v)]
        tm["n_unique_mols"] = int(len(v))
        if tm["task_type"] == "reg" and len(v) > 2:
            tm["mu"] = float(np.mean(v))
            tm["sd"] = max(float(np.std(v)), 1e-4)
        else:
            tm["mu"] = 0.0
            tm["sd"] = 1.0
            tm["pos_rate"] = float(np.mean(v)) if len(v) else 0.0

    # Save verifiable manifest of ALL training molecules
    manifest_sha = None
    if manifest_out_path is not None:
        manifest_out_path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for s in corp_smis:
            k = chemical_identity_keys(s)
            rows.append(
                {
                    "can_smiles": s,
                    "conn_smiles": k["conn_smiles"] or "",
                    "ik14_can": k["ik14_can"] or "",
                    "taut_smiles": k["taut_smiles"] or "",
                    "taut_ik14": k["taut_ik14"] or "",
                    "n_tasks": len(mol_labels[s]),
                    "sources": "|".join(sorted(mol_sources[s])),
                }
            )
        mdf = pd.DataFrame(rows)
        mdf.to_csv(manifest_out_path, index=False, compression="gzip" if str(manifest_out_path).endswith(".gz") else None)
        manifest_sha = hashlib.sha256(manifest_out_path.read_bytes()).hexdigest()

    total_excluded = sum(v["n_excluded_test_overlap"] for v in audit_per_source.values())
    audit = {
        "n_unique_corpus_molecules": n_mols,
        "n_tasks": n_tasks,
        "n_total_labels": int(np.isfinite(Y).sum()),
        "total_excluded_overlap_rows_removed": int(total_excluded),
        "post_clean_overlap_vs_target_test": post_ov_test,
        "post_clean_overlap_vs_full_excl": post_ov_full,
        "manifest_path": _rel_path(manifest_out_path, root),
        "manifest_sha256": manifest_sha,
        "per_source_audit": audit_per_source,
    }
    print(
        f"[MT-CORPUS] {n_mols} unique mols x {n_tasks} ADME tasks ({int(np.isfinite(Y).sum())} labels) | "
        f"removed {total_excluded} test-overlapping rows | post-clean test overlap={post_ov_test}",
        flush=True,
    )
    return corp_smis, Y, task_meta, audit


def _get_device():
    import torch

    torch.set_num_threads(2)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _build_mt_gnn_net(mp_hp: dict, mp_sd: dict, extra_dim: int, n_tasks: int, emb_dim: int = 512, dropout: float = 0.20):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from chemprop import nn as cp_nn

    class MultiTaskADMECheMeleon(nn.Module):
        def __init__(self):
            super().__init__()
            self.mp = cp_nn.BondMessagePassing(**mp_hp)
            self.mp.load_state_dict(mp_sd)
            self.agg = cp_nn.MeanAggregation()
            mp_dim = int(mp_hp.get("d_h", 2048))
            self.extra_enc = nn.Sequential(
                nn.Linear(extra_dim, 256),
                nn.LayerNorm(256),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            in_dim = mp_dim + 256
            self.trunk_in = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Dropout(dropout),
                nn.Linear(in_dim, 768),
                nn.LayerNorm(768),
                nn.SiLU(),
            )
            self.res_block = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(768, 768),
                nn.LayerNorm(768),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(768, 768),
                nn.LayerNorm(768),
            )
            self.embed_proj = nn.Sequential(
                nn.Linear(768, emb_dim),
                nn.LayerNorm(emb_dim),
                nn.SiLU(),
            )
            self.head = nn.Linear(emb_dim, n_tasks)

        def encode(self, bmg, x_extra):
            h_g = self.agg(self.mp(bmg), bmg.batch)
            h_e = self.extra_enc(x_extra)
            h = self.trunk_in(torch.cat([h_g, h_e], dim=-1))
            h = F.silu(h + self.res_block(h))
            return self.embed_proj(h)

        def forward(self, bmg, x_extra):
            z = self.encode(bmg, x_extra)
            return self.head(z), z

    return MultiTaskADMECheMeleon()


def _build_mt_fm_mlp(in_dim: int, n_tasks: int, emb_dim: int = 256, hidden: int = 1024, dropout: float = 0.25):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class MultiTaskADMEFMMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
            self.b1 = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
            )
            self.b2 = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden // 2),
                nn.LayerNorm(hidden // 2),
                nn.SiLU(),
                nn.Dropout(dropout * 0.8),
                nn.Linear(hidden // 2, emb_dim),
                nn.LayerNorm(emb_dim),
                nn.SiLU(),
            )
            self.head = nn.Linear(emb_dim, n_tasks)

        def forward(self, x):
            h = self.in_proj(x)
            h = F.silu(h + self.b1(h))
            z = self.b2(h)
            return self.head(z), z

    return MultiTaskADMEFMMLP()


def _mixed_multitask_loss(logits, y_std, is_cls_t, task_weights_t):
    import torch
    import torch.nn.functional as F

    mask = torch.isfinite(y_std)
    if not mask.any():
        return logits.sum() * 0.0
    y_c = torch.where(mask, y_std, torch.zeros_like(y_std))
    cls_loss = F.binary_cross_entropy_with_logits(logits, y_c.clamp(0.0, 1.0), reduction="none")
    reg_loss = 0.55 * F.smooth_l1_loss(logits, y_c, beta=0.5, reduction="none") + 0.45 * (logits - y_c) ** 2
    per_elem = torch.where(is_cls_t[None, :], cls_loss, reg_loss)
    per_elem = torch.where(mask, per_elem, torch.zeros_like(per_elem))
    # Task-balanced average across active tasks in batch
    counts = mask.float().sum(dim=0)
    active = counts > 0
    if not active.any():
        return logits.sum() * 0.0
    task_means = per_elem.sum(dim=0)[active] / counts[active]
    tw = task_weights_t[active]
    return (task_means * tw).sum() / tw.sum().clamp(min=1e-6)


def train_and_extract_multitask_adme(
    store: UnifiedFeatureStore,
    corp_smis: List[str],
    Y_corp: np.ndarray,
    task_meta: List[Dict],
    query_smis: List[Optional[str]],
    out_dir: Path,
    run_tag: str,
    gnn_epochs: int = 16,
    fm_epochs: int = 24,
    seed: int = 42,
    overwrite: bool = False,
) -> Dict[str, Path]:
    """Train BOTH MultiTaskADMECheMeleon (supervised GNN) and MultiTaskADMEFMMLP on the
    tautomer-clean external ADME corpus and extract supervised embeddings + calibrated
    public ADME property predictions for all query_smis (plus save ADME-pretrained
    CheMeleon encoder weights for downstream fine-tuning).
    """
    import torch
    from chemprop import featurizers as cp_feat
    from chemprop.data import BatchMolGraph

    out_dir.mkdir(parents=True, exist_ok=True)
    feat_npz = out_dir / f"{run_tag}__mt_features.npz"
    mp_ckpt = out_dir / f"{run_tag}__adme_chemeleon_mp.pt"
    meta_json = out_dir / f"{run_tag}__mt_meta.json"
    query_sha = _sha256_str("\n".join(s or "" for s in query_smis))

    if (not overwrite) and feat_npz.exists() and mp_ckpt.exists() and meta_json.exists():
        m = json.loads(meta_json.read_text())
        if m.get("query_sha256") == query_sha and m.get("n_corpus") == len(corp_smis):
            print(f"[MT-ADME CACHED] Reusing {feat_npz.name} & {mp_ckpt.name}", flush=True)
            return {"features": feat_npz, "mp_ckpt": mp_ckpt, "meta": meta_json}

    device = _get_device()
    n_corp, n_tasks = Y_corp.shape
    is_cls = np.array([tm["task_type"] == "cls" for tm in task_meta], dtype=bool)
    y_mu = np.array([tm["mu"] for tm in task_meta], dtype=np.float32)
    y_sd = np.array([tm["sd"] for tm in task_meta], dtype=np.float32)
    Y_std = np.where(is_cls[None, :], Y_corp, (Y_corp - y_mu[None, :]) / y_sd[None, :]).astype(np.float32)

    counts = np.maximum(np.isfinite(Y_corp).sum(axis=0).astype(np.float32), 1.0)
    mean_c = float(np.mean(counts))
    task_weights = np.clip((mean_c / counts) ** 0.35, 0.65, 2.5).astype(np.float32)

    # 95/5 internal corpus split strictly for convergence monitoring (zero target test molecules!)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_corp)
    n_val = max(200, int(0.05 * n_corp))
    va_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    print(f"[MT-ADME] Looking up features for {n_corp} corpus + {len(query_smis)} query mols...", flush=True)
    t0 = time.time()
    Xp_c, Ecm_c, Emf_c, Ecb_c, cov_c = store.lookup_arrays(corp_smis)
    Xp_q, Ecm_q, Emf_q, Ecb_q, cov_q = store.lookup_arrays(query_smis)
    print(f"  Feature store coverage: corpus={cov_c:.4f}, query={cov_q:.4f} ({time.time()-t0:.1f}s)", flush=True)

    # Extra tabular block for GNN: precomputed 144-d deterministic physics (scaled strictly on corpus tr_idx!)
    X_ex_c_raw = Xp_c.astype(np.float32)
    X_ex_q_raw = Xp_q.astype(np.float32)
    sc_ex = RobustScaler()
    sc_ex.fit(X_ex_c_raw[tr_idx])
    X_ex_c_all = np.clip(sc_ex.transform(X_ex_c_raw), -6.0, 6.0).astype(np.float32)
    X_ex_q = np.clip(sc_ex.transform(X_ex_q_raw), -6.0, 6.0).astype(np.float32)

    is_cls_t = torch.tensor(is_cls, dtype=torch.bool, device=device)
    tw_t = torch.tensor(task_weights, dtype=torch.float32, device=device)

    # ------------------------------------------------------------------
    # MODEL A: Supervised Multi-Task ADME CheMeleon D-MPNN (512-d z_gnn)
    # ------------------------------------------------------------------
    print(f"[MT-GNN] Training MultiTaskADMECheMeleon ({n_corp} mols, {n_tasks} tasks, {gnn_epochs} epochs on {device})...", flush=True)
    t_gnn = time.time()
    ckpt_p = store.root / "scratch" / "fm_cache" / "chemeleon_mp.pt"
    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    mp_hp, mp_sd = ckpt["hyper_parameters"], ckpt["state_dict"]

    featurizer = cp_feat.SimpleMoleculeMolGraphFeaturizer()
    dummy_mg = featurizer(Chem.MolFromSmiles("C"))
    corp_mgs = [featurizer(Chem.MolFromSmiles(s)) for s in corp_smis]
    query_mgs = []
    for s in query_smis:
        m = safe_mol_from_smiles(s) if s is not None else None
        try:
            query_mgs.append(featurizer(m) if m is not None else dummy_mg)
        except Exception:
            query_mgs.append(dummy_mg)

    torch.manual_seed(seed)
    gnn = _build_mt_gnn_net(mp_hp, mp_sd, extra_dim=X_ex_c_all.shape[1], n_tasks=n_tasks, emb_dim=512, dropout=0.20).to(device)
    opt = torch.optim.AdamW(
        [
            {"params": gnn.mp.parameters(), "lr": 1.8e-4, "weight_decay": 1e-4},
            {"params": [p for n, p in gnn.named_parameters() if not n.startswith("mp.")], "lr": 1.2e-3, "weight_decay": 1e-4},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=gnn_epochs, eta_min=1e-5)
    bs_gnn = 256
    best_val_loss = 1e9
    best_state = None

    for ep in range(gnn_epochs):
        gnn.train()
        order = rng.permutation(tr_idx)
        ep_loss, n_b = 0.0, 0
        for i in range(0, len(order), bs_gnn):
            idx = order[i : i + bs_gnn]
            bmg = BatchMolGraph([corp_mgs[k] for k in idx])
            bmg.to(device=device)
            xb = torch.tensor(X_ex_c_all[idx], device=device)
            yb = torch.tensor(Y_std[idx], device=device)
            opt.zero_grad(set_to_none=True)
            logits, _ = gnn(bmg, xb)
            loss = _mixed_multitask_loss(logits, yb, is_cls_t, tw_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gnn.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1
        sched.step()

        if (ep + 1) % 2 == 0 or ep == gnn_epochs - 1:
            gnn.eval()
            va_losses = []
            with torch.no_grad():
                for i in range(0, len(va_idx), 256):
                    idx = va_idx[i : i + 256]
                    bmg = BatchMolGraph([corp_mgs[k] for k in idx])
                    bmg.to(device=device)
                    xb = torch.tensor(X_ex_c_all[idx], device=device)
                    yb = torch.tensor(Y_std[idx], device=device)
                    logits, _ = gnn(bmg, xb)
                    va_losses.append(float(_mixed_multitask_loss(logits, yb, is_cls_t, tw_t).item()))
            vl = float(np.mean(va_losses))
            if vl < best_val_loss:
                best_val_loss = vl
                best_state = {k: v.detach().cpu().clone() for k, v in gnn.state_dict().items()}
            print(
                f"  [MT-GNN ep {ep+1:02d}/{gnn_epochs}] tr_loss={ep_loss/max(n_b,1):.4f} va_loss={vl:.4f} (best={best_val_loss:.4f})",
                flush=True,
            )

    gnn.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    gnn.eval()

    # Compute internal 5% validation metrics on external corpus
    va_logits_l = []
    with torch.no_grad():
        for i in range(0, len(va_idx), 256):
            idx = va_idx[i : i + 256]
            bmg = BatchMolGraph([corp_mgs[k] for k in idx])
            bmg.to(device=device)
            xb = torch.tensor(X_ex_c_all[idx], device=device)
            lg, _ = gnn(bmg, xb)
            va_logits_l.append(lg.cpu().numpy())
    va_logits = np.vstack(va_logits_l)
    gnn_val_metrics = {}
    for j, tm in enumerate(task_meta):
        yt = Y_corp[va_idx, j]
        m = np.isfinite(yt)
        if m.sum() < 10:
            continue
        if tm["task_type"] == "cls":
            if len(np.unique(yt[m])) < 2:
                continue
            yp = expit(va_logits[m, j])
            gnn_val_metrics[tm["task_id"]] = {"auroc": round(float(roc_auc_score(yt[m], yp)), 4), "n_val": int(m.sum())}
        else:
            yp = va_logits[m, j] * tm["sd"] + tm["mu"]
            sp = float(spearmanr(yt[m], yp)[0])
            gnn_val_metrics[tm["task_id"]] = {
                "spearman": round(sp if np.isfinite(sp) else 0.0, 4),
                "mae": round(float(mean_absolute_error(yt[m], yp)), 4),
                "n_val": int(m.sum()),
            }

    # Save ADME-adapted CheMeleon BondMessagePassing encoder weights for downstream fine-tuning!
    torch.save({"hyper_parameters": mp_hp, "state_dict": {k: v.detach().cpu() for k, v in gnn.mp.state_dict().items()}}, mp_ckpt)

    # Extract z_gnn (512-d) and y_hat_gnn (K-d) for all query_smis
    z_gnn_l, yhat_gnn_l = [], []
    with torch.no_grad():
        for i in range(0, len(query_mgs), 256):
            bmg = BatchMolGraph(query_mgs[i : i + 256])
            bmg.to(device=device)
            xb = torch.tensor(X_ex_q[i : i + 256], device=device)
            lg, z = gnn(bmg, xb)
            lg_np = lg.cpu().numpy()
            yp = np.where(is_cls[None, :], expit(lg_np), lg_np * y_sd[None, :] + y_mu[None, :])
            z_gnn_l.append(z.cpu().numpy())
            yhat_gnn_l.append(yp)
    Z_gnn_q = np.vstack(z_gnn_l).astype(np.float32)
    Yhat_gnn_q = np.vstack(yhat_gnn_l).astype(np.float32)
    del gnn, best_state, corp_mgs, query_mgs
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    print(f"[MT-GNN DONE] Trained & extracted {Z_gnn_q.shape} + {Yhat_gnn_q.shape} in {time.time()-t_gnn:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # MODEL B: Supervised Multi-Task Multi-FM Residual MLP (256-d z_fm)
    # ------------------------------------------------------------------
    t_fm = time.time()
    X_fm_c = np.hstack([Ecm_c, Emf_c, Ecb_c, X_ex_c_all]).astype(np.float32)
    X_fm_q = np.hstack([Ecm_q, Emf_q, Ecb_q, X_ex_q]).astype(np.float32)
    mu_f = X_fm_c[tr_idx].mean(axis=0, keepdims=True)
    sd_f = np.maximum(X_fm_c[tr_idx].std(axis=0, keepdims=True), 1e-4)
    X_fm_tr_t = torch.tensor(np.clip((X_fm_c[tr_idx] - mu_f) / sd_f, -6.0, 6.0), dtype=torch.float32, device=device)
    X_fm_va_t = torch.tensor(np.clip((X_fm_c[va_idx] - mu_f) / sd_f, -6.0, 6.0), dtype=torch.float32, device=device)
    X_fm_q_t = torch.tensor(np.clip((X_fm_q - mu_f) / sd_f, -6.0, 6.0), dtype=torch.float32, device=device)
    Y_tr_t = torch.tensor(Y_std[tr_idx], dtype=torch.float32, device=device)
    Y_va_t = torch.tensor(Y_std[va_idx], dtype=torch.float32, device=device)
    del X_fm_c, X_fm_q, Ecm_c, Emf_c, Ecb_c

    Z_fm_q = np.zeros((len(query_smis), 256), dtype=np.float32)
    Yhat_fm_q = np.zeros((len(query_smis), n_tasks), dtype=np.float32)
    va_logits_fm = np.zeros((len(va_idx), n_tasks), dtype=np.float32)

    for sd_i in range(2):
        torch.manual_seed(seed + 100 + sd_i)
        mlp = _build_mt_fm_mlp(X_fm_tr_t.shape[1], n_tasks, emb_dim=256, hidden=1024, dropout=0.25).to(device)
        opt_m = torch.optim.AdamW(mlp.parameters(), lr=8e-4, weight_decay=2e-3)
        sched_m = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m, T_max=fm_epochs, eta_min=1e-5)
        best_vl_m = 1e9
        best_st_m = None
        for ep in range(fm_epochs):
            mlp.train()
            order = rng.permutation(len(tr_idx))
            for i in range(0, len(order), 256):
                idx = order[i : i + 256]
                opt_m.zero_grad(set_to_none=True)
                lg, _ = mlp(X_fm_tr_t[idx])
                loss = _mixed_multitask_loss(lg, Y_tr_t[idx], is_cls_t, tw_t)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mlp.parameters(), 2.0)
                opt_m.step()
            sched_m.step()
            if (ep + 1) % 3 == 0 or ep >= fm_epochs - 3:
                mlp.eval()
                with torch.no_grad():
                    vlg, _ = mlp(X_fm_va_t)
                    vl = float(_mixed_multitask_loss(vlg, Y_va_t, is_cls_t, tw_t).item())
                if vl < best_vl_m:
                    best_vl_m = vl
                    best_st_m = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}
        mlp.load_state_dict({k: v.to(device) for k, v in best_st_m.items()})
        mlp.eval()
        with torch.no_grad():
            vlg, _ = mlp(X_fm_va_t)
            va_logits_fm += vlg.cpu().numpy() / 2.0
            qlg_l, qz_l = [], []
            for i in range(0, len(query_smis), 512):
                qlg, qz = mlp(X_fm_q_t[i : i + 512])
                qlg_l.append(qlg.cpu().numpy())
                qz_l.append(qz.cpu().numpy())
            qlg_np = np.vstack(qlg_l)
            yp_m = np.where(is_cls[None, :], expit(qlg_np), qlg_np * y_sd[None, :] + y_mu[None, :])
            Yhat_fm_q += yp_m.astype(np.float32) / 2.0
            Z_fm_q += np.vstack(qz_l).astype(np.float32) / 2.0
        del mlp, best_st_m

    fm_val_metrics = {}
    for j, tm in enumerate(task_meta):
        yt = Y_corp[va_idx, j]
        m = np.isfinite(yt)
        if m.sum() < 10:
            continue
        if tm["task_type"] == "cls":
            if len(np.unique(yt[m])) < 2:
                continue
            yp = expit(va_logits_fm[m, j])
            fm_val_metrics[tm["task_id"]] = {"auroc": round(float(roc_auc_score(yt[m], yp)), 4), "n_val": int(m.sum())}
        else:
            yp = va_logits_fm[m, j] * tm["sd"] + tm["mu"]
            sp = float(spearmanr(yt[m], yp)[0])
            fm_val_metrics[tm["task_id"]] = {
                "spearman": round(sp if np.isfinite(sp) else 0.0, 4),
                "mae": round(float(mean_absolute_error(yt[m], yp)), 4),
                "n_val": int(m.sum()),
            }

    del X_fm_tr_t, X_fm_va_t, X_fm_q_t, Y_tr_t, Y_va_t
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    print(f"[MT-FM-MLP DONE] Extracted {Z_fm_q.shape} + {Yhat_fm_q.shape} in {time.time()-t_fm:.1f}s", flush=True)

    task_ids = np.array([tm["task_id"] for tm in task_meta])
    np.savez_compressed(
        feat_npz,
        query_smiles=np.array([s or "" for s in query_smis]),
        task_ids=task_ids,
        z_gnn=Z_gnn_q.astype(np.float32),
        y_hat_gnn=Yhat_gnn_q.astype(np.float32),
        z_fm_adme=Z_fm_q.astype(np.float32),
        y_hat_fm_adme=Yhat_fm_q.astype(np.float32),
    )
    meta = {
        "run_tag": run_tag,
        "query_sha256": query_sha,
        "n_query": len(query_smis),
        "n_corpus": n_corp,
        "n_tasks": n_tasks,
        "task_meta": task_meta,
        "gnn_internal_val_metrics": gnn_val_metrics,
        "fm_mlp_internal_val_metrics": fm_val_metrics,
        "features_npz": _rel_path(feat_npz, store.root),
        "mp_ckpt": _rel_path(mp_ckpt, store.root),
    }
    meta_json.write_text(json.dumps(meta, indent=2) + "\n")
    return {"features": feat_npz, "mp_ckpt": mp_ckpt, "meta": meta_json}
