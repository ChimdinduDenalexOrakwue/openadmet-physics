#!/usr/bin/env python3
"""Colab GPU Foundation-Model & CheMeleon D-MPNN Pipeline for OpenADMET + TDC ADMET.

Runs on a single Colab GPU session with strict zero-leakage isolation:
  1. Zero-Experimental-Label Pretrained Foundation Representations across all 48,261 unique SMILES:
       - CheMeleon (MIT Chemprop v2 Mordred-pretrained D-MPNN, 2048-d)
       - ChemBERTa-77M-MLM (384-d self-supervised SMILES transformer)
       - MoLFormer-XL (768-d self-supervised rotary SMILES transformer)
       - Uni-Mol v1 (512-d 3D SE(3) transformer on core TDC safety/substrate/clearance sets)
     Saves unsupervised SVD-96 compact embeddings per model for downstream local GBDT stacking.
  2. Split-Isolated 5-Fold Bemis-Murcko Scaffold-Grouped End-to-End Fine-Tuned CheMeleon D-MPNN
     across all 17 benchmark suites (10 official TDC + 3 extra TDC + 4 OpenADMET blind challenges):
       - dmpnn_pure: Pure CheMeleon D-MPNN (no physics descriptors)
       - dmpnn_phys: Physics-Augmented CheMeleon D-MPNN (concatenates fold-standardized
         pKa/CYP-heme/SOM-TDI/3D-pharmacophore physics features into readout FFN)
  3. Split-Isolated 5-Fold Multimodal Foundation Residual MLP:
       - fm_pure_mlp: Pure pretrained foundation embeddings only (baseline ablation)
       - fm_phys_mlp: Pretrained foundation embeddings + fold-standardized 2D/3D physics

Strict Zero-Leakage Guarantee:
  - Every TDC benchmark trains ONLY on its own training split and its own 5 scaffold folds.
  - Every scaler/imputer is fit strictly inside each training fold.
  - Test splits are NEVER touched during training, normalization, or model selection.
"""
from __future__ import annotations

import gc
import json
import math
import os
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


def ensure_pkg(import_name: str, pip_spec: str | None = None):
    try:
        __import__(import_name)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_spec or import_name], check=True)


ensure_pkg("rdkit", "rdkit>=2025.3,<2026.0")
ensure_pkg("transformers", "transformers")
ensure_pkg("sklearn", "scikit-learn")
ensure_pkg("chemprop", "chemprop>=2.2.0")
ensure_pkg("pyarrow", "pyarrow")
try:
    import unimol_tools  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "unimol-tools"], check=False)

from rdkit import Chem, RDLogger
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import average_precision_score, matthews_corrcoef, mean_absolute_error, r2_score, roc_auc_score
from sklearn.preprocessing import RobustScaler

RDLogger.DisableLog("rdApp.*")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WORK = Path("/content/openadmet_work")
OUT = Path("/content/openadmet_out")
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "preds").mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)
np.random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

T_START = time.time()
print(f"=== OPENADMET COLAB GPU PIPELINE | device={DEVICE} | torch={torch.__version__} ===", flush=True)
if torch.cuda.is_available():
    prop = torch.cuda.get_device_properties(0)
    print(f"GPU: {prop.name} | VRAM: {prop.total_memory / 1e9:.2f} GB", flush=True)

with tarfile.open("/content/openadmet_bundle.tar.gz", "r:gz") as tar:
    tar.extractall(WORK)

master_df = pd.read_parquet(WORK / "master_molecules.parquet")
phys_df = pd.read_parquet(WORK / "master_physics_3d.parquet")
smi_to_idx = {s: i for i, s in enumerate(master_df["can_smiles"].tolist())}
all_smis = master_df["can_smiles"].tolist()
N_ALL = len(all_smis)

phys_cols = [c for c in phys_df.columns if c not in ("mol_id", "can_smiles", "_valid")]
# Align phys_df strictly to master_df order
phys_aligned = master_df[["can_smiles"]].merge(phys_df[["can_smiles"] + phys_cols], on="can_smiles", how="left")
X_PHYS_ALL = np.nan_to_num(phys_aligned[phys_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
print(f"Loaded master registry: N={N_ALL} | physics_3d shape={X_PHYS_ALL.shape}", flush=True)


def sanitize(a: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(a, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def score_metric(y_true: np.ndarray, y_pred: np.ndarray, task_type: str, metric: str) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() < 5:
        return 0.0
    yt, yp = y_true[mask], y_pred[mask]
    if task_type == "classification":
        if len(np.unique(yt)) < 2:
            return 0.0
        if metric == "AUPRC":
            return float(average_precision_score(yt, yp))
        elif metric == "MCC":
            # Best threshold on validation for MCC monitoring
            best = -1.0
            for th in np.linspace(0.15, 0.85, 15):
                best = max(best, float(matthews_corrcoef(yt, (yp >= th).astype(int))))
            return best
        return float(roc_auc_score(yt, yp))
    else:
        if metric == "Spearman":
            r = spearmanr(yt, yp)[0]
            return float(r) if np.isfinite(r) else 0.0
        elif metric == "MAE":
            return -float(mean_absolute_error(yt, yp))  # higher is better
        return float(r2_score(yt, yp))


# ==============================================================================
# PART 1: PRETRAINED ZERO-LABEL FOUNDATION REPRESENTATIONS
# ==============================================================================
foundation_status = {}

# --- 1A: CheMeleon (MIT Chemprop v2 Mordred-pretrained D-MPNN, 2048d) ---
chemeleon_ckpt_path = Path("/content/chemeleon_mp.pt")
chemeleon_hp = None
chemeleon_sd = None
mgraphs_all = None
E_cm_all = None

try:
    t0 = time.time()
    print("\n[Part 1A] Loading CheMeleon (MIT Chemprop v2 Mordred-pretrained D-MPNN)...", flush=True)
    if not chemeleon_ckpt_path.exists():
        urllib.request.urlretrieve("https://zenodo.org/records/15460715/files/chemeleon_mp.pt", chemeleon_ckpt_path)
    from chemprop import featurizers as cp_feat
    from chemprop import nn as cp_nn
    from chemprop.data import BatchMolGraph

    ckpt = torch.load(chemeleon_ckpt_path, map_location="cpu", weights_only=True)
    chemeleon_hp = ckpt["hyper_parameters"]
    chemeleon_sd = ckpt["state_dict"]
    mp_enc = cp_nn.BondMessagePassing(**chemeleon_hp)
    mp_enc.load_state_dict(chemeleon_sd)
    agg = cp_nn.MeanAggregation()
    mp_enc = mp_enc.to(DEVICE).eval()
    featurizer = cp_feat.SimpleMoleculeMolGraphFeaturizer()

    print(f"  Featurizing {N_ALL} molecular graphs for CheMeleon...", flush=True)
    mgraphs_all = [featurizer(Chem.MolFromSmiles(s)) for s in all_smis]
    embs = []
    with torch.no_grad():
        for i in range(0, N_ALL, 512):
            bmg = BatchMolGraph(mgraphs_all[i : i + 512])
            bmg.to(device=DEVICE)
            h_atoms = mp_enc(bmg)
            h_mol = agg(h_atoms, bmg.batch)
            embs.append(h_mol.float().cpu().numpy())
    E_cm_all = sanitize(np.vstack(embs))
    del mp_enc, embs
    torch.cuda.empty_cache()
    foundation_status["chemeleon"] = {"ok": True, "dim": int(E_cm_all.shape[1]), "sec": round(time.time() - t0, 1)}
    print(f"  CheMeleon extracted: shape={E_cm_all.shape}, std={E_cm_all.std():.4f} in {time.time()-t0:.1f}s", flush=True)
except Exception as e:
    print(f"  ERROR CheMeleon failed: {e}", flush=True)
    foundation_status["chemeleon"] = {"ok": False, "err": str(e)[:200]}


def extract_hf_embeddings(model_name: str, smiles_list: List[str], batch_size: int = 384, max_len: int = 202, trust_remote: bool = False):
    from transformers import AutoModel, AutoTokenizer

    t0 = time.time()
    print(f"  Extracting {model_name} on {len(smiles_list)} molecules...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
    mod = (
        AutoModel.from_pretrained(model_name, trust_remote_code=trust_remote, deterministic_eval=True)
        if trust_remote
        else AutoModel.from_pretrained(model_name)
    )
    mod = mod.to(DEVICE).eval()
    use_amp = torch.cuda.is_available() and not trust_remote
    embs = []
    with torch.no_grad():
        for i in range(0, len(smiles_list), batch_size):
            batch = smiles_list[i : i + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = mod(**enc)
                hs = out.last_hidden_state.float()
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            embs.append(pooled.cpu().numpy())
    arr = sanitize(np.vstack(embs))
    del mod, tok
    torch.cuda.empty_cache()
    print(f"    Done {model_name}: shape={arr.shape}, std={arr.std():.4f} in {time.time()-t0:.1f}s", flush=True)
    return arr


# --- 1B: ChemBERTa-77M-MLM (384d) & MoLFormer-XL (768d) ---
E_cb_all = None
E_mf_all = None
print("\n[Part 1B] Extracting self-supervised SMILES transformer embeddings...", flush=True)
for tag, mname, trust, bs in [
    ("chemberta_mlm", "DeepChem/ChemBERTa-77M-MLM", False, 512),
    ("molformer_xl", "ibm/MoLFormer-XL-both-10pct", True, 256),
]:
    try:
        t0 = time.time()
        arr = extract_hf_embeddings(mname, all_smis, batch_size=bs, max_len=202, trust_remote=trust)
        if tag == "chemberta_mlm":
            E_cb_all = arr
        else:
            E_mf_all = arr
        foundation_status[tag] = {"ok": True, "dim": int(arr.shape[1]), "sec": round(time.time() - t0, 1)}
    except Exception as e:
        print(f"  WARN {mname} failed: {e}", flush=True)
        foundation_status[tag] = {"ok": False, "err": str(e)[:200]}

# --- 1C: 3D SE(3) Uni-Mol v1 (512d) on Core TDC Safety/Substrate/Clearance + OpenADMET PXR ---
E_unimol_map: Dict[str, np.ndarray] = {}
try:
    from unimol_tools import UniMolRepr

    t0 = time.time()
    core_smis_set = set()
    for fname in [
        "tdc/hERG_train.parquet", "tdc/hERG_test.parquet",
        "tdc/DILI_train.parquet", "tdc/DILI_test.parquet",
        "tdc/CYP2C9_Substrate_CarbonMangels_train.parquet", "tdc/CYP2C9_Substrate_CarbonMangels_test.parquet",
        "tdc/CYP2D6_Substrate_CarbonMangels_train.parquet", "tdc/CYP2D6_Substrate_CarbonMangels_test.parquet",
        "tdc/CYP3A4_Substrate_CarbonMangels_train.parquet", "tdc/CYP3A4_Substrate_CarbonMangels_test.parquet",
        "tdc/Clearance_Hepatocyte_AZ_train.parquet", "tdc/Clearance_Hepatocyte_AZ_test.parquet",
        "tdc/Clearance_Microsome_AZ_train.parquet", "tdc/Clearance_Microsome_AZ_test.parquet",
    ]:
        df_tmp = pd.read_parquet(WORK / fname)
        core_smis_set.update(df_tmp["can_smiles"].dropna().tolist())
    core_smis = sorted(core_smis_set)
    print(f"\n[Part 1C] Extracting 3D SE(3) Uni-Mol v1 on {len(core_smis)} core TDC safety/substrate/clearance molecules...", flush=True)
    clf = UniMolRepr(data_type="molecule", remove_hs=False, model_name="unimolv1", use_cuda=torch.cuda.is_available())
    rep = clf.get_repr(core_smis, return_atomic_reprs=False)
    raw_cls = rep["cls_repr"] if isinstance(rep, dict) else rep
    arr_u = sanitize(np.array(raw_cls, dtype=np.float32))
    for s, vec in zip(core_smis, arr_u):
        E_unimol_map[s] = vec
    # Save Uni-Mol core embeddings
    u_df = pd.DataFrame(arr_u, columns=[f"unimol_{j}" for j in range(arr_u.shape[1])])
    u_df.insert(0, "can_smiles", core_smis)
    u_df.to_parquet(OUT / "unimol_core_tdc.parquet", index=False)
    del clf
    torch.cuda.empty_cache()
    foundation_status["unimolv1_core"] = {"ok": True, "n": len(core_smis), "dim": int(arr_u.shape[1]), "sec": round(time.time() - t0, 1)}
    print(f"  Uni-Mol v1 extracted: shape={arr_u.shape} in {time.time()-t0:.1f}s", flush=True)
except Exception as e:
    print(f"  WARN Uni-Mol v1 skipped: {e}", flush=True)
    foundation_status["unimolv1_core"] = {"ok": False, "err": str(e)[:200]}

# --- Save unsupervised SVD compact foundation embeddings for local GBDT stacking ---
print("\n[Part 1D] Fitting unsupervised SVD-96 compact foundation embeddings for local GBDTs...", flush=True)
svd_cols = {"can_smiles": all_smis}
for prefix, arr, n_comp in [("cm", E_cm_all, 128), ("mf", E_mf_all, 96), ("cb", E_cb_all, 64)]:
    if arr is None:
        continue
    mu = arr.mean(axis=0, keepdims=True)
    svd = TruncatedSVD(n_components=min(n_comp, arr.shape[1] - 1), random_state=42)
    Z = svd.fit_transform(arr - mu).astype(np.float32)
    for j in range(Z.shape[1]):
        svd_cols[f"fm_{prefix}_svd{j}"] = Z[:, j]
    print(f"  SVD {prefix}: shape={Z.shape}, explained_var={svd.explained_variance_ratio_.sum():.3f}", flush=True)
pd.DataFrame(svd_cols).to_parquet(OUT / "foundation_svd.parquet", index=False)

# Build combined full foundation matrix in RAM for Part 3 ResMLP
fm_blocks = [b for b in (E_cm_all, E_mf_all, E_cb_all) if b is not None]
E_FM_ALL = np.hstack(fm_blocks).astype(np.float32)
print(f"Combined full foundation matrix: shape={E_FM_ALL.shape}", flush=True)


# ==============================================================================
# BENCHMARK REGISTRY (ALL 17 SUITES)
# ==============================================================================
BENCHMARKS = [
    # 10 Official TDC ADMET Benchmark Group Scaffold Splits
    {"tag": "tdc__CYP2C9_Veith", "dir": "tdc", "base": "CYP2C9_Veith", "targets": ["Y"], "task": "classification", "metric": "AUPRC", "epochs": 18, "bs": 128},
    {"tag": "tdc__CYP2D6_Veith", "dir": "tdc", "base": "CYP2D6_Veith", "targets": ["Y"], "task": "classification", "metric": "AUPRC", "epochs": 18, "bs": 128},
    {"tag": "tdc__CYP3A4_Veith", "dir": "tdc", "base": "CYP3A4_Veith", "targets": ["Y"], "task": "classification", "metric": "AUPRC", "epochs": 18, "bs": 128},
    {"tag": "tdc__CYP2C9_Substrate_CarbonMangels", "dir": "tdc", "base": "CYP2C9_Substrate_CarbonMangels", "targets": ["Y"], "task": "classification", "metric": "AUPRC", "epochs": 30, "bs": 48, "use_unimol": True},
    {"tag": "tdc__CYP2D6_Substrate_CarbonMangels", "dir": "tdc", "base": "CYP2D6_Substrate_CarbonMangels", "targets": ["Y"], "task": "classification", "metric": "AUPRC", "epochs": 30, "bs": 48, "use_unimol": True},
    {"tag": "tdc__CYP3A4_Substrate_CarbonMangels", "dir": "tdc", "base": "CYP3A4_Substrate_CarbonMangels", "targets": ["Y"], "task": "classification", "metric": "AUROC", "epochs": 30, "bs": 48, "use_unimol": True},
    {"tag": "tdc__hERG", "dir": "tdc", "base": "hERG", "targets": ["Y"], "task": "classification", "metric": "AUROC", "epochs": 30, "bs": 48, "use_unimol": True},
    {"tag": "tdc__DILI", "dir": "tdc", "base": "DILI", "targets": ["Y"], "task": "classification", "metric": "AUROC", "epochs": 30, "bs": 48, "use_unimol": True},
    {"tag": "tdc__Clearance_Hepatocyte_AZ", "dir": "tdc", "base": "Clearance_Hepatocyte_AZ", "targets": ["Y"], "task": "regression", "metric": "Spearman", "log_cols": ["Y"], "epochs": 30, "bs": 48, "use_unimol": True},
    {"tag": "tdc__Clearance_Microsome_AZ", "dir": "tdc", "base": "Clearance_Microsome_AZ", "targets": ["Y"], "task": "regression", "metric": "Spearman", "log_cols": ["Y"], "epochs": 30, "bs": 48, "use_unimol": True},
    # 3 Additional Strict TDC Scaffold Splits (Completing CYP1A2, CYP2C19 + Large hERG_Karim)
    {"tag": "tdc__CYP1A2_Veith", "dir": "tdc", "base": "CYP1A2_Veith", "targets": ["Y"], "task": "classification", "metric": "AUPRC", "epochs": 16, "bs": 128},
    {"tag": "tdc__CYP2C19_Veith", "dir": "tdc", "base": "CYP2C19_Veith", "targets": ["Y"], "task": "classification", "metric": "AUPRC", "epochs": 16, "bs": 128},
    {"tag": "tdc__hERG_Karim", "dir": "tdc", "base": "hERG_Karim", "targets": ["Y"], "task": "classification", "metric": "AUROC", "epochs": 16, "bs": 128},
    # 4 Official OpenADMET Blind Challenges (Unblinded Real Prospective Test Splits)
    {
        "tag": "openadmet__cyp_inhibition", "dir": "openadmet", "base": "cyp_inhibition",
        "targets": [
            "CYP1A2_pIC50_direct_inhibition", "CYP2C9_pIC50_direct_inhibition",
            "CYP2D6_pIC50_direct_inhibition", "CYP3A4_pIC50_direct_inhibition",
        ],
        "std_cols": [
            "CYP1A2_pIC50_direct_inhibition_std", "CYP2C9_pIC50_direct_inhibition_std",
            "CYP2D6_pIC50_direct_inhibition_std", "CYP3A4_pIC50_direct_inhibition_std",
        ],
        "task": "regression", "metric": "MAE", "epochs": 26, "bs": 96,
    },
    {
        "tag": "openadmet__cyp_tdi", "dir": "openadmet", "base": "cyp_tdi",
        "targets": ["CYP2D6_is_TDI", "CYP3A4_is_TDI"],
        "task": "classification", "metric": "MCC", "epochs": 24, "bs": 96,
    },
    {
        "tag": "openadmet__pxr_induction", "dir": "openadmet", "base": "pxr_induction",
        "targets": ["pEC50"],
        "std_cols": ["pEC50_std.error (-log10(molarity))"],
        "task": "regression", "metric": "MAE", "epochs": 26, "bs": 96,
    },
    {
        "tag": "openadmet__expansionrx", "dir": "openadmet", "base": "expansionrx",
        "targets": [
            "LogD", "KSOL", "HLM CLint", "MLM CLint",
            "Caco-2 Permeability Papp A>B", "Caco-2 Permeability Efflux",
            "MPPB", "MBPB", "MGMB",
        ],
        "log10_cols": [
            "KSOL", "HLM CLint", "MLM CLint",
            "Caco-2 Permeability Papp A>B", "Caco-2 Permeability Efflux",
            "MPPB", "MBPB", "MGMB",
        ],
        "task": "regression", "metric": "MAE", "epochs": 24, "bs": 96,
    },
]


# ==============================================================================
# MODELS
# ==============================================================================
class CheMeleonFineTuneNet(nn.Module):
    def __init__(self, mp_hp: dict, mp_sd: dict, n_tasks: int, extra_dim: int = 0, dropout: float = 0.2):
        super().__init__()
        self.mp = cp_nn.BondMessagePassing(**mp_hp)
        self.mp.load_state_dict(mp_sd)
        self.agg = cp_nn.MeanAggregation()
        mp_dim = int(mp_hp.get("d_h", 2048))
        self.extra_dim = extra_dim
        if extra_dim > 0:
            self.phys_enc = nn.Sequential(
                nn.Linear(extra_dim, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            in_dim = mp_dim + 128
        else:
            self.phys_enc = None
            in_dim = mp_dim
        self.head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, 512),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.SiLU(),
            nn.Linear(128, n_tasks),
        )

    def forward(self, bmg, x_extra=None):
        h = self.agg(self.mp(bmg), bmg.batch)
        if self.phys_enc is not None and x_extra is not None:
            h = torch.cat([h, self.phys_enc(x_extra)], dim=-1)
        return self.head(h)


class ResidualFMMLP(nn.Module):
    def __init__(self, in_dim: int, n_tasks: int, hidden: int = 512, dropout: float = 0.30):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.block1 = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.block2 = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.SiLU(),
        )
        self.head = nn.Linear(hidden // 2, n_tasks)

    def forward(self, x):
        h = self.in_proj(x)
        h = F.silu(h + self.block1(h))
        return self.head(self.block2(h))


def transform_targets(df: pd.DataFrame, cfg: dict) -> np.ndarray:
    Y = np.full((len(df), len(cfg["targets"])), np.nan, dtype=np.float32)
    log_cols = set(cfg.get("log_cols", []))
    log10_cols = set(cfg.get("log10_cols", []))
    for j, col in enumerate(cfg["targets"]):
        vals = df[col].values.astype(np.float64)
        mask = np.isfinite(vals)
        if col in log_cols:
            vals[mask] = np.log1p(np.clip(vals[mask], 0.0, None))
        elif col in log10_cols:
            vals[mask] = np.log10(np.clip(vals[mask], 0.0, None) + 1.0)
        Y[:, j] = vals.astype(np.float32)
    return Y


def get_sample_weights(df: pd.DataFrame, cfg: dict) -> np.ndarray:
    W = np.ones((len(df), len(cfg["targets"])), dtype=np.float32)
    std_cols = cfg.get("std_cols", [])
    if std_cols:
        for j, sc in enumerate(std_cols):
            if sc in df.columns:
                sv = df[sc].values.astype(np.float64)
                ok = np.isfinite(sv) & (sv > 0)
                w = np.ones(len(df), dtype=np.float64)
                # Precision-weighted: sharp curves get weight ~1.0, very noisy curves downweighted to >= 0.25
                w[ok] = np.clip(1.0 / (1.0 + (sv[ok] / 0.35) ** 2), 0.25, 1.0)
                W[:, j] = w.astype(np.float32)
    return W


def masked_loss(logits, y, w, task: str):
    mask = torch.isfinite(y)
    if not mask.any():
        return logits.sum() * 0.0
    if task == "classification":
        y_clean = torch.where(mask, y, torch.zeros_like(y))
        loss = F.binary_cross_entropy_with_logits(logits, y_clean, reduction="none")
    else:
        y_clean = torch.where(mask, y, torch.zeros_like(y))
        loss = F.smooth_l1_loss(logits, y_clean, beta=0.5, reduction="none")
    w_m = torch.where(mask, w, torch.zeros_like(w))
    return (loss * w_m).sum() / w_m.sum().clamp(min=1.0)


def train_dmpnn_5fold(
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    Y_tr: np.ndarray,
    W_tr: np.ndarray,
    folds: np.ndarray,
    cfg: dict,
    use_phys: bool,
) -> Tuple[np.ndarray, np.ndarray, float]:
    n_tr, n_tasks = Y_tr.shape
    n_te = len(te_idx)
    oof = np.full((n_tr, n_tasks), np.nan, dtype=np.float32)
    test_preds = np.zeros((n_te, n_tasks), dtype=np.float32)
    task = cfg["task"]
    metric = cfg["metric"]
    epochs = cfg["epochs"]
    bs = cfg["bs"]

    tr_mgraphs = [mgraphs_all[i] for i in tr_idx]
    te_mgraphs = [mgraphs_all[i] for i in te_idx]

    for fold in range(5):
        va_mask = folds == fold
        tr_mask = ~va_mask
        tr_pos = np.where(tr_mask)[0]
        va_pos = np.where(va_mask)[0]

        # Standardize regression targets per fold (strictly fit on train_fold)
        y_mu = np.zeros(n_tasks, dtype=np.float32)
        y_sd = np.ones(n_tasks, dtype=np.float32)
        if task == "regression":
            for j in range(n_tasks):
                v = Y_tr[tr_pos, j]
                v = v[np.isfinite(v)]
                if len(v) > 2:
                    y_mu[j] = float(v.mean())
                    y_sd[j] = max(float(v.std()), 1e-4)
        Y_tr_s = (Y_tr - y_mu) / y_sd

        if use_phys:
            sc = RobustScaler()
            Xp_tr = np.clip(sc.fit_transform(X_PHYS_ALL[tr_idx[tr_pos]]), -6.0, 6.0).astype(np.float32)
            Xp_va = np.clip(sc.transform(X_PHYS_ALL[tr_idx[va_pos]]), -6.0, 6.0).astype(np.float32)
            Xp_te = np.clip(sc.transform(X_PHYS_ALL[te_idx]), -6.0, 6.0).astype(np.float32)
            extra_dim = Xp_tr.shape[1]
        else:
            Xp_tr = Xp_va = Xp_te = None
            extra_dim = 0

        torch.manual_seed(42 + fold)
        model = CheMeleonFineTuneNet(chemeleon_hp, chemeleon_sd, n_tasks, extra_dim=extra_dim, dropout=0.22).to(DEVICE)
        opt = torch.optim.AdamW(
            [
                {"params": model.mp.parameters(), "lr": 1.5e-4, "weight_decay": 1e-4},
                {"params": [p for n, p in model.named_parameters() if not n.startswith("mp.")], "lr": 1.0e-3, "weight_decay": 1e-4},
            ]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        best_score = -1e9
        best_va_pred = None
        best_state = None
        rng = np.random.default_rng(100 + fold)

        for ep in range(epochs):
            model.train()
            order = rng.permutation(len(tr_pos))
            for i in range(0, len(order), bs):
                b_loc = order[i : i + bs]
                b_orig = tr_pos[b_loc]
                bmg = BatchMolGraph([tr_mgraphs[k] for k in b_orig])
                bmg.to(device=DEVICE)
                yb = torch.tensor(Y_tr_s[b_orig], device=DEVICE)
                wb = torch.tensor(W_tr[b_orig], device=DEVICE)
                xb = torch.tensor(Xp_tr[b_loc], device=DEVICE) if use_phys else None
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16, enabled=torch.cuda.is_available()):
                    logits = model(bmg, xb)
                    loss = masked_loss(logits.float(), yb, wb, task)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            # Evaluate every 2 epochs (and final 4 epochs)
            if (ep + 1) % 2 == 0 or ep >= epochs - 4:
                model.eval()
                va_preds = []
                with torch.no_grad():
                    for i in range(0, len(va_pos), 256):
                        b_orig = va_pos[i : i + 256]
                        bmg = BatchMolGraph([tr_mgraphs[k] for k in b_orig])
                        bmg.to(device=DEVICE)
                        xb = torch.tensor(Xp_va[i : i + 256], device=DEVICE) if use_phys else None
                        out = model(bmg, xb).float()
                        p = torch.sigmoid(out) if task == "classification" else (out * torch.tensor(y_sd, device=DEVICE) + torch.tensor(y_mu, device=DEVICE))
                        va_preds.append(p.cpu().numpy())
                va_p = np.vstack(va_preds)
                sc_val = float(np.mean([score_metric(Y_tr[va_pos, j], va_p[:, j], task, metric) for j in range(n_tasks)]))
                if sc_val > best_score:
                    best_score = sc_val
                    best_va_pred = va_p
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        oof[va_pos] = best_va_pred
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
        model.eval()
        te_fold = []
        with torch.no_grad():
            for i in range(0, n_te, 256):
                bmg = BatchMolGraph(te_mgraphs[i : i + 256])
                bmg.to(device=DEVICE)
                xb = torch.tensor(Xp_te[i : i + 256], device=DEVICE) if use_phys else None
                out = model(bmg, xb).float()
                p = torch.sigmoid(out) if task == "classification" else (out * torch.tensor(y_sd, device=DEVICE) + torch.tensor(y_mu, device=DEVICE))
                te_fold.append(p.cpu().numpy())
        test_preds += np.vstack(te_fold) / 5.0
        del model, best_state
        torch.cuda.empty_cache()

    oof_score = float(np.mean([score_metric(Y_tr[:, j], oof[:, j], task, metric) for j in range(n_tasks)]))
    return oof, test_preds, oof_score


def train_fm_mlp_5fold(
    X_tr_raw: np.ndarray,
    X_te_raw: np.ndarray,
    Y_tr: np.ndarray,
    W_tr: np.ndarray,
    folds: np.ndarray,
    cfg: dict,
) -> Tuple[np.ndarray, np.ndarray, float]:
    n_tr, n_tasks = Y_tr.shape
    n_te = len(X_te_raw)
    oof = np.full((n_tr, n_tasks), np.nan, dtype=np.float32)
    test_preds = np.zeros((n_te, n_tasks), dtype=np.float32)
    task = cfg["task"]
    metric = cfg["metric"]
    epochs = 45 if n_tr < 2000 else 32
    bs = 64 if n_tr < 2000 else 256

    for fold in range(5):
        va_mask = folds == fold
        tr_pos = np.where(~va_mask)[0]
        va_pos = np.where(va_mask)[0]

        y_mu = np.zeros(n_tasks, dtype=np.float32)
        y_sd = np.ones(n_tasks, dtype=np.float32)
        if task == "regression":
            for j in range(n_tasks):
                v = Y_tr[tr_pos, j]
                v = v[np.isfinite(v)]
                if len(v) > 2:
                    y_mu[j] = float(v.mean())
                    y_sd[j] = max(float(v.std()), 1e-4)
        Y_tr_s = (Y_tr - y_mu) / y_sd

        # Fold-strict standardization
        mu_x = X_tr_raw[tr_pos].mean(axis=0, keepdims=True)
        sd_x = np.maximum(X_tr_raw[tr_pos].std(axis=0, keepdims=True), 1e-4)
        Xtr_t = torch.tensor(np.clip((X_tr_raw[tr_pos] - mu_x) / sd_x, -6.0, 6.0), device=DEVICE)
        Xva_t = torch.tensor(np.clip((X_tr_raw[va_pos] - mu_x) / sd_x, -6.0, 6.0), device=DEVICE)
        Xte_t = torch.tensor(np.clip((X_te_raw - mu_x) / sd_x, -6.0, 6.0), device=DEVICE)
        Ytr_t = torch.tensor(Y_tr_s[tr_pos], device=DEVICE)
        Wtr_t = torch.tensor(W_tr[tr_pos], device=DEVICE)

        torch.manual_seed(2024 + fold)
        model = ResidualFMMLP(X_tr_raw.shape[1], n_tasks, hidden=512, dropout=0.35 if n_tr < 2000 else 0.25).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        best_score = -1e9
        best_va = None
        best_te = None
        rng = np.random.default_rng(300 + fold)

        for ep in range(epochs):
            model.train()
            order = rng.permutation(len(tr_pos))
            for i in range(0, len(order), bs):
                idx = order[i : i + bs]
                opt.zero_grad(set_to_none=True)
                out = model(Xtr_t[idx])
                loss = masked_loss(out, Ytr_t[idx], Wtr_t[idx], task)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            if (ep + 1) % 3 == 0 or ep >= epochs - 5:
                model.eval()
                with torch.no_grad():
                    vo = model(Xva_t)
                    vp = (torch.sigmoid(vo) if task == "classification" else vo * torch.tensor(y_sd, device=DEVICE) + torch.tensor(y_mu, device=DEVICE)).cpu().numpy()
                sc = float(np.mean([score_metric(Y_tr[va_pos, j], vp[:, j], task, metric) for j in range(n_tasks)]))
                if sc > best_score:
                    best_score = sc
                    best_va = vp
                    with torch.no_grad():
                        to = model(Xte_t)
                        best_te = (torch.sigmoid(to) if task == "classification" else to * torch.tensor(y_sd, device=DEVICE) + torch.tensor(y_mu, device=DEVICE)).cpu().numpy()

        oof[va_pos] = best_va
        test_preds += best_te / 5.0
        del model, Xtr_t, Xva_t, Xte_t
        torch.cuda.empty_cache()

    oof_score = float(np.mean([score_metric(Y_tr[:, j], oof[:, j], task, metric) for j in range(n_tasks)]))
    return oof, test_preds, oof_score


# ==============================================================================
# PART 2 & 3: RUN ALL 17 BENCHMARK SUITES
# ==============================================================================
gpu_summary = {"foundation_status": foundation_status, "benchmarks": {}}

for cfg in BENCHMARKS:
    tag = cfg["tag"]
    t0 = time.time()
    tr_df = pd.read_parquet(WORK / cfg["dir"] / f"{cfg['base']}_train.parquet")
    te_df = pd.read_parquet(WORK / cfg["dir"] / f"{cfg['base']}_test.parquet")
    folds = np.load(WORK / "folds" / f"{tag}_folds.npy")

    tr_smis = tr_df["can_smiles"].tolist()
    te_smis = te_df["can_smiles"].tolist()
    tr_idx = np.array([smi_to_idx[s] for s in tr_smis], dtype=int)
    te_idx = np.array([smi_to_idx[s] for s in te_smis], dtype=int)

    Y_tr = transform_targets(tr_df, cfg)
    Y_te = transform_targets(te_df, cfg)
    W_tr = get_sample_weights(tr_df, cfg)

    # Build FM feature matrices (+ UniMol v1 3D on core TDC benchmarks!)
    X_fm_tr = E_FM_ALL[tr_idx]
    X_fm_te = E_FM_ALL[te_idx]
    if cfg.get("use_unimol") and E_unimol_map:
        u_dim = next(iter(E_unimol_map.values())).shape[0]
        U_tr = np.array([E_unimol_map.get(s, np.zeros(u_dim, dtype=np.float32)) for s in tr_smis], dtype=np.float32)
        U_te = np.array([E_unimol_map.get(s, np.zeros(u_dim, dtype=np.float32)) for s in te_smis], dtype=np.float32)
        X_fm_tr = np.hstack([X_fm_tr, U_tr])
        X_fm_te = np.hstack([X_fm_te, U_te])

    X_fmp_tr = np.hstack([X_fm_tr, X_PHYS_ALL[tr_idx]])
    X_fmp_te = np.hstack([X_fm_te, X_PHYS_ALL[te_idx]])

    rec = {"n_train": int(len(tr_df)), "n_test": int(len(te_df)), "targets": cfg["targets"], "models": {}}

    # 1. Pure Foundation ResMLP
    oof_fp, te_fp, sc_oof = train_fm_mlp_5fold(X_fm_tr, X_fm_te, Y_tr, W_tr, folds, cfg)
    sc_te = float(np.mean([score_metric(Y_te[:, j], te_fp[:, j], cfg["task"], cfg["metric"]) for j in range(Y_te.shape[1])]))
    np.save(OUT / "preds" / f"{tag}__fm_pure_mlp__oof.npy", oof_fp)
    np.save(OUT / "preds" / f"{tag}__fm_pure_mlp__test.npy", te_fp)
    rec["models"]["fm_pure_mlp"] = {"oof": round(sc_oof, 4), "test": round(sc_te, 4)}

    # 2. Foundation + Physics ResMLP
    oof_fmp, te_fmp, sc_oof2 = train_fm_mlp_5fold(X_fmp_tr, X_fmp_te, Y_tr, W_tr, folds, cfg)
    sc_te2 = float(np.mean([score_metric(Y_te[:, j], te_fmp[:, j], cfg["task"], cfg["metric"]) for j in range(Y_te.shape[1])]))
    np.save(OUT / "preds" / f"{tag}__fm_phys_mlp__oof.npy", oof_fmp)
    np.save(OUT / "preds" / f"{tag}__fm_phys_mlp__test.npy", te_fmp)
    rec["models"]["fm_phys_mlp"] = {"oof": round(sc_oof2, 4), "test": round(sc_te2, 4)}

    # 3. Pure CheMeleon D-MPNN Fine-Tuned
    if mgraphs_all is not None:
        oof_dp, te_dp, sc_oof3 = train_dmpnn_5fold(tr_idx, te_idx, Y_tr, W_tr, folds, cfg, use_phys=False)
        sc_te3 = float(np.mean([score_metric(Y_te[:, j], te_dp[:, j], cfg["task"], cfg["metric"]) for j in range(Y_te.shape[1])]))
        np.save(OUT / "preds" / f"{tag}__dmpnn_pure__oof.npy", oof_dp)
        np.save(OUT / "preds" / f"{tag}__dmpnn_pure__test.npy", te_dp)
        rec["models"]["dmpnn_pure"] = {"oof": round(sc_oof3, 4), "test": round(sc_te3, 4)}

        # 4. Physics-Augmented CheMeleon D-MPNN Fine-Tuned
        oof_dpp, te_dpp, sc_oof4 = train_dmpnn_5fold(tr_idx, te_idx, Y_tr, W_tr, folds, cfg, use_phys=True)
        sc_te4 = float(np.mean([score_metric(Y_te[:, j], te_dpp[:, j], cfg["task"], cfg["metric"]) for j in range(Y_te.shape[1])]))
        np.save(OUT / "preds" / f"{tag}__dmpnn_phys__oof.npy", oof_dpp)
        np.save(OUT / "preds" / f"{tag}__dmpnn_phys__test.npy", te_dpp)
        rec["models"]["dmpnn_phys"] = {"oof": round(sc_oof4, 4), "test": round(sc_te4, 4)}

    dt = time.time() - t0
    rec["elapsed_sec"] = round(dt, 1)
    gpu_summary["benchmarks"][tag] = rec
    print(
        f"[{tag:40s}] ({dt:5.1f}s) | FM_pure={sc_te:.4f} | FM+Phys={sc_te2:.4f} | "
        f"DMPNN_pure={rec['models'].get('dmpnn_pure',{}).get('test')} | "
        f"DMPNN+Phys={rec['models'].get('dmpnn_phys',{}).get('test')}",
        flush=True,
    )
    (OUT / "gpu_summary.json").write_text(json.dumps(gpu_summary, indent=2))
    gc.collect()
    torch.cuda.empty_cache()

# Pack results cleanly into tarball
out_tar = Path("/content/openadmet_gpu_results.tar.gz")
with tarfile.open(out_tar, "w:gz") as tar:
    tar.add(OUT, arcname="openadmet_gpu_out")
print(f"\n=== COMPLETE in {(time.time()-T_START)/60:.1f} min | packed -> {out_tar} ({out_tar.stat().st_size/1e6:.1f} MB) ===", flush=True)
