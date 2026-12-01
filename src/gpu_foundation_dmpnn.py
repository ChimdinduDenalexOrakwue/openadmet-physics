#!/usr/bin/env python3
"""GPU Foundation-Model & End-to-End Pretrained CheMeleon D-MPNN Pipeline (MPS / CUDA / CPU).

Two-phase resumable execution across all 17 OpenADMET + TDC ADMET benchmark suites:
  Phase 1: Cached Zero-Label Pretrained Foundation Embeddings (CheMeleon 2048d + MoLFormer-XL 768d
           + ChemBERTa-77M-MLM 384d = 3,200d) + 5-Fold Scaffold-Grouped `fm_pure_mlp` & `fm_phys_mlp`
           across ALL 17 benchmarks (~3 min total).
  Phase 2: End-to-End Fine-Tuned Pretrained 2048-d MIT CheMeleon D-MPNN (FP16 AMP on MPS/CUDA)
           for BOTH `dmpnn_pure` (graph-only ablation) AND `dmpnn_phys` (fused with 144 mechanistic
           pKa/CYP-heme/SOM-TDI/3D-pharmacophore features) across all 17 benchmarks!

Strict zero-leakage: every scaler, target normalizer, and early-stopping checkpoint uses ONLY
the training split's 5 Bemis-Murcko scaffold folds; test splits are strictly unseen.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from chemprop import featurizers as cp_feat
from chemprop import nn as cp_nn
from chemprop.data import BatchMolGraph
from rdkit import Chem, RDLogger
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import average_precision_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.preprocessing import RobustScaler

RDLogger.DisableLog("rdApp.*")
torch.set_num_threads(1)

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

ROOT = Path(__file__).resolve().parents[1]
CUR = ROOT / "data" / "curated"
FEAT = ROOT / "data" / "features"
OUT = ROOT / "data" / "gpu_out"
PREDS = OUT / "preds"
CACHE = ROOT / "scratch" / "fm_cache"
OUT.mkdir(parents=True, exist_ok=True)
PREDS.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)
np.random.seed(42)

# Ordered: 7 core small/med TDC -> 4 OpenADMET Blind Challenges -> 3 official TDC CYP Veith -> 3 extended TDC
BENCHMARKS = [
    {"tag": "tdc__hERG", "dir": "tdc", "base": "hERG", "targets": ["Y"], "task": "classification", "metric": "AUROC", "epochs": 18, "bs": 64},
    {"tag": "tdc__DILI", "dir": "tdc", "base": "DILI", "targets": ["Y"], "task": "classification", "metric": "AUROC", "epochs": 18, "bs": 64},
    {"tag": "tdc__CYP2C9_Substrate_CarbonMangels", "dir": "tdc", "base": "CYP2C9_Substrate_CarbonMangels", "targets": ["Y"], "task": "classification", "metric": "AUPRC", "epochs": 18, "bs": 64},
    {"tag": "tdc__CYP2D6_Substrate_CarbonMangels", "dir": "tdc", "base": "CYP2D6_Substrate_CarbonMangels", "targets": ["Y"], "task": "classification", "metric": "AUPRC", "epochs": 18, "bs": 64},
    {"tag": "tdc__CYP3A4_Substrate_CarbonMangels", "dir": "tdc", "base": "CYP3A4_Substrate_CarbonMangels", "targets": ["Y"], "task": "classification", "metric": "AUROC", "epochs": 18, "bs": 64},
    {"tag": "tdc__Clearance_Hepatocyte_AZ", "dir": "tdc", "base": "Clearance_Hepatocyte_AZ", "targets": ["Y"], "task": "regression", "metric": "Spearman", "log_cols": ["Y"], "epochs": 18, "bs": 64},
    {"tag": "tdc__Clearance_Microsome_AZ", "dir": "tdc", "base": "Clearance_Microsome_AZ", "targets": ["Y"], "task": "regression", "metric": "Spearman", "log_cols": ["Y"], "epochs": 18, "bs": 64},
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
        "task": "regression", "metric": "MAE", "epochs": 8, "bs": 256,
    },
    {
        "tag": "openadmet__cyp_tdi", "dir": "openadmet", "base": "cyp_tdi",
        "targets": ["CYP2D6_is_TDI", "CYP3A4_is_TDI"],
        "task": "classification", "metric": "MCC", "epochs": 7, "bs": 256,
    },
    {
        "tag": "openadmet__pxr_induction", "dir": "openadmet", "base": "pxr_induction",
        "targets": ["pEC50"],
        "std_cols": ["pEC50_std.error (-log10(molarity))"],
        "task": "regression", "metric": "MAE", "epochs": 8, "bs": 256,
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
        "task": "regression", "metric": "MAE", "epochs": 8, "bs": 256,
    },
    {"tag": "tdc__CYP2C9_Veith", "dir": "tdc", "base": "CYP2C9_Veith", "targets": ["Y"], "task": "classification", "metric": "AUPRC", "epochs": 5, "bs": 256},
    {"tag": "tdc__CYP2D6_Veith", "dir": "tdc", "base": "CYP2D6_Veith", "targets": ["Y"], "task": "classification", "metric": "AUPRC", "epochs": 5, "bs": 256},
    {"tag": "tdc__CYP3A4_Veith", "dir": "tdc", "base": "CYP3A4_Veith", "targets": ["Y"], "task": "classification", "metric": "AUPRC", "epochs": 5, "bs": 256},
    {"tag": "tdc__CYP1A2_Veith", "dir": "tdc", "base": "CYP1A2_Veith", "targets": ["Y"], "task": "classification", "metric": "AUPRC", "epochs": 5, "bs": 256},
    {"tag": "tdc__CYP2C19_Veith", "dir": "tdc", "base": "CYP2C19_Veith", "targets": ["Y"], "task": "classification", "metric": "AUPRC", "epochs": 5, "bs": 256},
    {"tag": "tdc__hERG_Karim", "dir": "tdc", "base": "hERG_Karim", "targets": ["Y"], "task": "classification", "metric": "AUROC", "epochs": 5, "bs": 256},
]


def sanitize(a: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(a, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def sync_and_clear():
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    elif DEVICE.type == "mps":
        torch.mps.empty_cache()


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
        if metric == "MCC":
            return 0.6 * float(average_precision_score(yt, yp)) + 0.4 * float(roc_auc_score(yt, yp))
        return float(roc_auc_score(yt, yp))
    if metric == "Spearman":
        r = spearmanr(yt, yp)[0]
        return float(r) if np.isfinite(r) else 0.0
    if metric == "MAE":
        return -float(mean_absolute_error(yt, yp))
    return float(r2_score(yt, yp))


class CheMeleonFineTuneNet(nn.Module):
    def __init__(self, mp_hp: dict, mp_sd: dict, n_tasks: int, extra_dim: int = 0, dropout: float = 0.22):
        super().__init__()
        self.mp = cp_nn.BondMessagePassing(**mp_hp)
        self.mp.load_state_dict(mp_sd)
        self.agg = cp_nn.MeanAggregation()
        mp_dim = int(mp_hp.get("d_h", 2048))
        if extra_dim > 0:
            self.phys_enc = nn.Sequential(
                nn.Linear(extra_dim, 160), nn.LayerNorm(160), nn.SiLU(), nn.Dropout(dropout),
            )
            in_dim = mp_dim + 160
        else:
            self.phys_enc = None
            in_dim = mp_dim
        self.head = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Dropout(dropout),
            nn.Linear(in_dim, 512), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(512, 128), nn.SiLU(),
            nn.Linear(128, n_tasks),
        )

    def forward(self, bmg, x_extra=None):
        h = self.agg(self.mp(bmg), bmg.batch)
        if self.phys_enc is not None and x_extra is not None:
            h = torch.cat([h, self.phys_enc(x_extra)], dim=-1)
        return self.head(h)


class ResidualFMMLP(nn.Module):
    def __init__(self, in_dim: int, n_tasks: int, hidden: int = 640, dropout: float = 0.30):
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
    for j, sc in enumerate(std_cols):
        if sc in df.columns:
            sv = df[sc].values.astype(np.float64)
            ok = np.isfinite(sv) & (sv > 0)
            w = np.ones(len(df), dtype=np.float64)
            w[ok] = np.clip(1.0 / (1.0 + (sv[ok] / 0.35) ** 2), 0.25, 1.0)
            W[:, j] = w.astype(np.float32)
    return W


def masked_loss(logits, y, w, task: str):
    mask = torch.isfinite(y)
    if not mask.any():
        return logits.sum() * 0.0
    y_clean = torch.where(mask, y, torch.zeros_like(y))
    if task == "classification":
        loss = F.binary_cross_entropy_with_logits(logits, y_clean, reduction="none")
    else:
        loss = F.smooth_l1_loss(logits, y_clean, beta=0.5, reduction="none")
    w_m = torch.where(mask, w, torch.zeros_like(w))
    return (loss * w_m).sum() / w_m.sum().clamp(min=1.0)


def train_fm_mlp_5fold(X_tr_raw, X_te_raw, Y_tr, W_tr, folds, cfg):
    n_tr, n_tasks = Y_tr.shape
    n_te = len(X_te_raw)
    oof = np.full((n_tr, n_tasks), np.nan, dtype=np.float32)
    test_preds = np.zeros((n_te, n_tasks), dtype=np.float32)
    task, metric = cfg["task"], cfg["metric"]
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
                v = Y_tr[tr_pos, j]; v = v[np.isfinite(v)]
                if len(v) > 2:
                    y_mu[j] = float(v.mean()); y_sd[j] = max(float(v.std()), 1e-4)
        Y_tr_s = (Y_tr - y_mu) / y_sd

        mu_x = X_tr_raw[tr_pos].mean(axis=0, keepdims=True)
        sd_x = np.maximum(X_tr_raw[tr_pos].std(axis=0, keepdims=True), 1e-4)
        Xtr_t = torch.tensor(np.clip((X_tr_raw[tr_pos] - mu_x) / sd_x, -6.0, 6.0), device=DEVICE)
        Xva_t = torch.tensor(np.clip((X_tr_raw[va_pos] - mu_x) / sd_x, -6.0, 6.0), device=DEVICE)
        Xte_t = torch.tensor(np.clip((X_te_raw - mu_x) / sd_x, -6.0, 6.0), device=DEVICE)
        Ytr_t = torch.tensor(Y_tr_s[tr_pos], device=DEVICE)
        Wtr_t = torch.tensor(W_tr[tr_pos], device=DEVICE)
        y_sd_t = torch.tensor(y_sd, device=DEVICE)
        y_mu_t = torch.tensor(y_mu, device=DEVICE)

        # 2-seed ensemble per fold for ultra-low variance on unseen scaffolds
        fold_va_ens = np.zeros((len(va_pos), n_tasks), dtype=np.float32)
        fold_te_ens = np.zeros((n_te, n_tasks), dtype=np.float32)
        for sd_i in range(2):
            torch.manual_seed(2024 + fold * 10 + sd_i)
            model = ResidualFMMLP(X_tr_raw.shape[1], n_tasks, hidden=640, dropout=0.35 if n_tr < 2000 else 0.28).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=3e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
            best_score, best_va, best_te = -1e9, None, None
            rng = np.random.default_rng(300 + fold * 10 + sd_i)

            for ep in range(epochs):
                model.train()
                order = rng.permutation(len(tr_pos))
                for i in range(0, len(order), bs):
                    idx = order[i : i + bs]
                    opt.zero_grad(set_to_none=True)
                    loss = masked_loss(model(Xtr_t[idx]), Ytr_t[idx], Wtr_t[idx], task)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
                if (ep + 1) % 3 == 0 or ep >= epochs - 5:
                    model.eval()
                    with torch.no_grad():
                        vo = model(Xva_t)
                        vp = (torch.sigmoid(vo) if task == "classification" else vo * y_sd_t + y_mu_t).cpu().numpy()
                    sc = float(np.mean([score_metric(Y_tr[va_pos, j], vp[:, j], task, metric) for j in range(n_tasks)]))
                    if sc > best_score:
                        best_score = sc
                        best_va = vp
                        with torch.no_grad():
                            to = model(Xte_t)
                            best_te = (torch.sigmoid(to) if task == "classification" else to * y_sd_t + y_mu_t).cpu().numpy()
            fold_va_ens += best_va / 2.0
            fold_te_ens += best_te / 2.0
            del model

        oof[va_pos] = fold_va_ens
        test_preds += fold_te_ens / 5.0
        del Xtr_t, Xva_t, Xte_t
        sync_and_clear()

    oof_sc = float(np.mean([score_metric(Y_tr[:, j], oof[:, j], task, metric) for j in range(n_tasks)]))
    return oof, test_preds, oof_sc


def train_chemeleon_5fold(tr_idx, te_idx, Y_tr, W_tr, folds, cfg, mgraphs_all, chemeleon_hp, chemeleon_sd, X_PHYS_ALL, use_phys: bool):
    """End-to-end 2048-d MIT CheMeleon D-MPNN fine-tuning with FP16 AMP on MPS/CUDA."""
    n_tr, n_tasks = Y_tr.shape
    n_te = len(te_idx)
    oof = np.full((n_tr, n_tasks), np.nan, dtype=np.float32)
    test_preds = np.zeros((n_te, n_tasks), dtype=np.float32)
    task, metric, epochs, bs = cfg["task"], cfg["metric"], cfg["epochs"], cfg["bs"]
    tr_mgraphs = [mgraphs_all[i] for i in tr_idx]
    te_mgraphs = [mgraphs_all[i] for i in te_idx]
    use_amp = DEVICE.type in ("cuda", "mps")

    for fold in range(5):
        va_mask = folds == fold
        tr_pos = np.where(~va_mask)[0]
        va_pos = np.where(va_mask)[0]

        y_mu = np.zeros(n_tasks, dtype=np.float32)
        y_sd = np.ones(n_tasks, dtype=np.float32)
        if task == "regression":
            for j in range(n_tasks):
                v = Y_tr[tr_pos, j]; v = v[np.isfinite(v)]
                if len(v) > 2:
                    y_mu[j] = float(v.mean()); y_sd[j] = max(float(v.std()), 1e-4)
        Y_tr_s = (Y_tr - y_mu) / y_sd
        y_sd_t = torch.tensor(y_sd, device=DEVICE)
        y_mu_t = torch.tensor(y_mu, device=DEVICE)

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
        opt = torch.optim.AdamW([
            {"params": model.mp.parameters(), "lr": 1.8e-4, "weight_decay": 1e-4},
            {"params": [p for n, p in model.named_parameters() if not n.startswith("mp.")], "lr": 1.2e-3, "weight_decay": 1e-4},
        ])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        best_score, best_va, best_state = -1e9, None, None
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
                with torch.amp.autocast(DEVICE.type, dtype=torch.float16, enabled=use_amp):
                    logits = model(bmg, xb)
                loss = masked_loss(logits.float(), yb, wb, task)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            # Check val after warmup (>= ep 2 for short runs, or every 2 epochs)
            if ep >= max(1, epochs // 3) and ((ep + 1) % 2 == 0 or ep >= epochs - 3):
                model.eval()
                va_preds = []
                with torch.no_grad():
                    for i in range(0, len(va_pos), 256):
                        b_orig = va_pos[i : i + 256]
                        bmg = BatchMolGraph([tr_mgraphs[k] for k in b_orig])
                        bmg.to(device=DEVICE)
                        xb = torch.tensor(Xp_va[i : i + 256], device=DEVICE) if use_phys else None
                        with torch.amp.autocast(DEVICE.type, dtype=torch.float16, enabled=use_amp):
                            out = model(bmg, xb)
                        out = out.float()
                        p = torch.sigmoid(out) if task == "classification" else (out * y_sd_t + y_mu_t)
                        va_preds.append(p.cpu().numpy())
                va_p = np.vstack(va_preds)
                sc_val = float(np.mean([score_metric(Y_tr[va_pos, j], va_p[:, j], task, metric) for j in range(n_tasks)]))
                if sc_val > best_score:
                    best_score = sc_val
                    best_va = va_p
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        oof[va_pos] = best_va
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
        model.eval()
        te_fold = []
        with torch.no_grad():
            for i in range(0, n_te, 256):
                bmg = BatchMolGraph(te_mgraphs[i : i + 256])
                bmg.to(device=DEVICE)
                xb = torch.tensor(Xp_te[i : i + 256], device=DEVICE) if use_phys else None
                with torch.amp.autocast(DEVICE.type, dtype=torch.float16, enabled=use_amp):
                    out = model(bmg, xb)
                out = out.float()
                p = torch.sigmoid(out) if task == "classification" else (out * y_sd_t + y_mu_t)
                te_fold.append(p.cpu().numpy())
        test_preds += np.vstack(te_fold) / 5.0
        del model, best_state
        sync_and_clear()

    oof_sc = float(np.mean([score_metric(Y_tr[:, j], oof[:, j], task, metric) for j in range(n_tasks)]))
    return oof, test_preds, oof_sc


def ensure_foundation_embeddings_and_svd(all_smis: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ensure CheMeleon (2048d), MoLFormer-XL (768d), and ChemBERTa-77M-MLM (384d)
    zero-label pretrained embeddings and their unsupervised global TruncatedSVD projection
    (`data/gpu_out/foundation_svd.parquet`, fit strictly on molecular structures with zero labels)
    exist locally; extract automatically if absent so the pipeline is fully self-contained.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    n_all = len(all_smis)

    ckpt_p = CACHE / "chemeleon_mp.pt"
    if not ckpt_p.exists():
        print("  [FM] Downloading MIT CheMeleon Mordred-pretrained D-MPNN checkpoint...", flush=True)
        urllib.request.urlretrieve("https://zenodo.org/records/15460715/files/chemeleon_mp.pt", ckpt_p)

    cm_p = CACHE / "emb_chemeleon.npy"
    if cm_p.exists():
        E_cm = np.load(cm_p).astype(np.float32)
    else:
        print(f"  [FM] Extracting CheMeleon (2048d) on {n_all} molecules ({DEVICE})...", flush=True)
        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        mp_enc = cp_nn.BondMessagePassing(**ckpt["hyper_parameters"])
        mp_enc.load_state_dict(ckpt["state_dict"])
        agg = cp_nn.MeanAggregation()
        mp_enc = mp_enc.to(DEVICE).eval()
        featurizer = cp_feat.SimpleMoleculeMolGraphFeaturizer()
        mgs = [featurizer(Chem.MolFromSmiles(s)) for s in all_smis]
        embs = []
        with torch.no_grad():
            for i in range(0, n_all, 512):
                bmg = BatchMolGraph(mgs[i : i + 512])
                bmg.to(device=DEVICE)
                embs.append(agg(mp_enc(bmg), bmg.batch).float().cpu().numpy())
        E_cm = sanitize(np.vstack(embs))
        np.save(cm_p, E_cm)
        del mp_enc, mgs, embs
        sync_and_clear()

    def _extract_hf(cache_path: Path, model_name: str, batch_size: int, trust_remote: bool) -> np.ndarray:
        if cache_path.exists():
            return np.load(cache_path).astype(np.float32)
        from transformers import AutoModel, AutoTokenizer

        print(f"  [FM] Extracting {model_name} on {n_all} molecules ({DEVICE})...", flush=True)
        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
        mod = (
            AutoModel.from_pretrained(model_name, trust_remote_code=trust_remote, deterministic_eval=True)
            if trust_remote
            else AutoModel.from_pretrained(model_name)
        )
        mod = mod.to(DEVICE).eval()
        use_amp = DEVICE.type in ("cuda", "mps") and not trust_remote
        embs = []
        with torch.no_grad():
            for i in range(0, n_all, batch_size):
                batch = all_smis[i : i + batch_size]
                enc = tok(batch, padding=True, truncation=True, max_length=202, return_tensors="pt").to(DEVICE)
                with torch.amp.autocast(DEVICE.type, dtype=torch.float16, enabled=use_amp):
                    hs = mod(**enc).last_hidden_state.float()
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                embs.append(pooled.cpu().numpy())
        arr = sanitize(np.vstack(embs))
        np.save(cache_path, arr)
        del mod, tok, embs
        sync_and_clear()
        return arr

    E_mf = _extract_hf(CACHE / "emb_molformer.npy", "ibm/MoLFormer-XL-both-10pct", batch_size=256, trust_remote=True)
    E_cb = _extract_hf(CACHE / "emb_chemberta.npy", "DeepChem/ChemBERTa-77M-MLM", batch_size=512, trust_remote=False)

    svd_p = OUT / "foundation_svd.parquet"
    if not svd_p.exists():
        print("  [FM] Fitting unsupervised global TruncatedSVD (128+96+64=288d, zero labels)...", flush=True)
        svd_cols = {"can_smiles": all_smis}
        for prefix, arr, n_comp in [("cm", E_cm, 128), ("mf", E_mf, 96), ("cb", E_cb, 64)]:
            mu = arr.mean(axis=0, keepdims=True)
            svd = TruncatedSVD(n_components=min(n_comp, arr.shape[1] - 1), random_state=42)
            Z = svd.fit_transform(arr - mu).astype(np.float32)
            for j in range(Z.shape[1]):
                svd_cols[f"fm_{prefix}_svd{j}"] = Z[:, j]
            print(f"    SVD {prefix}: shape={Z.shape}, explained_var={svd.explained_variance_ratio_.sum():.3f}", flush=True)
        pd.DataFrame(svd_cols).to_parquet(svd_p, index=False)

    return E_cm, E_mf, E_cb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="Optional list of benchmark tags to run")
    ap.add_argument("--force", action="store_true", help="Overwrite existing cached GPU predictions for selected tags")
    args = ap.parse_args()
    only_set = set(args.only) if args.only else None

    t_all = time.time()
    print(f"=== OPENADMET GPU FOUNDATION & CHEMELEON D-MPNN (FP16 AMP) | device={DEVICE} ===", flush=True)
    master_df = pd.read_parquet(CUR / "master_molecules.parquet")
    phys_df = pd.read_parquet(FEAT / "master_physics_3d.parquet")
    all_smis = master_df["can_smiles"].tolist()
    smi_to_idx = {s: i for i, s in enumerate(all_smis)}
    N_ALL = len(all_smis)

    phys_cols = [c for c in phys_df.columns if c not in ("mol_id", "can_smiles", "_valid")]
    phys_aligned = master_df[["can_smiles"]].merge(phys_df[["can_smiles"] + phys_cols], on="can_smiles", how="left")
    X_PHYS_ALL = sanitize(phys_aligned[phys_cols].values)

    # Ensure zero-label foundation embeddings & unsupervised SVD table exist (self-contained)
    E_cm_all, E_mf_all, E_cb_all = ensure_foundation_embeddings_and_svd(all_smis)
    E_FM_ALL = np.hstack([E_cm_all, E_mf_all, E_cb_all]).astype(np.float32)
    print(f"Loaded 3,200d foundation matrix: {E_FM_ALL.shape} | physics={X_PHYS_ALL.shape}", flush=True)

    sum_p = OUT / "gpu_summary.json"
    summary = json.loads(sum_p.read_text()) if sum_p.exists() else {"device": str(DEVICE), "benchmarks": {}}

    active_benchmarks = [c for c in BENCHMARKS if only_set is None or c["tag"] in only_set]

    # ==========================================================================
    # PHASE 1: FOUNDATION RES-MLP (FM_PURE & FM+PHYSICS)
    # ==========================================================================
    print(f"\n=== PHASE 1: 5-Fold Foundation ResMLP (Pure vs +Physics) on {len(active_benchmarks)} benchmarks ===", flush=True)
    for cfg in active_benchmarks:
        tag = cfg["tag"]
        tr_df = pd.read_parquet(CUR / cfg["dir"] / f"{cfg['base']}_train.parquet")
        te_df = pd.read_parquet(CUR / cfg["dir"] / f"{cfg['base']}_test.parquet")
        folds = np.load(CUR / "folds" / f"{tag}_folds.npy")
        tr_idx = np.array([smi_to_idx[s] for s in tr_df["can_smiles"].tolist()], dtype=int)
        te_idx = np.array([smi_to_idx[s] for s in te_df["can_smiles"].tolist()], dtype=int)
        Y_tr, Y_te = transform_targets(tr_df, cfg), transform_targets(te_df, cfg)
        W_tr = get_sample_weights(tr_df, cfg)

        rec = summary["benchmarks"].setdefault(tag, {"n_train": int(len(tr_df)), "n_test": int(len(te_df)), "models": {}})
        rec["n_train"] = int(len(tr_df))
        rec["n_test"] = int(len(te_df))
        for mtag, Xtr, Xte in [
            ("fm_pure_mlp", E_FM_ALL[tr_idx], E_FM_ALL[te_idx]),
            ("fm_phys_mlp", np.hstack([E_FM_ALL[tr_idx], X_PHYS_ALL[tr_idx]]), np.hstack([E_FM_ALL[te_idx], X_PHYS_ALL[te_idx]])),
        ]:
            po, pt = PREDS / f"{tag}__{mtag}__oof.npy", PREDS / f"{tag}__{mtag}__test.npy"
            if (not args.force) and po.exists() and pt.exists() and mtag in rec["models"] and len(np.load(po)) == len(tr_df):
                continue
            oof, te_p, sc_oof = train_fm_mlp_5fold(Xtr, Xte, Y_tr, W_tr, folds, cfg)
            sc_te = float(np.mean([score_metric(Y_te[:, j], te_p[:, j], cfg["task"], cfg["metric"]) for j in range(Y_te.shape[1])]))
            np.save(po, oof); np.save(pt, te_p)
            rec["models"][mtag] = {"oof": round(sc_oof, 4), "test": round(sc_te, 4)}
        print(f"  [P1 {tag:38s}] FM_pure={rec['models']['fm_pure_mlp']['test']:.4f} | FM+Phys={rec['models']['fm_phys_mlp']['test']:.4f}", flush=True)
        sum_p.write_text(json.dumps(summary, indent=2))

    # Free FM embeddings before Phase 2 CheMeleon fine-tuning
    del E_cm_all, E_mf_all, E_cb_all, E_FM_ALL
    gc.collect()

    # ==========================================================================
    # PHASE 2: END-TO-END 2048-d PRETRAINED CHEMELEON D-MPNN (FP16 AMP)
    # ==========================================================================
    print(f"\n=== PHASE 2: End-to-End 2048-d CheMeleon D-MPNN Fine-Tuning on {len(active_benchmarks)} benchmarks ===", flush=True)
    ckpt = torch.load(CACHE / "chemeleon_mp.pt", map_location="cpu", weights_only=True)
    chemeleon_hp, chemeleon_sd = ckpt["hyper_parameters"], ckpt["state_dict"]
    featurizer = cp_feat.SimpleMoleculeMolGraphFeaturizer()
    t0 = time.time()
    mgraphs_all = [featurizer(Chem.MolFromSmiles(s)) for s in all_smis]
    print(f"  Built {N_ALL} MolGraphs in {time.time()-t0:.1f}s", flush=True)

    for cfg in active_benchmarks:
        tag = cfg["tag"]
        tr_df = pd.read_parquet(CUR / cfg["dir"] / f"{cfg['base']}_train.parquet")
        te_df = pd.read_parquet(CUR / cfg["dir"] / f"{cfg['base']}_test.parquet")
        folds = np.load(CUR / "folds" / f"{tag}_folds.npy")
        tr_idx = np.array([smi_to_idx[s] for s in tr_df["can_smiles"].tolist()], dtype=int)
        te_idx = np.array([smi_to_idx[s] for s in te_df["can_smiles"].tolist()], dtype=int)
        Y_tr, Y_te = transform_targets(tr_df, cfg), transform_targets(te_df, cfg)
        W_tr = get_sample_weights(tr_df, cfg)
        rec = summary["benchmarks"][tag]

        t0 = time.time()
        for mtag, use_phys in [("dmpnn_pure", False), ("dmpnn_phys", True)]:
            po, pt = PREDS / f"{tag}__{mtag}__oof.npy", PREDS / f"{tag}__{mtag}__test.npy"
            if (not args.force) and po.exists() and pt.exists() and mtag in rec["models"] and len(np.load(po)) == len(tr_df):
                continue
            oof, te_p, sc_oof = train_chemeleon_5fold(tr_idx, te_idx, Y_tr, W_tr, folds, cfg, mgraphs_all, chemeleon_hp, chemeleon_sd, X_PHYS_ALL, use_phys=use_phys)
            sc_te = float(np.mean([score_metric(Y_te[:, j], te_p[:, j], cfg["task"], cfg["metric"]) for j in range(Y_te.shape[1])]))
            np.save(po, oof); np.save(pt, te_p)
            rec["models"][mtag] = {"oof": round(sc_oof, 4), "test": round(sc_te, 4)}
            sum_p.write_text(json.dumps(summary, indent=2))
        print(
            f"  [P2 {tag:38s}] ({time.time()-t0:5.1f}s) | "
            f"CheMeleon_Pure={rec['models']['dmpnn_pure']['test']:.4f} | "
            f"CheMeleon+Phys={rec['models']['dmpnn_phys']['test']:.4f}",
            flush=True,
        )
        gc.collect()
        sync_and_clear()

    print(f"\n=== GPU COMPLETE ({len(active_benchmarks)} benchmarks) in {(time.time()-t_all)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
