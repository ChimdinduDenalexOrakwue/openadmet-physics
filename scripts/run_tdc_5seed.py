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
    split n=132 untouched) and emitting `herg_clean_trva_fitted_row_ids.json`.

Unrounded per-seed metrics are used to compute exact population standard deviations
(`ddof=0`) BEFORE rounding to 4 decimals alongside PyTDC's verbatim 3-decimal
`admet_group.evaluate_many()` summary.

Usage:
  # Official 10-task 5-seed evaluation:
  python scripts/run_tdc_5seed.py --mode official --phase gpu
  python scripts/run_tdc_5seed.py --mode official --phase local
  python scripts/run_tdc_5seed.py --mode official --phase stack

  # Controlled hERG train+valid zero-overlap ablation (+ provenance JSON):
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
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

DEFAULT_ROOT = Path(__file__).resolve().parents[1]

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


def _import_pkg_modules(root: Path):
    for p in (root / "src", root):
        sp = str(p)
        if p.exists() and sp not in sys.path:
            sys.path.insert(0, sp)
    try:
        from openadmet_physics import (
            curate_datasets,
            featurizers,
            gpu_foundation_dmpnn,
            metrics_and_stats,
            train_local_gbdt_and_stack,
        )
        return curate_datasets, featurizers, gpu_foundation_dmpnn, metrics_and_stats, train_local_gbdt_and_stack
    except ImportError:
        from src import (
            curate_datasets,
            featurizers,
            gpu_foundation_dmpnn,
            metrics_and_stats,
            train_local_gbdt_and_stack,
        )
        return curate_datasets, featurizers, gpu_foundation_dmpnn, metrics_and_stats, train_local_gbdt_and_stack


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _filter_df_against_test(df_part, te_can_s: set, te_conn_s: set, te_ik14_s: set, curate_datasets):
    import numpy as np

    canonicalize_smiles = curate_datasets.canonicalize_smiles
    canonical_connectivity = curate_datasets.canonical_connectivity
    inchi_key14 = curate_datasets.inchi_key14

    fitted_pos, fitted_dids, fitted_smis, fitted_hashes, fitted_y = [], [], [], [], []
    excised = []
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
        if m_can or m_conn or m_ik:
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
            fitted_pos.append(int(pos))
            fitted_dids.append(did)
            fitted_smis.append(cs)
            fitted_hashes.append(_sha256_str(cs))
            fitted_y.append(float(row["Y"]))

    # Assert exact 0/0/0 post-clean overlap against locked test split
    for cs in fitted_smis:
        cn = canonical_connectivity(cs) if cs else None
        ik_s = inchi_key14(cs) if cs else None
        ik_c = inchi_key14(cn) if cn else None
        assert not ((cs in te_can_s) or (cn in te_conn_s) or (ik_s in te_ik14_s) or (ik_c in te_ik14_s))

    return (
        fitted_smis,
        np.array(fitted_y, dtype=np.float64),
        {
            "n_raw": int(len(df_part)),
            "n_fitted": int(len(fitted_pos)),
            "n_excised": int(len(excised)),
            "fitted_row_positions": fitted_pos,
            "fitted_drug_ids": fitted_dids,
            "fitted_can_smiles_sha256": fitted_hashes,
            "manifest_sha256": _sha256_str("\n".join(fitted_hashes)),
            "excised_records": excised,
        },
    )


def _build_split_data(group, cfg: dict, seed: int, mode: str, curate_datasets):
    import numpy as np

    canonicalize_smiles = curate_datasets.canonicalize_smiles
    canonical_connectivity = curate_datasets.canonical_connectivity
    inchi_key14 = curate_datasets.inchi_key14

    name = cfg["tdc_name"]
    bench = group.get(name)
    te_df = bench["test"]
    te_can = [canonicalize_smiles(s)[0] for s in te_df["Drug"].tolist()]
    tr_raw, va_raw = group.get_train_valid_split(benchmark=name, split_type="default", seed=seed)

    if mode == "clean_trva":
        te_can_s, te_conn_s, te_ik14_s = set(), set(), set()
        for s in te_can:
            te_can_s.add(s)
            c = canonical_connectivity(s) if s else None
            if c:
                te_conn_s.add(c)
            for k in (inchi_key14(s), inchi_key14(c) if c else None):
                if k:
                    te_ik14_s.add(k)
        tr_can, tr_y, tr_prov = _filter_df_against_test(tr_raw, te_can_s, te_conn_s, te_ik14_s, curate_datasets)
        va_can, va_y, va_prov = _filter_df_against_test(va_raw, te_can_s, te_conn_s, te_ik14_s, curate_datasets)
        n_exc_tr, n_exc_va = tr_prov["n_excised"], va_prov["n_excised"]
    else:
        tr_can = [canonicalize_smiles(s)[0] for s in tr_raw["Drug"].tolist()]
        va_can = [canonicalize_smiles(s)[0] for s in va_raw["Drug"].tolist()]
        tr_y = tr_raw["Y"].values.astype(np.float64)
        va_y = va_raw["Y"].values.astype(np.float64)
        n_exc_tr = n_exc_va = 0
        tr_prov = va_prov = None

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
        n_exc_tr,
        n_exc_va,
        tr_prov,
        va_prov,
    )


def _select_suites(mode: str, suite_filter: Optional[set]) -> List[dict]:
    if mode == "clean_trva":
        suites = [c for c in TDC_SUITES if c["tdc_name"] == "hERG"]
    else:
        suites = TDC_SUITES
    if suite_filter:
        suites = [c for c in suites if c["tdc_name"] in suite_filter]
    return suites


def run_gpu(root: Path, tdc_data: Path, out_dir: Path, mode: str, suite_filter: Optional[set] = None):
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

    curate_datasets, _, gfd, _, _ = _import_pkg_modules(root)
    canonicalize_smiles = curate_datasets.canonicalize_smiles
    RDLogger.DisableLog("rdApp.*")

    cur_dir = root / "data" / "curated"
    feat_dir = root / "data" / "features"
    fm_cache = root / "scratch" / "fm_cache"
    cache_dir = out_dir / ("cache_herg_trva" if mode == "clean_trva" else "cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"[TDC 5-SEED GPU | mode={mode}] device={gfd.DEVICE}", flush=True)
    group = admet_group(path=str(tdc_data))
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
    ckpt = torch.load(fm_cache / "chemeleon_mp.pt", map_location="cpu", weights_only=True)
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

    for cfg in _select_suites(mode, suite_filter):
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
            if out_p.exists():
                continue
            if mg_cache is None:
                mg_cache = {s: featurizer(Chem.MolFromSmiles(s)) for s in all_suite_smis}
            _, tr_can, tr_y, va_can, va_y, te_can, _, n_exc_tr, n_exc_va, _, _ = _build_split_data(
                group, cfg, seed, mode, curate_datasets
            )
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
            )
        print(f"[GPU DONE] {name:34s} ({mode:10s}) in {time.time() - t0:.1f}s", flush=True)
        del mg_cache
        gc.collect()
        gfd.sync_and_clear()


def run_local(root: Path, tdc_data: Path, out_dir: Path, mode: str, suite_filter: Optional[set] = None):
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["OPENBLAS_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"

    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    import xgboost as xgb
    from catboost import CatBoostClassifier, CatBoostRegressor
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import RobustScaler
    from sklearn.svm import SVC, SVR
    from tdc.benchmark_group import admet_group

    curate_datasets, featurizers, _, _, tls = _import_pkg_modules(root)
    canonicalize_smiles = curate_datasets.canonicalize_smiles
    smiles_to_maplight_fp = featurizers.smiles_to_maplight_fp
    smiles_to_rdkit2d_mqn = featurizers.smiles_to_rdkit2d_mqn

    feat_dir = root / "data" / "features"
    gpu_out = root / "data" / "gpu_out"
    cache_dir = out_dir / ("cache_herg_trva" if mode == "clean_trva" else "cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    group = admet_group(path=str(tdc_data))

    tables = {}
    phys_df = pd.read_parquet(feat_dir / "master_physics_3d.parquet")
    tables["physics"] = (
        phys_df[[c for c in phys_df.columns if c not in ("mol_id", "_valid")]]
        .drop_duplicates("can_smiles")
        .set_index("can_smiles")
    )
    tables["xtb"] = pd.read_parquet(feat_dir / "xtb_qm_fukui.parquet").drop_duplicates("can_smiles").set_index("can_smiles")
    tables["fm_svd"] = pd.read_parquet(gpu_out / "foundation_svd.parquet").drop_duplicates("can_smiles").set_index("can_smiles")
    for dp in sorted(feat_dir.glob("vina_*.parquet")):
        tables[f"dock_{dp.stem.replace('vina_', '')}"] = (
            pd.read_parquet(dp).drop_duplicates("can_smiles").set_index("can_smiles")
        )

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

    for cfg in _select_suites(mode, suite_filter):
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
            if out_p.exists():
                continue
            if not fp_cache_ready:
                pos_map = {s: i for i, s in enumerate(all_smis)}
                map_fp_all = smiles_to_maplight_fp(all_smis, include_rdkit_fp=True)
                rdk_all, _ = smiles_to_rdkit2d_mqn(all_smis)
                rdk_all = np.nan_to_num(rdk_all, nan=0.0, posinf=0.0, neginf=0.0)
                fp_cache_ready = True

            _, tr_can, tr_y, va_can, va_y, te_can, te_y, n_exc_tr, n_exc_va, _, _ = _build_split_data(
                group, cfg, seed, mode, curate_datasets
            )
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
            for blk_name in ["physics", "xtb"] + [f"dock_{d}" for d in cfg.get("dock", [])]:
                if blk_name not in tables:
                    continue
                b1, c1 = tls.align_table(tables[blk_name], tr_can)
                b2, c2 = tls.align_table(tables[blk_name], va_can)
                b3, c3 = tls.align_table(tables[blk_name], te_can)
                if blk_name == "physics" or (c1 >= 0.85 and c2 >= 0.85 and c3 >= 0.85):
                    po_tr.append(b1); po_va.append(b2); po_te.append(b3)
                    ex_tr.append(b1); ex_va.append(b2); ex_te.append(b3)
                    dn_tr.append(b1); dn_va.append(b2); dn_te.append(b3)
            f1, _ = tls.align_table(tables["fm_svd"], tr_can)
            f2, _ = tls.align_table(tables["fm_svd"], va_can)
            f3, _ = tls.align_table(tables["fm_svd"], te_can)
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
                n_excised_train=np.array([n_exc_tr]),
                n_excised_valid=np.array([n_exc_va]),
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
    import numpy as np
    from tdc.benchmark_group import admet_group

    curate_datasets, _, _, metrics_mod, tls = _import_pkg_modules(root)
    PUBLISHED_TDC_BASELINES = metrics_mod.PUBLISHED_TDC_BASELINES
    compute_metric = metrics_mod.compute_metric

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / ("cache_herg_trva" if mode == "clean_trva" else "cache")
    group = admet_group(path=str(tdc_data))

    res_p = out_dir / "tdc_5seed_results.json"
    results = json.loads(res_p.read_text()) if res_p.exists() else {"official_unmodified": {}, "zero_leakage_trva_ablation": {}}
    bucket = "official_unmodified" if mode == "official" else "zero_leakage_trva_ablation"
    results.setdefault(bucket, {})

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
        for seed in [1, 2, 3, 4, 5]:
            loc = np.load(cache_dir / f"loc__{name}__{mode}__s{seed}.npz")
            gpu = np.load(cache_dir / f"gpu__{name}__{mode}__s{seed}.npz")
            va_y = loc["va_y"]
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

            preds_full.append({tdc_key: te_full})
            preds_ml.append({tdc_key: te_ml})
            preds_po.append({tdc_key: te_po})
            sc_s = float(compute_metric(y_te_raw, te_full, metric))
            raw_full.append(sc_s)
            seed_rec = {
                "seed": seed,
                "n_train": int(loc["n_train"][0]),
                "n_valid": int(len(va_y)),
                "test_score": round(sc_s, 4),
                "test_score_unrounded": round(sc_s, 6),
                "weights": weights,
            }
            if mode == "clean_trva":
                seed_rec["n_excised_train"] = int(loc["n_excised_train"][0])
                seed_rec["n_excised_valid"] = int(loc["n_excised_valid"][0])
                seed_rec["post_train_test_overlap"] = 0
                seed_rec["post_valid_test_overlap"] = 0
                _, _, _, _, _, _, _, _, _, tr_prov, va_prov = _build_split_data(group, cfg, seed, mode, curate_datasets)
                seeds_prov.append(
                    {
                        "seed": seed,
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
            y_test=y_te_raw,
            **{f"seed_{i + 1}_full": preds_full[i][tdc_key] for i in range(5)},
            **{f"seed_{i + 1}_maplight": preds_ml[i][tdc_key] for i in range(5)},
            **{f"seed_{i + 1}_physonly": preds_po[i][tdc_key] for i in range(5)},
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
            prov_out = out_dir / "herg_clean_trva_fitted_row_ids.json"
            prov_obj = {
                "benchmark": "hERG",
                "tdc_key": tdc_key,
                "mode": "clean_trva",
                "preds_archive_filename": npz_path.name,
                "preds_archive_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
                "per_seed_provenance": seeds_prov,
            }
            prov_out.write_text(json.dumps(prov_obj, indent=2) + "\n")
            print(f"Saved hERG clean_trva provenance -> {prov_out}", flush=True)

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
    args = ap.parse_args()

    root = args.root.resolve()
    tdc_data = (args.tdc_data or (root / "data" / "raw" / "tdc")).resolve()
    out_dir = (args.out_dir or (root / "scratch" / "tdc_5seed")).resolve()
    sf = set(args.suites) if args.suites else None

    if args.phase == "gpu":
        run_gpu(root, tdc_data, out_dir, args.mode, sf)
    elif args.phase == "local":
        run_local(root, tdc_data, out_dir, args.mode, sf)
    else:
        run_stack(root, tdc_data, out_dir, args.mode, sf)


if __name__ == "__main__":
    main()
