#!/usr/bin/env python3
"""Generate deterministic 5-fold Bemis-Murcko scaffold-grouped CV folds on every
benchmark's training set (strictly ignoring test sets) so GPU D-MPNNs, GPU Foundation
ResMLPs, and local Physics/xTB/Vina/MapLight GBDTs share identical leak-free OOF folds.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CUR = ROOT / "data" / "curated"
FOLD_DIR = CUR / "folds"
FOLD_DIR.mkdir(parents=True, exist_ok=True)


def assign_scaffold_folds(scaffolds: List[str], n_folds: int = 5, seed: int = 42) -> np.ndarray:
    """Greedy balanced Bemis-Murcko scaffold grouping (identical to DeepChem/Chemprop
    scaffold CV): assigns largest scaffolds first to the currently smallest fold so
    no scaffold is ever split across train and validation folds.
    """
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for idx, scaf in enumerate(scaffolds):
        key = scaf if (isinstance(scaf, str) and scaf.strip()) else f"__SINGLETON_{idx}"
        groups[key].append(idx)

    # Sort by descending group size; break ties deterministically with RNG
    group_list = list(groups.values())
    perm = rng.permutation(len(group_list))
    order = sorted(range(len(group_list)), key=lambda i: (-len(group_list[i]), int(perm[i])))

    fold_sizes = np.zeros(n_folds, dtype=int)
    folds = np.zeros(len(scaffolds), dtype=int)
    for gi in order:
        idxs = group_list[gi]
        target_fold = int(np.argmin(fold_sizes))
        folds[idxs] = target_fold
        fold_sizes[target_fold] += len(idxs)
    return folds


def main():
    summary = {}
    targets = sorted((CUR / "tdc").glob("*_train.parquet")) + sorted((CUR / "openadmet").glob("*_train.parquet"))
    for p in targets:
        df = pd.read_parquet(p)
        folds = assign_scaffold_folds(df["scaffold"].tolist(), n_folds=5, seed=42)
        tag = f"{p.parent.name}__{p.stem.replace('_train', '')}"
        out_p = FOLD_DIR / f"{tag}_folds.npy"
        np.save(out_p, folds)
        counts = [int((folds == k).sum()) for k in range(5)]
        # Verify zero scaffold leakage across folds
        scaf_per_fold = [set(s for s in df.loc[folds == k, "scaffold"] if isinstance(s, str) and s) for k in range(5)]
        overlap = sum(len(scaf_per_fold[i] & scaf_per_fold[j]) for i in range(5) for j in range(i + 1, 5))
        assert overlap == 0, f"Scaffold overlap detected in {tag}!"
        summary[tag] = {"n": int(len(df)), "fold_counts": counts, "cross_fold_scaffold_overlap": overlap}
        print(f"[FOLDS] {tag:46s} | n={len(df):5d} | counts={counts} | overlap={overlap}")
    (FOLD_DIR / "fold_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
