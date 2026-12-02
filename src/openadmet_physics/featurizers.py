#!/usr/bin/env python3
"""MapLight-grade molecular featurizers (zero experimental leakage):
  - ECFP4 (Morgan radius 2, 2048 bit + count)
  - ECFP6 (Morgan radius 3, 2048 bit)
  - FCFP4 (Feature-Morgan pharmacophore radius 2, 1024 bit)
  - Avalon fingerprint (1024 bit)
  - RDKit Topological fingerprint (2048 bit)
  - MACCS 167 structural keys
  - ErG (Extended Reduced Graphs, 315 continuous pharmacophore descriptors)
  - RDKit 2D full descriptor suite (~210 descriptors) + 42 MQN quantum numbers
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Avalon import pyAvalonTools
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors, rdReducedGraphs

RDLogger.DisableLog("rdApp.*")

_MORGAN_R2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_MORGAN_R3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
_FMORGAN_R2 = rdFingerprintGenerator.GetMorganGenerator(
    radius=2, fpSize=1024, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
)
_RDK_FP = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=7, fpSize=2048)

# Stable RDKit 2D descriptor list (exclude slow/Ipc overflow descriptor)
_RDKIT2D_FUNCS = [(name, fn) for name, fn in Descriptors._descList if name != "Ipc"]


def smiles_to_morgan_fp(smiles_list: List[str], radius: int = 2, fp_size: int = 2048, count: bool = False) -> np.ndarray:
    gen = _MORGAN_R2 if (radius == 2 and fp_size == 2048) else (
        _MORGAN_R3 if (radius == 3 and fp_size == 2048) else rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_size)
    )
    dtype = np.float32 if count else np.uint8
    out = np.zeros((len(smiles_list), fp_size), dtype=dtype)
    for i, s in enumerate(smiles_list):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            continue
        if count:
            arr = gen.GetCountFingerprintAsNumPy(m)
            out[i] = np.log1p(arr.astype(np.float32))
        else:
            out[i] = gen.GetFingerprintAsNumPy(m)
    return out


def smiles_to_maplight_fp(smiles_list: List[str], include_rdkit_fp: bool = True) -> np.ndarray:
    """Compute MapLight-style multi-resolution representation:
    Morgan r=2 count (2048) + Morgan r=3 bit (1024 folded) + FCFP4 (1024) + Avalon (1024)
    + MACCS (167) + ErG (315) [+ RDKit topological 1024].
    """
    n = len(smiles_list)
    m2_gen = _MORGAN_R2
    m3_gen = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024)
    rdk_gen = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=6, fpSize=1024)

    dim = 2048 + 1024 + 1024 + 1024 + 167 + 315 + (1024 if include_rdkit_fp else 0)
    X = np.zeros((n, dim), dtype=np.float32)

    for i, s in enumerate(smiles_list):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            continue
        pos = 0
        # 1. Morgan r=2 log1p count (2048)
        X[i, pos:pos + 2048] = np.log1p(m2_gen.GetCountFingerprintAsNumPy(m).astype(np.float32))
        pos += 2048
        # 2. Morgan r=3 bit (1024)
        X[i, pos:pos + 1024] = m3_gen.GetFingerprintAsNumPy(m)
        pos += 1024
        # 3. FCFP4 pharmacophore (1024)
        X[i, pos:pos + 1024] = _FMORGAN_R2.GetFingerprintAsNumPy(m)
        pos += 1024
        # 4. Avalon (1024)
        try:
            av = pyAvalonTools.GetAvalonFP(m, nBits=1024)
            X[i, pos:pos + 1024] = np.frombuffer(av.ToBitString().encode("ascii"), dtype=np.uint8) - 48
        except Exception:
            pass
        pos += 1024
        # 5. MACCS keys (167)
        try:
            mk = MACCSkeys.GenMACCSKeys(m)
            X[i, pos:pos + 167] = np.frombuffer(mk.ToBitString().encode("ascii"), dtype=np.uint8) - 48
        except Exception:
            pass
        pos += 167
        # 6. ErG pharmacophore reduced graph (315)
        try:
            erg = rdReducedGraphs.GetErGFingerprint(m)
            X[i, pos:pos + 315] = np.nan_to_num(erg.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        except Exception:
            pass
        pos += 315
        # 7. RDKit topological path FP (1024)
        if include_rdkit_fp:
            X[i, pos:pos + 1024] = rdk_gen.GetFingerprintAsNumPy(m)
    return X


def smiles_to_rdkit2d_mqn(smiles_list: List[str]) -> Tuple[np.ndarray, List[str]]:
    """Compute ~210 RDKit 2D physicochemical descriptors + 42 MQN descriptors."""
    names = [f"rdk_{n}" for n, _ in _RDKIT2D_FUNCS] + [f"mqn_{i}" for i in range(42)]
    X = np.full((len(smiles_list), len(names)), np.nan, dtype=np.float32)
    n_rdk = len(_RDKIT2D_FUNCS)
    for i, s in enumerate(smiles_list):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            continue
        for j, (_, fn) in enumerate(_RDKIT2D_FUNCS):
            try:
                v = float(fn(m))
                if np.isfinite(v) and abs(v) < 1e12:
                    X[i, j] = v
            except Exception:
                pass
        try:
            mqn = rdMolDescriptors.MQNs_(m)
            X[i, n_rdk:n_rdk + 42] = np.array(mqn, dtype=np.float32)
        except Exception:
            pass
    return X, names
