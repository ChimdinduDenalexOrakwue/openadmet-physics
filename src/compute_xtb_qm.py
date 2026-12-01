#!/usr/bin/env python3
"""First-principles GFN2-xTB v6.8.0 Quantum Reactivity & Solvation Engine.

Computes exact semiempirical QM electronic, Fukui reactivity, and ALPB(water) solvation
descriptors strictly from 3D molecular geometry (zero experimental label leakage):
  - Orbital electronics: E_HOMO, E_LUMO, HOMO-LUMO gap, chemical potential (mu),
    chemical hardness (eta), Parr electrophilicity index (omega = mu^2 / (2*eta))
  - Condensed Fukui reactivity indices (--vfukui):
      f(+) nucleophilic-attack susceptibility (TDI/DILI covalent trapping)
      f(-) electrophilic CYP Compound-I oxidation susceptibility (C, N, S resolved)
      f(0) radical H-abstraction susceptibility (metabolic clearance & CYP substrates)
  - ALPB(water) solvation free energy decomposition: Gsolv, Gelec, Gsasa, Ghb
  - Mulliken/CM5 partial charge extremes (incl. most electron-rich N for CYP Type-II Fe ligation)
  - Quantum dipole moment (Debye) & traceless quadrupole anisotropy
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
CUR = ROOT / "data" / "curated"
FEAT = ROOT / "data" / "features"
XTB_BIN = str(ROOT / "bin" / "xtb")
XTB_SHARE = str(ROOT / "bin" / "share_xtb")

HA_TO_KCAL = 627.509474
RE_FLOAT = r"([-+]?\d+\.\d+)"
PATTERNS = {
    "total_e": re.compile(rf"\|\s+TOTAL ENERGY\s+{RE_FLOAT}\s+Eh"),
    "gsolv": re.compile(rf"->\s+Gsolv\s+{RE_FLOAT}\s+Eh"),
    "gelec": re.compile(rf"->\s+Gelec\s+{RE_FLOAT}\s+Eh"),
    "gsasa": re.compile(rf"->\s+Gsasa\s+{RE_FLOAT}\s+Eh"),
    "ghb": re.compile(rf"->\s+Ghb\s+{RE_FLOAT}\s+Eh"),
}
RE_FUKUI = re.compile(r"^\s*(\d+)([A-Za-z]+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s*$")

XTB_COLS = [
    "xtb_ok", "xtb_homo_ev", "xtb_lumo_ev", "xtb_gap_ev",
    "xtb_chem_pot_ev", "xtb_hardness_ev", "xtb_electrophilicity_ev",
    "xtb_gsolv_kcal", "xtb_gelec_kcal", "xtb_gsasa_kcal", "xtb_ghb_kcal",
    "xtb_dipole_debye", "xtb_quad_aniso",
    "xtb_q_min", "xtb_q_max", "xtb_q_std", "xtb_q_min_N", "xtb_q_max_H",
    "xtb_f_plus_max", "xtb_f_minus_max", "xtb_f_zero_max",
    "xtb_f_plus_max_C", "xtb_f_minus_max_C", "xtb_f_zero_max_C",
    "xtb_f_minus_max_N", "xtb_f_minus_max_S", "xtb_f_plus_sum_top3", "xtb_f_minus_sum_top3",
]


def compute_xtb_single(smi: str) -> Dict[str, float]:
    out = {k: np.nan for k in XTB_COLS}
    out["xtb_ok"] = 0.0
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumHeavyAtoms() > 60 or mol.GetNumHeavyAtoms() < 2:
        return out

    # Only run standard organic elements cleanly supported by GFN2-xTB ALPB
    allowed = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}
    if any(a.GetAtomicNum() not in allowed for a in mol.GetAtoms()):
        return out

    charge = int(Chem.GetFormalCharge(mol))
    try:
        m3 = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        params.maxIterations = 35
        cid = AllChem.EmbedMolecule(m3, params)
        if cid < 0:
            params.useRandomCoords = True
            cid = AllChem.EmbedMolecule(m3, params)
        if cid < 0:
            return out
        xyz_str = Chem.MolToXYZBlock(m3)
        atom_syms = [a.GetSymbol() for a in m3.GetAtoms()]
    except Exception:
        return out

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["XTBPATH"] = XTB_SHARE

    with tempfile.TemporaryDirectory() as td:
        xyz_p = os.path.join(td, "mol.xyz")
        with open(xyz_p, "w") as f:
            f.write(xyz_str)
        cmd = [
            XTB_BIN, "mol.xyz", "--gfn", "2", "--alpb", "water",
            "--vfukui", "--json", "--chrg", str(charge),
        ]
        try:
            res = subprocess.run(cmd, cwd=td, env=env, capture_output=True, text=True, timeout=35)
        except Exception:
            return out
        if res.returncode != 0:
            return out

        txt = res.stdout
        for k, pat in PATTERNS.items():
            m = pat.search(txt)
            if m and k != "total_e":
                out[f"xtb_{k}_kcal"] = float(m.group(1)) * HA_TO_KCAL

        # Dipole & quadrupole
        full_lines = [ln.strip() for ln in txt.splitlines() if ln.strip().startswith("full:")]
        if len(full_lines) >= 1:
            parts = full_lines[0].split()
            if len(parts) >= 5:
                try:
                    out["xtb_dipole_debye"] = float(parts[4])
                except ValueError:
                    pass
        if len(full_lines) >= 2:
            parts = full_lines[1].split()
            if len(parts) >= 7:
                try:
                    qv = [float(x) for x in parts[1:7]]
                    Q = np.array([[qv[0], qv[1], qv[3]], [qv[1], qv[2], qv[4]], [qv[3], qv[4], qv[5]]], dtype=np.float64)
                    eig = np.sort(np.linalg.eigvalsh(Q))
                    out["xtb_quad_aniso"] = float(eig[-1] - eig[0])
                except ValueError:
                    pass

        # Parse Fukui indices
        fp_all, fm_all, f0_all = [], [], []
        fp_c, fm_c, f0_c, fm_n, fm_s = [], [], [], [], []
        in_fukui = False
        for ln in txt.splitlines():
            if "Fukui functions:" in ln:
                in_fukui = True
                continue
            if in_fukui:
                m = RE_FUKUI.match(ln)
                if m:
                    sym = m.group(2)
                    fp, fm, f0 = float(m.group(3)), float(m.group(4)), float(m.group(5))
                    if sym != "H":
                        fp_all.append(fp)
                        fm_all.append(fm)
                        f0_all.append(f0)
                    if sym == "C":
                        fp_c.append(fp)
                        fm_c.append(fm)
                        f0_c.append(f0)
                    elif sym == "N":
                        fm_n.append(fm)
                    elif sym == "S":
                        fm_s.append(fm)
                elif fp_all and not ln.strip():
                    break

        if fp_all:
            out["xtb_f_plus_max"] = float(max(fp_all))
            out["xtb_f_minus_max"] = float(max(fm_all))
            out["xtb_f_zero_max"] = float(max(f0_all))
            out["xtb_f_plus_sum_top3"] = float(sum(sorted(fp_all, reverse=True)[:3]))
            out["xtb_f_minus_sum_top3"] = float(sum(sorted(fm_all, reverse=True)[:3]))
        out["xtb_f_plus_max_C"] = float(max(fp_c)) if fp_c else 0.0
        out["xtb_f_minus_max_C"] = float(max(fm_c)) if fm_c else 0.0
        out["xtb_f_zero_max_C"] = float(max(f0_c)) if f0_c else 0.0
        out["xtb_f_minus_max_N"] = float(max(fm_n)) if fm_n else 0.0
        out["xtb_f_minus_max_S"] = float(max(fm_s)) if fm_s else 0.0

        # Parse JSON orbital energies & partial charges
        jp = os.path.join(td, "xtbout.json")
        if os.path.exists(jp):
            try:
                jd = json.load(open(jp))
                occ = jd.get("fractional occupation", [])
                orb = jd.get("orbital energies / eV", [])
                if occ and orb and len(occ) == len(orb):
                    occ_idx = [i for i, o in enumerate(occ) if o > 0.5]
                    if occ_idx and occ_idx[-1] + 1 < len(orb):
                        homo = float(orb[occ_idx[-1]])
                        lumo = float(orb[occ_idx[-1] + 1])
                        gap = max(0.05, lumo - homo)
                        mu = 0.5 * (homo + lumo)
                        eta = 0.5 * gap
                        out["xtb_homo_ev"] = homo
                        out["xtb_lumo_ev"] = lumo
                        out["xtb_gap_ev"] = gap
                        out["xtb_chem_pot_ev"] = mu
                        out["xtb_hardness_ev"] = eta
                        out["xtb_electrophilicity_ev"] = float((mu * mu) / (2.0 * eta))
                qs = jd.get("partial charges", [])
                if qs and len(qs) == len(atom_syms):
                    qarr = np.array(qs, dtype=np.float64)
                    out["xtb_q_min"] = float(qarr.min())
                    out["xtb_q_max"] = float(qarr.max())
                    out["xtb_q_std"] = float(qarr.std())
                    qn = [qarr[i] for i, s in enumerate(atom_syms) if s == "N"]
                    qh = [qarr[i] for i, s in enumerate(atom_syms) if s == "H"]
                    out["xtb_q_min_N"] = float(min(qn)) if qn else 0.0
                    out["xtb_q_max_H"] = float(max(qh)) if qh else 0.0
            except Exception:
                pass

        out["xtb_ok"] = 1.0
    return out


def collect_target_smiles() -> List[str]:
    """Collect unique canonical SMILES for 100% of the 7 core TDC safety/substrate/clearance
    endpoints (hERG, DILI, CYP2C9/2D6/3A4 Substrates, CL_Hepa, CL_Micro) — 2,970 molecules —
    plus OpenADMET CYP TDI test+positive molecules & PXR test molecules.
    """
    smis = set()
    core_tdc = [
        "tdc/hERG",
        "tdc/DILI",
        "tdc/CYP2C9_Substrate_CarbonMangels",
        "tdc/CYP2D6_Substrate_CarbonMangels",
        "tdc/CYP3A4_Substrate_CarbonMangels",
        "tdc/Clearance_Hepatocyte_AZ",
        "tdc/Clearance_Microsome_AZ",
    ]
    for base in core_tdc:
        for suf in ("_train", "_test"):
            df = pd.read_parquet(CUR / f"{base}{suf}.parquet")
            smis.update(df["can_smiles"].dropna().tolist())
    # Also include 100% of OpenADMET blind test sets (CYP inhibition, CYP TDI, PXR) for direct QM audit
    for p in [
        "openadmet/cyp_inhibition_test.parquet",
        "openadmet/cyp_tdi_test.parquet",
        "openadmet/pxr_induction_test.parquet",
    ]:
        df = pd.read_parquet(CUR / p)
        smis.update(df["can_smiles"].dropna().tolist())
    return sorted(smis)


def main():
    os.environ["OMP_NUM_THREADS"] = "1"
    FEAT.mkdir(parents=True, exist_ok=True)
    out_p = FEAT / "xtb_qm_fukui.parquet"

    smis = collect_target_smiles()
    # Resume cleanly if partial cache exists
    existing = {}
    if out_p.exists():
        old = pd.read_parquet(out_p)
        for row in old.to_dict("records"):
            existing[row["can_smiles"]] = row
    todo = [s for s in smis if s not in existing]
    print(f"[xTB-QM] Total target unique mols={len(smis)} | cached={len(existing)} | todo={len(todo)} (4 workers)")

    t0 = time.time()
    if todo:
        with ProcessPoolExecutor(max_workers=4) as ex:
            for idx, (s, rec) in enumerate(zip(todo, ex.map(compute_xtb_single, todo, chunksize=8)), 1):
                rec["can_smiles"] = s
                existing[s] = rec
                if idx % 400 == 0 or idx == len(todo):
                    dt = time.time() - t0
                    rate = idx / max(dt, 1e-6)
                    df_tmp = pd.DataFrame(list(existing.values()))
                    df_tmp.to_parquet(out_p, index=False)
                    print(
                        f"  [xTB-QM] {idx}/{len(todo)} ({100*idx/len(todo):.1f}%) | "
                        f"{rate:.2f} mol/s | ok={df_tmp['xtb_ok'].mean():.2%} | elapsed={dt:.0f}s",
                        flush=True,
                    )
    df_final = pd.DataFrame(list(existing.values()))
    df_final.to_parquet(out_p, index=False)
    print(f"[xTB-QM] Completed {len(df_final)} molecules | ok={df_final['xtb_ok'].mean():.2%} | saved -> {out_p}")


if __name__ == "__main__":
    main()
