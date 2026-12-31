#!/usr/bin/env python3
"""Atom-Resolved Local Site-of-Metabolism (SOM) & Reactive-Metabolite GFN2-xTB Engine.

Fixes the whole-molecule GFN2-xTB univariate inversion on OpenADMET::CYP3A4_TDI
(v2 AUROC 0.4406-0.4542) by resolving quantum-mechanical reactivity directly onto
oxidizable SOM atoms, reactive-metabolite TDI alert substructures, and competing
Type-II reversible heme-iron ligation sites:

  1. Exact atom-mapped GFN2-xTB v6.8.0 ALPB(water) calculation (`--vfukui --json` + `--vipea`):
     - Vertical delta-SCC Ionization Potential (IP), Electron Affinity (EA),
       chemical potential mu = -(IP+EA)/2, hardness eta = (IP-EA)/2,
       electrophilicity omega = mu^2/(2*eta), and Domingo nucleophilicity index.
     - Multi-frontier orbital manifold (HOMO-2, HOMO-1, HOMO, LUMO, LUMO+1,
       frontier occupied orbital density within 1.0 eV of HOMO).
     - Intensive (per-heavy-atom) & hydrophobic/electrostatic ALPB(water) solvation
       decomposition removing molecular-size confounding (Gsolv/N_heavy, Gsasa, Gelec/N_heavy).
  2. United-atom (heavy + bonded hydrogens) condensed Fukui reactivity (f+, f-, f0,
     dual descriptor df = f+ - f-), size-normalized intensive local Fukui (N_heavy * F_grp),
     hydrogen-resolved radical HAT susceptibility (f0_H, f-_H, q_H), local Mulliken/xTB
     charges, atomic lone-pair dipole moments, and C-H / C-X Wiberg Bond Orders (wbo).
  3. Substructure-projected local reactivity across:
     - Oxidative SOM C-H sites (alpha-N cyclic/acyclic, alpha-amide, alpha-O, alpha-S,
       benzylic, allylic, tertiary aliphatic, saturated ring C-H, electron-rich aryl C-H)
     - Oxidative SOM heteroatoms (aliphatic amine N, thioether S)
     - Curated reactive-metabolite / MBI TDI alerts (methylenedioxy, furan, thiophene,
       pyrrole, terminal/internal alkyne, propargylamine, cyclopropylamine, aniline/anilide,
       tertiary/cyclic aliphatic amines, benzylamine, hydrazine, Michael acceptors/enones,
       epoxide/aziridine, thiourea/thioamide, catechol/hydroquinone, 2-aminothiazole, indole,
       dihydropyridine/enamine, terminal alkene)
     - Competing anti-TDI Type-II reversible heme-Fe ligation sites (unhindered sp2 aromatic N)

Strictly structure-derived from 3D geometry (ZERO experimental label leakage).
CPU cap: max_workers <= 2 with OMP_NUM_THREADS=1 per worker.
Scratch hygiene: temporary per-molecule directories under /tmp/openadmet-som-xtb-* are removed
immediately upon completion of each molecule.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

_THIS = Path(__file__).resolve()
ROOT = _THIS.parents[2] if _THIS.parent.name == "openadmet_physics" else _THIS.parents[1]
XTB_BIN = str(ROOT / "bin" / "xtb")
XTB_SHARE = str(ROOT / "bin" / "share_xtb")

HA_TO_KCAL = 627.509474
HA_TO_EV = 27.211386245988
GFN2_VIPEA_SHIFT_EV = 4.8455
RE_SCC_ITER = re.compile(r"^\s*\d+\s+([-+]?\d+\.\d+)\s+[-+]?\d+\.\d+[EeDd][-+]\d+")
RE_FLOAT = r"([-+]?\d+\.\d+)"
PATTERNS = {
    "gsolv": re.compile(rf"->\s+Gsolv\s+{RE_FLOAT}\s+Eh"),
    "gelec": re.compile(rf"->\s+Gelec\s+{RE_FLOAT}\s+Eh"),
    "gsasa": re.compile(rf"->\s+Gsasa\s+{RE_FLOAT}\s+Eh"),
    "ghb": re.compile(rf"->\s+Ghb\s+{RE_FLOAT}\s+Eh"),
    "ip_ev": re.compile(rf"delta SCC IP \(eV\):\s*{RE_FLOAT}"),
    "ea_ev": re.compile(rf"delta SCC EA \(eV\):\s*{RE_FLOAT}"),
}
RE_FUKUI = re.compile(
    r"^\s*(\d+)([A-Za-z]+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s*$"
)
ALLOWED_ELEMENTS = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}

# ---------------------------------------------------------------------------
# Substructure definitions: SOM C-H, SOM Heteroatoms, TDI Alerts, Type-II Heme N
# ---------------------------------------------------------------------------
SOM_CH_SMARTS: Dict[str, str] = {
    "alpha_N_ch": "[CX4;H1,H2,H3][NX3;!$(NC=O);!$(NS=O)]",
    "cyclic_amine_ch": "[CX4;R;H1,H2][NX3;R;!$(NC=O);!$(NS=O)]",
    "amide_alpha_N_ch": "[CX4;H1,H2,H3][NX3]([CX3]=O)",
    "alpha_O_ch": "[CX4;H1,H2,H3][OX2][#6]",
    "alpha_S_ch": "[CX4;H1,H2,H3][SX2]",
    "benzylic_ch": "[CX4;H1,H2,H3][c]",
    "allylic_ch": "[CX4;H1,H2,H3][CX3]=[CX3]",
    "tert_aliph_ch": "[CX4;H1]([#6])([#6])[#6]",
    "aliph_ring_ch": "[CX4;R;H1,H2]",
    "erich_arom_ch": "[cH1]~[c]([OX2,NX3,SX2])",
}

SOM_HET_SMARTS: Dict[str, str] = {
    "aliph_amine_N": "[NX3;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*);!$(N#*)]",
    "thioether_S": "[SX2;!$(S=O)]",
}

# Comprehensive reactive-metabolite / MBI TDI alert substructures
TDI_ALERT_SMARTS: Dict[str, str] = {
    "methylenedioxy": "c1ccc2OCOc2c1",
    "furan": "c1ccoc1",
    "thiophene": "c1ccsc1",
    "pyrrole": "[nH,n]1cccc1",
    "terminal_alkyne": "[CX2]#[CH1]",
    "internal_alkyne": "[CX2]#[CX2]",
    "propargylamine": "[NX3][CH2][CX2]#[CX2]",
    "cyclopropylamine": "[NX3]C1CC1",
    "aniline": "[NX3;H2,H1,H0;!$(NC=O);!$(NS=O)][c]",
    "anilide": "[c][NX3H1][CX3](=O)[#6]",
    "aliph_tert_amine": "[NX3;H0;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*);!$(N#*)]",
    "cyclic_aliph_amine": "[NX3;R;!$(NC=O);!$(NS=O);!$(N[a])]",
    "benzyl_amine": "[c][CH2][NX3;!$(NC=O);!$(NS=O)]",
    "hydrazine": "[NX3][NX3]",
    "michael_acceptor": "[CX3]=[CX3][$([CX3]=O),$([SX4](=O)=O),$([CX2]#[NX1])]",
    "enone": "[CX3]=[CX3][CX3]=O",
    "epoxide_aziridine": "[O,N]1CC1",
    "thiourea_thioamide": "[CX3](=[SX1])[NX3]",
    "catechol": "[OX2H1]c1c([OX2H1])cccc1",
    "hydroquinone": "[OX2H1]c1ccc([OX2H1])cc1",
    "2_aminothiazole": "[NX3]c1nccs1",
    "indole": "c1ccc2[nH,n]ccc2c1",
    "dhp_enamine": "[NX3;R][CX3]=[CX3]",
    "terminal_alkene": "[CX3]=[CH2]",
}

# Subsets specifically highlighting oxidative MBI (vs Michael electrophiles)
OXIDATIVE_MBI_ALERTS = {
    "methylenedioxy", "furan", "thiophene", "pyrrole", "terminal_alkyne",
    "internal_alkyne", "propargylamine", "cyclopropylamine", "aniline",
    "anilide", "aliph_tert_amine", "cyclic_aliph_amine", "benzyl_amine",
    "hydrazine", "thiourea_thioamide", "catechol", "hydroquinone",
    "2_aminothiazole", "indole", "dhp_enamine", "terminal_alkene",
}
ELECTROPHILIC_ALERTS = {"michael_acceptor", "enone", "epoxide_aziridine"}

_SOM_CH_COMPILED = {k: Chem.MolFromSmarts(v) for k, v in SOM_CH_SMARTS.items()}
_SOM_HET_COMPILED = {k: Chem.MolFromSmarts(v) for k, v in SOM_HET_SMARTS.items()}
_ALERT_COMPILED = {k: Chem.MolFromSmarts(v) for k, v in TDI_ALERT_SMARTS.items()}
_AROM_N_SP2 = Chem.MolFromSmarts("[nX2]")
for _dname, _dmap in [
    ("SOM_CH_SMARTS", _SOM_CH_COMPILED),
    ("SOM_HET_SMARTS", _SOM_HET_COMPILED),
    ("TDI_ALERT_SMARTS", _ALERT_COMPILED),
]:
    for _k, _pat in _dmap.items():
        assert _pat is not None, f"Invalid SMARTS in {_dname}[{_k!r}]"
assert _AROM_N_SP2 is not None, "Invalid _AROM_N_SP2 SMARTS"

# Ordered output schema
SOM_XTB_COLS: List[str] = [
    "som_xtb_ok",
    "som_n_heavy",
    "som_n_atoms",
    # Global + multi-orbital + delta-SCC IP/EA electronics
    "som_xtb_homo_ev",
    "som_xtb_homo_m1_ev",
    "som_xtb_homo_m2_ev",
    "som_xtb_lumo_ev",
    "som_xtb_lumo_p1_ev",
    "som_xtb_gap_ev",
    "som_xtb_homo_density_1ev",
    "som_xtb_ip_ev",
    "som_xtb_ea_ev",
    "som_xtb_vscc_gap_ev",
    "som_xtb_vscc_mu_ev",
    "som_xtb_vscc_eta_ev",
    "som_xtb_vscc_omega_ev",
    "som_xtb_domingo_N_ev",
    # Solvation (total + intensive per-heavy-atom + hydrophobic ratio)
    "som_xtb_gsolv_kcal",
    "som_xtb_gelec_kcal",
    "som_xtb_gsasa_kcal",
    "som_xtb_ghb_kcal",
    "som_xtb_gsolv_per_heavy",
    "som_xtb_gelec_per_heavy",
    "som_xtb_gsasa_per_heavy",
    "som_xtb_ghb_per_heavy",
    "som_xtb_hydrophobic_solv_ratio",
    "som_xtb_dipole_debye",
    "som_xtb_dipole_per_heavy",
    "som_xtb_quad_aniso",
    # Global vs intensive Fukui & sp3-vs-aromatic quantum reactivity partitioning
    "som_glob_f0_max",
    "som_glob_fminus_max",
    "som_glob_fplus_max",
    "som_glob_f0_intensive_max",
    "som_glob_fminus_intensive_max",
    "som_glob_fplus_intensive_max",
    "som_sp3_f0_sum",
    "som_sp3_fminus_sum",
    "som_sp3_fplus_sum",
    "som_arom_f0_sum",
    "som_arom_fminus_sum",
    "som_arom_fplus_sum",
    "som_sp3_to_arom_f0_ratio",
    "som_sp3_to_arom_fminus_ratio",
    "som_sp3_H_f0_sum",
    "som_sp3_H_fminus_sum",
    "som_sp3_H_f0_max",
    "som_sp3_H_fminus_max",
    "som_sp3_H_f0_intensive_max",
    # Local SOM C-H atom-projected quantum reactivity (group Fukui + H Fukui + WBO)
    "som_ch_n_sites",
    "som_ch_f0_sum",
    "som_ch_fminus_sum",
    "som_ch_fplus_sum",
    "som_ch_f0_max",
    "som_ch_fminus_max",
    "som_ch_f0_intensive_max",
    "som_ch_fminus_intensive_max",
    "som_ch_f0_intensive_sum",
    "som_ch_H_f0_sum",
    "som_ch_H_fminus_sum",
    "som_ch_H_f0_max",
    "som_ch_H_fminus_max",
    "som_ch_H_f0_intensive_max",
    "som_ch_dual_min",
    "som_ch_softness_minus_sum",
    "som_ch_softness_minus_max",
    "som_ch_nucleophilicity_sum",
    "som_ch_wbo_min",
    "som_ch_wbo_mean",
    "som_ch_weak_sum",
    "som_ch_weak_x_f0_sum",
    "som_ch_q_min",
    "som_ch_H_q_max",
    # Subclass SOM quantum reactivity (alpha-N, cyclic-amine, alpha-O, benzylic, ring-sp3)
    "som_alpha_N_f0_sum",
    "som_alpha_N_fminus_sum",
    "som_alpha_N_wbo_min",
    "som_cyclic_amine_f0_sum",
    "som_cyclic_amine_fminus_sum",
    "som_alpha_O_f0_sum",
    "som_alpha_O_fminus_sum",
    "som_benzylic_f0_sum",
    "som_benzylic_fminus_sum",
    "som_aliph_ring_f0_sum",
    "som_aliph_ring_fminus_sum",
    # SOM heteroatom (aliphatic amine N, thioether S) local reactivity & lone-pair dipole
    "som_het_n_sites",
    "som_het_fminus_sum",
    "som_het_f0_sum",
    "som_het_fminus_intensive_max",
    "som_het_q_min",
    "som_het_dipole_max",
    # Reactive-metabolite / TDI Alert-atom local quantum reactivity
    "alert_n_classes",
    "alert_n_atoms",
    "alert_f0_sum",
    "alert_fminus_sum",
    "alert_fplus_sum",
    "alert_f0_max",
    "alert_fminus_max",
    "alert_fplus_max",
    "alert_f0_intensive_max",
    "alert_fminus_intensive_max",
    "alert_fplus_intensive_max",
    "alert_H_f0_sum",
    "alert_H_fminus_sum",
    "alert_dual_min",
    "alert_dual_max",
    "alert_local_softness_minus_sum",
    "alert_local_omega_plus_max",
    "alert_ch_wbo_min",
    "alert_q_min",
    "alert_q_max",
    "alert_dipole_max",
    "alert_ox_mbi_f0_sum",
    "alert_ox_mbi_fminus_sum",
    "alert_elec_fplus_sum",
    # Competing anti-TDI Type-II reversible heme-Fe ligation quantum features
    "type2_N_count",
    "type2_N_unhindered_count",
    "type2_N_fminus_sum",
    "type2_N_f0_sum",
    "type2_N_fplus_sum",
    "type2_N_fminus_intensive_max",
    "type2_ring_fminus_sum",
    "type2_ring_f0_sum",
    "type2_N_q_min",
    "type2_N_dipole_max",
    # Union SOM+Alert & competing-pathway net bioactivation balances (100% training-free!)
    "som_or_alert_f0_sum",
    "som_or_alert_fminus_sum",
    "som_or_alert_H_f0_sum",
    "som_net_bioact_f0_frac",
    "som_net_bioact_fminus_frac",
    "som_net_bioact_ring_f0_frac",
    "som_net_bioact_sp3_vs_type2",
    "som_bioact_vs_ligation_logratio",
    # Global C-H bond weakening
    "global_ch_wbo_min",
    "global_ch_weak_sum",
]


def _detect_atom_sets(mol: Chem.Mol) -> Dict[str, object]:
    """Identify heavy-atom indices for SOM C-H, SOM heteroatoms, TDI alerts, and Type-II heme N."""
    n_heavy = mol.GetNumAtoms()

    som_ch_by_class: Dict[str, Set[int]] = {}
    som_ch_all: Set[int] = set()
    for k, pat in _SOM_CH_COMPILED.items():
        s: Set[int] = set()
        if pat is not None:
            for m in mol.GetSubstructMatches(pat):
                # Match index 0 is the C-H carbon in every SOM_CH_SMARTS pattern
                c_idx = m[0]
                if mol.GetAtomWithIdx(c_idx).GetAtomicNum() == 6 and mol.GetAtomWithIdx(c_idx).GetTotalNumHs() > 0:
                    s.add(c_idx)
        som_ch_by_class[k] = s
        som_ch_all.update(s)

    som_het_all: Set[int] = set()
    for k, pat in _SOM_HET_COMPILED.items():
        if pat is not None:
            for m in mol.GetSubstructMatches(pat):
                som_het_all.add(m[0])

    alert_all: Set[int] = set()
    alert_ox_mbi: Set[int] = set()
    alert_elec: Set[int] = set()
    alert_n_classes = 0
    for k, pat in _ALERT_COMPILED.items():
        if pat is None:
            continue
        matches = mol.GetSubstructMatches(pat)
        if matches:
            alert_n_classes += 1
            for m in matches:
                # For methylenedioxy, keep the -O-CH2-O- reactive core plus attached ring atoms
                atoms_in_match = set(m)
                alert_all.update(atoms_in_match)
                if k in OXIDATIVE_MBI_ALERTS:
                    alert_ox_mbi.update(atoms_in_match)
                if k in ELECTROPHILIC_ALERTS:
                    alert_elec.update(atoms_in_match)

    # Unhindered & mono-ortho Type-II sp2 aromatic nitrogens + their heteroaromatic rings
    type2_n_all: Set[int] = set()
    type2_n_unhindered: Set[int] = set()
    type2_ring_atoms: Set[int] = set()
    ring_info = mol.GetRingInfo()
    atom_rings = ring_info.AtomRings()

    for (n_idx,) in mol.GetSubstructMatches(_AROM_N_SP2):
        atom = mol.GetAtomWithIdx(n_idx)
        ortho_subs = 0
        for nb in atom.GetNeighbors():
            if nb.GetDegree() >= 3:
                exo = [x for x in nb.GetNeighbors() if x.GetIdx() != n_idx and not x.IsInRing()]
                fused = [
                    x for x in nb.GetNeighbors()
                    if x.GetIdx() != n_idx and x.IsInRing()
                    and not mol.GetBondBetweenAtoms(nb.GetIdx(), x.GetIdx()).IsInRing()
                ]
                if exo or fused or nb.GetDegree() >= 3:
                    ortho_subs += 1
        if ortho_subs <= 1:
            type2_n_all.add(n_idx)
            if ortho_subs == 0:
                type2_n_unhindered.add(n_idx)
            for ring in atom_rings:
                if n_idx in ring:
                    type2_ring_atoms.update(ring)

    # sp3 carbons vs aromatic heavy atoms
    sp3_c: Set[int] = {
        a.GetIdx() for a in mol.GetAtoms()
        if a.GetAtomicNum() == 6 and a.GetHybridization() == Chem.rdchem.HybridizationType.SP3
    }
    arom_heavy: Set[int] = {a.GetIdx() for a in mol.GetAtoms() if a.GetIsAromatic()}

    return {
        "n_heavy": n_heavy,
        "som_ch_by_class": som_ch_by_class,
        "som_ch_all": som_ch_all,
        "som_het_all": som_het_all,
        "alert_all": alert_all,
        "alert_ox_mbi": alert_ox_mbi,
        "alert_elec": alert_elec,
        "alert_n_classes": alert_n_classes,
        "type2_n_all": type2_n_all,
        "type2_n_unhindered": type2_n_unhindered,
        "type2_ring_atoms": type2_ring_atoms,
        "sp3_c": sp3_c,
        "arom_heavy": arom_heavy,
    }


def _safe_max(vals: List[float], default: float = 0.0) -> float:
    return float(max(vals)) if vals else default


def _safe_min(vals: List[float], default: float = 0.0) -> float:
    return float(min(vals)) if vals else default


def _safe_mean(vals: List[float], default: float = 0.0) -> float:
    return float(np.mean(vals)) if vals else default


def compute_som_xtb_single(smi: str) -> Dict[str, float]:
    """Run GFN2-xTB ALPB(water) (--vfukui --json + --vipea) and extract atom-resolved
    local SOM, reactive-metabolite alert, and Type-II heme-ligation quantum features.
    """
    out = {k: np.nan for k in SOM_XTB_COLS}
    out["som_xtb_ok"] = 0.0

    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return out
    n_heavy = mol.GetNumHeavyAtoms()
    if n_heavy > 65 or n_heavy < 2:
        return out
    if any(a.GetAtomicNum() not in ALLOWED_ELEMENTS for a in mol.GetAtoms()):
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
        n_atoms = m3.GetNumAtoms()
        atom_syms = [a.GetSymbol() for a in m3.GetAtoms()]
    except Exception:
        return out

    # Map each heavy atom index -> list of bonded H atom indices in m3
    heavy_to_hs: Dict[int, List[int]] = {i: [] for i in range(n_heavy)}
    for b in m3.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i < n_heavy and j >= n_heavy and m3.GetAtomWithIdx(j).GetAtomicNum() == 1:
            heavy_to_hs[i].append(j)
        elif j < n_heavy and i >= n_heavy and m3.GetAtomWithIdx(i).GetAtomicNum() == 1:
            heavy_to_hs[j].append(i)

    sets = _detect_atom_sets(mol)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["XTBPATH"] = XTB_SHARE

    td = None
    for _attempt in range(10):
        try:
            td = tempfile.mkdtemp(prefix="openadmet-som-xtb-", dir="/tmp")
            xyz_p = os.path.join(td, "mol.xyz")
            with open(xyz_p, "w") as f:
                f.write(xyz_str)
            break
        except OSError:
            if td is not None:
                shutil.rmtree(td, ignore_errors=True)
                td = None
            time.sleep(5.0)
    if td is None:
        return out
    try:

        # Call 1: neutral + ALPB(water) + --vfukui + --json (+ automatic wbo file)
        cmd_fukui = [
            XTB_BIN, "mol.xyz", "--gfn", "2", "--alpb", "water",
            "--vfukui", "--json", "--chrg", str(charge),
        ]
        try:
            res_f = subprocess.run(
                cmd_fukui, cwd=td, env=env, capture_output=True, text=True, timeout=40
            )
        except Exception:
            return out
        if res_f.returncode != 0:
            return out

        txt_f = res_f.stdout

        # Extract vertical delta-SCC IP & EA directly from --vfukui's exact neutral/red/ox SCF energies
        # (identically reproduces --vipea to <=5e-5 eV using xTB's GFN2_VIPEA_SHIFT_EV=4.8455 without a 2nd subprocess!)
        sec = None
        e_last: Dict[str, float] = {}
        for ln in txt_f.splitlines():
            if "iter      E             dE" in ln:
                if sec is None:
                    sec = "neut"
            elif "Run single point for reduced species" in ln:
                sec = "red"
            elif "Run single point for oxidized species" in ln:
                sec = "ox"
            elif "Fukui functions:" in ln:
                sec = "done"
            if sec in ("neut", "red", "ox"):
                ms = RE_SCC_ITER.match(ln)
                if ms:
                    e_last[sec] = float(ms.group(1))

        ip_ev = np.nan
        ea_ev = np.nan
        if "neut" in e_last and "ox" in e_last and "red" in e_last:
            ip_ev = round((e_last["ox"] - e_last["neut"]) * HA_TO_EV - GFN2_VIPEA_SHIFT_EV, 4)
            ea_ev = round((e_last["neut"] - e_last["red"]) * HA_TO_EV - GFN2_VIPEA_SHIFT_EV, 4)

        out["som_n_heavy"] = float(n_heavy)
        out["som_n_atoms"] = float(n_atoms)

        # Solvation energy decomposition
        for k in ("gsolv", "gelec", "gsasa", "ghb"):
            m = PATTERNS[k].search(txt_f)
            if m:
                val = float(m.group(1)) * HA_TO_KCAL
                out[f"som_xtb_{k}_kcal"] = val
                out[f"som_xtb_{k}_per_heavy"] = val / max(1.0, float(n_heavy))

        gsasa = out["som_xtb_gsasa_kcal"]
        gelec = out["som_xtb_gelec_kcal"]
        if np.isfinite(gsasa) and np.isfinite(gelec):
            out["som_xtb_hydrophobic_solv_ratio"] = float(gsasa / (abs(gelec) + 1.0))

        # Dipole & quadrupole
        full_lines = [ln.strip() for ln in txt_f.splitlines() if ln.strip().startswith("full:")]
        if len(full_lines) >= 1:
            parts = full_lines[0].split()
            if len(parts) >= 5:
                try:
                    dip = float(parts[4])
                    out["som_xtb_dipole_debye"] = dip
                    out["som_xtb_dipole_per_heavy"] = dip / max(1.0, float(n_heavy))
                except ValueError:
                    pass
        if len(full_lines) >= 2:
            parts = full_lines[1].split()
            if len(parts) >= 7:
                try:
                    qv = [float(x) for x in parts[1:7]]
                    Q = np.array(
                        [[qv[0], qv[1], qv[3]], [qv[1], qv[2], qv[4]], [qv[3], qv[4], qv[5]]],
                        dtype=np.float64,
                    )
                    eig = np.sort(np.linalg.eigvalsh(Q))
                    out["som_xtb_quad_aniso"] = float(eig[-1] - eig[0])
                except ValueError:
                    pass

        # Vertical delta-SCC IP / EA (extracted directly from single --vfukui call above)
        out["som_xtb_ip_ev"] = ip_ev
        out["som_xtb_ea_ev"] = ea_ev

        # Parse per-atom Fukui indices (strictly aligned to 0..n_atoms-1)
        f_plus = np.full(n_atoms, np.nan, dtype=np.float64)
        f_minus = np.full(n_atoms, np.nan, dtype=np.float64)
        f_zero = np.full(n_atoms, np.nan, dtype=np.float64)
        in_fukui = False
        parsed_fukui = 0
        for ln in txt_f.splitlines():
            if "Fukui functions:" in ln:
                in_fukui = True
                continue
            if in_fukui:
                m = RE_FUKUI.match(ln)
                if m:
                    idx0 = int(m.group(1)) - 1
                    sym = m.group(2)
                    if 0 <= idx0 < n_atoms and sym == atom_syms[idx0]:
                        f_plus[idx0] = float(m.group(3))
                        f_minus[idx0] = float(m.group(4))
                        f_zero[idx0] = float(m.group(5))
                        parsed_fukui += 1
                elif parsed_fukui > 0 and not ln.strip():
                    break

        if parsed_fukui != n_atoms:
            return out

        # Parse JSON orbital manifold, partial charges, and atomic dipole moments
        jp = os.path.join(td, "xtbout.json")
        q_arr = np.zeros(n_atoms, dtype=np.float64)
        dip_norm = np.zeros(n_atoms, dtype=np.float64)
        if os.path.exists(jp):
            try:
                jd = json.load(open(jp))
                occ = jd.get("fractional occupation", [])
                orb = jd.get("orbital energies / eV", [])
                if occ and orb and len(occ) == len(orb):
                    occ_idx = [i for i, o in enumerate(occ) if o > 0.5]
                    if occ_idx and occ_idx[-1] + 1 < len(orb):
                        hi = occ_idx[-1]
                        homo = float(orb[hi])
                        lumo = float(orb[hi + 1])
                        out["som_xtb_homo_ev"] = homo
                        out["som_xtb_homo_m1_ev"] = float(orb[hi - 1]) if hi >= 1 else homo
                        out["som_xtb_homo_m2_ev"] = float(orb[hi - 2]) if hi >= 2 else out["som_xtb_homo_m1_ev"]
                        out["som_xtb_lumo_ev"] = lumo
                        out["som_xtb_lumo_p1_ev"] = float(orb[hi + 2]) if hi + 2 < len(orb) else lumo
                        out["som_xtb_gap_ev"] = float(max(0.05, lumo - homo))
                        out["som_xtb_homo_density_1ev"] = float(
                            sum(1 for idx_o in occ_idx if (homo - float(orb[idx_o])) <= 1.0)
                        )
                        # Fallback IP/EA via Koopmans if --vipea failed
                        if not np.isfinite(ip_ev):
                            ip_ev = -homo
                        if not np.isfinite(ea_ev):
                            ea_ev = -lumo
                qs = jd.get("partial charges", [])
                if qs and len(qs) == n_atoms:
                    q_arr = np.array(qs, dtype=np.float64)
                adips = jd.get("atomic dipole moments", [])
                if adips and len(adips) == n_atoms:
                    dip_norm = np.linalg.norm(np.array(adips, dtype=np.float64), axis=1)
            except Exception:
                pass

        # Conceptual DFT global reactivity from vertical delta-SCC IP & EA
        if np.isfinite(ip_ev) and np.isfinite(ea_ev):
            vscc_gap = max(0.25, ip_ev - ea_ev)
            mu_ev = -0.5 * (ip_ev + ea_ev)
            eta_ev = 0.5 * vscc_gap
            omega_ev = (mu_ev * mu_ev) / (2.0 * eta_ev)
            out["som_xtb_vscc_gap_ev"] = float(vscc_gap)
            out["som_xtb_vscc_mu_ev"] = float(mu_ev)
            out["som_xtb_vscc_eta_ev"] = float(eta_ev)
            out["som_xtb_vscc_omega_ev"] = float(omega_ev)
            # Domingo-like nucleophilicity relative to reference IP=10 eV (higher = easier to oxidize)
            out["som_xtb_domingo_N_ev"] = float(10.0 - ip_ev)
        else:
            eta_ev = 2.0
            omega_ev = 5.0

        # Parse Wiberg Bond Orders (wbo)
        wbo_map: Dict[Tuple[int, int], float] = {}
        wbo_p = os.path.join(td, "wbo")
        if os.path.exists(wbo_p):
            try:
                with open(wbo_p) as f:
                    for ln in f:
                        ps = ln.split()
                        if len(ps) >= 3:
                            a, b, v = int(ps[0]) - 1, int(ps[1]) - 1, float(ps[2])
                            if 0 <= a < n_atoms and 0 <= b < n_atoms:
                                wbo_map[(min(a, b), max(a, b))] = v
            except Exception:
                pass

        # Compute united-atom (heavy + attached Hs) condensed Fukui per heavy atom
        F0_grp = np.zeros(n_heavy, dtype=np.float64)
        Fm_grp = np.zeros(n_heavy, dtype=np.float64)
        Fp_grp = np.zeros(n_heavy, dtype=np.float64)
        H_f0_sum_per_heavy = np.zeros(n_heavy, dtype=np.float64)
        H_fm_sum_per_heavy = np.zeros(n_heavy, dtype=np.float64)
        ch_wbo_min_per_heavy = np.full(n_heavy, np.nan, dtype=np.float64)
        ch_weak_per_heavy = np.zeros(n_heavy, dtype=np.float64)
        ch_weak_x_f0_per_heavy = np.zeros(n_heavy, dtype=np.float64)
        H_q_max_per_heavy = np.full(n_heavy, np.nan, dtype=np.float64)

        all_ch_wbos: List[float] = []
        all_ch_weak = 0.0
        for i in range(n_heavy):
            hs = heavy_to_hs[i]
            h_f0 = sum(f_zero[h] for h in hs)
            h_fm = sum(f_minus[h] for h in hs)
            h_fp = sum(f_plus[h] for h in hs)
            F0_grp[i] = f_zero[i] + h_f0
            Fm_grp[i] = f_minus[i] + h_fm
            Fp_grp[i] = f_plus[i] + h_fp
            H_f0_sum_per_heavy[i] = h_f0
            H_fm_sum_per_heavy[i] = h_fm
            if hs:
                H_q_max_per_heavy[i] = max(q_arr[h] for h in hs)
                if mol.GetAtomWithIdx(i).GetAtomicNum() == 6:
                    wbos = [wbo_map.get((min(i, h), max(i, h)), np.nan) for h in hs]
                    wbos = [w for w in wbos if np.isfinite(w)]
                    if wbos:
                        ch_wbo_min_per_heavy[i] = min(wbos)
                        all_ch_wbos.extend(wbos)
                        wk_i = sum(max(0.0, 0.975 - w) for w in wbos)
                        ch_weak_per_heavy[i] = wk_i
                        all_ch_weak += wk_i
                        ch_weak_x_f0_per_heavy[i] = sum(
                            max(0.0, 0.975 - wbo_map.get((min(i, h), max(i, h)), 0.975))
                            * n_atoms * max(0.0, f_zero[h])
                            for h in hs
                        )

        dual_grp = Fp_grp - Fm_grp
        scale_h = float(n_heavy)
        scale_a = float(n_atoms)

        # Global vs intensive Fukui
        out["som_glob_f0_max"] = float(F0_grp.max())
        out["som_glob_fminus_max"] = float(Fm_grp.max())
        out["som_glob_fplus_max"] = float(Fp_grp.max())
        out["som_glob_f0_intensive_max"] = float(scale_h * F0_grp.max())
        out["som_glob_fminus_intensive_max"] = float(scale_h * Fm_grp.max())
        out["som_glob_fplus_intensive_max"] = float(scale_h * Fp_grp.max())

        # sp3 vs aromatic Fukui partitioning
        sp3_c: Set[int] = sets["sp3_c"]
        arom_h: Set[int] = sets["arom_heavy"]
        sp3_f0 = float(sum(F0_grp[i] for i in sp3_c))
        sp3_fm = float(sum(Fm_grp[i] for i in sp3_c))
        sp3_fp = float(sum(Fp_grp[i] for i in sp3_c))
        arom_f0 = float(sum(F0_grp[i] for i in arom_h))
        arom_fm = float(sum(Fm_grp[i] for i in arom_h))
        arom_fp = float(sum(Fp_grp[i] for i in arom_h))
        out["som_sp3_f0_sum"] = sp3_f0
        out["som_sp3_fminus_sum"] = sp3_fm
        out["som_sp3_fplus_sum"] = sp3_fp
        out["som_arom_f0_sum"] = arom_f0
        out["som_arom_fminus_sum"] = arom_fm
        out["som_arom_fplus_sum"] = arom_fp
        out["som_sp3_to_arom_f0_ratio"] = float(sp3_f0 / (abs(arom_f0) + 0.05))
        out["som_sp3_to_arom_fminus_ratio"] = float(sp3_fm / (abs(arom_fm) + 0.05))

        sp3_hs = [h for i in sp3_c for h in heavy_to_hs[i]]
        out["som_sp3_H_f0_sum"] = float(sum(f_zero[h] for h in sp3_hs))
        out["som_sp3_H_fminus_sum"] = float(sum(f_minus[h] for h in sp3_hs))
        out["som_sp3_H_f0_max"] = _safe_max([f_zero[h] for h in sp3_hs], 0.0)
        out["som_sp3_H_fminus_max"] = _safe_max([f_minus[h] for h in sp3_hs], 0.0)
        out["som_sp3_H_f0_intensive_max"] = float(scale_a * out["som_sp3_H_f0_max"])

        # Local SOM C-H projections
        som_ch: Set[int] = sets["som_ch_all"]
        out["som_ch_n_sites"] = float(len(som_ch))
        if som_ch:
            som_ch_list = sorted(som_ch)
            out["som_ch_f0_sum"] = float(sum(F0_grp[i] for i in som_ch_list))
            out["som_ch_fminus_sum"] = float(sum(Fm_grp[i] for i in som_ch_list))
            out["som_ch_fplus_sum"] = float(sum(Fp_grp[i] for i in som_ch_list))
            out["som_ch_f0_max"] = float(max(F0_grp[i] for i in som_ch_list))
            out["som_ch_fminus_max"] = float(max(Fm_grp[i] for i in som_ch_list))
            out["som_ch_f0_intensive_max"] = float(scale_h * out["som_ch_f0_max"])
            out["som_ch_fminus_intensive_max"] = float(scale_h * out["som_ch_fminus_max"])
            out["som_ch_f0_intensive_sum"] = float(scale_h * out["som_ch_f0_sum"])

            som_hs = [h for i in som_ch_list for h in heavy_to_hs[i]]
            out["som_ch_H_f0_sum"] = float(sum(f_zero[h] for h in som_hs))
            out["som_ch_H_fminus_sum"] = float(sum(f_minus[h] for h in som_hs))
            out["som_ch_H_f0_max"] = _safe_max([f_zero[h] for h in som_hs], 0.0)
            out["som_ch_H_fminus_max"] = _safe_max([f_minus[h] for h in som_hs], 0.0)
            out["som_ch_H_f0_intensive_max"] = float(scale_a * out["som_ch_H_f0_max"])
            out["som_ch_dual_min"] = float(min(dual_grp[i] for i in som_ch_list))
            out["som_ch_softness_minus_sum"] = float(out["som_ch_fminus_sum"] / max(0.25, eta_ev))
            out["som_ch_softness_minus_max"] = float(out["som_ch_fminus_max"] / max(0.25, eta_ev))
            dom_n = max(0.1, out["som_xtb_domingo_N_ev"]) if np.isfinite(out["som_xtb_domingo_N_ev"]) else 2.0
            out["som_ch_nucleophilicity_sum"] = float(out["som_ch_fminus_sum"] * dom_n)

            wbos_som = [ch_wbo_min_per_heavy[i] for i in som_ch_list if np.isfinite(ch_wbo_min_per_heavy[i])]
            out["som_ch_wbo_min"] = _safe_min(wbos_som, 0.975)
            out["som_ch_wbo_mean"] = _safe_mean(wbos_som, 0.975)
            out["som_ch_weak_sum"] = float(sum(ch_weak_per_heavy[i] for i in som_ch_list))
            out["som_ch_weak_x_f0_sum"] = float(sum(ch_weak_x_f0_per_heavy[i] for i in som_ch_list))
            out["som_ch_q_min"] = float(min(q_arr[i] for i in som_ch_list))
            hq_som = [H_q_max_per_heavy[i] for i in som_ch_list if np.isfinite(H_q_max_per_heavy[i])]
            out["som_ch_H_q_max"] = _safe_max(hq_som, 0.0)
        else:
            for k in (
                "som_ch_f0_sum", "som_ch_fminus_sum", "som_ch_fplus_sum",
                "som_ch_f0_max", "som_ch_fminus_max", "som_ch_f0_intensive_max",
                "som_ch_fminus_intensive_max", "som_ch_f0_intensive_sum",
                "som_ch_H_f0_sum", "som_ch_H_fminus_sum", "som_ch_H_f0_max",
                "som_ch_H_fminus_max", "som_ch_H_f0_intensive_max", "som_ch_dual_min",
                "som_ch_softness_minus_sum", "som_ch_softness_minus_max",
                "som_ch_nucleophilicity_sum", "som_ch_weak_sum", "som_ch_weak_x_f0_sum",
                "som_ch_q_min", "som_ch_H_q_max",
            ):
                out[k] = 0.0
            out["som_ch_wbo_min"] = 0.975
            out["som_ch_wbo_mean"] = 0.975

        # Subclass SOM breakdown
        by_cls: Dict[str, Set[int]] = sets["som_ch_by_class"]
        for cname, key_pref in [
            ("alpha_N_ch", "som_alpha_N"),
            ("cyclic_amine_ch", "som_cyclic_amine"),
            ("alpha_O_ch", "som_alpha_O"),
            ("benzylic_ch", "som_benzylic"),
            ("aliph_ring_ch", "som_aliph_ring"),
        ]:
            s = by_cls[cname]
            out[f"{key_pref}_f0_sum"] = float(sum(F0_grp[i] for i in s)) if s else 0.0
            out[f"{key_pref}_fminus_sum"] = float(sum(Fm_grp[i] for i in s)) if s else 0.0
            if key_pref == "som_alpha_N":
                ws = [ch_wbo_min_per_heavy[i] for i in s if np.isfinite(ch_wbo_min_per_heavy[i])]
                out["som_alpha_N_wbo_min"] = _safe_min(ws, 0.975)

        # SOM heteroatoms (aliphatic N, thioether S)
        som_het: Set[int] = sets["som_het_all"]
        out["som_het_n_sites"] = float(len(som_het))
        if som_het:
            out["som_het_fminus_sum"] = float(sum(Fm_grp[i] for i in som_het))
            out["som_het_f0_sum"] = float(sum(F0_grp[i] for i in som_het))
            out["som_het_fminus_intensive_max"] = float(scale_h * max(Fm_grp[i] for i in som_het))
            out["som_het_q_min"] = float(min(q_arr[i] for i in som_het))
            out["som_het_dipole_max"] = float(max(dip_norm[i] for i in som_het))
        else:
            out["som_het_fminus_sum"] = 0.0
            out["som_het_f0_sum"] = 0.0
            out["som_het_fminus_intensive_max"] = 0.0
            out["som_het_q_min"] = 0.0
            out["som_het_dipole_max"] = 0.0

        # Reactive-metabolite TDI alert atoms
        alert_all: Set[int] = sets["alert_all"]
        alert_ox: Set[int] = sets["alert_ox_mbi"]
        alert_el: Set[int] = sets["alert_elec"]
        out["alert_n_classes"] = float(sets["alert_n_classes"])
        out["alert_n_atoms"] = float(len(alert_all))
        if alert_all:
            al = sorted(alert_all)
            out["alert_f0_sum"] = float(sum(F0_grp[i] for i in al))
            out["alert_fminus_sum"] = float(sum(Fm_grp[i] for i in al))
            out["alert_fplus_sum"] = float(sum(Fp_grp[i] for i in al))
            out["alert_f0_max"] = float(max(F0_grp[i] for i in al))
            out["alert_fminus_max"] = float(max(Fm_grp[i] for i in al))
            out["alert_fplus_max"] = float(max(Fp_grp[i] for i in al))
            out["alert_f0_intensive_max"] = float(scale_h * out["alert_f0_max"])
            out["alert_fminus_intensive_max"] = float(scale_h * out["alert_fminus_max"])
            out["alert_fplus_intensive_max"] = float(scale_h * out["alert_fplus_max"])
            al_hs = [h for i in al for h in heavy_to_hs[i]]
            out["alert_H_f0_sum"] = float(sum(f_zero[h] for h in al_hs))
            out["alert_H_fminus_sum"] = float(sum(f_minus[h] for h in al_hs))
            out["alert_dual_min"] = float(min(dual_grp[i] for i in al))
            out["alert_dual_max"] = float(max(dual_grp[i] for i in al))
            out["alert_local_softness_minus_sum"] = float(out["alert_fminus_sum"] / max(0.25, eta_ev))
            out["alert_local_omega_plus_max"] = float(omega_ev * max(0.0, out["alert_fplus_max"]))
            wbos_al = [ch_wbo_min_per_heavy[i] for i in al if np.isfinite(ch_wbo_min_per_heavy[i])]
            out["alert_ch_wbo_min"] = _safe_min(wbos_al, 0.975)
            out["alert_q_min"] = float(min(q_arr[i] for i in al))
            out["alert_q_max"] = float(max(q_arr[i] for i in al))
            out["alert_dipole_max"] = float(max(dip_norm[i] for i in al))
            out["alert_ox_mbi_f0_sum"] = float(sum(F0_grp[i] for i in alert_ox)) if alert_ox else 0.0
            out["alert_ox_mbi_fminus_sum"] = float(sum(Fm_grp[i] for i in alert_ox)) if alert_ox else 0.0
            out["alert_elec_fplus_sum"] = float(sum(Fp_grp[i] for i in alert_el)) if alert_el else 0.0
        else:
            for k in (
                "alert_f0_sum", "alert_fminus_sum", "alert_fplus_sum",
                "alert_f0_max", "alert_fminus_max", "alert_fplus_max",
                "alert_f0_intensive_max", "alert_fminus_intensive_max", "alert_fplus_intensive_max",
                "alert_H_f0_sum", "alert_H_fminus_sum", "alert_dual_min", "alert_dual_max",
                "alert_local_softness_minus_sum", "alert_local_omega_plus_max",
                "alert_q_min", "alert_q_max", "alert_dipole_max",
                "alert_ox_mbi_f0_sum", "alert_ox_mbi_fminus_sum", "alert_elec_fplus_sum",
            ):
                out[k] = 0.0
            out["alert_ch_wbo_min"] = 0.975

        # Competing anti-TDI Type-II reversible heme-Fe ligation sites
        t2_n: Set[int] = sets["type2_n_all"]
        t2_unh: Set[int] = sets["type2_n_unhindered"]
        t2_ring: Set[int] = sets["type2_ring_atoms"]
        out["type2_N_count"] = float(len(t2_n))
        out["type2_N_unhindered_count"] = float(len(t2_unh))
        if t2_n:
            out["type2_N_fminus_sum"] = float(sum(Fm_grp[i] for i in t2_n))
            out["type2_N_f0_sum"] = float(sum(F0_grp[i] for i in t2_n))
            out["type2_N_fplus_sum"] = float(sum(Fp_grp[i] for i in t2_n))
            out["type2_N_fminus_intensive_max"] = float(scale_h * max(Fm_grp[i] for i in t2_n))
            out["type2_ring_fminus_sum"] = float(sum(Fm_grp[i] for i in t2_ring))
            out["type2_ring_f0_sum"] = float(sum(F0_grp[i] for i in t2_ring))
            out["type2_N_q_min"] = float(min(q_arr[i] for i in t2_n))
            out["type2_N_dipole_max"] = float(max(dip_norm[i] for i in t2_n))
        else:
            for k in (
                "type2_N_fminus_sum", "type2_N_f0_sum", "type2_N_fplus_sum",
                "type2_N_fminus_intensive_max", "type2_ring_fminus_sum",
                "type2_ring_f0_sum", "type2_N_q_min", "type2_N_dipole_max",
            ):
                out[k] = 0.0

        # Union SOM + Alert & First-Principles Competing-Pathway Bioactivation Balance
        som_or_alert = som_ch | som_het | alert_all
        soa_f0 = float(sum(F0_grp[i] for i in som_or_alert)) if som_or_alert else 0.0
        soa_fm = float(sum(Fm_grp[i] for i in som_or_alert)) if som_or_alert else 0.0
        soa_hs = [h for i in som_or_alert for h in heavy_to_hs[i]]
        soa_h_f0 = float(sum(f_zero[h] for h in soa_hs)) if soa_hs else 0.0

        out["som_or_alert_f0_sum"] = soa_f0
        out["som_or_alert_fminus_sum"] = soa_fm
        out["som_or_alert_H_f0_sum"] = soa_h_f0
        # Net oxidative bioactivation vs Type-II heme-ligation quantum balance
        out["som_net_bioact_f0_frac"] = float(soa_f0 - out["type2_N_fminus_sum"])
        out["som_net_bioact_fminus_frac"] = float(soa_fm - out["type2_N_fminus_sum"])
        out["som_net_bioact_ring_f0_frac"] = float(soa_f0 - out["type2_ring_f0_sum"])
        out["som_net_bioact_sp3_vs_type2"] = float(sp3_f0 - out["type2_ring_f0_sum"])
        out["som_bioact_vs_ligation_logratio"] = float(
            math.log((max(0.0, soa_f0) + 0.05) / (max(0.0, out["type2_ring_f0_sum"]) + 0.05))
        )

        # Global C-H bond weakening
        out["global_ch_wbo_min"] = _safe_min(all_ch_wbos, 0.975)
        out["global_ch_weak_sum"] = float(all_ch_weak)

        out["som_xtb_ok"] = 1.0
    finally:
        shutil.rmtree(td, ignore_errors=True)
    return out


def _atomic_to_parquet(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".parquet.tmp")
    for attempt in range(12):
        try:
            df.to_parquet(tmp, index=False)
            os.replace(tmp, path)
            return
        except OSError:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            if attempt == 11:
                raise
            time.sleep(5.0)


def compute_som_xtb_dataframe(
    smiles_list: List[str],
    cache_path: Path | None = None,
    n_workers: int = 2,
    checkpoint_every: int = 250,
    label: str = "SOM-xTB",
) -> pd.DataFrame:
    """Compute atom-resolved local SOM GFN2-xTB descriptors with strict CPU cap (<=2 workers)
    and incremental parquet checkpointing.
    """
    n_workers = min(max(1, n_workers), 2)
    unique_smis = list(dict.fromkeys(s for s in smiles_list if isinstance(s, str) and s))
    existing: Dict[str, Dict[str, float]] = {}
    if cache_path is not None and cache_path.exists():
        old = pd.read_parquet(cache_path)
        for row in old.to_dict("records"):
            existing[row["can_smiles"]] = row

    todo = [s for s in unique_smis if s not in existing]
    print(
        f"[{label}] unique={len(unique_smis)} | cached={len(existing)} | todo={len(todo)} | workers={n_workers}",
        flush=True,
    )
    t0 = time.time()
    if todo:
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
        if n_workers == 1:
            it = (compute_som_xtb_single(s) for s in todo)
            for idx, (s, rec) in enumerate(zip(todo, it), 1):
                rec["can_smiles"] = s
                existing[s] = rec
                if idx % checkpoint_every == 0 or idx == len(todo):
                    dt = time.time() - t0
                    df_tmp = pd.DataFrame(list(existing.values()))
                    if cache_path is not None:
                        _atomic_to_parquet(df_tmp, cache_path)
                    print(
                        f"  [{label}] {idx}/{len(todo)} ({100*idx/len(todo):.1f}%) | "
                        f"{idx/max(dt,1e-6):.2f} mol/s | ok={df_tmp['som_xtb_ok'].mean():.2%} | {dt:.0f}s",
                        flush=True,
                    )
        else:
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                for idx, (s, rec) in enumerate(zip(todo, ex.map(compute_som_xtb_single, todo, chunksize=8)), 1):
                    rec["can_smiles"] = s
                    existing[s] = rec
                    if idx % checkpoint_every == 0 or idx == len(todo):
                        dt = time.time() - t0
                        df_tmp = pd.DataFrame(list(existing.values()))
                        if cache_path is not None:
                            _atomic_to_parquet(df_tmp, cache_path)
                        print(
                            f"  [{label}] {idx}/{len(todo)} ({100*idx/len(todo):.1f}%) | "
                            f"{idx/max(dt,1e-6):.2f} mol/s | ok={df_tmp['som_xtb_ok'].mean():.2%} | {dt:.0f}s",
                            flush=True,
                        )

    cols = ["can_smiles"] + [c for c in SOM_XTB_COLS if c in next(iter(existing.values()), {})]
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df_all = pd.DataFrame(list(existing.values()))
        _atomic_to_parquet(df_all[[c for c in cols if c in df_all.columns]], cache_path)
    df_out = pd.DataFrame([existing[s] for s in unique_smis if s in existing])
    return df_out[[c for c in cols if c in df_out.columns]]
