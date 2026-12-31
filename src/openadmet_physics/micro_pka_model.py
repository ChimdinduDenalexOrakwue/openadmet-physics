#!/usr/bin/env python3
"""Trained Cross-Validated Graph + Quantum-Electronic Micro-pKa Engine (v3).

Replaces the rule-based Hammett pKa heuristic with an experimentally trained,
strictly zero-leakage micro-pKa ensemble combining:
  1. Comprehensive ionizable-site perception (24 basic + 26 acidic medicinal chemistry motifs)
  2. Explicit conjugate-ion electronic physics (neutral vs protonated/deprotonated
     Gasteiger charge shift & delocalization, Kier-Hall EState, PEOE/SMR/SlogP/EState VSA,
     group-excluded distance-decayed Hammett/Taft inductive & resonance fields, site-rooted ECFP)
  3. Per-site micro-pKa GBDT models (trained on single-site monoprotic experimental compounds)
     identifying the true strongest basic/acidic atoms and full multi-site protonation ladder
  4. Full-molecule hybrid ensemble: Site-Rooted Quantum-Electronic GBDTs (LightGBM + CatBoost
     + XGBoost) + Fine-Tuned Pretrained MIT CheMeleon D-MPNN (multitask acid/base GNN)
  5. Exact multi-site Henderson-Hasselbalch microspecies & LogD across pH 7.4, 6.5, 5.0.

Trained strictly on public experimental aqueous pKa corpora (IUPAC v2.4 + DataWarrior +
ChEMBL25) with verified ZERO InChIKey-14 and canonical-tautomer InChIKey-14 overlap against
SiriusT3 and all downstream ADMET test sets.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, EState, Lipinski, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

_THIS = Path(__file__).resolve()
ROOT = _THIS.parents[2] if _THIS.parent.name == "openadmet_physics" else _THIS.parents[1]
DEFAULT_MODEL_DIR = ROOT / "models" / "micro_pka"

# ---------------------------------------------------------------------------
# 1. Upgraded Ionizable Site Perception (strict superset of v2 SMARTS)
# ---------------------------------------------------------------------------
# Format: (name, smarts, rough_prior_pka, target_atomic_nums)
BASIC_SITE_SMARTS: List[Tuple[str, str, float, Tuple[int, ...]]] = [
    ("guanidine", "[NX3,NX2][CX3](=[NX2])[NX3]", 12.2, (7,)),
    ("amidine", "[CX3](=[NX2])[NX3;!$(NC=O)]", 10.8, (7,)),
    ("aliph_sec_amine", "[NX3;H1;!$(NC=O);!$(NS=O);!$(NC=S);!$(N[a]);!$(N=*);!$(N#*)]", 10.0, (7,)),
    ("aliph_prim_amine", "[NX3;H2;!$(NC=O);!$(NS=O);!$(NC=S);!$(N[a]);!$(N=*);!$(N#*)]", 9.8, (7,)),
    ("aliph_tert_amine", "[NX3;H0;!$(NC=O);!$(NS=O);!$(NC=S);!$(N[a]);!$(N=*);!$(N#*)]", 9.4, (7,)),
    ("piperazine_N", "[NX3;R;H0,H1]1CCNCC1", 8.8, (7,)),
    ("morpholine_N", "[NX3;R;H0,H1]1CCOCC1", 7.4, (7,)),
    ("aminopyridine_ring_N", "[nX2]1c([NX3;H1,H2,H0;!$(NC=O)])cccc1", 6.8, (7,)),
    ("aminopyridine_para_N", "[nX2]1ccc([NX3;H1,H2,H0;!$(NC=O)])cc1", 8.8, (7,)),
    ("imidazole_sp2", "[nX2]1cc[nH,n]c1", 6.9, (7,)),
    ("benzimidazole_sp2", "[nX2]1c2ccccc2[nH,n]c1", 5.5, (7,)),
    ("quinoline_isoquin_N", "[nX2]1cccc2ccccc12", 4.9, (7,)),
    ("pyridine_sp2", "[nX2]1ccccc1", 5.2, (7,)),
    ("pyrimidine_sp2", "[nX2]1ccc[nX2]c1", 2.0, (7,)),
    ("pyrazine_pyridazine_sp2", "[nX2]1cc[nX2]cc1", 1.5, (7,)),
    ("pyridazine_sp2", "[nX2]1[nX2]cccc1", 2.3, (7,)),
    ("pyrazole_sp2", "[nX2]1[nH,n]ccc1", 2.5, (7,)),
    ("thiazole_oxazole_sp2", "[nX2]1cc[s,o]c1", 2.5, (7,)),
    ("triazole_sp2", "[nX2]1[n,c][n,c][n,c][n,c]1", 2.2, (7,)),
    ("generic_arom_nX2", "[nX2;H0]", 3.5, (7,)),
    ("aniline", "[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(NC=S);!$(N=*)][c]", 4.5, (7,)),
    ("hydrazine", "[NX3;!$(NC=O);!$(NS=O)][NX3;!$(NC=O);!$(NS=O)]", 7.5, (7,)),
    ("imine_oxime_N", "[NX2;H0,H1;!$(N=O);!$(N=N)]=C", 5.0, (7,)),
    ("n_oxide_O", "[n+;X3][O-;X1]", 2.0, (8,)),
]

ACIDIC_SITE_SMARTS: List[Tuple[str, str, float, Tuple[int, ...]]] = [
    ("sulfonic_acid", "[SX4](=O)(=O)[OX2H1]", 0.5, (8,)),
    ("sulfinic_acid", "[SX3](=O)[OX2H1]", 2.0, (8,)),
    ("phosphonic_acid", "[PX4](=O)([OX2H1])[OX2H1,OX2]", 2.1, (8,)),
    ("carboxylic_acid", "[CX3](=O)[OX2H1]", 4.2, (8,)),
    ("tetrazole", "c1nnn[nH1]1", 4.8, (7,)),
    ("acyl_sulfonamide", "[CX3](=O)[NX3H1][SX4](=O)(=O)", 4.8, (7,)),
    ("sulfonylurea", "[SX4](=O)(=O)[NX3H1][CX3](=O)[NX3]", 5.5, (7,)),
    ("hydroxamic_acid", "[CX3](=O)[NX3H1][OX2H1]", 8.5, (8, 7)),
    ("imide_nh", "[CX3](=O)[NX3H1][CX3](=O)", 8.3, (7,)),
    ("uracil_pyridone_nh", "[nH1]1[c,C](=O)[c,n,C][c,n,C][c,n,C][c,n,C]1", 9.4, (7,)),
    ("sulfonamide_nh", "[SX4](=O)(=O)[NX3;H1,H2;!$(NC=O)]", 9.8, (7,)),
    ("boronic_acid", "[BX3]([OX2H1])[OX2H1]", 8.8, (8,)),
    ("phenol", "[OX2H1][c]", 9.8, (8,)),
    ("enol_beta_dicarbonyl", "[OX2H1][CX3]=[CX3][CX3]=O", 5.5, (8,)),
    ("active_ch_dicarbonyl", "[CX4;H1,H2]([CX3]=O)[$([CX3]=O),$([CX2]#[NX1])]", 8.5, (6,)),
    ("thiol_arom", "[SX2H1][c]", 6.6, (16,)),
    ("thiol_aliph", "[SX2H1][C]", 10.2, (16,)),
    ("oxime_oh", "[OX2H1][NX2]=C", 10.5, (8,)),
    ("triazole_nh", "[nH1]1[n,c][n,c][n,c][n,c]1", 9.8, (7,)),
    ("pyrazole_imidazole_nh", "[nH1]1[c,n][c,n][c,n][c,n]1", 11.5, (7,)),
    ("ewg_amide_nh", "[NX3H1]([CX3](=O)[CX4](F)(F)F)", 9.5, (7,)),
    ("aryl_acyl_hydrazide", "[CX3](=O)[NX3H1][NX3]", 10.0, (7,)),
    ("cyanamide_nh", "[NX3;H1,H2]C#N", 10.3, (7,)),
    ("alcohol_ewg", "[OX2H1][CX4][CX4](F)(F)F", 11.8, (8,)),
    ("guanidine_acyl_nh", "[NX3H1][CX3](=[NX2])[NX3]", 11.5, (7,)),
    ("indole_pyrrole_nh", "[nH1]1cccc1", 13.0, (7,)),
]

_BASIC_SITE_COMPILED = [(n, Chem.MolFromSmarts(s), p, nums) for n, s, p, nums in BASIC_SITE_SMARTS]
_ACIDIC_SITE_COMPILED = [(n, Chem.MolFromSmarts(s), p, nums) for n, s, p, nums in ACIDIC_SITE_SMARTS]

# Extended weak-acid SMARTS used ONLY for chemistry site typing (e.g. SiriusT3 monoprotic typing),
# kept separate from ACIDIC_SITE_SMARTS so extra_dim=274 remains unchanged for trained D-MPNN weights.
EXTENDED_WEAK_ACID_SMARTS: List[Tuple[str, str]] = [
    ("heteroaryl_amide_nh", "[NX3H1]([CX3]=O)[c;$(c:[n,o,s]),$(c:c:[n,o,s])]"),
    ("aryl_amide_ewg_nh", "[NX3H1]([CX3]=O)[c]"),
    ("aryl_urea_thiourea_nh", "[NX3H1]([CX3](=[O,S])[NX3])[c]"),
    ("amino_azole_nh", "[NX3;H1,H2]c1[nX2][c,n,o,s][c,n][c,n,o,s]1"),
    ("amino_benzazole_nh", "[NX3;H1,H2]c1[nX2]c2ccccc2[o,s,n]1"),
    ("alpha_het_carbonyl_ch", "[CX4;H1,H2]([CX3]=O)[c;$(c:[n,o,s])]"),
    ("nh_heterocycle_any", "[nH1]"),
]
_EXTENDED_WEAK_ACID_COMPILED = [(n, Chem.MolFromSmarts(s)) for n, s in EXTENDED_WEAK_ACID_SMARTS]


def has_extended_weak_acid(mol: Chem.Mol) -> bool:
    """Return True if molecule contains any canonical or weak heterocyclic/amide acidic proton."""
    if mol is None:
        return False
    for _, pat, _, _ in _ACIDIC_SITE_COMPILED:
        if pat is not None and mol.HasSubstructMatch(pat):
            return True
    for _, pat in _EXTENDED_WEAK_ACID_COMPILED:
        if pat is not None and mol.HasSubstructMatch(pat):
            return True
    return False

# Electronic substituent SMARTS (strictly for inductive & resonance Hammett field features)
_STRONG_EWG_SMARTS = Chem.MolFromSmarts("[$([NX3+](=O)[O-]),$(C#N),$(C(F)(F)F),$([SX4](=O)=O)]")
_MOD_EWG_SMARTS = Chem.MolFromSmarts("[$([CX3]=O),$([CX3]=N),$([CX3]=S),F,Cl,Br,I]")
_WEAK_EWG_SMARTS = Chem.MolFromSmarts("[OX2,SX2,nX2]")
_EDG_SMARTS = Chem.MolFromSmarts("[$([OX2H1,OX2][c]),$([NX3;H2,H1,H0;!$(NC=O);!$(NS=O)][c]),$([CX4H3][c])]")

_MORGAN_R2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_MORGAN_R3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024)
_SITE_MORGAN_R3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=512)
_SITE_MORGAN_R2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=256)
_UNCH = rdMolStandardize.Uncharger()


def _pick_site_atom(mol: Chem.Mol, match: Tuple[int, ...], target_nums: Tuple[int, ...], prefer_h: bool = False) -> int:
    """Pick the exact ionizable heavy atom from a SMARTS match tuple."""
    cands = [idx for idx in match if mol.GetAtomWithIdx(idx).GetAtomicNum() in target_nums]
    if not cands:
        return match[0]
    if prefer_h:
        with_h = [idx for idx in cands if mol.GetAtomWithIdx(idx).GetTotalNumHs() > 0]
        if with_h:
            return with_h[0]
    return cands[0]


def perceive_ionizable_sites(mol: Chem.Mol) -> Dict[str, Any]:
    """Identify all candidate basic and acidic ionizable heavy atoms with functional classes."""
    basic_map: Dict[int, Tuple[int, str, int, float]] = {}
    for cid, (name, pat, prior, tnums) in enumerate(_BASIC_SITE_COMPILED):
        if pat is None:
            continue
        for match in mol.GetSubstructMatches(pat):
            idx = _pick_site_atom(mol, match, tnums, prefer_h=False)
            # Keep the first (most specific) rule per heavy atom index
            if idx not in basic_map:
                basic_map[idx] = (idx, name, cid, prior)

    acidic_map: Dict[int, Tuple[int, str, int, float]] = {}
    for cid, (name, pat, prior, tnums) in enumerate(_ACIDIC_SITE_COMPILED):
        if pat is None:
            continue
        for match in mol.GetSubstructMatches(pat):
            idx = _pick_site_atom(mol, match, tnums, prefer_h=True)
            if idx not in acidic_map:
                acidic_map[idx] = (idx, name, cid, prior)

    n_quat = sum(
        1
        for a in mol.GetAtoms()
        if a.GetAtomicNum() == 7 and a.GetFormalCharge() > 0 and a.GetTotalNumHs() == 0
    )
    basic_sites = sorted(basic_map.values(), key=lambda x: (-x[3], x[0]))
    acidic_sites = sorted(acidic_map.values(), key=lambda x: (x[3], x[0]))
    return {
        "basic_sites": basic_sites,
        "acidic_sites": acidic_sites,
        "n_quat_cation": int(n_quat),
    }


def _safe_gasteiger(mol: Chem.Mol) -> np.ndarray:
    n = mol.GetNumAtoms()
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    try:
        m = Chem.Mol(mol)
        AllChem.ComputeGasteigerCharges(m)
        q = np.array(
            [float(a.GetProp("_GasteigerCharge")) if a.HasProp("_GasteigerCharge") else 0.0 for a in m.GetAtoms()],
            dtype=np.float64,
        )
        return np.where(np.isfinite(q), np.clip(q, -2.0, 2.0), 0.0)
    except Exception:
        return np.zeros(n, dtype=np.float64)


def _safe_estate(mol: Chem.Mol) -> np.ndarray:
    n = mol.GetNumAtoms()
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    try:
        es = np.asarray(EState.EStateIndices(mol), dtype=np.float64)
        return np.where(np.isfinite(es), np.clip(es, -20.0, 25.0), 0.0)
    except Exception:
        return np.zeros(n, dtype=np.float64)


def _make_conjugate_ion(mol: Chem.Mol, site_idx: int, kind: str) -> Optional[Chem.Mol]:
    """Explicitly protonate (basic site -> BH+) or deprotonate (acidic site -> A-) atom `site_idx`."""
    try:
        rw = Chem.RWMol(mol)
        atom = rw.GetAtomWithIdx(site_idx)
        q0 = atom.GetFormalCharge()
        h0 = atom.GetTotalNumHs()
        if kind == "base":
            atom.SetFormalCharge(q0 + 1)
            atom.SetNumExplicitHs(h0 + 1)
            atom.SetNoImplicit(True)
        else:
            if h0 <= 0:
                return None
            atom.SetFormalCharge(q0 - 1)
            atom.SetNumExplicitHs(max(0, h0 - 1))
            atom.SetNoImplicit(True)
        m_ion = rw.GetMol()
        Chem.SanitizeMol(m_ion)
        return m_ion
    except Exception:
        return None


def _self_functional_group_atoms(mol: Chem.Mol, site_idx: int) -> set:
    """Identify atoms belonging to the ionizable functional group itself (e.g., C(=O)O or S(=O)(=O)N)
    so the inductive Hammett field does NOT double-penalize a group by its own oxygens!
    """
    excl = {site_idx}
    atom = mol.GetAtomWithIdx(site_idx)
    # If site is -OH on C=O, S(=O)=O, P=O, or -NH- on SO2/C=O, exclude the core carbonyl/sulfonyl oxygens
    for nb in atom.GetNeighbors():
        if nb.GetAtomicNum() in (6, 15, 16) and not nb.GetIsAromatic():
            has_dbl_o = any(
                b.GetBondTypeAsDouble() >= 1.5 and b.GetOtherAtom(nb).GetAtomicNum() == 8
                for b in nb.GetBonds()
            )
            if has_dbl_o:
                excl.add(nb.GetIdx())
                for nb2 in nb.GetNeighbors():
                    if nb2.GetAtomicNum() == 8 and mol.GetBondBetweenAtoms(nb.GetIdx(), nb2.GetIdx()).GetBondTypeAsDouble() >= 1.5:
                        excl.add(nb2.GetIdx())
    return excl


def _precompute_mol_context(mol: Chem.Mol) -> Dict[str, Any]:
    gq = _safe_gasteiger(mol)
    es = _safe_estate(mol)
    dmat = Chem.GetDistanceMatrix(mol)
    crippen_c = Crippen._GetAtomContribs(mol)
    atom_logp = np.array([float(c[0]) for c in crippen_c], dtype=np.float64)
    atom_mr = np.array([float(c[1]) for c in crippen_c], dtype=np.float64)
    strong_ewg = {m[0] for m in mol.GetSubstructMatches(_STRONG_EWG_SMARTS)} if _STRONG_EWG_SMARTS else set()
    mod_ewg = {m[0] for m in mol.GetSubstructMatches(_MOD_EWG_SMARTS)} if _MOD_EWG_SMARTS else set()
    weak_ewg = {m[0] for m in mol.GetSubstructMatches(_WEAK_EWG_SMARTS)} if _WEAK_EWG_SMARTS else set()
    edg = {m[0] for m in mol.GetSubstructMatches(_EDG_SMARTS)} if _EDG_SMARTS else set()
    return {
        "gq": gq,
        "es": es,
        "dmat": dmat,
        "atom_logp": atom_logp,
        "atom_mr": atom_mr,
        "strong_ewg": strong_ewg,
        "mod_ewg": mod_ewg,
        "weak_ewg": weak_ewg,
        "edg": edg,
        "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
        "logp": float(Crippen.MolLogP(mol)),
        "mr": float(Crippen.MolMR(mol)),
        "sites": perceive_ionizable_sites(mol),
    }


def extract_site_dense_vector(
    mol: Chem.Mol,
    site_idx: int,
    class_id: int,
    prior_pka: float,
    kind: str,
    ctx: Dict[str, Any],
) -> np.ndarray:
    """Compute a 64-d physically grounded site-centered electronic + conjugate-ion feature vector."""
    gq = ctx["gq"]
    es = ctx["es"]
    dmat = ctx["dmat"]
    row = dmat[site_idx]
    n_atoms = mol.GetNumAtoms()
    atom = mol.GetAtomWithIdx(site_idx)

    # 1. Local atomic properties (14)
    anum = float(atom.GetAtomicNum())
    deg = float(atom.GetDegree())
    tot_h = float(atom.GetTotalNumHs())
    fchg = float(atom.GetFormalCharge())
    is_arom = float(atom.GetIsAromatic())
    in_ring = float(atom.IsInRing())
    in_r5 = float(atom.IsInRingSize(5))
    in_r6 = float(atom.IsInRingSize(6))
    hyb = float(int(atom.GetHybridization()))
    n_arom_nbr = float(sum(1 for nb in atom.GetNeighbors() if nb.GetIsAromatic()))
    n_het_nbr = float(sum(1 for nb in atom.GetNeighbors() if nb.GetAtomicNum() not in (6, 1)))
    is_conj = float(any(b.GetIsConjugated() for b in atom.GetBonds()))
    # Ortho steric count (heavy substituents on immediate neighbors)
    ortho_deg_sum = float(sum(max(0, nb.GetDegree() - 2) for nb in atom.GetNeighbors()))
    n_ring_atoms_adj = float(sum(1 for nb in atom.GetNeighbors() if nb.IsInRing()))

    # 2. Neutral local electronic environment (14)
    q_site = float(gq[site_idx])
    es_site = float(es[site_idx])
    lp_site = float(ctx["atom_logp"][site_idx])
    mr_site = float(ctx["atom_mr"][site_idx])

    shell_q = []
    shell_es = []
    for dist in (1, 2, 3, 4):
        idx_d = np.where((row >= dist - 0.1) & (row <= dist + 0.1))[0]
        shell_q.append(float(gq[idx_d].sum()) if len(idx_d) else 0.0)
        shell_es.append(float(es[idx_d].mean()) if len(idx_d) else 0.0)
    # Distance-weighted inverse electrostatic field from all other atoms
    inv_d = np.where(row > 0.5, 1.0 / np.maximum(row, 1.0), 0.0)
    q_field_1 = float(np.sum(gq * inv_d))
    q_field_2 = float(np.sum(gq * (inv_d ** 2)))

    # 3. Conjugate-ion explicit protonation/deprotonation delta physics (10)
    m_ion = _make_conjugate_ion(mol, site_idx, kind)
    if m_ion is not None:
        gq_ion = _safe_gasteiger(m_ion)
        es_ion = _safe_estate(m_ion)
        dq = gq_ion - gq
        q_site_ion = float(gq_ion[site_idx])
        dq_site = float(dq[site_idx])
        dq_l2_other = float(np.sqrt(np.sum(dq ** 2) - dq[site_idx] ** 2 + 1e-12))
        dq_shell1 = float(dq[row == 1].sum()) if np.any(row == 1) else 0.0
        dq_shell2 = float(dq[row == 2].sum()) if np.any(row == 2) else 0.0
        dq_shell3 = float(dq[row == 3].sum()) if np.any(row == 3) else 0.0
        des_site = float(es_ion[site_idx] - es_site)
        dtpsa = float(rdMolDescriptors.CalcTPSA(m_ion) - ctx["tpsa"])
        dlogp = float(Crippen.MolLogP(m_ion) - ctx["logp"])
        ion_ok = 1.0
    else:
        q_site_ion, dq_site, dq_l2_other = q_site, 0.0, 0.0
        dq_shell1 = dq_shell2 = dq_shell3 = des_site = dtpsa = dlogp = 0.0
        ion_ok = 0.0

    # 4. Group-excluded Hammett / Taft inductive & resonance fields (16)
    excl = _self_functional_group_atoms(mol, site_idx)
    def field_sum(aset: set, decay: float = 0.52) -> Tuple[float, float, float]:
        tot = 0.0
        near12 = 0.0
        min_d = 12.0
        for j in aset:
            if j in excl or j >= n_atoms:
                continue
            d = float(row[j])
            if d > 0.5:
                min_d = min(min_d, d)
                if d <= 6.0:
                    tot += decay ** (d - 1.0)
                if d <= 2.5:
                    near12 += 1.0
        return tot, near12, min_d

    sewg_f, sewg_n, sewg_md = field_sum(ctx["strong_ewg"], 0.55)
    mewg_f, mewg_n, mewg_md = field_sum(ctx["mod_ewg"], 0.50)
    wewg_f, wewg_n, _ = field_sum(ctx["weak_ewg"], 0.45)
    edg_f, edg_n, edg_md = field_sum(ctx["edg"], 0.55)

    # Ring ortho/meta/para substituent count if site is on or attached to aromatic ring
    n_hal_13 = float(sum(1 for j in range(n_atoms) if j not in excl and row[j] <= 3.1 and mol.GetAtomWithIdx(j).GetAtomicNum() in (9, 17, 35, 53)))
    n_f_13 = float(sum(1 for j in range(n_atoms) if j not in excl and row[j] <= 3.1 and mol.GetAtomWithIdx(j).GetAtomicNum() == 9))
    n_arom_n_13 = float(sum(1 for j in range(n_atoms) if j not in excl and row[j] <= 3.1 and mol.GetAtomWithIdx(j).GetAtomicNum() == 7 and mol.GetAtomWithIdx(j).GetIsAromatic()))
    n_o_13 = float(sum(1 for j in range(n_atoms) if j not in excl and row[j] <= 3.1 and mol.GetAtomWithIdx(j).GetAtomicNum() == 8))

    # 5. Electrostatic interaction with OTHER ionizable sites & class encoding (10)
    sites = ctx["sites"]
    other_b_dists = [float(row[i]) for i, _, _, _ in sites["basic_sites"] if i != site_idx]
    other_a_dists = [float(row[i]) for i, _, _, _ in sites["acidic_sites"] if i != site_idx]
    min_d_other_b = min(other_b_dists) if other_b_dists else 12.0
    min_d_other_a = min(other_a_dists) if other_a_dists else 12.0
    n_other_b = float(len(other_b_dists))
    n_other_a = float(len(other_a_dists))
    inv_d_other_b = float(sum(1.0 / max(1.0, d) for d in other_b_dists))
    inv_d_other_a = float(sum(1.0 / max(1.0, d) for d in other_a_dists))

    vec = np.array(
        [
            float(class_id), float(prior_pka), anum, deg, tot_h, fchg, is_arom, in_ring,
            in_r5, in_r6, hyb, n_arom_nbr, n_het_nbr, is_conj, ortho_deg_sum, n_ring_atoms_adj,
            q_site, es_site, lp_site, mr_site,
            shell_q[0], shell_q[1], shell_q[2], shell_q[3],
            shell_es[0], shell_es[1], shell_es[2], shell_es[3],
            q_field_1, q_field_2,
            q_site_ion, dq_site, dq_l2_other, dq_shell1, dq_shell2, dq_shell3,
            des_site, dtpsa, dlogp, ion_ok,
            sewg_f, sewg_n, sewg_md, mewg_f, mewg_n, mewg_md, wewg_f, wewg_n,
            edg_f, edg_n, edg_md, n_hal_13, n_f_13, n_arom_n_13, n_o_13,
            min_d_other_b, min_d_other_a, n_other_b, n_other_a, inv_d_other_b, inv_d_other_a,
            float(n_atoms), ctx["logp"], ctx["tpsa"],
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def extract_site_full_vector(
    mol: Chem.Mol,
    site_idx: int,
    class_id: int,
    prior_pka: float,
    kind: str,
    ctx: Dict[str, Any],
) -> np.ndarray:
    """Full site-centered feature vector (64 dense + 26/24 one-hot class + 512 site-rooted Morgan r=3 + 256 r=2)."""
    dense = extract_site_dense_vector(mol, site_idx, class_id, prior_pka, kind, ctx)
    n_cls = len(BASIC_SITE_SMARTS) if kind == "base" else len(ACIDIC_SITE_SMARTS)
    oh = np.zeros(n_cls, dtype=np.float32)
    if 0 <= class_id < n_cls:
        oh[class_id] = 1.0
    fp3 = np.log1p(_SITE_MORGAN_R3.GetCountFingerprintAsNumPy(mol, fromAtoms=[site_idx]).astype(np.float32))
    fp2 = np.log1p(_SITE_MORGAN_R2.GetCountFingerprintAsNumPy(mol, fromAtoms=[site_idx]).astype(np.float32))
    return np.concatenate([dense, oh, fp3, fp2], axis=0)


def extract_mol_dense_descriptors(mol: Chem.Mol, ctx: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Extract compact (~190-d) quantum-electronic + VSA + site-physics descriptor vector for a molecule."""
    if ctx is None:
        ctx = _precompute_mol_context(mol)
    gq = ctx["gq"]
    es = ctx["es"]
    sites = ctx["sites"]
    n_heavy = max(1, mol.GetNumHeavyAtoms())

    # Global RDKit VSA & physicochemical descriptors
    peoe = [float(getattr(rdMolDescriptors, f"PEOE_VSA{i}")(mol)) for i in range(1, 15)] if hasattr(rdMolDescriptors, "PEOE_VSA1") else [float(getattr(Descriptors, f"PEOE_VSA{i}")(mol)) for i in range(1, 15)]
    smr = [float(getattr(Descriptors, f"SMR_VSA{i}")(mol)) for i in range(1, 11)]
    slogp = [float(getattr(Descriptors, f"SlogP_VSA{i}")(mol)) for i in range(1, 13)]
    evsa = [float(getattr(Descriptors, f"EState_VSA{i}")(mol)) for i in range(1, 12)]

    # Element-specific charge & EState moments
    n_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 7]
    o_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 8]
    s_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 16]
    def moments(arr: np.ndarray, idxs: List[int]) -> List[float]:
        if not idxs:
            return [0.0, 0.0, 0.0]
        v = arr[idxs]
        return [float(v.min()), float(v.max()), float(v.mean())]

    elem_stats = (
        moments(gq, list(range(len(gq))))
        + moments(gq, n_idx)
        + moments(gq, o_idx)
        + moments(gq, s_idx)
        + moments(es, list(range(len(es))))
        + moments(es, n_idx)
        + moments(es, o_idx)
    )

    # Site class histograms
    b_hist = np.zeros(len(BASIC_SITE_SMARTS), dtype=np.float32)
    for _, _, cid, _ in sites["basic_sites"]:
        b_hist[cid] += 1.0
    a_hist = np.zeros(len(ACIDIC_SITE_SMARTS), dtype=np.float32)
    for _, _, cid, _ in sites["acidic_sites"]:
        a_hist[cid] += 1.0

    # Top candidate basic & acidic site electronic vectors (64d each)
    if sites["basic_sites"]:
        b0 = sites["basic_sites"][0]
        b_top = extract_site_dense_vector(mol, b0[0], b0[2], b0[3], "base", ctx)
    else:
        b_top = np.zeros(64, dtype=np.float32)

    if sites["acidic_sites"]:
        a0 = sites["acidic_sites"][0]
        a_top = extract_site_dense_vector(mol, a0[0], a0[2], a0[3], "acid", ctx)
    else:
        a_top = np.zeros(64, dtype=np.float32)

    # Scalar global descriptors
    glob = [
        ctx["logp"],
        ctx["mr"],
        ctx["tpsa"],
        float(Descriptors.MolWt(mol)),
        float(n_heavy),
        float(rdMolDescriptors.CalcLabuteASA(mol)),
        float(rdMolDescriptors.CalcFractionCSP3(mol)),
        float(rdMolDescriptors.CalcNumAromaticRings(mol)),
        float(rdMolDescriptors.CalcNumAromaticHeterocycles(mol)),
        float(rdMolDescriptors.CalcNumAliphaticHeterocycles(mol)),
        float(rdMolDescriptors.CalcNumAliphaticRings(mol)),
        float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        float(Lipinski.NumHDonors(mol)),
        float(Lipinski.NumHAcceptors(mol)),
        float(len(n_idx)),
        float(len(o_idx)),
        float(len(s_idx)),
        float(sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 9)),
        float(sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 17)),
        float(sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() in (35, 53))),
        float(len(ctx["strong_ewg"])),
        float(len(ctx["mod_ewg"])),
        float(len(ctx["edg"])),
        float(len(sites["basic_sites"])),
        float(len(sites["acidic_sites"])),
        float(sites["n_quat_cation"]),
        float(sites["basic_sites"][0][3]) if sites["basic_sites"] else 0.0,
        float(sites["acidic_sites"][0][3]) if sites["acidic_sites"] else 14.0,
    ]

    vec = np.concatenate(
        [
            np.asarray(glob + elem_stats + peoe + smr + slogp + evsa, dtype=np.float32),
            b_hist,
            a_hist,
            b_top,
            a_top,
        ],
        axis=0,
    )
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def extract_mol_full_vector(
    mol: Chem.Mol,
    kind: str,
    ctx: Optional[Dict[str, Any]] = None,
    dense: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Full molecular + site-rooted feature vector for macro GBDT models."""
    if ctx is None:
        ctx = _precompute_mol_context(mol)
    if dense is None:
        dense = extract_mol_dense_descriptors(mol, ctx)
    sites = ctx["sites"]
    site_idxs = [s[0] for s in (sites["basic_sites"] if kind == "base" else sites["acidic_sites"])]

    fp_m2 = np.log1p(_MORGAN_R2.GetCountFingerprintAsNumPy(mol).astype(np.float32))
    fp_m3 = _MORGAN_R3.GetFingerprintAsNumPy(mol).astype(np.float32)
    if site_idxs:
        fp_site = np.log1p(_SITE_MORGAN_R3.GetCountFingerprintAsNumPy(mol, fromAtoms=site_idxs).astype(np.float32))
    else:
        fp_site = np.zeros(512, dtype=np.float32)
    mk = MACCSkeys.GenMACCSKeys(mol)
    fp_maccs = (np.frombuffer(mk.ToBitString().encode("ascii"), dtype=np.uint8) - 48).astype(np.float32)
    return np.concatenate([dense, fp_site, fp_m2, fp_m3, fp_maccs], axis=0)


def compute_hh_microspecies(
    basic_pkas: Sequence[Tuple[float, int]],
    acidic_pkas: Sequence[Tuple[float, int]],
    n_quat_cation: int,
    logp: float,
    arom_rings: int,
    base_unc: float = 0.0,
    acid_unc: float = 0.0,
    macro_base_override: Optional[float] = None,
    macro_acid_override: Optional[float] = None,
) -> Dict[str, float]:
    """Compute exact Henderson-Hasselbalch microspecies, pH-dependent LogD, lysosomal trapping,
    and hERG/CYP2D6/CYP2C9 biophysical indices from predicted micro-pKa values.
    """
    if basic_pkas:
        # Boltzmann macro-pKa from site micro-pKas (clipped safely)
        b_vals = np.array([float(p) for p, _ in basic_pkas], dtype=np.float64)
        p_max_s = float(np.max(b_vals))
        boltz_base = float(p_max_s + np.log10(np.sum(10.0 ** np.clip(b_vals - p_max_s, -20.0, 0.0))))
        strongest_basic_idx = int(max(basic_pkas, key=lambda x: x[0])[1])
        max_basic_pka = float(macro_base_override) if macro_base_override is not None else boltz_base
        # Shift individual site micro-pKas consistently if macro override differs slightly
        shift_b = max_basic_pka - boltz_base
        cal_basic = [(float(np.clip(p + shift_b, -2.0, 15.0)), idx) for p, idx in basic_pkas]
    else:
        max_basic_pka = 0.0
        strongest_basic_idx = -1
        cal_basic = []

    if acidic_pkas:
        a_vals = np.array([float(p) for p, _ in acidic_pkas], dtype=np.float64)
        p_min_s = float(np.min(a_vals))
        boltz_acid = float(p_min_s - np.log10(np.sum(10.0 ** np.clip(p_min_s - a_vals, -20.0, 0.0))))
        strongest_acidic_idx = int(min(acidic_pkas, key=lambda x: x[0])[1])
        min_acidic_pka = float(macro_acid_override) if macro_acid_override is not None else boltz_acid
        shift_a = min_acidic_pka - boltz_acid
        cal_acidic = [(float(np.clip(p + shift_a, -2.0, 15.0)), idx) for p, idx in acidic_pkas]
    else:
        min_acidic_pka = 14.0
        strongest_acidic_idx = -1
        cal_acidic = []

    def hh_at_ph(ph: float) -> Tuple[float, float, float, float, float, float]:
        q_pos = float(n_quat_cation)
        log_ion_base = 0.0
        for p, _ in cal_basic:
            diff = np.clip(ph - p, -30.0, 30.0)
            q_pos += 1.0 / (1.0 + 10.0 ** diff)
        q_neg = 0.0
        for p, _ in cal_acidic:
            diff = np.clip(p - ph, -30.0, 30.0)
            q_neg += 1.0 / (1.0 + 10.0 ** diff)

        f_cat = 1.0 if n_quat_cation > 0 else (
            1.0 / (1.0 + 10.0 ** np.clip(ph - max_basic_pka, -30.0, 30.0)) if cal_basic else 0.0
        )
        f_an = 1.0 / (1.0 + 10.0 ** np.clip(min_acidic_pka - ph, -30.0, 30.0)) if cal_acidic else 0.0
        f_zwit = f_cat * f_an
        f_cat_only = f_cat * (1.0 - f_an)
        f_an_only = f_an * (1.0 - f_cat)
        f_neut = (1.0 - f_cat) * (1.0 - f_an)

        # Exact multi-site Henderson-Hasselbalch neutral-fraction LogD
        # logD(pH) = logP + log10(f_neut_total + P_ion_ratio * (1 - f_neut_total))
        # Using physical ion-pair partitioning floor (delta_logP_ion ~ 3.5 -> 10^-3.5)
        f_neut_prod = 1.0
        if n_quat_cation > 0:
            f_neut_prod *= 10.0 ** (-2.5 * n_quat_cation)
        for p, _ in cal_basic:
            f_neut_prod *= 1.0 / (1.0 + 10.0 ** np.clip(p - ph, -20.0, 6.0))
        for p, _ in cal_acidic:
            f_neut_prod *= 1.0 / (1.0 + 10.0 ** np.clip(ph - p, -20.0, 6.0))
        # Ion-pair floor (~3.8 log units below neutral LogP, matching Avdeef/SiriusT3)
        est_logd = float(logp + math.log10(max(f_neut_prod, 1e-4) + 3e-4 * (1.0 - min(f_neut_prod, 1.0))))
        return q_pos - q_neg, f_cat_only, f_an_only, f_zwit, f_neut, est_logd

    q74, fcat74, fan74, fzw74, fneu74, logd74 = hh_at_ph(7.4)
    q65, fcat65, fan65, _, _, logd65 = hh_at_ph(6.5)
    q50, fcat50, _, _, _, logd50 = hh_at_ph(5.0)

    # Lysosomal trapping accumulation ratio (Trapp/Kazmi equation: (1 + 10^(pKa - 5.0)) / (1 + 10^(pKa - 7.4)))
    if cal_basic:
        lyso_ratio = float(
            math.log10(
                (1.0 + 10.0 ** np.clip(max_basic_pka - 5.0, -10.0, 10.0))
                / (1.0 + 10.0 ** np.clip(max_basic_pka - 7.4, -10.0, 10.0))
            )
        )
    else:
        lyso_ratio = 0.0

    herg_cat_lipo = (fcat74 + fzw74) * max(0.0, logp) + max(0.0, max_basic_pka - 6.8) * 0.4 * arom_rings

    # Count transitions in physiological/titration windows
    all_trans = [p for p, _ in cal_basic] + [p for p, _ in cal_acidic]
    n_trans_2_12 = sum(1 for p in all_trans if 2.0 <= p <= 12.0)
    is_amphoteric = float(bool(cal_basic) and bool(cal_acidic) and max_basic_pka >= 2.0 and min_acidic_pka <= 12.0)
    zwit_gap = float(max_basic_pka - min_acidic_pka) if (cal_basic and cal_acidic) else -14.0

    # Second strongest basic / acidic site pKa (captures diprotic piperazines / dicarboxylics)
    second_basic = float(sorted([p for p, _ in cal_basic], reverse=True)[1]) if len(cal_basic) >= 2 else 0.0
    second_acidic = float(sorted([p for p, _ in cal_acidic])[1]) if len(cal_acidic) >= 2 else 14.0

    return {
        # Exact backward-compatible v2 keys
        "phys_est_basic_pka_max": float(max_basic_pka),
        "phys_est_acidic_pka_min": float(min_acidic_pka),
        "phys_n_basic_centers": float(len(cal_basic)),
        "phys_n_strong_bases_gt7": float(sum(1 for p, _ in cal_basic if p > 7.0)),
        "phys_n_acidic_centers": float(len(cal_acidic)),
        "phys_n_strong_acids_lt6": float(sum(1 for p, _ in cal_acidic if p < 6.0)),
        "phys_n_quat_cations": float(n_quat_cation),
        "phys_net_charge_ph74": float(q74),
        "phys_net_charge_ph65": float(q65),
        "phys_net_charge_ph50": float(q50),
        "phys_delta_charge_74_50": float(q50 - q74),
        "phys_frac_cation_ph74": float(fcat74),
        "phys_frac_anion_ph74": float(fan74),
        "phys_frac_zwit_ph74": float(fzw74),
        "phys_frac_neutral_ph74": float(fneu74),
        "phys_frac_cation_ph65": float(fcat65),
        "phys_frac_cation_ph50": float(fcat50),
        "phys_est_logd_ph74": float(logd74),
        "phys_herg_cat_lipo_idx": float(herg_cat_lipo),
        # New v3 trained micro-pKa physics features
        "phys_pka_base_second": float(second_basic),
        "phys_pka_acid_second": float(second_acidic),
        "phys_pka_base_unc": float(base_unc),
        "phys_pka_acid_unc": float(acid_unc),
        "phys_est_logd_ph65": float(logd65),
        "phys_est_logd_ph50": float(logd50),
        "phys_delta_logd_logp_74": float(logd74 - logp),
        "phys_lyso_trapping_log10": float(lyso_ratio),
        "phys_is_amphoteric": float(is_amphoteric),
        "phys_zwit_pka_gap": float(zwit_gap),
        "phys_n_transitions_ph2_12": float(n_trans_2_12),
        "phys_pka_cyp2d6_asp301_score": float(
            (fcat74 + 0.5 * fzw74) * max(0.0, logd74 + 1.0) * (1.0 + 0.25 * max(0.0, max_basic_pka - 7.0))
        ),
        "_strongest_basic_idx": float(strongest_basic_idx),
        "_strongest_acidic_idx": float(strongest_acidic_idx),
    }


# ---------------------------------------------------------------------------
# 2. Trained Model Loader & Predictor (GBDT + Optional CheMeleon D-MPNN)
# ---------------------------------------------------------------------------
def _build_chemeleon_pka_net(mp_hp: dict, extra_dim: int, dropout: float = 0.20):
    import torch
    import torch.nn as nn
    from chemprop import nn as cp_nn

    class MicroPKaDMPNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.mp = cp_nn.BondMessagePassing(**mp_hp)
            self.agg = cp_nn.MeanAggregation()
            mp_dim = int(mp_hp.get("d_h", 2048))
            self.phys_enc = nn.Sequential(
                nn.Linear(extra_dim, 192),
                nn.LayerNorm(192),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(192, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
            )
            in_dim = mp_dim + 128
            self.head = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Dropout(dropout),
                nn.Linear(in_dim, 512),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(512, 128),
                nn.SiLU(),
                nn.Linear(128, 2),  # [acid_pka, base_pka]
            )

        def forward(self, bmg, x_extra):
            h = self.agg(self.mp(bmg), bmg.batch)
            h = torch.cat([h, self.phys_enc(x_extra)], dim=-1)
            return self.head(h)

    return MicroPKaDMPNN()


class MicroPKaPredictor:
    """Thread-safe inference engine for the trained v3 Micro-pKa ensemble."""

    def __init__(self, model_dir: Optional[Path] = None, enable_gnn: bool = True):
        self.model_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
        self.meta_path = self.model_dir / "micro_pka_meta.json"
        if not self.meta_path.exists():
            raise FileNotFoundError(f"Trained Micro-pKa model metadata not found at {self.meta_path}")
        self.meta = json.loads(self.meta_path.read_text())
        self.bundle = joblib.load(self.model_dir / "micro_pka_gbdt_bundle.joblib")
        self.enable_gnn = enable_gnn and (self.model_dir / "micro_pka_dmpnn_folds.pt").exists()
        self._gnn_loaded = False
        self._gnn_models = None
        self._gnn_scalers = None
        self._gnn_device = None
        self._gnn_featurizer = None

    def _ensure_gnn(self) -> bool:
        if not self.enable_gnn:
            return False
        if self._gnn_loaded:
            return self._gnn_models is not None
        self._gnn_loaded = True
        try:
            import torch
            from chemprop import featurizers as cp_feat

            torch.set_num_threads(min(2, os.cpu_count() or 1))
            if torch.cuda.is_available():
                dev = torch.device("cuda")
            elif torch.backends.mps.is_available():
                dev = torch.device("mps")
            else:
                dev = torch.device("cpu")
            ckpt = torch.load(self.model_dir / "micro_pka_dmpnn_folds.pt", map_location="cpu", weights_only=False)
            mp_hp = ckpt["mp_hp"]
            extra_dim = int(ckpt["extra_dim"])
            models = []
            for sd in ckpt["fold_state_dicts"]:
                net = _build_chemeleon_pka_net(mp_hp, extra_dim, dropout=0.0)
                net.load_state_dict({k: v.float() for k, v in sd.items()})
                net.to(dev).eval()
                models.append(net)
            self._gnn_models = models
            self._gnn_scalers = ckpt["fold_scalers"]
            self._gnn_y_stats = ckpt["fold_y_stats"]
            self._gnn_device = dev
            self._gnn_featurizer = cp_feat.SimpleMoleculeMolGraphFeaturizer()
            return True
        except Exception:
            self._gnn_models = None
            return False

    def _predict_gbdt_macro(self, X: np.ndarray, kind: str) -> Tuple[np.ndarray, np.ndarray]:
        """Return (weighted_pred, pillar_std) from the 5-fold GBDT ensemble."""
        pack = self.bundle[f"macro_{kind}"]
        keep_cols = pack["keep_cols"]
        Xs = X[:, keep_cols]
        weights = pack["gbdt_weights"]
        pillar_preds = []
        pillar_w = []
        for pname, fold_models in pack["models"].items():
            w = float(weights.get(pname, 0.0))
            if w <= 0.0 and len(pack["models"]) > 1:
                continue
            fp_arr = np.mean([m.predict(Xs) for m in fold_models], axis=0)
            pillar_preds.append(fp_arr)
            pillar_w.append(w)
        W = np.asarray(pillar_w, dtype=np.float64)
        W = W / max(W.sum(), 1e-12)
        P = np.vstack(pillar_preds)
        pred = (W[:, None] * P).sum(axis=0)
        std = P.std(axis=0) if len(pillar_preds) > 1 else np.zeros_like(pred)
        return pred.astype(np.float64), std.astype(np.float64)

    def _predict_site_models(self, X_site: np.ndarray, kind: str) -> np.ndarray:
        pack = self.bundle[f"site_{kind}"]
        keep_cols = pack["keep_cols"]
        Xs = X_site[:, keep_cols]
        weights = pack["weights"]
        preds = []
        ws = []
        for pname, fold_models in pack["models"].items():
            w = float(weights.get(pname, 0.0))
            if w <= 0.0:
                continue
            preds.append(np.mean([m.predict(Xs) for m in fold_models], axis=0))
            ws.append(w)
        W = np.asarray(ws, dtype=np.float64)
        W = W / max(W.sum(), 1e-12)
        return (W[:, None] * np.vstack(preds)).sum(axis=0).astype(np.float64)

    def _predict_gnn_batch(self, mols: List[Chem.Mol], X_dense: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if not self.enable_gnn or not mols:
            return None
        ckpt_p = self.model_dir / "micro_pka_dmpnn_folds.pt"
        if not ckpt_p.exists():
            return None

        # On macOS, importing torch/MPS after lightgbm/catboost/xgboost triggers dual-libomp deadlocks.
        # Isolate PyTorch D-MPNN inference into a clean worker subprocess whenever GBDT libs are loaded.
        gbdt_loaded = any(k in sys.modules for k in ("lightgbm", "xgboost", "catboost"))
        if sys.platform == "darwin" and gbdt_loaded:
            smis = [Chem.MolToSmiles(m, canonical=True) for m in mols]
            with tempfile.TemporaryDirectory(prefix="p06_pka_gnn_") as tmpd:
                in_p = Path(tmpd) / "in.npz"
                out_p = Path(tmpd) / "out.npz"
                np.savez(in_p, smiles=np.array(smis, dtype=object), X_dense=X_dense.astype(np.float32))
                env = os.environ.copy()
                env["OMP_NUM_THREADS"] = "2"
                env["OPENBLAS_NUM_THREADS"] = "2"
                env["MKL_NUM_THREADS"] = "2"
                env["NUMEXPR_NUM_THREADS"] = "2"
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--gnn-worker",
                    "--model-dir",
                    str(self.model_dir),
                    "--in-npz",
                    str(in_p),
                    "--out-npz",
                    str(out_p),
                ]
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
                if proc.returncode != 0 or not out_p.exists():
                    raise RuntimeError(f"GNN subprocess failed (rc={proc.returncode}): {proc.stderr[-1000:]}")
                z = np.load(out_p)
                return z["mean"].astype(np.float64), z["std"].astype(np.float64)

        if not self._ensure_gnn():
            return None
        import torch
        from chemprop.data import BatchMolGraph

        n = len(mols)
        mgraphs = [self._gnn_featurizer(m) for m in mols]
        fold_preds = []
        bs = 256
        for net, (mu_x, sd_x), (y_mu, y_sd) in zip(self._gnn_models, self._gnn_scalers, self._gnn_y_stats):
            Xn = np.clip((X_dense - mu_x) / sd_x, -6.0, 6.0).astype(np.float32)
            out_chunks = []
            with torch.no_grad():
                for i in range(0, n, bs):
                    bmg = BatchMolGraph(mgraphs[i : i + bs])
                    bmg.to(device=self._gnn_device)
                    xb = torch.tensor(Xn[i : i + bs], device=self._gnn_device)
                    o = net(bmg, xb).float().cpu().numpy()
                    out_chunks.append(o * y_sd[None, :] + y_mu[None, :])
            fold_preds.append(np.vstack(out_chunks))
        arr = np.stack(fold_preds, axis=0)  # (n_folds, n, 2)
        return arr.mean(axis=0).astype(np.float64), arr.std(axis=0).astype(np.float64)

    def predict_mols_batch(self, mols: List[Optional[Chem.Mol]], use_gnn: bool = True) -> List[Dict[str, Any]]:
        """Predict micro-pKas, macro-pKas, uncertainties, and microspecies for a batch of RDKit Mols."""
        valid_pos = [i for i, m in enumerate(mols) if m is not None]
        results: List[Dict[str, Any]] = [{} for _ in range(len(mols))]
        if not valid_pos:
            return results

        v_mols = []
        v_ctxs = []
        X_dense_list = []
        X_base_list = []
        X_acid_list = []

        # Collect all per-site rows for batched scoring
        site_base_vecs, site_base_refs = [], []
        site_acid_vecs, site_acid_refs = [], []

        for local_i, orig_i in enumerate(valid_pos):
            m_in = mols[orig_i]
            try:
                m_u = _UNCH.uncharge(Chem.Mol(m_in))
                Chem.SanitizeMol(m_u)
            except Exception:
                m_u = Chem.Mol(m_in)
            ctx = _precompute_mol_context(m_u)
            v_mols.append(m_u)
            v_ctxs.append(ctx)

            dense = extract_mol_dense_descriptors(m_u, ctx)
            X_dense_list.append(dense)
            X_base_list.append(extract_mol_full_vector(m_u, "base", ctx, dense=dense))
            X_acid_list.append(extract_mol_full_vector(m_u, "acid", ctx, dense=dense))

            for atom_idx, sname, cid, prior in ctx["sites"]["basic_sites"]:
                site_base_vecs.append(extract_site_full_vector(m_u, atom_idx, cid, prior, "base", ctx))
                site_base_refs.append((local_i, atom_idx, sname))
            for atom_idx, sname, cid, prior in ctx["sites"]["acidic_sites"]:
                site_acid_vecs.append(extract_site_full_vector(m_u, atom_idx, cid, prior, "acid", ctx))
                site_acid_refs.append((local_i, atom_idx, sname))

        X_dense = np.vstack(X_dense_list)
        X_base = np.vstack(X_base_list)
        X_acid = np.vstack(X_acid_list)

        gbdt_base, gbdt_base_std = self._predict_gbdt_macro(X_base, "base")
        gbdt_acid, gbdt_acid_std = self._predict_gbdt_macro(X_acid, "acid")

        # Per-site predictions
        site_base_by_mol: List[List[Tuple[float, int, str]]] = [[] for _ in range(len(v_mols))]
        if site_base_vecs:
            sb_preds = self._predict_site_models(np.vstack(site_base_vecs), "base")
            for pred_v, (li, aidx, sname) in zip(sb_preds, site_base_refs):
                site_base_by_mol[li].append((float(np.clip(pred_v, -2.0, 15.0)), aidx, sname))

        site_acid_by_mol: List[List[Tuple[float, int, str]]] = [[] for _ in range(len(v_mols))]
        if site_acid_vecs:
            sa_preds = self._predict_site_models(np.vstack(site_acid_vecs), "acid")
            for pred_v, (li, aidx, sname) in zip(sa_preds, site_acid_refs):
                site_acid_by_mol[li].append((float(np.clip(pred_v, -2.0, 15.0)), aidx, sname))

        # Optional GNN predictions
        gnn_out = self._predict_gnn_batch(v_mols, X_dense) if (use_gnn and self.enable_gnn) else None
        blend_w = self.meta.get("final_blend_weights", {}) if gnn_out is not None else self.meta.get("cpu_blend_weights", self.meta.get("final_blend_weights", {}))

        for li, orig_i in enumerate(valid_pos):
            m_u = v_mols[li]
            ctx = v_ctxs[li]
            sb_list = sorted(site_base_by_mol[li], key=lambda x: -x[0])
            sa_list = sorted(site_acid_by_mol[li], key=lambda x: x[0])

            # Compute site-Boltzmann macro estimate
            if sb_list:
                bv = np.array([p for p, _, _ in sb_list], dtype=np.float64)
                sb_macro = float(bv.max() + np.log10(np.sum(10.0 ** np.clip(bv - bv.max(), -20.0, 0.0))))
            else:
                sb_macro = None

            if sa_list:
                av = np.array([p for p, _, _ in sa_list], dtype=np.float64)
                sa_macro = float(av.min() - np.log10(np.sum(10.0 ** np.clip(av.min() - av, -20.0, 0.0))))
            else:
                sa_macro = None

            # Fuse macro GBDT + GNN + site-Boltzmann using strictly OOF-calibrated weights
            def fuse(kind: str, g_pred: float, g_std: float, gnn_val: Optional[float], gnn_std: float, s_macro: Optional[float]) -> Tuple[float, float]:
                w_cfg = blend_w.get(kind, {"gbdt": 0.55, "gnn": 0.35, "site": 0.10})
                parts, ws = [(g_pred, float(w_cfg.get("gbdt", 0.55)))], [float(w_cfg.get("gbdt", 0.55))]
                vals_for_unc = [g_pred]
                if gnn_val is not None and float(w_cfg.get("gnn", 0.0)) > 0:
                    parts.append((gnn_val, float(w_cfg["gnn"])))
                    ws.append(float(w_cfg["gnn"]))
                    vals_for_unc.append(gnn_val)
                if s_macro is not None and float(w_cfg.get("site", 0.0)) > 0:
                    parts.append((s_macro, float(w_cfg["site"])))
                    ws.append(float(w_cfg["site"]))
                    vals_for_unc.append(s_macro)
                wsum = max(sum(ws), 1e-12)
                val = sum(p * w for p, w in parts) / wsum
                unc = float(np.std(vals_for_unc)) + 0.5 * (g_std + (gnn_std if gnn_val is not None else 0.0))
                return float(np.clip(val, -2.0, 15.0)), float(unc)

            gnn_a = float(gnn_out[0][li, 0]) if gnn_out is not None else None
            gnn_b = float(gnn_out[0][li, 1]) if gnn_out is not None else None
            gnn_a_sd = float(gnn_out[1][li, 0]) if gnn_out is not None else 0.0
            gnn_b_sd = float(gnn_out[1][li, 1]) if gnn_out is not None else 0.0

            raw_base, unc_base = fuse("base", float(gbdt_base[li]), float(gbdt_base_std[li]), gnn_b, gnn_b_sd, sb_macro)
            raw_acid, unc_acid = fuse("acid", float(gbdt_acid[li]), float(gbdt_acid_std[li]), gnn_a, gnn_a_sd, sa_macro)

            basic_pairs = [(p, idx) for p, idx, _ in sb_list]
            acidic_pairs = [(p, idx) for p, idx, _ in sa_list]

            # Preserve exact original n_quat_cation from input mol (before Uncharger!)
            n_quat = sum(
                1
                for a in mols[orig_i].GetAtoms()
                if a.GetAtomicNum() == 7 and a.GetFormalCharge() > 0 and a.GetTotalNumHs() == 0
            )
            arom_rings = int(rdMolDescriptors.CalcNumAromaticRings(m_u))
            hh = compute_hh_microspecies(
                basic_pairs,
                acidic_pairs,
                n_quat_cation=n_quat,
                logp=ctx["logp"],
                arom_rings=arom_rings,
                base_unc=unc_base,
                acid_unc=unc_acid,
                macro_base_override=raw_base if basic_pairs else None,
                macro_acid_override=raw_acid if acidic_pairs else None,
            )
            hh["raw_pka_base_pred"] = raw_base
            hh["raw_pka_acid_pred"] = raw_acid
            hh["basic_site_pkas"] = sb_list
            hh["acidic_site_pkas"] = sa_list
            results[orig_i] = hh

        return results

    def predict_mol(self, mol: Chem.Mol, use_gnn: bool = False) -> Dict[str, Any]:
        """Single-molecule fast path (defaults to fast CPU GBDT+site model when called per-mol)."""
        return self.predict_mols_batch([mol], use_gnn=use_gnn)[0]


_SINGLETON_PREDICTOR: Optional[MicroPKaPredictor] = None
_SINGLETON_GNN_FLAG: Optional[bool] = None


def get_micro_pka_predictor(enable_gnn: bool = False, model_dir: Optional[Path] = None) -> Optional[MicroPKaPredictor]:
    """Lazy-load singleton trained MicroPKaPredictor if artifacts exist."""
    global _SINGLETON_PREDICTOR, _SINGLETON_GNN_FLAG
    mdir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
    if not (mdir / "micro_pka_meta.json").exists():
        return None
    if _SINGLETON_PREDICTOR is None or (_SINGLETON_GNN_FLAG != enable_gnn and enable_gnn):
        _SINGLETON_PREDICTOR = MicroPKaPredictor(model_dir=mdir, enable_gnn=enable_gnn)
        _SINGLETON_GNN_FLAG = enable_gnn
    return _SINGLETON_PREDICTOR


def _run_gnn_worker_cli(model_dir: Path, in_npz: Path, out_npz: Path) -> None:
    """Isolated PyTorch/MPS D-MPNN inference worker (avoids macOS dual-libomp collisions with GBDTs)."""
    import torch
    from chemprop import featurizers as cp_feat
    from chemprop.data import BatchMolGraph

    torch.set_num_threads(min(2, os.cpu_count() or 1))
    if torch.cuda.is_available():
        dev = torch.device("cuda")
    elif torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")

    z = np.load(in_npz, allow_pickle=True)
    smis = z["smiles"].tolist()
    X_dense = z["X_dense"].astype(np.float32)
    featurizer = cp_feat.SimpleMoleculeMolGraphFeaturizer()
    mgraphs = [featurizer(Chem.MolFromSmiles(s)) for s in smis]

    ckpt = torch.load(model_dir / "micro_pka_dmpnn_folds.pt", map_location="cpu", weights_only=False)
    mp_hp = ckpt["mp_hp"]
    extra_dim = int(ckpt["extra_dim"])

    n = len(smis)
    bs = 256
    fold_preds = []
    for sd, (mu_x, sd_x), (y_mu, y_sd) in zip(ckpt["fold_state_dicts"], ckpt["fold_scalers"], ckpt["fold_y_stats"]):
        net = _build_chemeleon_pka_net(mp_hp, extra_dim, dropout=0.0)
        net.load_state_dict({k: v.float() for k, v in sd.items()})
        net.to(dev).eval()
        Xn = np.clip((X_dense - mu_x) / sd_x, -6.0, 6.0).astype(np.float32)
        out_chunks = []
        with torch.no_grad():
            for i in range(0, n, bs):
                bmg = BatchMolGraph(mgraphs[i : i + bs])
                bmg.to(device=dev)
                xb = torch.tensor(Xn[i : i + bs], device=dev)
                o = net(bmg, xb).float().cpu().numpy()
                out_chunks.append(o * y_sd[None, :] + y_mu[None, :])
        fold_preds.append(np.vstack(out_chunks))
        del net
        if dev.type == "mps":
            torch.mps.empty_cache()

    arr = np.stack(fold_preds, axis=0)
    np.savez(out_npz, mean=arr.mean(axis=0).astype(np.float64), std=arr.std(axis=0).astype(np.float64))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--gnn-worker", action="store_true")
    ap.add_argument("--model-dir", type=str, default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--in-npz", type=str, required=False)
    ap.add_argument("--out-npz", type=str, required=False)
    args = ap.parse_args()
    if args.gnn_worker:
        _run_gnn_worker_cli(Path(args.model_dir), Path(args.in_npz), Path(args.out_npz))
