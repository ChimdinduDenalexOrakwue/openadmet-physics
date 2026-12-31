#!/usr/bin/env python3
"""Mechanistic Drug-Safety & Metabolic Liability Physics Engine.

Computes strictly structure-derived (zero experimental leakage) medicinal chemistry
and 3D biophysics descriptors targeting CYP450 inhibition/TDI/substrates, hERG
cardiotoxicity, PXR nuclear-receptor induction, DILI, and metabolic clearance:
  1. Hammett/inductive-corrected micro-pKa & Henderson-Hasselbalch microspecies (pH 7.4, 6.5, 5.0)
     + pH-dependent LogD_7.4 + lysosomal trapping + hERG cationic-lipophilicity index
  2. CYP heme-iron Type-II coordination pharmacophores with ortho steric-accessibility scoring
  3. Oxidative Site-of-Metabolism (SOM) soft-spot density + 28 curated TDI/DILI reactive-metabolite alerts
  4. 3D ETKDGv3/MMFF94s conformational geometry (PBF planarity, NPR1/2, volume, thickness, 3D dipole)
     + 3D Cavalli/Pearlstein hERG basic-N/aromatic pharmacophore triad
     + 3D CYP2D6 (Asp301-heme) & CYP2C9 (Arg108-heme) pharmacophore distances
  5. Gasteiger charge distribution moments & polar/apolar surface descriptors
"""
from __future__ import annotations

import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, Descriptors3D, Lipinski, QED, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------------------
# 1. Ionizable group SMARTS with baseline aqueous pKa & inductive sensitivity
# ---------------------------------------------------------------------------
BASIC_SMARTS: List[Tuple[str, str, float]] = [
    ("guanidine", "[NX3][CX3](=[NX2])[NX3]", 12.5),
    ("amidine", "[CX3](=[NX2])[NX3]", 11.2),
    ("aliph_tert_amine", "[NX3;H0;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*);!$(N#*)]", 9.6),
    ("aliph_sec_amine", "[NX3;H1;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*)]", 10.1),
    ("aliph_prim_amine", "[NX3;H2;!$(NC=O);!$(NS=O);!$(N[a]);!$(N=*)]", 9.9),
    ("piperazine_N", "[NX3;R;H0,H1]1CCNCC1", 8.8),
    ("imidazole_sp2", "[nX2]1cc[nH,n]c1", 7.0),
    ("pyridine_sp2", "[nX2]1ccccc1", 5.2),
    ("aniline", "[NX3;H2,H1,H0;!$(NC=O);!$(NS=O)][c]", 4.6),
    ("benzimidazole", "[nX2]1c2ccccc2[nH,n]c1", 5.5),
]

ACIDIC_SMARTS: List[Tuple[str, str, float]] = [
    ("sulfonic_acid", "[SX4](=O)(=O)[OX2H1]", 0.5),
    ("phosphonic_acid", "[PX4](=O)([OX2H1])[OX2H1,OX2]", 2.0),
    ("carboxylic_acid", "[CX3](=O)[OX2H1]", 4.2),
    ("tetrazole", "c1nnn[nH]1", 4.9),
    ("acyl_sulfonamide", "[CX3](=O)[NX3H1][SX4](=O)(=O)", 4.8),
    ("hydroxamic_acid", "[CX3](=O)[NX3H1][OX2H1]", 8.5),
    ("sulfonamide_nh", "[SX4](=O)(=O)[NX3;H1,H2;!$(NC=O)]", 9.8),
    ("phenol", "[OX2H1][c]", 9.9),
    ("imide_nh", "[CX3](=O)[NX3H1][CX3](=O)", 8.3),
    ("thiol", "[SX2H1]", 9.0),
]

EWG_SMARTS = Chem.MolFromSmarts("[F,Cl,Br,I,$([CX3]=O),$([SX4](=O)=O),$([NX3+](=O)[O-]),$(C#N),$(C(F)(F)F),O]")

# ---------------------------------------------------------------------------
# 2. CYP Heme-Fe Type-II Ligation Heterocycles
# ---------------------------------------------------------------------------
HEME_LIGAND_SMARTS: Dict[str, str] = {
    "heme_imidazole": "n1cc[n,nH]c1",
    "heme_triazole_124": "n1cnc[n,nH]1",
    "heme_triazole_123": "n1nncc1",
    "heme_pyridine": "[nX2]1ccccc1",
    "heme_pyrimidine": "[nX2]1ccc[nX2]c1",
    "heme_pyrazine": "[nX2]1cc[nX2]cc1",
    "heme_thiazole": "[nX2]1ccsc1",
    "heme_oxazole": "[nX2]1ccoc1",
    "heme_pyrazole": "[nX2]1[n,nH]ccc1",
    "heme_quinoline": "[nX2]1cccc2ccccc12",
    "heme_isoquinoline": "c1cc[nX2]cc1",
    "heme_nitrile": "[CX2]#[NX1]",
    "heme_prim_alkylamine": "[NX3;H2][CX4]",
}

# ---------------------------------------------------------------------------
# 3. Oxidative Metabolic Soft Spots (SOM) — Clearance & CYP Substrate drivers
# ---------------------------------------------------------------------------
SOM_SMARTS: Dict[str, str] = {
    "som_benzylic_ch": "[c][CX4;H1,H2,H3]",
    "som_allylic_ch": "[CX3]=[CX3][CX4;H1,H2,H3]",
    "som_n_methyl": "[NX3;!$(NC=O)][CH3]",
    "som_n_alkyl_ch2": "[NX3;!$(NC=O)][CH2]",
    "som_o_methyl": "[c,C][OX2][CH3]",
    "som_o_alkyl": "[c,C][OX2][CH2,CH1]",
    "som_s_alkyl": "[c,C][SX2][CH3,CH2]",
    "som_para_arom_ch": "[cH1]1[cH1][cH1]c[cH1][cH1]1",
    "som_electron_rich_arom": "[cH1]~[c]([OX2,NX3])",
    "som_tert_aliph_ch": "[CX4;H1]([#6])([#6])[#6]",
    "som_ester_lactone": "[CX3](=O)[OX2][#6]",
    "som_amide": "[CX3](=O)[NX3]",
}

# ---------------------------------------------------------------------------
# 4. Mechanism-Based Inactivation (TDI) & Reactive-Metabolite (DILI) Alerts
# ---------------------------------------------------------------------------
TDI_DILI_SMARTS: Dict[str, Tuple[str, str]] = {
    "alert_furan": ("c1ccoc1", "tdi_dili"),
    "alert_thiophene": ("c1ccsc1", "tdi_dili"),
    "alert_pyrrole": ("[nH,n]1cccc1", "tdi_dili"),
    "alert_methylenedioxy": ("c1ccc2OCOc2c1", "tdi"),
    "alert_terminal_alkyne": ("[CX2]#[CH1]", "tdi"),
    "alert_internal_alkyne": ("[CX2]#[CX2]", "tdi"),
    "alert_cyclopropylamine": ("[NX3]C1CC1", "tdi"),
    "alert_aniline": ("[NX3;H2,H1][c]", "tdi_dili"),
    "alert_p_aminophenol": ("[OX2H1,OX2C]c1ccc([NX3])cc1", "dili"),
    "alert_p_phenylenediamine": ("[NX3]c1ccc([NX3])cc1", "dili"),
    "alert_hydrazine": ("[NX3][NX3]", "tdi_dili"),
    "alert_nitroaromatic": ("[c][NX3+](=O)[O-]", "dili"),
    "alert_michael_acceptor": ("[CX3]=[CX3][CX3,SX4,CX2](=O,=O,#N)", "tdi_dili"),
    "alert_enone": ("[CX3]=[CX3][CX3]=O", "tdi_dili"),
    "alert_epoxide_aziridine": ("[O,N]1CC1", "tdi_dili"),
    "alert_alkyl_halide": ("[CX4][Cl,Br,I]", "dili"),
    "alert_thiourea_thioamide": ("[CX3](=[SX1])[NX3]", "tdi_dili"),
    "alert_catechol": ("[OX2H1]c1c([OX2H1])cccc1", "tdi_dili"),
    "alert_hydroquinone": ("[OX2H1]c1ccc([OX2H1])cc1", "tdi_dili"),
    "alert_quinone": ("O=C1C=CC(=O)C=C1", "dili"),
    "alert_2_aminothiazole": ("[NX3]c1ncsc1", "tdi_dili"),
    "alert_aryl_acetic_acid": ("c[CX4H2]C(=O)[OX2H1]", "dili"),
    "alert_sulfonamide": ("[SX4](=O)(=O)[NX3]", "dili"),
    "alert_polyaromatic_3ring": ("c1ccc2c(c1)ccc3ccccc23", "dili"),
    "alert_benzyl_amine_tert": ("[c][CH2][NX3]([#6])[#6]", "tdi"),
    "alert_propargylamine": ("[NX3][CH2][CX2]#[CX2]", "tdi"),
    "alert_indole_3sub": ("c1ccc2[nH]cc([#6])c2c1", "tdi_dili"),
    "alert_polyhalogen_arom": ("c([Cl,Br])c([Cl,Br])", "dili"),
}

# Precompile SMARTS once
_BASIC_COMPILED = [(n, Chem.MolFromSmarts(s), p) for n, s, p in BASIC_SMARTS]
_ACIDIC_COMPILED = [(n, Chem.MolFromSmarts(s), p) for n, s, p in ACIDIC_SMARTS]
_HEME_COMPILED = {k: Chem.MolFromSmarts(v) for k, v in HEME_LIGAND_SMARTS.items()}
_SOM_COMPILED = {k: Chem.MolFromSmarts(v) for k, v in SOM_SMARTS.items()}
_ALERT_COMPILED = {k: (Chem.MolFromSmarts(v[0]), v[1]) for k, v in TDI_DILI_SMARTS.items()}
_AROM_N_SP2 = Chem.MolFromSmarts("[nX2]")


def _inductive_ewg_penalty(mol: Chem.Mol, atom_idx: int, ewg_set: set) -> float:
    """Count electron-withdrawing atoms at graph distances 1, 2, 3 from ionizable center."""
    dmat = Chem.GetDistanceMatrix(mol)
    row = dmat[atom_idx]
    p = 0.0
    for j in ewg_set:
        if j == atom_idx:
            continue
        d = int(row[j])
        if d == 1:
            p += 1.8
        elif d == 2:
            p += 1.0
        elif d == 3:
            p += 0.45
    return min(p, 5.5)


def estimate_microspecies_pka_hammett_v2(mol: Chem.Mol, logp: float) -> Dict[str, float]:
    """Legacy v2 rule-based Hammett/inductive heuristic micro-pKa estimator (retained for ablation & fallback)."""
    ewg_matches = mol.GetSubstructMatches(EWG_SMARTS) if EWG_SMARTS else ()
    ewg_set = {m[0] for m in ewg_matches}

    basic_pkas: List[Tuple[float, int]] = []
    for name, pat, base_pka in _BASIC_COMPILED:
        if pat is None:
            continue
        for match in mol.GetSubstructMatches(pat):
            idx = match[0]
            # Pick nitrogen atom if match[0] is carbon (e.g., amidine)
            if mol.GetAtomWithIdx(idx).GetAtomicNum() != 7:
                for a in match:
                    if mol.GetAtomWithIdx(a).GetAtomicNum() == 7:
                        idx = a
                        break
            pen = _inductive_ewg_penalty(mol, idx, ewg_set)
            # Aniline / aromatic basic N less penalized by own ring
            scale = 0.65 if name in ("pyridine_sp2", "imidazole_sp2", "aniline", "benzimidazole") else 0.85
            pka_est = max(0.5, base_pka - scale * pen)
            basic_pkas.append((pka_est, idx))

    acidic_pkas: List[Tuple[float, int]] = []
    for name, pat, base_pka in _ACIDIC_COMPILED:
        if pat is None:
            continue
        for match in mol.GetSubstructMatches(pat):
            idx = match[0]
            pen = _inductive_ewg_penalty(mol, idx, ewg_set)
            # EWGs LOWER acidic pKa (making acid stronger!)
            pka_est = max(0.0, base_pka - 0.55 * pen)
            acidic_pkas.append((pka_est, idx))

    # Permanent quaternary ammonium cations
    n_quat_cation = sum(
        1 for a in mol.GetAtoms() if a.GetAtomicNum() == 7 and a.GetFormalCharge() > 0 and a.GetTotalNumHs() == 0
    )

    max_basic_pka = max([p for p, _ in basic_pkas], default=0.0)
    strongest_basic_idx = max(basic_pkas, key=lambda x: x[0])[1] if basic_pkas else -1
    min_acidic_pka = min([p for p, _ in acidic_pkas], default=14.0)
    strongest_acidic_idx = min(acidic_pkas, key=lambda x: x[0])[1] if acidic_pkas else -1

    def hh_stats(ph: float):
        # Single-site dominant microspecies approximation + multi-site net charge
        q_pos = float(n_quat_cation)
        for p, _ in basic_pkas:
            q_pos += 1.0 / (1.0 + 10.0 ** (ph - p))
        q_neg = 0.0
        for p, _ in acidic_pkas:
            q_neg += 1.0 / (1.0 + 10.0 ** (p - ph))
        f_cat = 1.0 if n_quat_cation > 0 else (1.0 / (1.0 + 10.0 ** (ph - max_basic_pka)) if max_basic_pka > 0 else 0.0)
        f_an = 1.0 / (1.0 + 10.0 ** (min_acidic_pka - ph)) if min_acidic_pka < 14.0 else 0.0
        f_zwit = f_cat * f_an
        f_cat_only = f_cat * (1.0 - f_an)
        f_an_only = f_an * (1.0 - f_cat)
        f_neut = (1.0 - f_cat) * (1.0 - f_an)
        return q_pos - q_neg, f_cat_only, f_an_only, f_zwit, f_neut

    q74, fcat74, fan74, fzw74, fneu74 = hh_stats(7.4)
    q65, fcat65, fan65, _, _ = hh_stats(6.5)
    q50, fcat50, _, _, _ = hh_stats(5.0)

    # Henderson-Hasselbalch LogD at pH 7.4
    ion_term = 1.0
    if max_basic_pka > 0:
        ion_term += 10.0 ** (max_basic_pka - 7.4)
    if min_acidic_pka < 14.0:
        ion_term += 10.0 ** (7.4 - min_acidic_pka)
    est_logd_74 = logp - math.log10(min(ion_term, 1e6))
    if n_quat_cation > 0:
        est_logd_74 -= 2.5

    arom_rings = rdMolDescriptors.CalcNumAromaticRings(mol)
    herg_cat_lipo = (fcat74 + fzw74) * max(0.0, logp) + max(0.0, max_basic_pka - 6.8) * 0.4 * arom_rings

    return {
        "phys_est_basic_pka_max": float(max_basic_pka),
        "phys_est_acidic_pka_min": float(min_acidic_pka),
        "phys_n_basic_centers": float(len(basic_pkas)),
        "phys_n_strong_bases_gt7": float(sum(1 for p, _ in basic_pkas if p > 7.0)),
        "phys_n_acidic_centers": float(len(acidic_pkas)),
        "phys_n_strong_acids_lt6": float(sum(1 for p, _ in acidic_pkas if p < 6.0)),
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
        "phys_est_logd_ph74": float(est_logd_74),
        "phys_herg_cat_lipo_idx": float(herg_cat_lipo),
        "_strongest_basic_idx": float(strongest_basic_idx),
        "_strongest_acidic_idx": float(strongest_acidic_idx),
    }


def _sanitize_v3_pka_dict(raw_res: Dict[str, Any]) -> Dict[str, float]:
    """Convert MicroPKaPredictor output dict into strictly scalar float features."""
    out: Dict[str, float] = {}
    for k, v in raw_res.items():
        if k in ("basic_site_pkas", "acidic_site_pkas"):
            continue
        if k == "raw_pka_base_pred":
            out["phys_pka_raw_base"] = float(v)
        elif k == "raw_pka_acid_pred":
            out["phys_pka_raw_acid"] = float(v)
        elif isinstance(v, (int, float, np.floating, np.integer)):
            out[k] = float(v)
    return out


def estimate_microspecies_pka(
    mol: Chem.Mol,
    logp: float,
    pka_mode: str = "v3",
    use_gnn: bool = False,
) -> Dict[str, float]:
    """Compute strongest basic/acidic micro-pKa, Henderson-Hasselbalch microspecies (pH 7.4/6.5/5.0),
    and pH-dependent LogD using the trained zero-leakage v3 Micro-pKa ensemble (falling back cleanly
    to legacy Hammett v2 if `pka_mode=='hammett_v2'` or trained model artifacts are absent).
    """
    if pka_mode == "v3":
        try:
            from .micro_pka_model import get_micro_pka_predictor

            pred = get_micro_pka_predictor(enable_gnn=use_gnn)
            if pred is not None:
                return _sanitize_v3_pka_dict(pred.predict_mol(mol, use_gnn=use_gnn))
        except Exception:
            pass
    return estimate_microspecies_pka_hammett_v2(mol, logp)


def compute_heme_coordination_features(mol: Chem.Mol, gasteiger_q: np.ndarray) -> Dict[str, float]:
    """Quantify CYP heme-iron Type-II nitrogen coordination propensity AND
    ortho steric shielding (2-substituted / 2,6-disubstituted heterocycles cannot bind Fe!).
    """
    feats: Dict[str, float] = {}
    total_heme_motifs = 0
    for k, pat in _HEME_COMPILED.items():
        cnt = len(mol.GetSubstructMatches(pat)) if pat else 0
        feats[f"phys_{k}"] = float(cnt)
        if k != "heme_prim_alkylamine":
            total_heme_motifs += cnt

    # Steric accessibility of all aromatic sp2 lone-pair nitrogens ([nX2])
    n_sp2_matches = mol.GetSubstructMatches(_AROM_N_SP2)
    n_unhindered = 0
    n_mono_ortho = 0
    n_di_ortho = 0
    min_ortho_heavy = 99
    best_heme_n_charge = 0.0
    accessibility_score = 0.0

    for (n_idx,) in n_sp2_matches:
        atom = mol.GetAtomWithIdx(n_idx)
        nbrs = atom.GetNeighbors()
        # Count ortho substituents (non-ring exocyclic heavy atoms on neighbors of n_idx)
        ortho_subs = 0
        ortho_heavy_size = 0
        for nb in nbrs:
            if nb.GetDegree() >= 3:
                # Check if neighbor has an exocyclic substituent (not just ring fusion)
                exo = [x for x in nb.GetNeighbors() if x.GetIdx() != n_idx and not x.IsInRing()]
                fused = [x for x in nb.GetNeighbors() if x.GetIdx() != n_idx and x.IsInRing() and not mol.GetBondBetweenAtoms(nb.GetIdx(), x.GetIdx()).IsInRing()]
                if exo or fused or nb.GetDegree() >= 3:
                    ortho_subs += 1
                    ortho_heavy_size += sum(1 for x in nb.GetNeighbors() if x.GetIdx() != n_idx)
        if ortho_subs == 0:
            n_unhindered += 1
            accessibility_score += 1.0
        elif ortho_subs == 1:
            n_mono_ortho += 1
            accessibility_score += 0.4
        else:
            n_di_ortho += 1
            accessibility_score += 0.05
        min_ortho_heavy = min(min_ortho_heavy, ortho_heavy_size)
        if n_idx < len(gasteiger_q) and np.isfinite(gasteiger_q[n_idx]):
            best_heme_n_charge = min(best_heme_n_charge, float(gasteiger_q[n_idx]))

    feats["phys_total_heme_heterocycles"] = float(total_heme_motifs)
    feats["phys_n_sp2_arom_N"] = float(len(n_sp2_matches))
    feats["phys_n_unhindered_heme_N"] = float(n_unhindered)
    feats["phys_n_mono_ortho_heme_N"] = float(n_mono_ortho)
    feats["phys_n_di_ortho_blocked_heme_N"] = float(n_di_ortho)
    feats["phys_heme_N_accessibility_score"] = float(accessibility_score)
    feats["phys_heme_N_min_ortho_heavy"] = float(min_ortho_heavy if min_ortho_heavy < 99 else -1.0)
    feats["phys_heme_N_most_neg_charge"] = float(best_heme_n_charge)
    # High-potency Type-II signature: unhindered imidazole/triazole/pyridine + lipophilicity
    feats["phys_type2_azole_flag"] = float(
        (feats["phys_heme_imidazole"] + feats["phys_heme_triazole_124"] + feats["phys_heme_triazole_123"]) > 0
    )
    return feats


def compute_som_and_alerts(mol: Chem.Mol, logp: float, n_heavy: int) -> Dict[str, float]:
    feats: Dict[str, float] = {}
    tot_som = 0
    for k, pat in _SOM_COMPILED.items():
        cnt = len(mol.GetSubstructMatches(pat)) if pat else 0
        feats[f"phys_{k}"] = float(cnt)
        if k not in ("som_amide",):
            tot_som += cnt
    feats["phys_total_metabolic_softspots"] = float(tot_som)
    feats["phys_softspot_density"] = float(tot_som / max(1, n_heavy))
    feats["phys_softspot_x_logp"] = float(tot_som * max(0.0, logp))

    n_tdi = 0
    n_dili = 0
    for k, (pat, kind) in _ALERT_COMPILED.items():
        cnt = len(mol.GetSubstructMatches(pat)) if pat else 0
        feats[f"phys_{k}"] = float(cnt)
        if cnt > 0:
            if "tdi" in kind:
                n_tdi += 1
            if "dili" in kind:
                n_dili += 1
    feats["phys_n_tdi_alert_classes"] = float(n_tdi)
    feats["phys_n_dili_alert_classes"] = float(n_dili)
    feats["phys_any_tdi_alert"] = float(n_tdi > 0)
    feats["phys_any_dili_alert"] = float(n_dili > 0)
    return feats


def compute_3d_pharmacophore_and_shape(
    mol: Chem.Mol,
    basic_idx: int,
    acidic_idx: int,
    gasteiger_q: np.ndarray,
    do_3d: bool = True,
) -> Dict[str, float]:
    """Generate a deterministic ETKDGv3 + MMFF94s 3D conformer and extract:
    - 3D shape/planarity (PBF, NPR1, NPR2, asphericity, spherocity, eccentricity, Rg, 3D volume, box thickness)
    - 3D Cavalli/Pearlstein hERG basic-N to aromatic ring centroids distances & triad score
    - 3D CYP2D6 (basic-N to farthest hydrophobic/SOM atom) & CYP2C9 (acidic-O to hydrophobic/SOM)
    - 3D Gasteiger dipole moment & intramolecular H-bond count
    """
    keys = [
        "p3d_pbf", "p3d_npr1", "p3d_npr2", "p3d_asphericity", "p3d_eccentricity",
        "p3d_rg", "p3d_spherocity", "p3d_isf", "p3d_vol", "p3d_span_max",
        "p3d_span_mid", "p3d_span_min", "p3d_aspect_ratio", "p3d_dipole_gast",
        "p3d_imhb_count", "p3d_herg_min_N_arom_dist", "p3d_herg_max_N_arom_dist",
        "p3d_herg_n_arom_4p5_8p5", "p3d_herg_cavalli_triad",
        "p3d_cyp2d6_N_to_far_C", "p3d_cyp2d6_in_5_7A_zone", "p3d_cyp2d6_in_8_11A_zone",
        "p3d_cyp2c9_acid_to_far_C", "p3d_arom_centroid_max_span", "p3d_ok",
    ]
    out = {k: np.nan for k in keys}
    out["p3d_ok"] = 0.0
    if not do_3d or mol.GetNumHeavyAtoms() > 65:
        return out

    try:
        m3 = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        params.useRandomCoords = False
        params.maxIterations = 30
        cid = AllChem.EmbedMolecule(m3, params)
        if cid < 0:
            params.useRandomCoords = True
            params.maxIterations = 25
            cid = AllChem.EmbedMolecule(m3, params)
        if cid < 0:
            return out
        if mol.GetNumHeavyAtoms() <= 50:
            try:
                AllChem.MMFFOptimizeMolecule(m3, maxIters=25)
            except Exception:
                pass

        conf = m3.GetConformer()
        n_heavy = mol.GetNumAtoms()
        coords_heavy = np.array(
            [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(n_heavy)],
            dtype=np.float64,
        )
        # Standard RDKit 3D shape descriptors
        out["p3d_pbf"] = float(rdMolDescriptors.CalcPBF(m3))
        out["p3d_npr1"] = float(rdMolDescriptors.CalcNPR1(m3))
        out["p3d_npr2"] = float(rdMolDescriptors.CalcNPR2(m3))
        out["p3d_asphericity"] = float(rdMolDescriptors.CalcAsphericity(m3))
        out["p3d_eccentricity"] = float(rdMolDescriptors.CalcEccentricity(m3))
        out["p3d_rg"] = float(rdMolDescriptors.CalcRadiusOfGyration(m3))
        out["p3d_spherocity"] = float(rdMolDescriptors.CalcSpherocityIndex(m3))
        out["p3d_isf"] = float(rdMolDescriptors.CalcInertialShapeFactor(m3))
        out["p3d_vol"] = float(AllChem.ComputeMolVolume(m3, gridSpacing=0.8))

        # PCA principal spans (L_max, L_mid, L_min thickness)
        centered = coords_heavy - coords_heavy.mean(axis=0, keepdims=True)
        if len(coords_heavy) >= 3:
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            proj = centered @ vt.T
            spans = np.sort(proj.max(axis=0) - proj.min(axis=0))[::-1]
            out["p3d_span_max"] = float(spans[0])
            out["p3d_span_mid"] = float(spans[1])
            out["p3d_span_min"] = float(spans[2])
            out["p3d_aspect_ratio"] = float(spans[0] / max(0.5, spans[2]))

        # 3D Gasteiger dipole approximation
        if len(gasteiger_q) == n_heavy and np.all(np.isfinite(gasteiger_q)):
            dip_vec = (gasteiger_q[:, None] * centered).sum(axis=0)
            out["p3d_dipole_gast"] = float(np.linalg.norm(dip_vec) * 4.8032)

        # Intramolecular H-bond count (heavy-atom donor N/O within 2.95 A of acceptor N/O, graph dist >= 4)
        dmat_graph = Chem.GetDistanceMatrix(mol)
        donors = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() in (7, 8) and a.GetTotalNumHs() > 0]
        acceptors = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() in (7, 8)]
        imhb = 0
        for d in donors:
            for a in acceptors:
                if d != a and dmat_graph[d, a] >= 4:
                    if np.linalg.norm(coords_heavy[d] - coords_heavy[a]) <= 2.95:
                        imhb += 1
        out["p3d_imhb_count"] = float(imhb)

        # Aromatic ring centroids
        ring_info = mol.GetRingInfo()
        arom_centroids = []
        for ring in ring_info.AtomRings():
            if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
                arom_centroids.append(coords_heavy[list(ring)].mean(axis=0))
        if len(arom_centroids) >= 2:
            ac = np.array(arom_centroids)
            d_ac = np.linalg.norm(ac[:, None, :] - ac[None, :, :], axis=-1)
            out["p3d_arom_centroid_max_span"] = float(d_ac.max())
        else:
            out["p3d_arom_centroid_max_span"] = 0.0

        # Hydrophobic carbon positions
        hyd_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 6]
        hyd_pts = coords_heavy[hyd_idx] if hyd_idx else coords_heavy

        # hERG & CYP2D6 basic-N pharmacophore distances
        if 0 <= basic_idx < n_heavy:
            p_n = coords_heavy[basic_idx]
            if arom_centroids:
                dists_ar = [float(np.linalg.norm(p_n - c)) for c in arom_centroids]
                out["p3d_herg_min_N_arom_dist"] = min(dists_ar)
                out["p3d_herg_max_N_arom_dist"] = max(dists_ar)
                n_in_cav = sum(1 for d in dists_ar if 4.2 <= d <= 8.8)
                out["p3d_herg_n_arom_4p5_8p5"] = float(n_in_cav)
                out["p3d_herg_cavalli_triad"] = float(n_in_cav >= 2 and out["p3d_span_max"] >= 7.5)
            else:
                out["p3d_herg_min_N_arom_dist"] = 0.0
                out["p3d_herg_max_N_arom_dist"] = 0.0
                out["p3d_herg_n_arom_4p5_8p5"] = 0.0
                out["p3d_herg_cavalli_triad"] = 0.0
            d_c = np.linalg.norm(hyd_pts - p_n[None, :], axis=-1)
            out["p3d_cyp2d6_N_to_far_C"] = float(d_c.max())
            out["p3d_cyp2d6_in_5_7A_zone"] = float(np.sum((d_c >= 4.8) & (d_c <= 7.2)))
            out["p3d_cyp2d6_in_8_11A_zone"] = float(np.sum((d_c >= 7.8) & (d_c <= 11.2)))
        else:
            for k in [
                "p3d_herg_min_N_arom_dist", "p3d_herg_max_N_arom_dist",
                "p3d_herg_n_arom_4p5_8p5", "p3d_herg_cavalli_triad",
                "p3d_cyp2d6_N_to_far_C", "p3d_cyp2d6_in_5_7A_zone", "p3d_cyp2d6_in_8_11A_zone",
            ]:
                out[k] = 0.0

        # CYP2C9 acidic-anchor to hydrophobic C distance
        if 0 <= acidic_idx < n_heavy:
            p_a = coords_heavy[acidic_idx]
            d_ac2 = np.linalg.norm(hyd_pts - p_a[None, :], axis=-1)
            out["p3d_cyp2c9_acid_to_far_C"] = float(d_ac2.max())
        else:
            out["p3d_cyp2c9_acid_to_far_C"] = 0.0

        out["p3d_ok"] = 1.0
    except Exception:
        pass
    return out


def featurize_single_smiles(args: Tuple[Any, ...]) -> Dict[str, float]:
    """Compute complete mechanistic physics + 3D + Gasteiger descriptor vector for one SMILES.

    Accepts backward-compatible 2-tuple `(smi, do_3d)`, 3-tuple `(smi, do_3d, pka_mode)`,
    or 4-tuple `(smi, do_3d, pka_mode, precomputed_pka_dict)`.
    """
    if len(args) == 2:
        smi, do_3d = args
        pka_mode, pre_pka = "v3", None
    elif len(args) == 3:
        smi, do_3d, pka_mode = args
        pre_pka = None
    else:
        smi, do_3d, pka_mode, pre_pka = args
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return {"_valid": 0.0}

    try:
        AllChem.ComputeGasteigerCharges(mol)
        gq = np.array([
            float(a.GetProp("_GasteigerCharge")) if a.HasProp("_GasteigerCharge") else 0.0
            for a in mol.GetAtoms()
        ], dtype=np.float64)
        gq = np.where(np.isfinite(gq), gq, 0.0)
    except Exception:
        gq = np.zeros(mol.GetNumAtoms(), dtype=np.float64)

    logp = float(Crippen.MolLogP(mol))
    mr = float(Crippen.MolMR(mol))
    mw = float(Descriptors.MolWt(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    n_heavy = mol.GetNumHeavyAtoms()
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    n_arom = int(rdMolDescriptors.CalcNumAromaticRings(mol))
    n_rot = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    hbd = int(Lipinski.NumHDonors(mol))
    hba = int(Lipinski.NumHAcceptors(mol))

    # 1. Microspecies & pKa physics
    if pre_pka is not None:
        pka_d = dict(pre_pka)
    else:
        pka_d = estimate_microspecies_pka(mol, logp, pka_mode=pka_mode, use_gnn=False)
    basic_idx = int(pka_d.pop("_strongest_basic_idx", -1))
    acidic_idx = int(pka_d.pop("_strongest_acidic_idx", -1))

    # 2. Heme-Fe Type-II coordination physics
    heme_d = compute_heme_coordination_features(mol, gq)

    # 3. SOM & TDI/DILI alerts
    som_d = compute_som_and_alerts(mol, logp, n_heavy)

    # 4. 3D conformer & pharmacophore geometry
    d3 = compute_3d_pharmacophore_and_shape(mol, basic_idx, acidic_idx, gq, do_3d=do_3d)

    # 5. Electronic & physicochemical interaction terms
    q_pos_sum = float(gq[gq > 0].sum()) if len(gq) else 0.0
    q_neg_sum = float(gq[gq < 0].sum()) if len(gq) else 0.0
    elec_d = {
        "phys_gast_q_min": float(gq.min()) if len(gq) else 0.0,
        "phys_gast_q_max": float(gq.max()) if len(gq) else 0.0,
        "phys_gast_q_std": float(gq.std()) if len(gq) else 0.0,
        "phys_gast_q_pos_sum": q_pos_sum,
        "phys_gast_q_neg_sum": q_neg_sum,
        "phys_gast_q_abs_sum": float(np.abs(gq).sum()) if len(gq) else 0.0,
        "phys_logp": logp,
        "phys_mr": mr,
        "phys_mw": mw,
        "phys_tpsa": tpsa,
        "phys_fsp3": fsp3,
        "phys_n_arom_rings": float(n_arom),
        "phys_n_rot_bonds": float(n_rot),
        "phys_hbd": float(hbd),
        "phys_hba": float(hba),
        "phys_qed": float(QED.qed(mol)),
        "phys_labute_asa": float(rdMolDescriptors.CalcLabuteASA(mol)),
        "phys_logp_minus_tpsa_norm": float(logp - tpsa / 50.0),
        "phys_cyp3a4_bulk_lipo": float(mw * max(0.0, pka_d["phys_est_logd_ph74"]) / 1000.0),
        "phys_cyp1a2_planarity_idx": float(n_arom * (1.0 - fsp3) / max(1.0, mw / 250.0)),
        "phys_cyp2c9_anionic_lipo": float(pka_d["phys_frac_anion_ph74"] * max(0.0, logp)),
        "phys_cyp2d6_cationic_lipo": float(pka_d["phys_frac_cation_ph74"] * max(0.0, logp)),
        "phys_pxr_hydrophobic_bulk": float(max(0.0, logp) * (mw / 400.0) * (1.0 + 0.1 * n_rot)),
        "phys_n_halogens": float(sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() in (9, 17, 35, 53))),
        "phys_n_fluorines": float(sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 9)),
        "phys_n_sulfurs": float(sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 16)),
        "phys_n_fused_rings": float(rdMolDescriptors.CalcNumBridgeheadAtoms(mol) + rdMolDescriptors.CalcNumSpiroAtoms(mol)),
        "phys_n_het_arom_rings": float(rdMolDescriptors.CalcNumAromaticHeterocycles(mol)),
        "phys_n_carb_arom_rings": float(rdMolDescriptors.CalcNumAromaticCarbocycles(mol)),
        "phys_n_aliph_rings": float(rdMolDescriptors.CalcNumAliphaticRings(mol)),
        "phys_f_arom_atoms": float(sum(1 for a in mol.GetAtoms() if a.GetIsAromatic()) / max(1, n_heavy)),
    }

    res = {"_valid": 1.0}
    res.update(pka_d)
    res.update(heme_d)
    res.update(som_d)
    res.update(d3)
    res.update(elec_d)
    return res


def compute_physics_dataframe(
    smiles_list: List[str],
    do_3d: bool = True,
    n_workers: int = 2,
    pka_mode: str = "v3",
    use_gnn: bool = False,
) -> pd.DataFrame:
    """Compute physics + optional 3D features (capped at n_workers <= 2).

    When `pka_mode=='v3'`, runs batched MicroPKaPredictor inference once in the main process
    (supporting isolated MPS D-MPNN inference when `use_gnn=True`) before computing 2D/3D descriptors.
    """
    n_workers = min(max(1, n_workers), 2)
    pre_pka_list: Optional[List[Optional[Dict[str, float]]]] = None
    if pka_mode == "v3":
        try:
            from .micro_pka_model import get_micro_pka_predictor

            pred = get_micro_pka_predictor(enable_gnn=use_gnn)
            if pred is not None:
                mols = [Chem.MolFromSmiles(s) for s in smiles_list]
                raw_preds = pred.predict_mols_batch(mols, use_gnn=use_gnn)
                pre_pka_list = [_sanitize_v3_pka_dict(r) if r else None for r in raw_preds]
        except Exception:
            pre_pka_list = None

    if pre_pka_list is not None:
        tasks = [(s, do_3d, "precomputed", p) for s, p in zip(smiles_list, pre_pka_list)]
    else:
        tasks = [(s, do_3d, pka_mode, None) for s in smiles_list]

    if n_workers == 1 or len(tasks) < 64 or (not do_3d):
        rows = [featurize_single_smiles(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            rows = list(ex.map(featurize_single_smiles, tasks, chunksize=64))
    df = pd.DataFrame(rows)
    df.insert(0, "can_smiles", smiles_list)
    return df


def main():
    os.environ["OMP_NUM_THREADS"] = "2"
    root = Path(__file__).resolve().parents[2]
    reg = pd.read_parquet(root / "data" / "curated" / "master_molecules.parquet")
    out_p = root / "data" / "features" / "master_physics_3d.parquet"
    out_p.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[PHYSICS] Computing v3 Micro-pKa + CYP Heme + SOM/TDI + 3D ETKDGv3 features for {len(reg)} unique molecules (2 workers)...")
    smiles = reg["can_smiles"].tolist()
    df = compute_physics_dataframe(smiles, do_3d=True, n_workers=2, pka_mode="v3", use_gnn=False)
    df.insert(0, "mol_id", reg["mol_id"].values)
    df.to_parquet(out_p, index=False)
    ok_rate = float(df["p3d_ok"].mean())
    print(f"[PHYSICS] Done in {time.time() - t0:.1f}s | shape={df.shape} | 3D success={ok_rate:.2%} | saved -> {out_p}")


if __name__ == "__main__":
    main()
