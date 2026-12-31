#!/usr/bin/env python3
"""Unit and scientific invariant tests for OpenADMET-PhysNet."""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
CUR = ROOT / "data" / "curated"
FEAT = ROOT / "data" / "features"
RES = ROOT / "results"


def _check(cond: bool, msg: str = "OpenADMET unit test assertion failed") -> None:
    """Unconditional (-OB-safe) invariant check raising AssertionError on failure."""
    if not cond:
        raise AssertionError(msg)


def test_package_public_api():
    import openadmet_physics

    _check(openadmet_physics.__version__ == "0.2.0", f"Unexpected version: {openadmet_physics.__version__}")
    can, _ = openadmet_physics.canonicalize_smiles("c1ccncc1")
    _check(can == "c1ccncc1", f"Unexpected canonical SMILES: {can!r}")
    phys = openadmet_physics.featurize_single_smiles((can, False))
    flags = openadmet_physics.mechanistic_flags(phys)
    _check(isinstance(flags, list) and len(flags) >= 1, f"Unexpected mechanistic_flags: {flags!r}")

    for mod_name in (
        "calibrate_openadmet_cyp_train",
        "compute_xtb_qm",
        "curate_datasets",
        "featurizers",
        "generate_figures",
        "make_scaffold_folds",
        "metrics_and_stats",
        "micro_pka_model",
        "multitask_gnn_features",
        "nested_cv_utils",
        "physics_features",
        "predict_cli",
        "prepare_colab_bundle",
        "som_xtb_features",
        "structural_physics_analysis",
    ):
        mod = importlib.import_module(f"openadmet_physics.{mod_name}")
        _check(mod is not None, f"Failed to import openadmet_physics.{mod_name}")


def test_v020_new_modules():
    from openadmet_physics.micro_pka_model import BASIC_SITE_SMARTS, ACIDIC_SITE_SMARTS
    from openadmet_physics.nested_cv_utils import FOLD_PAIRS, deterministic_inner_es_split, pair_key, pair_tag
    from openadmet_physics.physics_features import featurize_single_smiles
    from openadmet_physics.som_xtb_features import HA_TO_EV

    _check(len(BASIC_SITE_SMARTS) >= 15 and len(ACIDIC_SITE_SMARTS) >= 15, "Micro-pKa SMARTS incomplete")
    _check(len(FOLD_PAIRS) == 10, f"Expected 10 pairwise folds, got {len(FOLD_PAIRS)}")
    _check(pair_key(4, 1) == (1, 4) and pair_tag(4, 1) == "p14", "pair_key/pair_tag invariant failed")

    y_reg = np.linspace(0.0, 1.0, 40)
    tr_idx, es_idx = deterministic_inner_es_split(y_reg, task="regression", seed=42, es_frac=0.15)
    _check(len(set(tr_idx) & set(es_idx)) == 0 and len(tr_idx) + len(es_idx) == len(y_reg), "ES split overlap")
    _check(abs(HA_TO_EV - 27.211386245988) < 1e-9, "HA_TO_EV constant mismatch")

    p_ham = featurize_single_smiles(("c1ccncc1", False, "hammett_v2"))
    _check(p_ham["_valid"] == 1.0 and p_ham["phys_n_unhindered_heme_N"] == 1.0, "3-tuple featurize failed")


def test_canonicalization_and_physics_mechanisms():
    from openadmet_physics.curate_datasets import canonicalize_smiles
    from openadmet_physics.physics_features import featurize_single_smiles

    # 1. Astemizole (classic potent hERG blocker: basic piperidine amine + lipophilic aromatic)
    astemizole = "COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc3ccc(F)cc3)CC2)cc1"
    can, scaf = canonicalize_smiles(astemizole)
    _check(can is not None and len(scaf) > 5, f"Invalid Astemizole canonicalization/scaffold: can={can!r}, scaf={scaf!r}")
    p_ast = featurize_single_smiles((can, True))
    _check(p_ast["phys_est_basic_pka_max"] >= 8.0, f"Astemizole basic pKa too low: {p_ast['phys_est_basic_pka_max']}")
    _check(p_ast["phys_frac_cation_ph74"] >= 0.80, f"Astemizole cation fraction too low: {p_ast['phys_frac_cation_ph74']}")
    _check(p_ast["phys_herg_cat_lipo_idx"] >= 4.0, f"Astemizole hERG cat_lipo_idx too low: {p_ast['phys_herg_cat_lipo_idx']}")
    _check(p_ast["p3d_ok"] == 1.0, f"Astemizole p3d_ok != 1.0: {p_ast['p3d_ok']}")

    # 2. Ketoconazole (classic potent CYP3A4 Type-II unhindered imidazole heme ligand)
    ketoconazole = "CC(=O)N1CCN(c2ccc(OC[C@H]3CO[C@](Cn4ccnc4)(c4ccc(Cl)cc4Cl)O3)cc2)CC1"
    can_k, _ = canonicalize_smiles(ketoconazole)
    p_keto = featurize_single_smiles((can_k, True))
    _check(p_keto["phys_heme_imidazole"] >= 1.0, f"Ketoconazole phys_heme_imidazole={p_keto['phys_heme_imidazole']}")
    _check(p_keto["phys_n_unhindered_heme_N"] >= 1.0, f"Ketoconazole phys_n_unhindered_heme_N={p_keto['phys_n_unhindered_heme_N']}")
    _check(p_keto["phys_type2_azole_flag"] == 1.0, f"Ketoconazole phys_type2_azole_flag={p_keto['phys_type2_azole_flag']}")

    # 3. 2,6-dimethylpyridine (ortho-blocked steric shield) vs pyridine (unhindered)
    p_pyr = featurize_single_smiles(("c1ccncc1", False))
    p_lut = featurize_single_smiles(("Cc1cccc(C)n1", False))
    _check(p_pyr["phys_n_unhindered_heme_N"] == 1.0, f"Pyridine phys_n_unhindered_heme_N={p_pyr['phys_n_unhindered_heme_N']}")
    _check(p_lut["phys_n_di_ortho_blocked_heme_N"] == 1.0, f"2,6-lutidine phys_n_di_ortho_blocked_heme_N={p_lut['phys_n_di_ortho_blocked_heme_N']}")
    _check(
        p_pyr["phys_heme_N_accessibility_score"] > p_lut["phys_heme_N_accessibility_score"],
        f"Pyridine accessibility ({p_pyr['phys_heme_N_accessibility_score']}) <= lutidine ({p_lut['phys_heme_N_accessibility_score']})",
    )

    # 4. Flurbiprofen (classic acidic CYP2C9 Arg108 ligand)
    flurbiprofen = "CC(C(=O)O)c1ccc(-c2ccccc2)c(F)c1"
    p_flurb = featurize_single_smiles((flurbiprofen, False))
    _check(p_flurb["phys_est_acidic_pka_min"] <= 5.0, f"Flurbiprofen acidic pKa too high: {p_flurb['phys_est_acidic_pka_min']}")
    _check(p_flurb["phys_frac_anion_ph74"] >= 0.95, f"Flurbiprofen anion fraction too low: {p_flurb['phys_frac_anion_ph74']}")

    # 5. Safrole / methylenedioxybenzene (classic CYP3A4/2D6 mechanism-based TDI alert)
    safrole = "C=CCc1ccc2c(c1)OCO2"
    p_saf = featurize_single_smiles((safrole, False))
    _check(p_saf["phys_alert_methylenedioxy"] >= 1.0, f"Safrole phys_alert_methylenedioxy={p_saf['phys_alert_methylenedioxy']}")
    _check(p_saf["phys_any_tdi_alert"] == 1.0, f"Safrole phys_any_tdi_alert={p_saf['phys_any_tdi_alert']}")


def test_zero_leakage_audit_all_datasets():
    from openadmet_physics.curate_datasets import inchi_key14

    # Verify InChIKey-14 merges keto-enol and charge-separated phosphorus isomers
    _check(
        inchi_key14("CCOP(=O)(Sc1ccccc1)Sc1ccccc1") == inchi_key14("CCO[P+]([O-])(Sc1ccccc1)Sc1ccccc1"),
        "InChIKey-14 failed to merge charge-separated phosphorus isomers",
    )
    _check(
        inchi_key14("O=c1cc[nH]cn1") == inchi_key14("Oc1ccncn1"),
        "InChIKey-14 failed to merge keto-enol tautomers",
    )

    aud_p = CUR / "dataset_audit.json"
    _check(aud_p.exists(), "dataset_audit.json missing")
    aud = json.loads(aud_p.read_text())
    _check(aud["registry"]["total_unique_molecules"] >= 40000, f"Too few unique molecules: {aud['registry']['total_unique_molecules']}")
    for name, info in aud["datasets"].items():
        if "post_clean_connectivity_overlap" in info:
            _check(info["post_clean_exact_smiles_overlap"] == 0, f"Exact SMILES leak in {name}")
            _check(info["post_clean_connectivity_overlap"] == 0, f"Connectivity leak in {name}")
            _check(info.get("post_clean_ik14_overlap", 0) == 0, f"InChIKey-14 leak in {name}")
            _check(info["clean_n_train"] > 200 and info["clean_n_test"] > 50, f"Unexpected dataset size in {name}: {info}")


def test_scaffold_fold_isolation():
    fold_sum = json.loads((CUR / "folds" / "fold_summary.json").read_text())
    _check(len(fold_sum) >= 17, f"Expected >= 17 fold summaries, got {len(fold_sum)}")
    for tag, info in fold_sum.items():
        _check(info["cross_fold_scaffold_overlap"] == 0, f"Fold scaffold leak in {tag}")


def test_metrics_and_st_rae():
    from openadmet_physics.metrics_and_stats import bootstrap_ci, paired_bootstrap_test, st_rae

    yt = np.array([5.0, 6.0, 4.0, 5.5, 6.5, 3.5, 4.5, 5.2, 6.1, 4.8])
    lo = yt - 0.3
    hi = yt + 0.3
    # Predictions strictly inside credible intervals must yield exact ST-RAE = 0.0
    _check(st_rae(yt, yt + 0.1, lo, hi) == 0.0, "ST-RAE inside credible interval != 0.0")
    # Mean prediction must yield exact ST-RAE = 1.0
    _check(abs(st_rae(yt, np.full_like(yt, yt.mean()), lo, hi) - 1.0) < 1e-6, "ST-RAE for mean prediction != 1.0")

    ci = bootstrap_ci(yt, yt + 0.05, lambda a, b: float(np.mean(np.abs(a - b))), n_boot=500)
    _check(abs(ci["point"] - 0.05) < 1e-6, f"bootstrap_ci point mismatch: {ci['point']}")
    pt = paired_bootstrap_test(yt, yt + 0.05, yt + 0.5, lambda a, b: float(np.mean(np.abs(a - b))), higher_is_better=False, n_boot=500)
    _check(pt["delta"] > 0.4 and pt["p_two_sided"] < 0.01, f"paired_bootstrap_test unexpected result: {pt}")


if __name__ == "__main__":
    test_package_public_api()
    test_v020_new_modules()
    test_canonicalization_and_physics_mechanisms()
    test_zero_leakage_audit_all_datasets()
    test_scaffold_fold_isolation()
    test_metrics_and_st_rae()
    print("ALL UNIT TESTS PASSED")
