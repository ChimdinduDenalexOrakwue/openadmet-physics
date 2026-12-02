#!/usr/bin/env python3
"""Unit and scientific invariant tests for OpenADMET-PhysNet."""
from __future__ import annotations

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


def test_package_public_api():
    import openadmet_physics

    assert openadmet_physics.__version__ == "0.1.0"
    can, _ = openadmet_physics.canonicalize_smiles("c1ccncc1")
    assert can == "c1ccncc1"
    phys = openadmet_physics.featurize_single_smiles((can, False))
    flags = openadmet_physics.mechanistic_flags(phys)
    assert isinstance(flags, list) and len(flags) >= 1


def test_canonicalization_and_physics_mechanisms():
    from openadmet_physics.curate_datasets import canonicalize_smiles
    from openadmet_physics.physics_features import featurize_single_smiles

    # 1. Astemizole (classic potent hERG blocker: basic piperidine amine + lipophilic aromatic)
    astemizole = "COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc3ccc(F)cc3)CC2)cc1"
    can, scaf = canonicalize_smiles(astemizole)
    assert can is not None and len(scaf) > 5
    p_ast = featurize_single_smiles((can, True))
    assert p_ast["phys_est_basic_pka_max"] >= 8.0, f"Astemizole basic pKa too low: {p_ast['phys_est_basic_pka_max']}"
    assert p_ast["phys_frac_cation_ph74"] >= 0.80
    assert p_ast["phys_herg_cat_lipo_idx"] >= 4.0
    assert p_ast["p3d_ok"] == 1.0

    # 2. Ketoconazole (classic potent CYP3A4 Type-II unhindered imidazole heme ligand)
    ketoconazole = "CC(=O)N1CCN(c2ccc(OC[C@H]3CO[C@](Cn4ccnc4)(c4ccc(Cl)cc4Cl)O3)cc2)CC1"
    can_k, _ = canonicalize_smiles(ketoconazole)
    p_keto = featurize_single_smiles((can_k, True))
    assert p_keto["phys_heme_imidazole"] >= 1.0
    assert p_keto["phys_n_unhindered_heme_N"] >= 1.0
    assert p_keto["phys_type2_azole_flag"] == 1.0

    # 3. 2,6-dimethylpyridine (ortho-blocked steric shield) vs pyridine (unhindered)
    p_pyr = featurize_single_smiles(("c1ccncc1", False))
    p_lut = featurize_single_smiles(("Cc1cccc(C)n1", False))
    assert p_pyr["phys_n_unhindered_heme_N"] == 1.0
    assert p_lut["phys_n_di_ortho_blocked_heme_N"] == 1.0
    assert p_pyr["phys_heme_N_accessibility_score"] > p_lut["phys_heme_N_accessibility_score"]

    # 4. Flurbiprofen (classic acidic CYP2C9 Arg108 ligand)
    flurbiprofen = "CC(C(=O)O)c1ccc(-c2ccccc2)c(F)c1"
    p_flurb = featurize_single_smiles((flurbiprofen, False))
    assert p_flurb["phys_est_acidic_pka_min"] <= 5.0
    assert p_flurb["phys_frac_anion_ph74"] >= 0.95

    # 5. Safrole / methylenedioxybenzene (classic CYP3A4/2D6 mechanism-based TDI alert)
    safrole = "C=CCc1ccc2c(c1)OCO2"
    p_saf = featurize_single_smiles((safrole, False))
    assert p_saf["phys_alert_methylenedioxy"] >= 1.0
    assert p_saf["phys_any_tdi_alert"] == 1.0


def test_zero_leakage_audit_all_datasets():
    from openadmet_physics.curate_datasets import inchi_key14

    # Verify InChIKey-14 merges keto-enol and charge-separated phosphorus isomers
    assert inchi_key14("CCOP(=O)(Sc1ccccc1)Sc1ccccc1") == inchi_key14("CCO[P+]([O-])(Sc1ccccc1)Sc1ccccc1")
    assert inchi_key14("O=c1cc[nH]cn1") == inchi_key14("Oc1ccncn1")

    aud_p = CUR / "dataset_audit.json"
    assert aud_p.exists(), "dataset_audit.json missing"
    aud = json.loads(aud_p.read_text())
    assert aud["registry"]["total_unique_molecules"] >= 40000
    for name, info in aud["datasets"].items():
        if "post_clean_connectivity_overlap" in info:
            assert info["post_clean_exact_smiles_overlap"] == 0, f"Exact SMILES leak in {name}"
            assert info["post_clean_connectivity_overlap"] == 0, f"Connectivity leak in {name}"
            assert info.get("post_clean_ik14_overlap", 0) == 0, f"InChIKey-14 leak in {name}"
            assert info["clean_n_train"] > 200 and info["clean_n_test"] > 50


def test_scaffold_fold_isolation():
    fold_sum = json.loads((CUR / "folds" / "fold_summary.json").read_text())
    assert len(fold_sum) >= 17
    for tag, info in fold_sum.items():
        assert info["cross_fold_scaffold_overlap"] == 0, f"Fold scaffold leak in {tag}"


def test_metrics_and_st_rae():
    from openadmet_physics.metrics_and_stats import bootstrap_ci, paired_bootstrap_test, st_rae

    yt = np.array([5.0, 6.0, 4.0, 5.5, 6.5, 3.5, 4.5, 5.2, 6.1, 4.8])
    lo = yt - 0.3
    hi = yt + 0.3
    # Predictions strictly inside credible intervals must yield exact ST-RAE = 0.0
    assert st_rae(yt, yt + 0.1, lo, hi) == 0.0
    # Mean prediction must yield exact ST-RAE = 1.0
    assert abs(st_rae(yt, np.full_like(yt, yt.mean()), lo, hi) - 1.0) < 1e-6

    ci = bootstrap_ci(yt, yt + 0.05, lambda a, b: float(np.mean(np.abs(a - b))), n_boot=500)
    assert abs(ci["point"] - 0.05) < 1e-6
    pt = paired_bootstrap_test(yt, yt + 0.05, yt + 0.5, lambda a, b: float(np.mean(np.abs(a - b))), higher_is_better=False, n_boot=500)
    assert pt["delta"] > 0.4 and pt["p_two_sided"] < 0.01


if __name__ == "__main__":
    test_package_public_api()
    test_canonicalization_and_physics_mechanisms()
    test_zero_leakage_audit_all_datasets()
    test_scaffold_fold_isolation()
    test_metrics_and_st_rae()
    print("ALL UNIT TESTS PASSED")
