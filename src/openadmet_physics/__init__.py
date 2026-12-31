"""OpenADMET-PhysNet: Tautomer-clean physics-grounded ADMET drug safety & metabolism engine."""

from __future__ import annotations

__version__ = "0.2.0"

from .curate_datasets import canonical_connectivity, canonicalize_smiles, inchi_key14
from .featurizers import smiles_to_maplight_fp, smiles_to_morgan_fp, smiles_to_rdkit2d_mqn
from .metrics_and_stats import bootstrap_ci, compute_metric, paired_bootstrap_test, st_rae
from .physics_features import (
    compute_physics_dataframe,
    estimate_microspecies_pka,
    estimate_microspecies_pka_hammett_v2,
    featurize_single_smiles,
)
from .predict_cli import mechanistic_flags

__all__ = [
    "__version__",
    "bootstrap_ci",
    "canonical_connectivity",
    "canonicalize_smiles",
    "compute_metric",
    "compute_physics_dataframe",
    "estimate_microspecies_pka",
    "estimate_microspecies_pka_hammett_v2",
    "featurize_single_smiles",
    "inchi_key14",
    "mechanistic_flags",
    "paired_bootstrap_test",
    "smiles_to_maplight_fp",
    "smiles_to_morgan_fp",
    "smiles_to_rdkit2d_mqn",
    "st_rae",
]
