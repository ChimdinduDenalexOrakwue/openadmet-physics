# OpenADMET-PhysNet

[![Interactive Web App](https://img.shields.io/badge/web%20explorer-openadmet--physics.pages.dev-16735B)](https://openadmet-physics.pages.dev)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24733473.svg)](https://doi.org/10.5281/zenodo.24733473)
[![PyPI](https://img.shields.io/pypi/v/openadmet-physics.svg)](https://pypi.org/project/openadmet-physics/)
[![CI](https://github.com/ChimdinduDenalexOrakwue/openadmet-physics/actions/workflows/ci.yml/badge.svg)](https://github.com/ChimdinduDenalexOrakwue/openadmet-physics/actions/workflows/ci.yml)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-1B365D)](#quickstart--exact-replay)
[![Clean Splits](https://img.shields.io/badge/splits-tautomer--clean%20%2817%2F17%29-007A5E)](#headline-results)
[![License: MIT](https://img.shields.io/badge/license-MIT-47505E)](https://github.com/ChimdinduDenalexOrakwue/openadmet-physics/blob/main/LICENSE)

> **Interactive Web Explorer:** [openadmet-physics.pages.dev](https://openadmet-physics.pages.dev) — inspect the 3-stage tautomer leak audit, test the live Hill CYP curve, and browse all 29 curated tests and all 22 official 5-seed PyTDC tasks in your browser.

## Why Early Drug Safety Screening Matters

In Hwang et al. (*JAMA Internal Medicine*, 2016), **57%** of late-stage drug failures stem from weak efficacy and **17%** stem from safety issues. Early ADMET screening flags toxic or poorly absorbed drugs before costly human trials. A drug can block liver enzymes (**CYP450**), clog a heart channel (**hERG**), harm the liver (**DILI**), turn on drug-clearing genes (**PXR**), or leave blood too fast.

**OpenADMET-PhysNet** predicts these drug risks before wet-lab tests. It blends 2D and 3D chemistry, quantum math, 3D protein docking, and neural models. All results span **17 public suites, 29 curated tests, 22 official 5-seed PyTDC tasks, and 48,261 unique molecules**.

![Tautomer-Aware Split Audit & Hill CYP Calibration](https://raw.githubusercontent.com/ChimdinduDenalexOrakwue/openadmet-physics/main/docs/figures/tautomer_leakage_audit.svg)

![29-Endpoint Paired-Bootstrap Win Matrix & ADMET Results](https://raw.githubusercontent.com/ChimdinduDenalexOrakwue/openadmet-physics/main/docs/figures/admet_win_matrix.svg)

---

## Two Hidden Flaws in Drug-AI Benchmarks

Drug-AI models often score high on paper yet miss real safety risks. We found two hidden flaws in standard public tests.

1. **Duplicate drugs wearing chemical "disguises":** Most benchmark tools check for train-test copies by matching text strings (`SMILES`). In water, though, a drug can shift one hydrogen atom or charge and create a new text string for the same drug. Our three-step check found **143 leaking train rows across 7 public TDC splits**, including **67 tautomer or charge disguises** missed by text filters.
2. **Missing safe drugs in dose-response data:** In the OpenADMET CYP test, full dose curves (`DRC`) came mostly from active blockers caught in an early screen. Safe, inactive drugs were left out (`CYP2D6` median `pIC50` is `4.73` in train vs. `2.31` in test), making raw models predict too much risk.

---

## How OpenADMET-PhysNet Fixes Both

We fixed both flaws first, then joined 3D physics with modern AI.

- **Disguise-proof splits (17/17 suites):** We remove all exact text, graph, and 14-character `InChIKey` tautomer overlaps from training sets while leaving every official test set `100%` untouched.
- **Physical Hill-curve calibration (`-32.6%` error on CYP):** Using only the companion `49.5 µM` training screen (`4,376` drugs, zero test overlap), a 3-parameter **Hill binding curve** restores safe drugs to training. Test error (`Macro MAE`) drops from `0.9890` to **`0.6661`** (`-32.6%`), and `Macro R²` jumps from `0.1206` to **`0.5646`**.
- **Five-pillar physics and 3D docking:** We compute **144** 2D and 3D physical features on all **48,261** drugs (`99.49%` 3D success), **28** quantum features from **GFN2-xTB v6.8.0** (`4,233` drugs), and **7,505** 3D docking runs with **AutoDock Vina v1.2.7** across six human proteins (`7CN1`, `4D6Z`, `4WNU`, `1R9O`, `2HI4`, `1M13`).

---

## Headline Results

CI live-checks every score below directly from raw predictions in [`results/preds/`](https://github.com/ChimdinduDenalexOrakwue/openadmet-physics/tree/main/results/preds) against [`results/benchmark_summary.json`](https://github.com/ChimdinduDenalexOrakwue/openadmet-physics/blob/main/results/benchmark_summary.json). All error bars use **5,000 bootstrap draws**.

- **Wins across 29 curated tests:** Beats **Morgan ECFP4 + LightGBM** on **28/29** tests (`24/29` at `p < 0.05`; `18/29` Holm-116), fine-tuned **CheMeleon D-MPNN** on **28/29**, our re-implemented **MapLight-style GBDT** on **27/29**, and **Multi-FM Pure MLP** on **23/29**.
- **Official 5-seed PyTDC `admet_group` (re-implemented vs. published baselines):** Kept strictly separate from our tautomer-clean CV runs, `OpenADMET-PhysNet` beats our re-implemented 5-seed **MapLight-style GBDT** on **`22/22`** official PyTDC tasks ([`results/tdc_22/tdc_22_official_5seed_summary.csv`](https://github.com/ChimdinduDenalexOrakwue/openadmet-physics/blob/main/results/tdc_22/tdc_22_official_5seed_summary.csv)). Against published Notwell & Wood baselines, `PhysNet Full` trails published **`MapLight`** on **`6/21`** tasks (including `3/9` core preprint tasks: `hERG`, `CYP2D6_Sub`, `CL_Micro_AZ`) and trails published **`MapLight+GNN`** on **`14/22`** tasks.
- **Zero-training 3D docking signal:** With zero ML training, 3D Vina docking into human **hERG (`7CN1`)** hits **AUROC `0.6542`** (`p = 7.01 × 10⁻³`) on test (`n = 132`) and **`0.6678`** (`p = 9.93 × 10⁻¹²`) pooled (`n = 635`).

### 1A. Clean 5-Fold CV on Tautomer-Clean TDC Splits (13 Suites)

| TDC Endpoint (Metric) | Morgan LGBM | MapLight-style (re-impl.) | FM Pure MLP | CheMeleon Pure | Physics Only | **PhysNet Full `[95% Boot CI]`** | `p` vs. Morgan / Re-impl. |
|---|---:|---:|---:|---:|---:|:---:|:---:|
| `CYP2C9_Veith` (AUPRC) | 0.7542 | 0.7914 | 0.7880 | 0.7987 | 0.7786 | **0.8054** `[0.7724, 0.8358]` | **0.0004** / **0.0096** |
| `CYP2D6_Veith` (AUPRC) | 0.6427 | 0.7271 | 0.7071 | 0.7206 | 0.7097 | **0.7469** `[0.7053, 0.7859]` | **0.0004** / **0.0024** |
| `CYP3A4_Veith` (AUPRC) | 0.8530 | 0.8897 | 0.8759 | 0.8926 | 0.8579 | **0.8957** `[0.8800, 0.9099]` | **0.0004** / **0.0164** |
| `CYP2C9_Substrate` (AUPRC) | 0.3652 | **0.4248** | 0.3545 | 0.4051 | 0.4155 | 0.4148 `[0.2914, 0.5750]` | 0.4323 / 0.7239 |
| `CYP2D6_Substrate` (AUPRC) | 0.6370 | 0.6902 | 0.7003 | 0.6793 | 0.6990 | **0.7249** `[0.5996, 0.8363]` | **0.0016** / 0.0884 |
| `CYP3A4_Substrate` (AUROC) | 0.6565 | 0.6364 | 0.6370 | 0.6257 | **0.6910** | 0.6693 `[0.5684, 0.7648]` | 0.7262 / 0.1912 |
| `hERG`† (AUROC, clean) | 0.8001 | 0.8697 | 0.8349 | 0.8209 | 0.8679 | **0.8703** `[0.7948, 0.9348]` | **0.0112** / 0.9606 |
| `DILI` (AUROC) | 0.8730 | 0.8961 | **0.9383** | 0.9048 | 0.8926 | 0.9248 `[0.8639, 0.9722]` | **0.0472** / 0.0608 |
| `Clearance_Hepatocyte_AZ` (`ρ`) | 0.3923 | 0.4760 | 0.4793 | 0.4568 | **0.5294** | 0.5166 `[0.4111, 0.6111]` | **0.0028** / 0.0872 |
| `Clearance_Microsome_AZ` (`ρ`) | 0.5658 | 0.6186 | 0.5923 | 0.5940 | 0.6349 | **0.6365** `[0.5472, 0.7146]` | **0.0176** / 0.2196 |
| `CYP1A2_Veith` (Ext., AUPRC) | 0.9190 | 0.9482 | 0.9464 | 0.9506 | 0.9381 | **0.9537** `[0.9453, 0.9617]` | **0.0004** / **0.0004** |
| `CYP2C19_Veith` (Ext., AUPRC) | 0.8564 | 0.8891 | 0.8853 | 0.8881 | 0.8742 | **0.9026** `[0.8866, 0.9172]` | **0.0004** / **0.0008** |
| `hERG_Karim`† (Ext., AUROC) | 0.8550 | 0.8967 | 0.8827 | 0.8698 | 0.8753 | **0.8979** `[0.8860, 0.9095]` | **0.0004** / 0.5603 |

*†Train overlaps and duplicates removed before training (`TDC::hERG`: `523 → 509`; `hERG_Karim`: `10,755 → 10,513`). Zero exact or tautomer overlap remains.*

### 1B. Official Unmodified 5-Seed PyTDC `admet_group` (Core 10 of 22 Tasks)

All `*_5seed_preds.npz` archives and `SHA256SUMS.txt` live in Release **[`v0.1.0-tdc-5seed`](https://github.com/ChimdinduDenalexOrakwue/openadmet-physics/releases/tag/v0.1.0-tdc-5seed)** and replay to `max|Δ| = 0.0` with `admet_group.evaluate_many()`.

| Official PyTDC Task (Metric) | **PhysNet Full (`evaluate_many`)** | Exact 4-Dec | Re-impl. 5-Seed `MapLight-style` | Matched 5-Seed `Phys.-Only` | Published TDC Refs. |
|---| :---: | :---: | :---: | :---: | :--- |
| `CYP3A4_Substrate_CarbonMangels` (AUROC) | `0.669 ± 0.014` | `0.6689 ± 0.0136` | `0.637 ± 0.023` | **`0.687 ± 0.008`** | CFA `0.667`, MiniMol `0.663` |
| `Clearance_Hepatocyte_AZ` (`ρ`) | `0.517 ± 0.011` | `0.5170 ± 0.0114` | `0.464 ± 0.013` | **`0.527 ± 0.013`** | CFA `0.536`, ML+GNN `0.498` |
| `CYP2D6_Veith` (AUPRC) | **`0.739 ± 0.003`** | `0.7389 ± 0.0028` | `0.723 ± 0.004` | `0.700 ± 0.006` | ML+GNN `0.790`, CtxPred `0.739` |
| `CYP3A4_Veith` (AUPRC) | **`0.896 ± 0.002`** | `0.8957 ± 0.0017` | `0.888 ± 0.002` | `0.854 ± 0.003` | ML+GNN `0.916`, CtxPred `0.904` |
| `CYP2C9_Veith` (AUPRC) | **`0.803 ± 0.003`** | `0.8036 ± 0.0030` | `0.785 ± 0.005` | `0.773 ± 0.001` | ML+GNN `0.859`, CtxPred `0.839` |
| `CYP2D6_Substrate_CarbonMangels` (AUPRC) | **`0.712 ± 0.013`** | `0.7117 ± 0.0130` | `0.677 ± 0.015` | `0.672 ± 0.016` | CtxPred `0.736`, ML+GNN `0.720` |
| `Clearance_Microsome_AZ` (`ρ`) | **`0.623 ± 0.013`** | `0.6232 ± 0.0123` | `0.613 ± 0.014` | `0.619 ± 0.010` | ML+GNN `0.630` *(no lead claim)* |
| `DILI` (AUROC) | **`0.904 ± 0.007`** | `0.9038 ± 0.0073` | `0.880 ± 0.015` | `0.887 ± 0.018` | MiniMol `0.956`, Zaira `0.925` |
| `hERG` (AUROC, unmodified) | `0.863 ± 0.011` | `0.8628 ± 0.0113` | `0.857 ± 0.009` | **`0.870 ± 0.014`** | ML+GNN `0.880`, CFA `0.875` |
| `CYP2C9_Substrate_CarbonMangels` (AUPRC) | **`0.418 ± 0.010`** | `0.4186 ± 0.0099` | `0.416 ± 0.018` | `0.408 ± 0.020` | MiniMol `0.474`, Zaira `0.441` |

### 2. Retrospective OpenADMET Challenge Tests (4 Suites / 16 Endpoints)

These runs load public `TEST-UNBLINDED` releases and are labeled **retrospective checks on originally blinded challenge sets**.

| Challenge / Endpoint (Metric) | `n_test` | Morgan LGBM | MapLight-style (re-impl.) | FM Pure MLP | CheMeleon Pure | **PhysNet Full** | Secondary Test Metrics | `p` vs. Re-impl. |
|---|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| **CYP Direct Inhibition (4-Isoform Macro, MAE ↓)** | **750** | 0.8197 | 0.7147 | 0.6865 | 0.7268 | **0.6661** | **MA-ST-RAE 0.5665, `ρ` 0.7417, `R²` 0.5646** | **4/4 `p ≤ 0.0016`** |
| **CYP TDI (2-Isoform Macro, MCC ↑, Putative-Neg. Aug.)** | **750** | 0.2895 | 0.3043 | 0.2877 | 0.2793 | **0.3263** | **AUROC 0.7726, AUPRC 0.4468, F1 0.4537** | `2D6`: .384 / `3A4`: .828 |
| — *Measured-Only TDI Ablation (0 putative negs.)* | *750* | ***0.2930*** | *0.2308* | *0.2205* | *0.2294* | *0.2266* | *AUROC 0.7070, AUPRC 0.3793* | *Putative negs drive 2D6 gain* |
| **PXR Induction Phase 1+2 (`pEC₅₀` MAE ↓)** | **513** | 0.5872 | 0.5014 | 0.4944 | 0.4873 | **0.4729** `[0.430, 0.518]` | **`ρ` 0.7926, `R²` 0.5110, AUC₅ 0.8980** | **0.0008** |
| **ExpansionRx 9-ADME Macro (MAE ↓)** | **2,282** | 0.3663 | 0.3251 | 0.3180 | 0.3297 | **0.3072** | **`ρ` 0.6804, `R²` 0.4173** | **9/9 wins** |

---

## Quickstart & Exact Replay

### Install & Verify All 29 Endpoints

```bash
# Option A: Install library & CLI from PyPI (Python 3.11–3.13)
uv add openadmet-physics
# or: pip install openadmet-physics

# Option B: Clone & live-verify all 29 endpoints
git clone https://github.com/ChimdinduDenalexOrakwue/openadmet-physics.git
cd openadmet-physics
uv venv --python 3.12 && uv pip install -e ".[dev]"

# 1. Run unit and chemistry checks
uv run pytest -v tests/test_openadmet.py

# 2. Live-recompute ALL 29/29 headline metrics & 5,000-resample 95% CIs
uv run python verify_openadmet.py --ci
```

### 6-Line Python Example

```python
from openadmet_physics import canonicalize_smiles, featurize_single_smiles, mechanistic_flags

can, _ = canonicalize_smiles("COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc3ccc(F)cc3)CC2)cc1")  # Astemizole
phys = featurize_single_smiles((can, True))
print(f"pKa={phys['phys_est_basic_pka_max']:.1f}  LogD7.4={phys['phys_est_logd_ph74']:.2f}  flags={mechanistic_flags(phys)}")
```

---

## Detailed Audits & Honest Limits

<details>
<summary><strong>1. Strictly Fold-Local Sensitivity &amp; Honest Limits</strong></summary>

- **Re-implemented vs. published `MapLight`:** Our internal `MapLight-style GBDT` is weaker than the published Notwell & Wood `MapLight` and `MapLight+GNN` checkpoints. Against published TDC numbers, `PhysNet Full` trails published `MapLight` on `6/21` tasks and `MapLight+GNN` on `14/22` tasks.
- **Fold-local sensitivity & catalog SVD:** The main pipeline fits catalog SVD (`foundation_svd.parquet`) across unlabeled features and reuses small validation folds in tuning. Refitting preprocessing, Hill curves, `TruncatedSVD`, and feature gating strictly inside each training fold improves `CYP_Inhibition` MAE slightly (`0.6661 → 0.6655`) and keeps headline win counts intact (`28/28/27/23`).
- **Global quantum features flip on `CYP3A4_TDI`:** Structural alerts rise in positives (`AUROC 0.5556`), while three global `GFN2-xTB` terms shift backward (`0.44–0.45`). Local site-of-metabolism quantum features (`results/som_v3/`) help address this gap.
- **Rule-based `pKa` on hard rings:** Our fast Hammett rule loses accuracy on electron-poor rings (`MAE 3.00–3.42`).
- **Rigid docking pockets:** AutoDock Vina holds protein pockets rigid and misses loop shifts or covalent iron bonds.

</details>

---

## Preprint, Sister Projects & Citation

- **Interactive Web Explorer:** [`openadmet-physics.pages.dev`](https://openadmet-physics.pages.dev) (source in `web/`).
- **Preprint (Zenodo Concept DOI):** [DOI: 10.5281/zenodo.24733473](https://doi.org/10.5281/zenodo.24733473).
- **Python Package (PyPI):** [`openadmet-physics`](https://pypi.org/project/openadmet-physics/).
- **5-Seed & Sensitivity Archive:** [GitHub Release `v0.1.0-tdc-5seed`](https://github.com/ChimdinduDenalexOrakwue/openadmet-physics/releases/tag/v0.1.0-tdc-5seed).

| Sister Project | Live Tool | Concept DOI | Focus |
|---|---|---|---|
| **[ThermoIDP](https://github.com/ChimdinduDenalexOrakwue/thermoidp)** | [thermoidp.com](https://thermoidp.com) | [`10.5281/zenodo.24708774`](https://doi.org/10.5281/zenodo.24708774) | Disordered-protein clumping & confidence-gated pLM fusion |
| **[ThermoAb](https://github.com/ChimdinduDenalexOrakwue/thermoab)** | [thermoab.dev](https://thermoab.dev) | [`10.5281/zenodo.24727880`](https://doi.org/10.5281/zenodo.24727880) | Signed 3D axial electrostatics for antibody developability |
| **[ThermoRNA](https://github.com/ChimdinduDenalexOrakwue/thermorna)** | [thermorna.com](https://thermorna.com) | [`10.5281/zenodo.24733469`](https://doi.org/10.5281/zenodo.24733469) | Pure-Rust RNA partition function & mRNA codon design |

**Author:** Chimdindu Denalex Orakwue ([ORCID: 0009-0003-9851-042X](https://orcid.org/0009-0003-9851-042X)) · **License:** [MIT License](https://github.com/ChimdinduDenalexOrakwue/openadmet-physics/blob/main/LICENSE).
