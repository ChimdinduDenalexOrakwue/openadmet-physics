# OpenADMET-PhysNet

[![Interactive Web App](https://img.shields.io/badge/web%20explorer-openadmet--physics.pages.dev-16735B)](https://openadmet-physics.pages.dev)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24733473.svg)](https://doi.org/10.5281/zenodo.24733473)
[![PyPI](https://img.shields.io/pypi/v/openadmet-physics.svg)](https://pypi.org/project/openadmet-physics/)
[![CI](https://github.com/ChimdinduDenalexOrakwue/openadmet-physics/actions/workflows/ci.yml/badge.svg)](https://github.com/ChimdinduDenalexOrakwue/openadmet-physics/actions/workflows/ci.yml)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-1B365D)](#quickstart--exact-replay)
[![Clean Splits](https://img.shields.io/badge/splits-tautomer--clean%20(17%2F17)-007A5E)](#headline-results)
[![License: MIT](https://img.shields.io/badge/license-MIT-47505E)](LICENSE)

> **Interactive Web Explorer:** [openadmet-physics.pages.dev](https://openadmet-physics.pages.dev) — inspect the 3-stage tautomer leak audit, test the live Hill CYP curve, and browse all 29 curated tests and 10 official 5-seed PyTDC tasks in your browser.

## Why Early Drug Safety Screening Matters

In Hwang et al. (*JAMA Internal Medicine*, 2016), **57%** of late-stage clinical failures stem from inadequate efficacy and **17%** stem from safety concerns. That makes early ADMET screening essential to flag toxic or poorly absorbed drugs before costly trials. A drug can block liver cleanup enzymes (**CYP450**), clog a heart rhythm channel (**hERG**), harm the liver (**DILI**), turn on drug-clearing genes (**PXR**), or leave the blood too fast.

**OpenADMET-PhysNet** predicts these drug risks before wet-lab tests. It blends 2D and 3D chemistry, quantum math, 3D protein docking, and neural models. All results cover **17 public suites, 29 safety and metabolism tests, and 48,261 unique molecules**.

![Tautomer-Aware Split Audit & Hill CYP Calibration](docs/figures/tautomer_leakage_audit.svg)

![29-Endpoint Paired-Bootstrap Win Matrix & Flagship ADMET Results](docs/figures/admet_win_matrix.svg)

---

## Two Hidden Flaws in Drug-AI Benchmarks

Drug-AI models often score high on paper but miss real safety risks. We found two hidden flaws in standard public tests.

1. **Duplicate molecules wearing chemical "disguises":** Most benchmark tools look for train-test copies by matching text strings (`SMILES`). In water, though, one molecule can move a hydrogen atom or shift a formal charge. That makes a new text string for the exact same drug. Our three-step check found **143 leaking train rows across 7 public TDC splits**. That includes **67 tautomer or charge disguises** missed by standard text filters (`59` unique chemical keys; `0/67` heavy-atom mismatches).
2. **Missing safe drugs in dose-response data:** In the OpenADMET CYP challenge, full dose-response curves (`DRC`) came mostly from active blockers caught in an early screen. Safe, inactive drugs were mostly left out (`CYP2D6` median `pIC50` is `4.73` in DRC train vs. `2.31` in test). Models trained only on DRC rows guess too much risk for normal drugs.

---

## How OpenADMET-PhysNet Fixes Both

We fixed both flaws first, then fused physics with modern AI.

- **Disguise-proof splits (17/17 suites):** We remove all exact text, connectivity, and 14-character `InChIKey` tautomer overlaps from training sets. Every official test set stays 100% untouched. Inside training, 5-fold cross-validation separates chemical scaffolds with zero cross-fold overlap.
- **Physical Hill-curve calibration (`-32.6%` error on CYP inhibition):** We use only the companion `49.5 µM` single-dose training screen (`4,376` drugs, zero test overlap). A 3-parameter **Hill binding curve** with inverse-variance weights brings safe, inactive drugs back into training. Test error (`Macro MAE`) drops from `0.9890` to **`0.6661`** (`-32.6%`). The official `MA-ST-RAE` drops from `0.8167` to **`0.5665`** (`-30.6%`), and `Macro R²` jumps from `0.1206` to **`0.5646`** (`Macro ρ`: `0.6864 → 0.7417`).
- **Five-pillar physics + AI fusion:** We compute **144** 2D and 3D physical features on all **48,261** molecules (`99.49%` 3D success). On core safety suites, we add **28** quantum features from **GFN2-xTB v6.8.0** (`4,233` drugs, `98.94%` converged) and **7,505** 3D docking runs (`7,460` converged, `99.40%`) with **AutoDock Vina v1.2.7** across six human proteins (`7CN1`, `4D6Z`, `4WNU`, `1R9O`, `2HI4`, `1M13`). Five model families blend using out-of-fold weights only, with no external lab-assay pretraining.

---

## Headline Results

CI live-checks every score below directly from raw prediction files in [`results/preds/`](results/preds/) against [`results/benchmark_summary.json`](results/benchmark_summary.json). All error bars and `p`-values use **5,000 bootstrap resamples**.

- **Wins across 29 safety and metabolism tests:** Beats **Morgan ECFP4 + LightGBM** on **28/29** tests (`24/29` at `p < 0.05`; `18/29` after Holm–Bonferroni across 116 tests). Beats fine-tuned **CheMeleon D-MPNN** on **28/29** (`18/29` nominal; `12/29` Holm-116). Beats **MapLight GBDT** on **27/29** (`17/29` nominal; `9/29` Holm-116). Beats **Multi-FM Pure MLP** on **23/29** (`16/29` nominal; `11/29` Holm-116).
- **Controlled physics lift:** Adding our 144 physics features to the same neural model beats pure neural networks on **22/29** tests (`15/17` suites) for CheMeleon and **21/29** for Multi-FM.
- **Official 5-seed PyTDC `admet_group` (10 of 22 tasks):** Kept separate from our clean 5-fold CV runs, `OpenADMET-PhysNet` beats matched 5-seed **MapLight GBDT** on **10/10** tasks. On `Clearance_Microsome_AZ`, our score (`0.623 ± 0.013`) sits below live leader `MapLight+GNN` (`0.630`), so we claim no lead there.
- **Zero-training 3D docking signal:** With no ML training at all, 3D Vina docking into the human **hERG (`7CN1`)** cryo-EM pore hits **AUROC `0.6542`** (`p = 7.01 × 10⁻³`) on `TDC::hERG` test (`n = 132`) and **`0.6678`** (`p = 9.93 × 10⁻¹²`) pooled (`n = 635`).

### 1A. Clean 5-Fold CV on Tautomer-Clean TDC Splits (13 Suites)

These single-split clean runs stay separate from the unmodified 5-seed PyTDC runs in Table 1B.

| TDC Endpoint (Metric) | Morgan LGBM | MapLight GBDT | FM Pure MLP | CheMeleon Pure | Physics Only | **PhysNet Full `[95% Boot CI]`** | `p` vs. Morgan / MapLight |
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

*†We removed train overlaps and intra-train copies before training (`TDC::hERG`: `523 → 509`; `TDC::hERG_Karim`: `10,755 → 10,513`). Zero exact, connectivity, or tautomer overlap remains.*

### 1B. Official Unmodified 5-Seed PyTDC `admet_group` (10 Selected Tasks out of 22)

All **11 `*_5seed_preds.npz`** archives (`55` seeds), `SHA256SUMS.txt`, and replay scripts live in Release **[`v0.1.0-tdc-5seed`](https://github.com/ChimdinduDenalexOrakwue/openadmet-physics/releases/tag/v0.1.0-tdc-5seed)**. They replay to `max|Δ| = 0.0` with `admet_group.evaluate_many()`.

| Official PyTDC Task (Metric) | **PhysNet Full (`evaluate_many`)** | Exact 4-Dec | Matched 5-Seed `MapLight` | Matched 5-Seed `Phys.-Only` | Published TDC Refs. |
|---| :---: | :---: | :---: | :---: | :--- |
| `CYP3A4_Substrate_CarbonMangels` (AUROC) | `0.669 ± 0.014` | `0.6689 ± 0.0136` | `0.637 ± 0.023` | **`0.687 ± 0.008`** | CFA `0.667`, MiniMol `0.663`, ML+GNN `0.647` |
| `Clearance_Hepatocyte_AZ` (`ρ`) | `0.517 ± 0.011` | `0.5170 ± 0.0114` | `0.464 ± 0.013` | **`0.527 ± 0.013`** | CFA `0.536`, ML+GNN `0.498`, MapL `0.466` |
| `CYP2D6_Veith` (AUPRC) | **`0.739 ± 0.003`** | `0.7389 ± 0.0028` | `0.723 ± 0.004` | `0.700 ± 0.006` | ML+GNN `0.790`, CtxPred `0.739`, MapL `0.723` |
| `CYP3A4_Veith` (AUPRC) | **`0.896 ± 0.002`** | `0.8957 ± 0.0017` | `0.888 ± 0.002` | `0.854 ± 0.003` | ML+GNN `0.916`, CtxPred `0.904`, MapL `0.881` |
| `CYP2C9_Veith` (AUPRC) | **`0.803 ± 0.003`** | `0.8036 ± 0.0030` | `0.785 ± 0.005` | `0.773 ± 0.001` | ML+GNN `0.859`, CtxPred `0.839`, MapL `0.783` |
| `CYP2D6_Substrate_CarbonMangels` (AUPRC) | **`0.712 ± 0.013`** | `0.7117 ± 0.0130` | `0.677 ± 0.015` | `0.672 ± 0.016` | CtxPred `0.736`, ML+GNN `0.720`, MapL `0.713` |
| `Clearance_Microsome_AZ` (`ρ`) | **`0.623 ± 0.013`** | `0.6232 ± 0.0123` | `0.613 ± 0.014` | `0.619 ± 0.010` | ML+GNN `0.630`, MiniMol `0.628`, MapL `0.626` *(no lead claim)* |
| `DILI` (AUROC) | **`0.904 ± 0.007`** | `0.9038 ± 0.0073` | `0.880 ± 0.015` | `0.887 ± 0.018` | MiniMol `0.956`, Zaira `0.925`, ML+GNN `0.917` |
| `hERG` (AUROC, official unmodified) | `0.863 ± 0.011` | `0.8628 ± 0.0113` | `0.857 ± 0.009` | **`0.870 ± 0.014`** | ML+GNN `0.880`, CFA `0.875`, MapL `0.871` |
| `CYP2C9_Substrate_CarbonMangels` (AUPRC) | **`0.418 ± 0.010`** | `0.4186 ± 0.0099` | `0.416 ± 0.018` | `0.408 ± 0.020` | MiniMol `0.474`, Zaira `0.441`, ML+GNN `0.437` |
| *Separated Ablation: `hERG` (`clean_trva`, `train`+`valid` clean)* | **`0.871 ± 0.007`** | `0.8713 ± 0.0068` | `0.852 ± 0.010` | **`0.875 ± 0.010`** | Mean delta `+0.008513`, Wilcoxon `p = 0.1875`; `6/523` raw IK14 / `7/523` union |

### 2. Retrospective OpenADMET Challenge Tests (4 Suites / 16 Endpoints)

These suites load the public `TEST-UNBLINDED` releases and lack a dated live-window receipt. We therefore label them **retrospective evaluations on originally blinded challenge test partitions**.

| Challenge / Endpoint (Metric) | `n_test` | Morgan LGBM | MapLight GBDT | FM Pure MLP | CheMeleon Pure | **PhysNet Full** | Secondary Test Metrics | `p` vs. MapLight |
|---|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| **CYP Direct Inhibition (4-Isoform Macro, MAE ↓)** | **750** | 0.8197 | 0.7147 | 0.6865 | 0.7268 | **0.6661** | **MA-ST-RAE 0.5665, `ρ` 0.7417, `R²` 0.5646** | **4/4 `p ≤ 0.0016` (3/4 Holm-116)** |
| — `CYP1A2 / 2C9 / 2D6 / 3A4` MAE | 748–750 | .773 / .686 / 1.09 / .730 | .700 / .603 / .915 / .641 | .729 / .582 / .834 / .601 | .721 / .603 / .942 / .642 | **.670 / .564 / .819 / .612** | `ρ`: .803 / .810 / .537 / .818 | **.0016 / .0004 / .0004 / .0004** |
| **CYP TDI (2-Isoform Macro, MCC ↑, Putative-Neg. Aug.)** | **750** | 0.2895 | 0.3043 | 0.2877 | 0.2793 | **0.3263** | **AUROC 0.7726, AUPRC 0.4468 (Morg. 0.4702), F1 0.4537** | `2D6`: .384 / `3A4`: .828 |
| — *Measured-Label-Only TDI Ablation (0 putative negs.)* | *750* | ***0.2930*** | *0.2308* | *0.2205* | *0.2294* | *0.2266* | *AUROC 0.7070, AUPRC 0.3793 (2D6 ΔMCC `+0.1899`, `p=.0044`)* | *3A4 n.s. (`ΔMCC=+0.0093`, `p=.5991`)* |
| **PXR Induction Phase 1+2 (`pEC₅₀` MAE ↓)** | **513** | 0.5872 | 0.5014 | 0.4944 | 0.4873 | **0.4729** `[0.430, 0.518]` | **`ρ` 0.7926, `R²` 0.5110, AUC₅ 0.8980** | **0.0008** (`0.0024` scaf.) |
| **ExpansionRx 9-ADME Macro (MAE ↓)**\* | **2,282** | 0.3663 | 0.3251 | 0.3180 | 0.3297 | **0.3072** | **`ρ` 0.6804, `R²` 0.4173** | **9/9 wins (7/9 nom.; 5/9 Holm-116 & cluster)** |

*\*`AUC₅` is AUROC at `pEC₅₀ >= 5`. `ExpansionRx` `LogD` uses raw units (`0.4617`, `ρ = 0.8073`). The other 8 tasks (`KSOL`, `HLM/MLM CLint`, `Caco-2 Papp/Efflux`, `MPPB`, `MBPB`, `MGMB`) use `log10(x + 1)` units.*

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

# Install with uv (Python 3.11–3.13) or pip
uv venv --python 3.12 && uv pip install -e ".[dev]"
# or: pip install -e ".[dev]"

# 1. Run unit and chemistry checks
uv run pytest -v tests/test_openadmet.py

# 2. Live-recompute ALL 29/29 headline metrics & 5,000-resample 95% CIs
uv run python verify_openadmet.py --ci
```

### Replay Release `v0.1.0-tdc-5seed` (Flat Directory, No Repo Clone Needed)

Use **Python 3.11 or 3.12** for the PyTDC replay (`PyTDC` does not yet support Python 3.13). Installing `PyTDC` with `--no-deps` avoids its stale optional pins while keeping the exact replay stack tested in a clean Python 3.12 environment:

```bash
mkdir -p tdc_5seed_assets && cd tdc_5seed_assets
gh release download v0.1.0-tdc-5seed -R ChimdinduDenalexOrakwue/openadmet-physics

# Create a fresh Python 3.11 or 3.12 environment (tested on Python 3.12.13)
uv venv --python 3.12 .venv-tdc
source .venv-tdc/bin/activate
uv pip install "rdkit>=2025.3,<2026.0" numpy scipy scikit-learn pandas requests tqdm fuzzywuzzy packaging huggingface-hub "setuptools<81"
uv pip install --no-deps PyTDC
# (Without uv: use `python3.12 -m venv .venv-tdc`, activate it, and replace `uv pip` with `pip`.)

# Replay all 11 5-seed TDC admet_group archives + SHA-256 checks (4/4 PASS)
env -u PYTHONPATH python -OB replay_tdc_5seed.py --dir .

# Replay fold-local Hill CYP + all 29 strictly fold-local tabular sensitivity archives (2/2 PASS)
env -u PYTHONPATH python -OB run_fold_local_inductive_sensitivity.py --part replay --release-dir .
```

### 6-Line Python Example

```python
from openadmet_physics import canonicalize_smiles, featurize_single_smiles, mechanistic_flags

can, _ = canonicalize_smiles("COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc3ccc(F)cc3)CC2)cc1")  # Astemizole
phys = featurize_single_smiles((can, True))
print(f"pKa={phys['phys_est_basic_pka_max']:.1f}  LogD7.4={phys['phys_est_logd_ph74']:.2f}  flags={mechanistic_flags(phys)}")
```

### CLI Inspector & Featurizer

```bash
# Print verified summary across all 29 endpoints
openadmet-physics inspect

# Profile Astemizole (hERG risk) and Ketoconazole (CYP heme-Fe binder)
openadmet-physics featurize --smiles \
  "COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc3ccc(F)cc3)CC2)cc1" \
  "CC(=O)N1CCN(c2ccc(OC[C@H]3CO[C@](Cn4ccnc4)(c4ccc(Cl)cc4Cl)O3)cc2)CC1"
```

---

## Detailed Audits, Caveats & Limitations

<details>
<summary><strong>1. Transductive SVD vs. Strictly Fold-Local Sensitivity (All 29 Endpoints)</strong></summary>

Primary archived tree and kernel models (Pillars 1–3) used unsupervised 288-d `TruncatedSVD` fit on the unlabeled 48,261-molecule catalog, plus full-train `keep_fp` masks. Neural Pillars 4–5 were already fit per fold. No test labels were used in fitting, tuning, or stacking.

We tested those choices directly across all 29 endpoints. For each fold `k`, we refit preprocessing, 3-parameter Hill fits, `TruncatedSVD`, `keep_fp`, and optional xTB/Vina block gating (`cov_tr_k >= 0.85`) strictly on training folds (`folds != k`), with no validation or test feature peeking. Tree models (LightGBM, CatBoost, XGBoost) used standard validation-fold `eval_set` early stopping to pick tree counts. Already-per-fold neural Pillars 4–5 stayed fixed. Individual steps were not ablated one by one.

| Sensitivity Audit Metric | Primary Archive | Strictly Fold-Local Rerun | Artifact / Exact Details |
|---|---:|---:|---|
| `OpenADMET::CYP_Inhibition` Macro MAE (↓) | `0.6661` | **`0.6655`** | `MA-ST-RAE 0.5666`, `ρ = 0.7419`, `R² = 0.5647`; `20` fold-local Hill fits (`results/fold_local_hill_params.json`, `results/per_benchmark/openadmet__cyp_inhibition_fold_local_inductive.json`) |
| All-29 Direction-Normalized Median Δ | — | **`+0.0004`** | Positive = fold-local better; fold-local ≥ archive on `20/29` (`results/fold_inductive_svd_sensitivity.json`) |
| All-29 Raw Signed Median Δ (inductive − archive) | — | **`-0.0003`** | Mean `|Δ| = 0.00349` overall / `0.00187` on 27 non-TDI endpoints |
| `ExpansionRx` Macro MAE / `PXR` MAE (↓) | `0.3072` / `0.4729` | **`0.3067`** / **`0.4722`** | All 29 `fold_inductive__*.npz` archived in `v0.1.0-tdc-5seed`; driver: `scripts/run_fold_local_inductive_sensitivity.py` |
| Headline Win Counts (Morgan / CheMeleon / MapLight / FM) | `28 / 28 / 27 / 23` | **`28 / 28 / 27 / 23`** | **`28/29`** vs. fold-local `MapLight` |

</details>

<details>
<summary><strong>2. CYP TDI Weights, Measured-Only Ablation, hERG clean_trva &amp; Leakage Audit</strong></summary>

Every audit caveat below is backed by a checked JSON file in this repo.

| Audit Topic | Key Numbers & Protocol Details | Source File |
|---|---|---|
| **CYP TDI putative-negative weights** | `2,725` `CYP2D6` and `197` `CYP3A4` unmeasured primary-screen non-inhibitors (`log2fc_fdr > 0.05` or `log2fc_estimate >= -0.15`) get putative label `0` with unit weight `w_i = 1.0` (`std_cols` omitted in `openadmet__cyp_tdi`). | [`data/curated/openadmet_cyp_hill_calibration.json`](data/curated/openadmet_cyp_hill_calibration.json) |
| **CYP TDI measured-only ablation** | With `0` putative negatives, `PhysNet Full` drops from `MA-MCC = 0.3263` (`AUROC 0.7726`, `AUPRC 0.4468` vs. Morgan `0.4702`) to `MA-MCC = 0.2266` (below Morgan `0.2930`). Putative-negative bias correction drives the `CYP2D6_is_TDI` gain (`ΔMCC = +0.1899`, `p = 0.0044`); `CYP3A4_is_TDI` has no significant change (`ΔMCC = +0.0093`, `p = 0.5991`). | [`results/per_benchmark/openadmet__cyp_tdi_measured_only.json`](results/per_benchmark/openadmet__cyp_tdi_measured_only.json) |
| **Separated `hERG` `clean_trva` ablation** | Removing test overlaps from both `train` and `valid` (`6/523` raw first-block InChIKey / `7/523` union; `fit_time_bound_v2` provenance) moves `PhysNet Full` from `0.863 ± 0.011` (`0.8628 ± 0.0113`) to **`0.871 ± 0.007`** (`0.8713 ± 0.0068`; unrounded delta **`+0.008513`**, Wilcoxon `p = 0.1875`). Matched `MapLight` moves `0.857 → 0.852`. | [`results/tdc_5seed_results.json`](results/tdc_5seed_results.json), [`results/herg_clean_trva_fitted_row_ids.json`](results/herg_clean_trva_fitted_row_ids.json) |
| **3-stage split-leakage breakdown** | `143` removed train rows across 7 TDC splits: `12` canonical, `64` connectivity/stereo, `67` Stage-3 first-block InChIKey tautomer/charge rows (`0/67` heavy-atom mismatches across `59` global keys / `62` per-suite sum: `59/67` in `hERG_Karim`, `6` in 4 official `admet_group` splits, `2` in `CYP2C19_Veith`), plus `153` intra-train duplicates in `Clearance_Hepatocyte_AZ`. | [`data/curated/dataset_audit.json`](data/curated/dataset_audit.json) |
| **Multiplicity & cluster bootstrap** | Global Holm–Bonferroni(116): `18/29` (Morgan), `12/29` (CheMeleon Pure), `9/29` (MapLight), `11/29` (FM Pure). Bemis–Murcko scaffold / Butina series clusters: `15/10/8/7` Holm-116 (`24/16/15/16` nominal). | [`results/statistical_sensitivity_audit.json`](results/statistical_sensitivity_audit.json) |

</details>

<details>
<summary><strong>3. Zero-Training Biophysical Signals, Honest Limitations &amp; Full Pipeline</strong></summary>

With zero ML training, raw physics and 3D docking match textbook human enzymology (two-sided SciPy Mann–Whitney `U` and Spearman tests in [`results/mechanistic_physics_audit.json`](results/mechanistic_physics_audit.json)):

| Scope (Zero ML Training) | Physical Feature | `n` | Univariate Signal | Two-Sided `p` |
|---|---|---:|---:|---:|
| `TDC::hERG` (test only / pooled) | AutoDock Vina `7CN1` cryo-EM pore affinity | 132 / 635 | AUROC **`0.6542`** / **`0.6678`** | `7.01×10⁻³` / `9.93×10⁻¹²` |
| `OpenADMET::CYP1A2` (test) | Planarity index / Vina `2HI4` | 748 | `ρ = +0.5620` / `-0.2418` | `1.67×10⁻⁶³` / `2.08×10⁻¹¹` |
| `OpenADMET::CYP3A4` (test) | Bulk-lipophilicity / unhindered heme-Fe `sp²` N | 748 | `ρ = +0.4959` / `+0.3168` | `1.12×10⁻⁴⁷` / `6.79×10⁻¹⁹` |
| `OpenADMET::CYP2C9` (test) | Est. `LogD7.4` / Vina `1R9O` | 750 | `ρ = +0.4783` / `-0.3799` | `3.95×10⁻⁴⁴` / `3.64×10⁻²⁷` |
| `OpenADMET::CYP2D6` (test) | Cationic lipophilicity / basic `pKa` | 748 | `ρ = +0.3227` / `+0.3048` | `1.37×10⁻¹⁹` / `1.52×10⁻¹⁷` |
| `OpenADMET::PXR` (test) | Hydrophobic bulk / Vina `1M13` | 513 | `ρ = +0.6015` / `-0.2441` | `8.71×10⁻⁵²` / `2.14×10⁻⁸` |

**Honest limitations:**

- **Global quantum shifts flip on `CYP3A4_TDI`:** Structural alerts rise in positives (`AUROC 0.5556`, `p = 0.0081`), but three global `GFN2-xTB` features shift backward (`-gap` `0.4406`, `f⁻_max` `0.4460`, `G_solv` `0.4542`). Positives here tend to be larger, more saturated rings. Local site-of-metabolism quantum features are a better next step.
- **Rule-based `pKa` on hard rings:** Our fast Hammett rule degrades on electron-deficient rings in the SiriusT3 set (`MAE 2.996–3.415`). A trained quantum `pKa` model would help most here.
- **Small splits and rigid pockets:** On small suites (`CYP2C9_Substrate`, `CYP3A4_Substrate`, `TDC::hERG`), `PhysNet` sits within error bars of `MapLight` or `FM`. Vina also holds protein pockets rigid and misses loop shifts or covalent Fe–N bonds.

**Full end-to-end rebuild:** Install `uv pip install -e ".[gbdt,docking,gpu]"`, put `xtb` v6.8.0 and `vina` v1.2.7 in `bin/`, and run the `src/` scripts in order:

```bash
python -m src.curate_datasets
python -m src.make_scaffold_folds
python -m src.calibrate_openadmet_cyp_train
python -m src.physics_features --workers 4
python -m src.compute_xtb_qm --workers 4
python -m src.compute_vina_docking --workers 4
python -m src.gpu_foundation_dmpnn
python -m src.train_local_gbdt_and_stack --mode all --threads 4
python -m src.structural_physics_analysis
python verify_openadmet.py
```

</details>

---

## Preprint, Sister Projects & Citation

- **Interactive Web Explorer:** [`openadmet-physics.pages.dev`](https://openadmet-physics.pages.dev) (source in `web/`).
- **Preprint (Zenodo Concept DOI — Always Latest):** [DOI: 10.5281/zenodo.24733473](https://doi.org/10.5281/zenodo.24733473).
- **Python Package (PyPI):** [`openadmet-physics`](https://pypi.org/project/openadmet-physics/).
- **5-Seed & Sensitivity Archive:** [GitHub Release `v0.1.0-tdc-5seed`](https://github.com/ChimdinduDenalexOrakwue/openadmet-physics/releases/tag/v0.1.0-tdc-5seed).

| Sister Project | Live Tool | Concept DOI | Focus |
|---|---|---|---|
| **[ThermoIDP](https://github.com/ChimdinduDenalexOrakwue/thermoidp)** | [thermoidp.com](https://thermoidp.com) | [`10.5281/zenodo.24708774`](https://doi.org/10.5281/zenodo.24708774) | Disordered-protein clumping & confidence-gated pLM fusion |
| **[ThermoAb](https://github.com/ChimdinduDenalexOrakwue/thermoab)** | [thermoab.dev](https://thermoab.dev) | [`10.5281/zenodo.24727880`](https://doi.org/10.5281/zenodo.24727880) | Signed 3D axial electrostatics for antibody developability |
| **[ThermoRNA](https://github.com/ChimdinduDenalexOrakwue/thermorna)** | [thermorna.com](https://thermorna.com) | [`10.5281/zenodo.24733469`](https://doi.org/10.5281/zenodo.24733469) | Pure-Rust RNA partition function & therapeutic mRNA codon design |

```bibtex
@misc{orakwue_2026_openadmet,
  author       = {Orakwue, Chimdindu Denalex},
  title        = {OpenADMET-PhysNet: Tautomer-Aware Curation,
                  Hill Primary-Screen Calibration, and Multi-Scale
                  Biophysical Modeling for ADMET Prediction},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24733473},
  url          = {https://doi.org/10.5281/zenodo.24733473}
}
```

**Author:** Chimdindu Denalex Orakwue ([ORCID: 0009-0003-9851-042X](https://orcid.org/0009-0003-9851-042X)) · **License:** [MIT License](LICENSE).
