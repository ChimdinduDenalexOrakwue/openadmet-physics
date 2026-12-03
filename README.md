# OpenADMET-PhysNet

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24733474.svg)](https://doi.org/10.5281/zenodo.24733474)
[![CI](https://github.com/ChimdinduDenalexOrakwue/openadmet-physics/actions/workflows/ci.yml/badge.svg)](https://github.com/ChimdinduDenalexOrakwue/openadmet-physics/actions/workflows/ci.yml)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-1B365D)](#try-it-yourself-quickstart)
[![Tautomer-Aware Splits](https://img.shields.io/badge/splits-tautomer--deduplicated%20(17%2F17)-007A5E)](#real-world-impact--key-results)
[![License: MIT](https://img.shields.io/badge/license-MIT-47505E)](LICENSE)

## The Problem in Plain English

Nearly 40% of promising small-molecule drug candidates fail late in clinical development—not because they fail to hit their biological target, but because of what happens everywhere else in the human body. A molecule can accidentally jam the liver's cleanup enzymes (**Cytochrome P450**, causing dangerous drug–drug interactions), clog the heart's electrical rhythm channel (**hERG**, risking fatal arrhythmias), trigger drug-induced liver injury (**DILI**), switch on enzyme induction (**PXR**), or get flushed out of the bloodstream before it can act. **OpenADMET-PhysNet** predicts these real-world drug safety and metabolism risks by uniting 2D/3D physical chemistry, semi-empirical quantum reactivity, cryo-EM/X-ray 3D active-site docking, and molecular foundation models inside a **tautomer-aware, deduplicated benchmark** (verified zero exact-SMILES, connectivity, or tautomer train–test overlaps) spanning **17 public suites, 29 endpoints, and 48,261 unique molecules**.

![Tautomer-Aware Split Audit & Hill CYP Calibration](docs/figures/tautomer_leakage_audit.svg)

![29-Endpoint Paired-Bootstrap Win Matrix & Flagship ADMET Results](docs/figures/admet_win_matrix.svg)

---

## Why This Is Hard (And Where Standard AI Breaks)

First, **public ADMET benchmarks quietly duplicate molecules across train and test splits.** Standard canonical SMILES filters only catch identical text strings—they miss keto–enol tautomers, pyrazole protomers, resonance forms, and pentavalent-vs-zwitterionic phosphorus drawings (`P(=O)` vs. `[P+][O-]`) that represent the *exact same chemical* in water. Auditing 17 public suites across **Therapeutics Data Commons (TDC)** and OpenADMET with a three-tier check — **Tier 1** (exact canonical isomeric SMILES), **Tier 2** (desalted, stereochemistry-stripped connectivity SMILES), and **Tier 3** (tautomer-only matches sharing the identical 14-character IUPAC **first-block InChIKey** connectivity layer, `InChIKey-14`, missed by Tiers 1–2) — exposed **143 overlapping training rows across 7 TDC splits**, including **67 Stage-3 tautomer/valence rows (`0/67` heavy-atom connectivity mismatches across `59` globally unique keys [`62` per-suite sum] across 6 TDC splits: `59/67` Stage-3 rows [`54/59` global keys] in extended `TDC::hERG_Karim`, `6` across 4 official `admet_group` suites [`CYP2C9/2D6/3A4_Veith`, `hERG`], and `2` in `CYP2C19_Veith`; plus `153` intra-train duplicates in `Clearance_Hepatocyte_AZ`)**.

Second, **industrial dose–response curves (DRCs) suffer severe primary-screen selection bias and physical blind spots.** In the `OpenADMET` CYP challenge release, full dose-response curves (`DRC`) were measured mainly on compounds that already flagged positive in primary screening (`CYP2D6` DRC train median $\mathrm{pIC}_{50} = 4.73$ vs. test `2.31`; time-dependent inhibition `CYP2D6_is_TDI` prevalence `21.64%` vs. test `5.88%`). Pure fingerprint or graph models trained on biased DRC rows dramatically over-predict potency on uniformly assayed drug candidates—and miss explicit 3D physical triggers like cationic hERG channel binding, unhindered heme-iron nitrogen ligation in `CYP3A4`, and anionic salt-bridging in `CYP2C9`.

*(Evaluation provenance note: Because `curate_datasets.py` downloads the public `TEST-UNBLINDED` OpenADMET partitions from Hugging Face and no dated frozen-prediction receipt from the live challenge window exists, all four OpenADMET suites are **retrospective evaluations on originally blinded challenge test partitions**, with zero test labels used during fitting, tuning, or stacking; primary archived tree/kernel families use unsupervised 288-d `TruncatedSVD` projections fitted transductively on the unlabeled structure catalog and full-train `keep_fp` filtering, audited directly via our strictly fold-local tabular sensitivity refitting Pillars 1–3 with training-fold-only optional block admission while holding already-per-fold neural Pillars 4–5 fixed.)*

---

## How It Works (The Core Breakthrough)

**OpenADMET-PhysNet** fixes both split integrity and physical modeling end to end:

1. **Tautomer-Aware 3-Tier Split Curation (17/17 Suites):** Every training-side Tier 1 (canonical SMILES), Tier 2 (stereo/charge connectivity), and Tier 3 (first-block InChIKey tautomer/charge) overlap with the test set is excised across all **17/17 suites** (keeping every official test set 100% untouched), paired with zero-overlap **Bemis–Murcko scaffold 5-fold CV**.
2. **Train-Only Physical Hill-Equation Calibration (`−32.6%` Test MAE / `−30.6%` MA-ST-RAE):** Using strictly the companion `49.5 µM` single-concentration *training* primary screen (`4,376` molecules, verified zero exact, connectivity, or first-block InChIKey overlap with both test splits), a 3-parameter physical **Hill binding isotherm** with inverse-variance precision weights recalibrates the inactive bulk distribution—slashing test Macro MAE from `0.9890` to **`0.6661`** (`−32.6%`, averaged before rounding; two-sided paired-bootstrap `p = 0.0004` on `CYP1A2`/`CYP2D6`, `0.0260` on `CYP2C9`), cutting official **Macro-Averaged Soft-Threshold Relative Absolute Error (`MA-ST-RAE`)** from `0.8167` to **`0.5665`** (`−30.6%`), and lifting Macro $R^2$ from `0.1206` to **`0.5646`** (Macro `ρ`: `0.6864 → 0.7417`; archived & CI-verified in [`results/per_benchmark/openadmet__cyp_inhibition_drc_only.json`](results/per_benchmark/openadmet__cyp_inhibition_drc_only.json)). For `CYP_TDI`, the `2,725` unmeasured `CYP2D6` (`197` `CYP3A4`) primary-screen non-inhibitors are labeled strictly as **putative negatives** ($y=0$, unit weight $w_i = 1.0$ since `openadmet__cyp_tdi` omits `std_cols`), audited by a dedicated measured-label-only TDI ablation ([`results/per_benchmark/openadmet__cyp_tdi_measured_only.json`](results/per_benchmark/openadmet__cyp_tdi_measured_only.json)).
3. **5 Orthogonal Physics + Quantum + Docking + Foundation-Model Pillars:** All **48,261** molecules are featurized with **144** 2D/3D mechanistic descriptors (`99.49%` ETKDGv3/MMFF94s convergence), augmented by **4,233** **GFN2-xTB v6.8.0** ALPB(water) + Fukui quantum reactivity calculations (`98.94%` converged) and **7,505 AutoDock Vina v1.2.7 docking attempts (`7,460` converged, `99.40%`)** across 6 experimental human structures (cryo-EM **hERG `7CN1`** and 5 X-ray crystal structures: **CYP3A4 `4D6Z`**, **CYP2D6 `4WNU`**, **CYP2C9 `1R9O`**, **CYP1A2 `2HI4`**, and **PXR `1M13`**). Five orthogonal model families — mechanistic physics + quantum + 3D docking, MapLight multi-fingerprint + physics GBDT, a dense tabular MLP, a multi-foundation-model ResMLP (`CheMeleon` + `MoLFormer-XL` + `ChemBERTa-77M-MLM`), and fine-tuned `CheMeleon` D-MPNN — are combined strictly via out-of-fold-only L2-regularized simplex optimization with zero external bioassay pretraining labels.

---

## Real-World Impact & Key Results

Every score below is verified to exact numerical precision (`max|Δ| = 0.00e+00`) against [`results/benchmark_summary.json`](results/benchmark_summary.json) and live-recomputed in CI directly from [`results/preds/*.npz`](results/preds/) — including genuine **5,000-resample bootstrap 95% CIs**, global **Holm–Bonferroni (116 tests)** multiplicity control, and **Bemis–Murcko scaffold / Butina series-cluster** sensitivity ([`results/statistical_sensitivity_audit.json`](results/statistical_sensitivity_audit.json)):

- **Broad Statistically Verified Wins Across All 29 Endpoints (Nominal Two-Sided & Global Holm–Bonferroni across 116 Tests):**
  - Beats strong **Morgan ECFP4 + LightGBM** on **28/29** endpoints (**24/29** nominal `p < 0.05`; **18/29** global Holm–Bonferroni(116); `24/29` nom. / `15/29` Holm-116 scaffold-clustered).
  - Beats end-to-end fine-tuned **CheMeleon 2048-d D-MPNN** on **28/29** endpoints (**18/29** nominal; **12/29** Holm-116; `16/29` nom. / `10/29` Holm-116 scaffold-clustered).
  - Beats **MapLight Multi-FP + RDKit2D/MQN GBDT** on **27/29** endpoints (**17/29** nominal; **9/29** Holm-116; `15/29` nom. / `8/29` Holm-116 scaffold-clustered).
  - Beats **Multi-Foundation-Model Pure ResMLP** on **23/29** endpoints (**16/29** nominal; **11/29** Holm-116; `16/29` nom. / `7/29` Holm-116 scaffold-clustered).
  - **Controlled Physics Ablations (same neural architecture + 144 physics descriptors):** Adding 144 physics features beats the pure neural backbone on **22/29** endpoints (**15/17** suites) for `CheMeleon` D-MPNN, and **21/29** endpoints for the Multi-FM ResMLP.
  - **Strictly Fold-Local Hill & Fold-Local Tabular Sensitivity (Training-Fold-Only Preprocessing + Standard Validation Early Stopping):** Refitting preprocessing, the 3-parameter Hill isotherm, 288-d `TruncatedSVD`, fingerprint masks (`keep_fp`), and optional feature-block coverage gating (`cov_tr_k >= 0.85`) strictly on training folds alone (`folds != k`, zero validation or test feature peeking), while using standard validation-fold `eval_set` early stopping for LightGBM/CatBoost/XGBoost tree-count model selection (runnable script [`scripts/run_fold_local_inductive_sensitivity.py`](scripts/run_fold_local_inductive_sensitivity.py), 20 per-fold Hill fits in [`results/fold_local_hill_params.json`](results/fold_local_hill_params.json)), yields `OpenADMET::CYP_Inhibition` Macro MAE **`0.6655`** (vs. `0.6661`; `MA-ST-RAE 0.5666`, Macro `ρ = 0.7419`, Macro `R² = 0.5647`; [`openadmet__cyp_inhibition_fold_local_inductive.json`](results/per_benchmark/openadmet__cyp_inhibition_fold_local_inductive.json)). Across all **29 endpoints** ([`fold_inductive_svd_sensitivity.json`](results/fold_inductive_svd_sensitivity.json) + all 29 `fold_inductive__*.npz` archives on Release `v0.1.0-tdc-5seed`), refitting `TruncatedSVD`, `keep_fp`, optional xTB/Vina block admission strictly by training-fold coverage (`cov_tr_k >= 0.85`, zero validation or test feature peeking), and every tabular learner across Pillars 1–3 (`ponly`, `ml_cb`, `ml_lgb`, `p_cb`, `p_lgb`, `p_xgb`, `p_lin`, `p_et`, `rbf`, with standard validation-fold `eval_set` early stopping for GBDTs; holding already-per-fold neural Pillars 4–5 fixed) yields direction-normalized median Δ **`+0.0004`** (positive = fold-local better; fold-local ≥ archive on `20/29`; raw signed median **`-0.0003`**; mean `|Δ| = 0.00349` overall / `0.00187` across 27 non-TDI endpoints; `ExpansionRx` Macro MAE `0.3072 → 0.3067`; `PXR` `0.4729 → 0.4722`), preserving all headline win counts at `28/29` (Morgan), `28/29` (CheMeleon Pure), `27/29` (MapLight; `28/29` vs. fold-local MapLight), and `23/29` (FM Pure); individual preprocessing steps were not ablated separately.
- **Zero-Training 3D Docking & Biophysical Signal:** With **zero ML training** (two-sided SciPy asymptotic/approximate Mann–Whitney $U$ and Spearman tests under ties), Vina docking into cryo-EM human **hERG (`7CN1`)** achieves univariate **AUROC `0.6542`** (`p = 7.01 × 10⁻³`) on official `TDC::hERG` (`n = 132`) and **`0.6678`** (`p = 9.93 × 10⁻¹²`) pooled (`n = 635`). Mechanistic physics recovers `CYP1A2` planarity (`ρ = +0.5620`), `CYP3A4` bulk-lipophilicity (`+0.4959`) & unhindered heme-Fe $\mathrm{sp}^2$ N (`+0.3168`), `CYP2C9` $\mathrm{LogD}_{7.4}$ (`+0.4783`) & Vina `1R9O` (`−0.3799`), `CYP2D6` cationic lipophilicity (`+0.3227`), and `PXR` hydrophobic bulk (`+0.6015`).

### 1A. Single-Split Curated 5-Fold CV on Tautomer-Deduplicated TDC Splits (13 Suites)

*(Strictly separate from official unmodified 5-seed `admet_group` leaderboard runs in Section 1B.)*

| TDC Endpoint (Metric) | Morgan LGBM | MapLight GBDT | FM Pure MLP | CheMeleon Pure | Physics Only | **PhysNet Full `[95% Boot CI]`** | `p` vs. Morgan / MapLight |
|---|---:|---:|---:|---:|---:|:---:|:---:|
| `CYP2C9_Veith` (AUPRC) | 0.7542 | 0.7914 | 0.7880 | 0.7987 | 0.7786 | **0.8054** `[0.7724, 0.8358]` | **0.0004** / **0.0096** |
| `CYP2D6_Veith` (AUPRC) | 0.6427 | 0.7271 | 0.7071 | 0.7206 | 0.7097 | **0.7469** `[0.7053, 0.7859]` | **0.0004** / **0.0024** |
| `CYP3A4_Veith` (AUPRC) | 0.8530 | 0.8897 | 0.8759 | 0.8926 | 0.8579 | **0.8957** `[0.8800, 0.9099]` | **0.0004** / **0.0164** |
| `CYP2C9_Substrate` (AUPRC) | 0.3652 | **0.4248** | 0.3545 | 0.4051 | 0.4155 | 0.4148 `[0.2914, 0.5750]` | 0.4323 / 0.7239 |
| `CYP2D6_Substrate` (AUPRC) | 0.6370 | 0.6902 | 0.7003 | 0.6793 | 0.6990 | **0.7249** `[0.5996, 0.8363]` | **0.0016** / 0.0884 |
| `CYP3A4_Substrate` (AUROC) | 0.6565 | 0.6364 | 0.6370 | 0.6257 | **0.6910** | 0.6693 `[0.5684, 0.7648]` | 0.7262 / 0.1912 |
| `hERG`† (AUROC, deduplicated) | 0.8001 | 0.8697 | 0.8349 | 0.8209 | 0.8679 | **0.8703** `[0.7948, 0.9348]` | **0.0112** / 0.9606 |
| `DILI` (AUROC) | 0.8730 | 0.8961 | **0.9383** | 0.9048 | 0.8926 | 0.9248 `[0.8639, 0.9722]` | **0.0472** / 0.0608 |
| `Clearance_Hepatocyte_AZ` (`ρ`) | 0.3923 | 0.4760 | 0.4793 | 0.4568 | **0.5294** | 0.5166 `[0.4111, 0.6111]` | **0.0028** / 0.0872 |
| `Clearance_Microsome_AZ` (`ρ`) | 0.5658 | 0.6186 | 0.5923 | 0.5940 | 0.6349 | **0.6365** `[0.5472, 0.7146]` | **0.0176** / 0.2196 |
| `CYP1A2_Veith` (Ext., AUPRC) | 0.9190 | 0.9482 | 0.9464 | 0.9506 | 0.9381 | **0.9537** `[0.9453, 0.9617]` | **0.0004** / **0.0004** |
| `CYP2C19_Veith` (Ext., AUPRC) | 0.8564 | 0.8891 | 0.8853 | 0.8881 | 0.8742 | **0.9026** `[0.8866, 0.9172]` | **0.0004** / **0.0008** |
| `hERG_Karim`† (Ext., AUROC) | 0.8550 | 0.8967 | 0.8827 | 0.8698 | 0.8753 | **0.8979** `[0.8860, 0.9095]` | **0.0004** / 0.5603 |

*†Evaluated strictly after excising 7 train overlaps and merging 7 intra-train duplicates in `TDC::hERG` (`523 → 509`), and excising 117 deduplicated train overlaps (`121` raw first-block InChIKey overlaps) plus merging 125 intra-train duplicates in `TDC::hERG_Karim` (`10,755 → 10,513`, zero post-clean canonical, connectivity, or tautomer overlap).*

### 1B. Official Unmodified 5-Seed PyTDC `admet_group` Evaluation (10 Selected Tasks out of 22) & Separated `hERG` Zero-Overlap Ablation

All **11 `*_5seed_preds.npz`** archives (`10` official unmodified tasks + `1` separated `hERG` `train+valid` zero-overlap ablation; `55` seeds total), `tdc_5seed_results.json`, `herg_clean_trva_fitted_row_ids.json`, runnable training driver [`scripts/run_tdc_5seed.py`](scripts/run_tdc_5seed.py), all **29 `fold_inductive__*.npz`** archives + `fold_local_hill_params.json` + [`scripts/run_fold_local_inductive_sensitivity.py`](scripts/run_fold_local_inductive_sensitivity.py), `SHA256SUMS.txt`, and [`scripts/replay_tdc_5seed.py`](scripts/replay_tdc_5seed.py) are published in versioned GitHub Release **[`v0.1.0-tdc-5seed`](https://github.com/ChimdinduDenalexOrakwue/openadmet-physics/releases/tag/v0.1.0-tdc-5seed)** and independently replay to **`max|Δ| = 0.0`** via `admet_group.evaluate_many()`.

| Official PyTDC `admet_group` Task (Metric) | **PhysNet Full (`evaluate_many`)** | Exact 4-Dec | Matched 5-Seed `MapLight` | Matched 5-Seed `Phys.-Only` | Published TDC Refs. |
|---| :---: | :---: | :---: | :---: | :--- |
| `CYP3A4_Substrate_CarbonMangels` (AUROC) | `0.669 ± 0.014` | `0.6689 ± 0.0136` | `0.637 ± 0.023` | **`0.687 ± 0.008`** | CFA `0.667`, MiniMol `0.663`, ML+GNN `0.647` |
| `Clearance_Hepatocyte_AZ` (`ρ`) | `0.517 ± 0.011` | `0.5170 ± 0.0114` | `0.464 ± 0.013` | **`0.527 ± 0.013`** | CFA `0.536`, ML+GNN `0.498`, MapL `0.466` |
| `CYP2D6_Veith` (AUPRC) | **`0.739 ± 0.003`** | `0.7389 ± 0.0028` | `0.723 ± 0.004` | `0.700 ± 0.006` | ML+GNN `0.790`, CtxPred `0.739`, MapL `0.723` |
| `CYP3A4_Veith` (AUPRC) | **`0.896 ± 0.002`** | `0.8957 ± 0.0017` | `0.888 ± 0.002` | `0.854 ± 0.003` | ML+GNN `0.916`, CtxPred `0.904`, MapL `0.881` |
| `CYP2C9_Veith` (AUPRC) | **`0.803 ± 0.003`** | `0.8036 ± 0.0030` | `0.785 ± 0.005` | `0.773 ± 0.001` | ML+GNN `0.859`, CtxPred `0.839`, MapL `0.783` |
| `CYP2D6_Substrate_CarbonMangels` (AUPRC) | **`0.712 ± 0.013`** | `0.7117 ± 0.0130` | `0.677 ± 0.015` | `0.672 ± 0.016` | CtxPred `0.736`, ML+GNN `0.720`, MapL `0.713` |
| `Clearance_Microsome_AZ` (`ρ`) | **`0.623 ± 0.013`** | `0.6232 ± 0.0123` | `0.613 ± 0.014` | `0.619 ± 0.010` | ML+GNN `0.630`, MiniMol `0.628`, MapL `0.626` *(no leadership claim)* |
| `DILI` (AUROC) | **`0.904 ± 0.007`** | `0.9038 ± 0.0073` | `0.880 ± 0.015` | `0.887 ± 0.018` | MiniMol `0.956`, Zaira `0.925`, ML+GNN `0.917` |
| `hERG` (AUROC, official unmodified) | `0.863 ± 0.011` | `0.8628 ± 0.0113` | `0.857 ± 0.009` | **`0.870 ± 0.014`** | ML+GNN `0.880`, CFA `0.875`, MapL `0.871` |
| `CYP2C9_Substrate_CarbonMangels` (AUPRC) | **`0.418 ± 0.010`** | `0.4186 ± 0.0099` | `0.416 ± 0.018` | `0.408 ± 0.020` | MiniMol `0.474`, Zaira `0.441`, ML+GNN `0.437` |
| *Separated Ablation: `hERG` (`clean_trva`, both `train`+`valid` cleaned)* | **`0.871 ± 0.007`** | `0.8713 ± 0.0068` | `0.852 ± 0.010` | **`0.875 ± 0.010`** | Excised `tr` `[5,6,5,7,6]` + `va` `[2,1,2,0,1]` (`6/523` raw IK14 / `7/523` union; Wilcoxon `p=0.1875`) |

### 2. Retrospective Evaluations on Originally Blinded OpenADMET Challenge Test Partitions (4 Suites / 16 Endpoints)

| Challenge / Endpoint (Metric) | `n_test` | Morgan LGBM | MapLight GBDT | FM Pure MLP | CheMeleon Pure | **PhysNet Full** | Secondary Test Metrics | `p` vs. MapLight |
|---|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| **CYP Direct Inhibition (4-Isoform Macro, MAE ↓)** | **750** | 0.8197 | 0.7147 | 0.6865 | 0.7268 | **0.6661** | **MA-ST-RAE 0.5665, `ρ` 0.7417, `R²` 0.5646** | **4/4 `p ≤ 0.0016` (3/4 Holm-116)** |
| — `CYP1A2 / 2C9 / 2D6 / 3A4` MAE | 748–750 | .773 / .686 / 1.09 / .730 | .700 / .603 / .915 / .641 | .729 / .582 / .834 / .601 | .721 / .603 / .942 / .642 | **.670 / .564 / .819 / .612** | `ρ`: .803 / .810 / .537 / .818 | **.0016 / .0004 / .0004 / .0004** |
| **CYP TDI (2-Isoform Macro, MCC ↑, Putative-Neg. Aug.)** | **750** | 0.2895 | 0.3043 | 0.2877 | 0.2793 | **0.3263** | **AUROC 0.7726, AUPRC 0.4468 (Morg. 0.4702), F1 0.4537** | `2D6`: .384 / `3A4`: .828 |
| — *Measured-Label-Only TDI Ablation (0 putative negs.)* | *750* | ***0.2930*** | *0.2308* | *0.2205* | *0.2294* | *0.2266* | *AUROC 0.7070, AUPRC 0.3793 (2D6 putative-aug ΔMCC `+0.1899`, `p=.0044`)* | *3A4 n.s. (`ΔMCC=+0.0093`, `p=.5991`)* |
| **PXR Induction Phase 1+2 (`pEC₅₀` MAE ↓)** | **513** | 0.5872 | 0.5014 | 0.4944 | 0.4873 | **0.4729** `[0.430, 0.518]` | **`ρ` 0.7926, `R²` 0.5110, AUC₅ 0.8980** | **0.0008** (`0.0024` scaf.) |
| **ExpansionRx 9-ADME Macro (MAE ↓)**\* | **2,282** | 0.3663 | 0.3251 | 0.3180 | 0.3297 | **0.3072** | **`ρ` 0.6804, `R²` 0.4173** | **9/9 wins (7/9 nom.; 5/9 Holm-116 & cluster)** |

*\*`AUC₅` = AUROC at `pEC₅₀ >= 5`. `ExpansionRx` `LogD` MAE is in raw `LogD` units (`0.4617`, `ρ = 0.8073`); the other 8 endpoints — kinetic solubility (`KSOL`), human/mouse liver microsome intrinsic clearance (`HLM/MLM CLint`), Caco-2 permeability/efflux (`Caco-2 Papp/Efflux`), and mouse plasma/brain/muscle protein binding (`MPPB`, `MBPB`, `MGMB`) — use `log10(x + 1)` units per challenge protocol.*

> ### Limitations
> - **Global `GFN2-xTB` descriptors invert on `CYP3A4_TDI`:** In univariate analysis on time-dependent inactivation, global quantum reactivity shifts in the inverse direction (`-gap` reactive direction AUROC `0.4406`, i.e., `+gap` AUROC `0.5594` with positives wider at `2.70` vs. `2.57 eV`; maximum electrophilic Fukui index $f^-_{\max}$ `0.4460`, solvation free energy $G_{\text{solv}}$ `0.4542`). As an observational hypothesis, `CYP3A4_TDI` positives in this series tend to be larger, more saturated multi-ring scaffolds—motivating future local site-of-metabolism quantum reactivity descriptors.
> - **Training-free Hammett $\mathrm{p}K_a$ on electron-deficient heterocycles:** Our fast rule-based micro-$\mathrm{p}K_a$ estimator degrades on electron-deficient heterocycles in the SiriusT3 potentiometric titration benchmark (`MAE 2.996–3.415`); high-accuracy $\mathrm{p}K_a$ for exotic medicinal-chemistry rings still benefits from dedicated quantum or experimental titration.
> - **Measured-only TDI & small-cohort power:** On `CYP2D6_is_TDI`, `PhysNet`'s advantage depends on putative-negative selection-bias correction (`MA-MCC 0.3263 → 0.2266` under strictly measured-only training, trailing `Morgan LGBM 0.2930`). On compact endpoints (`CYP2C9_Substrate`, `CYP3A4_Substrate`, `TDC::hERG`), `PhysNet` ties or edges strong `MapLight`/`FM` baselines within bootstrap uncertainty—every nominal, Holm-116, and cluster-bootstrap `p`-value is archived in `results/statistical_sensitivity_audit.json`.

---

## Try It Yourself (Quickstart)

### Install & Live-Verify All 29 Endpoints

```bash
# Option A: Install library & CLI from PyPI (Python 3.11–3.13)
uv add openadmet-physics
# or: pip install openadmet-physics

# Option B: Clone & live-verify all 29 endpoints
git clone https://github.com/ChimdinduDenalexOrakwue/openadmet-physics.git
cd openadmet-physics

# Recommended: install with uv (Python 3.11–3.13)
uv venv --python 3.12 && uv pip install -e ".[dev]"

# Or with pip
pip install -e ".[dev]"

# 1. Run unit & chemical-mechanism invariant tests
uv run pytest -v tests/test_openadmet.py

# 2. Live-recompute ALL 29/29 headline metrics & 5,000-resample 95% CIs from archived predictions + audit JSONs
uv run python verify_openadmet.py --ci

# 3. Independently replay ALL 11 5-seed TDC admet_group archives + 29 strictly fold-local sensitivity archives from Release v0.1.0-tdc-5seed
mkdir -p tdc_5seed_assets && cd tdc_5seed_assets
gh release download v0.1.0-tdc-5seed -R ChimdinduDenalexOrakwue/openadmet-physics
python replay_tdc_5seed.py --dir . --tdc-data ./tdc_cache
# Standalone fold-local Hill + 29-endpoint tabular sensitivity replay (zero repo clone or package install needed):
python run_fold_local_inductive_sensitivity.py --part replay --release-dir .
```

### 6-Line Python Example (Mechanistic Drug-Safety Profiler)

```python
from openadmet_physics import canonicalize_smiles, featurize_single_smiles, mechanistic_flags

can, _ = canonicalize_smiles("COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc3ccc(F)cc3)CC2)cc1")  # Astemizole
phys = featurize_single_smiles((can, True))
print(f"pKa={phys['phys_est_basic_pka_max']:.1f}  LogD7.4={phys['phys_est_logd_ph74']:.2f}  flags={mechanistic_flags(phys)}")
```

### CLI Inspector & Featurizer

```bash
# Summarize all 29 verified benchmark endpoints & deduplication status (from repo checkout)
openadmet-physics inspect

# Profile Astemizole (hERG risk) and Ketoconazole (CYP heme-Fe binder)
openadmet-physics featurize --smiles \
  "COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc3ccc(F)cc3)CC2)cc1" \
  "CC(=O)N1CCN(c2ccc(OC[C@H]3CO[C@](Cn4ccnc4)(c4ccc(Cl)cc4Cl)O3)cc2)CC1"
```

---

## Technical Architecture, Full Reproduction & Sister Projects

- **Verified audit & benchmark artifacts:** [`data/curated/dataset_audit.json`](data/curated/dataset_audit.json), [`data/curated/openadmet_cyp_hill_calibration.json`](data/curated/openadmet_cyp_hill_calibration.json), [`results/benchmark_summary.json`](results/benchmark_summary.json), [`results/statistical_sensitivity_audit.json`](results/statistical_sensitivity_audit.json), [`results/tdc_5seed_results.json`](results/tdc_5seed_results.json), [`results/herg_clean_trva_fitted_row_ids.json`](results/herg_clean_trva_fitted_row_ids.json), [`results/TDC_5SEED_SHA256SUMS.txt`](results/TDC_5SEED_SHA256SUMS.txt), [`results/fold_local_hill_params.json`](results/fold_local_hill_params.json), [`results/fold_inductive_svd_sensitivity.json`](results/fold_inductive_svd_sensitivity.json), [`results/per_benchmark/openadmet__cyp_inhibition_drc_only.json`](results/per_benchmark/openadmet__cyp_inhibition_drc_only.json), [`results/per_benchmark/openadmet__cyp_inhibition_fold_local_inductive.json`](results/per_benchmark/openadmet__cyp_inhibition_fold_local_inductive.json), [`results/per_benchmark/openadmet__cyp_tdi_measured_only.json`](results/per_benchmark/openadmet__cyp_tdi_measured_only.json), [`results/mechanistic_physics_audit.json`](results/mechanistic_physics_audit.json), [`results/preds/`](results/preds/), [`scripts/run_tdc_5seed.py`](scripts/run_tdc_5seed.py), [`scripts/run_fold_local_inductive_sensitivity.py`](scripts/run_fold_local_inductive_sensitivity.py), [`scripts/replay_tdc_5seed.py`](scripts/replay_tdc_5seed.py), and [`docs/figures/generate_hero_svgs.py`](docs/figures/generate_hero_svgs.py).
- **Full end-to-end reproduction:** Install optional extras (`uv pip install -e ".[gbdt,docking,gpu]"`), place `xtb` v6.8.0 and `vina` v1.2.7 in `bin/`, and run the pipeline scripts in [`src/`](src/) (`curate_datasets` → `make_scaffold_folds` → `calibrate_openadmet_cyp_train` → `physics_features` → `compute_xtb_qm` → `compute_vina_docking` → `gpu_foundation_dmpnn` → `train_local_gbdt_and_stack` → `structural_physics_analysis` → `verify_openadmet.py`).
- **Preprint (Zenodo):** [DOI: 10.5281/zenodo.24733474](https://doi.org/10.5281/zenodo.24733474) ([Zenodo Record 24733474](https://zenodo.org/records/24733474)).

### Sister Projects
- **[ThermoIDP](https://github.com/ChimdinduDenalexOrakwue/thermoidp)** ([thermoidp.com](https://thermoidp.com) · [DOI: 10.5281/zenodo.24708775](https://doi.org/10.5281/zenodo.24708775)) — First-principles disordered-protein clumping & disorder-gated pLM fusion.
- **[ThermoAb](https://github.com/ChimdinduDenalexOrakwue/thermoab)** ([thermoab.dev](https://thermoab.dev) · [DOI: 10.5281/zenodo.24727881](https://doi.org/10.5281/zenodo.24727881)) — Signed 3D axial electrostatics & physics-guided antibody developability.
- **[ThermoRNA](https://github.com/ChimdinduDenalexOrakwue/thermorna)** ([thermorna.com](https://thermorna.com) · [DOI: 10.5281/zenodo.24733470](https://doi.org/10.5281/zenodo.24733470)) — Pure-Rust multi-temperature Turner-2004 RNA partition function & synonymous mRNA shelf-life design.

---

## Citation & License

If you use OpenADMET-PhysNet, its tautomer-aware first-block InChIKey split curation, Hill-calibrated CYP modeling, or multi-scale physics + quantum + docking pipeline, please cite the Zenodo preprint:

> Chimdindu Denalex Orakwue (2026). *OpenADMET-PhysNet: Tautomer-Aware Curation, Hill-Calibrated Metabolism, and Multi-Scale Physics Fusion for Drug Safety and ADMET Prediction* (Zenodo archival record). https://doi.org/10.5281/zenodo.24733474

```bibtex
@misc{orakwue_2026_24733474,
  author       = {Orakwue, Chimdindu Denalex},
  title        = {OpenADMET-PhysNet: Tautomer-Aware Curation,
                  Hill-Calibrated Metabolism, and Multi-Scale Physics
                  Fusion for Drug Safety and ADMET Prediction},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24733474},
  url          = {https://doi.org/10.5281/zenodo.24733474}
}
```

**Author:** Chimdindu Denalex Orakwue ([ORCID: 0009-0003-9851-042X](https://orcid.org/0009-0003-9851-042X)) · **License:** [MIT License](LICENSE)
