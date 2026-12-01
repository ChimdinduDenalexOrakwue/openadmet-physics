# OpenADMET-PhysNet: Zero-Leakage Physics-Grounded Drug Safety & Metabolism Engine

[![CI](https://github.com/ChimdinduDenalexOrakwue/openadmet-physics/actions/workflows/ci.yml/badge.svg)](https://github.com/ChimdinduDenalexOrakwue/openadmet-physics/actions/workflows/ci.yml)
[![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-1B365D)](#quickstart)
[![Zero Leakage](https://img.shields.io/badge/leakage-0%2F0%2F0%20InChIKey--14%20(17%2F17)-007A5E)](#key-scientific-findings)
[![License: MIT](https://img.shields.io/badge/license-MIT-47505E)](LICENSE)

> **Why drug candidates fail late in development—and how physical chemistry plus strict zero-leakage curation fix ADMET prediction.**
> Nearly 40% of late-stage small-molecule drug attrition stems from **Cytochrome P450 (`CYP1A2`, `CYP2C9`, `CYP2C19`, `CYP2D6`, `CYP3A4`) drug–drug interactions and time-dependent inactivation (TDI)**, **hERG cardiac ion-channel block**, **PXR enzyme induction**, **drug-induced liver injury (DILI)**, and **rapid hepatic clearance**. **OpenADMET-PhysNet** unites first-principles 2D/3D biophysics, semi-empirical quantum reactivity (**GFN2-xTB v6.8.0**), experimental cryo-EM/X-ray active-site docking (**AutoDock Vina v1.2.7**), and zero-bioassay-label molecular foundation models inside a certified **`0 / 0 / 0` (`canonical / connectivity / InChIKey-14`) zero-leakage** benchmark spanning **17 public suites, 29 endpoints, and 48,261 unique molecules**.

![Zero-Leakage InChIKey-14 Forensics & Hill CYP Calibration](docs/figures/tautomer_leakage_audit.svg)

![29-Endpoint Paired-Bootstrap Win Matrix & Flagship ADMET Results](docs/figures/admet_win_matrix.svg)

---

## Key Scientific Findings

1. **Hidden `InChIKey-14` Tautomer & Charge Leakage Uncovered Across Public TDC Splits (`0/0/0` Certified Across `17/17` Suites):**
   Standard canonical and stereochemistry-stripped connectivity SMILES filters miss keto–enol tautomers, pyrazole protomers, barbiturate/phenolate resonance forms, and pentavalent-vs-zwitterionic phosphorus isomers (`P(=O)` vs `[P+][O-]`). Auditing 17 public ADMET suites exposed **143 overlapping training rows across 7 TDC splits**—including **60+ hidden unique `InChIKey-14` tautomer/charge keys (`67` deduplicated rows) across 6 TDC suites** (`117` raw leaks in `TDC::hERG_Karim`, `7` in official `TDC::hERG`, and `2–5` across the five `Veith` CYP splits, plus `153` intra-train duplicates merged in `Clearance_Hepatocyte_AZ`). Excising all training-side overlaps (while keeping every official test split 100% untouched) yields certified **`0 / 0 / 0` (`canonical / connectivity / InChIKey-14`)** train–test overlap and **`0` cross-fold Bemis–Murcko scaffold overlap** across all **17/17 suites**.
2. **Train-Only Hill-Equation Calibration Eliminates Prospective CYP Selection Bias (`−32.7%` Blind MAE / `−30.7%` MA-ST-RAE):**
   In the official `OpenADMET` CYP blind challenge, dose-response curve (DRC) training data were acquired primarily for single-concentration hits (`CYP2D6` DRC train median $\mathrm{pIC}_{50} = 4.73$ vs blind test $2.31$; `CYP2D6_is_TDI` prevalence `21.64%` vs blind test `5.88%`). Fitting a 3-parameter physical **Hill isotherm** strictly on the companion `49.5 µM` single-concentration training screen (`4,376` molecules, live-verified `0/0/0` overlap with both blind tests) with unified inverse-variance precision weights slashes blind-test Macro MAE from `0.9892` to **`0.6662` (`−32.7%`)**, cuts official `MA-ST-RAE` from `0.8170` to **`0.5665` (`−30.7%`)**, and lifts Macro $R^2$ from `0.1204` to **`0.5646`**.
3. **Broad Statistically Verified Gains Across All 29 Endpoints (`5,000`-Resample Paired Bootstrap):**
   - Beats strong **Morgan ECFP4 + LightGBM** on **28/29** endpoints (**24/29** at two-sided $p_2 < 0.05$).
   - Beats end-to-end fine-tuned **CheMeleon 2048-d D-MPNN** on **28/29** endpoints (**18/29** at $p_2 < 0.05$).
   - Beats strong **MapLight Multi-FP + RDKit2D/MQN GBDT** on **27/29** endpoints (**20/29** at one-sided $p_1 < 0.05$, **17/29** at $p_2 < 0.05$).
   - Beats **Multi-Foundation-Model Pure ResMLP** (`CheMeleon` + `MoLFormer-XL` + `ChemBERTa-77M-MLM`) on **23/29** endpoints (**16/29** at $p_2 < 0.05$).
   - **Controlled Physics Ablations (same neural architecture + 144 mechanistic descriptors):** `CheMeleon_DMPNN_Physics` beats `Pure` on **22/29** endpoints (**15/17** suites), and `FM_Physics_MLP` beats `Pure` on **21/29**.
4. **First-Principles Quantum Chemistry, Experimental 3D Docking & Honest Failure Modes:**
   - **48,261** catalog molecules featurized with **144** 2D/3D mechanistic biophysics descriptors (`99.49%` ETKDGv3/MMFF94s 3D convergence); **4,233** molecules computed with **GFN2-xTB v6.8.0 ALPB(water) + Fukui reactivity** (`98.94%` converged); **7,505** batch **AutoDock Vina v1.2.7** active-site docks across 6 experimental human cryo-EM/X-ray structures (`7CN1`, `4D6Z`, `4WNU`, `1R9O`, `2HI4`, `1M13`; `99.40%` converged).
   - With **zero ML training**, 3D Vina docking into cryo-EM human **hERG (`7CN1`)** achieves univariate **AUROC `0.6542`** ($p = 7.01 \times 10^{-3}$) on the official `TDC::hERG` test split alone (`n=132`) and **`0.6678`** ($p = 9.93 \times 10^{-12}$) pooled (`n=635`); blind OpenADMET physics recovers `CYP1A2` planarity ($\rho = +0.5620$), `CYP3A4` bulk-lipophilicity ($\rho = +0.4959$) & unhindered heme-Fe $\mathrm{sp}^2$ N ($\rho = +0.3168$), `CYP2C9` $\mathrm{LogD}_{7.4}$ ($+0.4783$) & Vina `1R9O` ($-0.3799$), `CYP2D6` cationic lipophilicity ($+0.3227$), and `PXR` hydrophobic bulk ($+0.6015$).
   - **Transparent negative findings:** Global `GFN2-xTB` descriptors shift in the inverse univariate direction on `CYP3A4_TDI` (`gap` AUROC `0.4406`, $f^-_{\max}$ `0.4460`, $G_{\text{solv}}$ `0.4542`) due to scaffold size/saturation confounding, and our zero-parameter Hammett $\mathrm{p}K_a$ rule degrades on electron-deficient SiriusT3 heterocycles (`MAE 2.996–3.415`).

---

## Architecture: 5 Orthogonal Physics + ML Pillars

| Pillar | Modality & Base Learners | Role in OOF-Calibrated Simplex Meta-Stack |
|---|---|---|
| **1. `Pillar_Physics_QM_Dock`** | 144 2D/3D mechanistic descriptors (+ 28 `GFN2-xTB` + 14 Vina features on the 7 core TDC suites with $\ge 85\%$ coverage) via `CatBoost` | Zero-fingerprint physical anchor; standalone `0.6910` on `CYP3A4_Substrate` and `0.5294` on `Clearance_Hepatocyte_AZ` |
| **2. `Pillar_MapLight_Phys_GBDT`** | Multi-resolution fingerprints (`Morgan r=2 count`, `r=3 bit`, `FCFP4`, `Avalon`, `MACCS`, `ErG`, `RDKitFP`) + `RDKit2D`/`MQN` + Physics + FM-SVD (`CatBoost` + `LightGBM` + `XGBoost`) | High-resolution substructure recall fused with physicochemical reactivity |
| **3. `Pillar_Smooth_Dense`** | Standardized Physics + `RDKit2D` + FM-SVD via `Ridge`/`Logistic`, `ExtraTrees`, and `RBF-SVR/SVC` ($n \le 2{,}500$) | Smooth low-variance interpolation on compact scaffold splits |
| **4. `Pillar_Foundation_ResMLP`** | Zero-bioassay-label `CheMeleon 2048d` + `MoLFormer-XL 768d` + `ChemBERTa-77M-MLM 384d` ($\pm 144$ Physics) 2-seed Residual MLP | Global chemical-space representation with per-fold standardization |
| **5. `Pillar_CheMeleon_DMPNN`** | End-to-end 5-fold fine-tuned 2048-d `CheMeleon` D-MPNN ($\pm 144$ Physics projection head) | Graph-level message passing augmented by explicit 3D/ionization biophysics |

*All 5 pillars are combined strictly via out-of-fold-only L2-regularized simplex optimization (`reg_strength = 0.025`, OOF logit z-standardization for classification). Zero external experimental bioassay labels are used in any pretraining.*

---

## Complete Verified Benchmarks (17 Suites / 29 Endpoints, Strict `0/0/0`)

Every score below is verified bitwise (`max|Δ| = 0.00e+00`) against [`results/benchmark_summary.json`](results/benchmark_summary.json) and live-recomputed in CI directly from [`results/preds/*.npz`](results/preds/).

### 1. Official & Extended TDC Strict Scaffold Splits (13 Suites)

| TDC Endpoint (Metric) | Morgan LGBM | MapLight GBDT | FM Pure MLP | CheMeleon Pure | Physics Only | **PhysNet Full [95% Boot CI]** | $p_1$ / $p_2$ vs Morgan | $p_1$ / $p_2$ vs MapLight |
|---|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| `CYP2C9_Veith` (AUPRC) | 0.7542 | 0.7914 | 0.7880 | 0.7987 | 0.7786 | **0.8054** `[0.7724, 0.8358]` | 0.0002 / **0.0004** | 0.0048 / **0.0096** |
| `CYP2D6_Veith` (AUPRC) | 0.6427 | 0.7271 | 0.7071 | 0.7206 | 0.7097 | **0.7469** `[0.7053, 0.7859]` | 0.0002 / **0.0004** | 0.0012 / **0.0024** |
| `CYP3A4_Veith` (AUPRC) | 0.8530 | 0.8897 | 0.8759 | 0.8926 | 0.8579 | **0.8957** `[0.8800, 0.9099]` | 0.0002 / **0.0004** | 0.0082 / **0.0164** |
| `CYP2C9_Substrate` (AUPRC) | 0.3652 | **0.4248** | 0.3545 | 0.4051 | 0.4155 | **0.4148** `[0.2914, 0.5750]` | 0.2162 / 0.4323 | 0.6383 / 0.7239 |
| `CYP2D6_Substrate` (AUPRC) | 0.6370 | 0.6902 | 0.7003 | 0.6793 | 0.6990 | **0.7249** `[0.5996, 0.8363]` | 0.0008 / **0.0016** | **0.0442** / 0.0884 |
| `CYP3A4_Substrate` (AUROC) | 0.6565 | 0.6364 | 0.6370 | 0.6257 | **0.6910** | **0.6693** `[0.5684, 0.7648]` | 0.3631 / 0.7262 | 0.0956 / 0.1912 |
| `hERG`† (AUROC, `0/0/0`) | 0.8001 | 0.8697 | 0.8349 | 0.8209 | 0.8679 | **0.8703** `[0.7948, 0.9348]` | 0.0056 / **0.0112** | 0.4803 / 0.9606 |
| `DILI` (AUROC) | 0.8730 | 0.8961 | **0.9383** | 0.9048 | 0.8926 | **0.9248** `[0.8639, 0.9722]` | 0.0236 / **0.0472** | **0.0304** / 0.0608 |
| `Clearance_Hepatocyte_AZ` ($\rho$) | 0.3923 | 0.4760 | 0.4793 | 0.4568 | **0.5294** | **0.5166** `[0.4111, 0.6111]` | 0.0014 / **0.0028** | **0.0436** / 0.0872 |
| `Clearance_Microsome_AZ` ($\rho$) | 0.5658 | 0.6186 | 0.5923 | 0.5940 | 0.6349 | **0.6365** `[0.5472, 0.7146]` | 0.0088 / **0.0176** | 0.1098 / 0.2196 |
| `CYP1A2_Veith` (Ext., AUPRC) | 0.9190 | 0.9482 | 0.9464 | 0.9506 | 0.9381 | **0.9537** `[0.9453, 0.9617]` | 0.0002 / **0.0004** | 0.0002 / **0.0004** |
| `CYP2C19_Veith` (Ext., AUPRC) | 0.8564 | 0.8891 | 0.8853 | 0.8881 | 0.8742 | **0.9026** `[0.8866, 0.9172]` | 0.0002 / **0.0004** | 0.0004 / **0.0008** |
| `hERG_Karim`† (Ext., AUROC) | 0.8550 | 0.8967 | 0.8827 | 0.8698 | 0.8753 | **0.8979** `[0.8860, 0.9095]` | 0.0002 / **0.0004** | 0.2801 / 0.5603 |

*†Strictly evaluated after excising 7 raw train leaks from `TDC::hERG` (`523 → 509`) and 117 raw train leaks from `TDC::hERG_Karim` (`10,755 → 10,513`, `0/0/0` post-clean).*

### 2. Official OpenADMET Prospective Blind Challenges (4 Suites / 16 Endpoints)

| Challenge / Endpoint (Metric) | $n_{\text{test}}$ | Morgan LGBM | MapLight GBDT | FM Pure MLP | CheMeleon Pure | **PhysNet Full [95% CI]** | Secondary Blind Metrics | $p_2$ vs MapLight |
|---|---:|---:|---:|---:|---:|:---:|:---:|:---:|
| **CYP Direct Inhibition (4-Isoform Macro, MAE ↓)** | **750** | 0.8197 | 0.7147 | 0.6865 | 0.7268 | **0.6662** | **MA-ST-RAE 0.5665, $\rho$ 0.7417, $R^2$ 0.5646** | **4/4 $p_2 \le 0.0016$** |
| — `CYP1A2` / `CYP2C9` / `CYP2D6` / `CYP3A4` MAE | 748–750 | .773 / .686 / 1.09 / .730 | .700 / .603 / .915 / .641 | .729 / .582 / .834 / .601 | .721 / .603 / .942 / .642 | **.670 / .564 / .819 / .612** | $\rho$: .803 / .810 / .537 / .818 | **.0016 / .0004 / .0004 / .0004** |
| **CYP TDI (2-Isoform Macro, MCC ↑)** | **750** | 0.2895 | 0.3043 | 0.2877 | 0.2793 | **0.3262** | **AUROC 0.7726, AUPRC 0.4468, F1 0.4537** | `2D6`: .384 / `3A4`: .828 |
| **PXR Induction Phase 1+2 ($\mathrm{pEC}_{50}$ MAE ↓)** | **513** | 0.5872 | 0.5014 | 0.4944 | 0.4873 | **0.4729** `[0.430, 0.518]` | **$\rho$ 0.7926, $R^2$ 0.5110, AUC$_5$ 0.8980** | **0.0008** |
| **ExpansionRx 9-ADME Macro (MAE ↓)**\* | **2,282** | 0.3663 | 0.3251 | 0.3180 | 0.3297 | **0.3072** | **$\rho$ 0.6804, $R^2$ 0.4173** | **9/9 wins (7/9 $p_2 \le .011$)** |

*\*`ExpansionRx` `LogD` MAE is in raw `LogD` units (`0.4617`, $\rho=0.8073$); the other 8 tasks (`KSOL`, `HLM/MLM CLint`, `Caco-2 Papp/Efflux`, `MPPB`, `MBPB`, `MGMB`) are evaluated in `log10(x + 1)` units per the challenge protocol.*

---

## Quickstart

### Install & Run Verification

```bash
git clone https://github.com/ChimdinduDenalexOrakwue/openadmet-physics.git
cd openadmet-physics
pip install -e ".[dev]"

# 1. Run chemical-mechanism, InChIKey-14, scaffold-fold, and ST-RAE unit tests
pytest -v tests/test_openadmet.py

# 2. Live-recompute ALL 29/29 headline metrics from archived predictions + audit 0/0/0 JSONs + zero-PII scan
python verify_openadmet.py --ci
```

### Mechanistic Physics Featurizer & Benchmark Inspector CLI

```bash
# Inspect all 29 verified benchmark endpoints
python -m src.predict_cli inspect

# Compute micro-pKa, LogD7.4, heme-Fe coordination accessibility, TDI/DILI alerts & 3D Cavalli pharmacophore
python -m src.predict_cli featurize --smiles \
  "COc1ccc(CCN2CCC(Nc3nc4ccccc4n3Cc3ccc(F)cc3)CC2)cc1" \
  "CC(=O)N1CCN(c2ccc(OC[C@H]3CO[C@](Cn4ccnc4)(c4ccc(Cl)cc4Cl)O3)cc2)CC1"
```

### Full End-to-End Pipeline Reproduction

Install optional GBDT, docking, and GPU extras (`pip install -e ".[gbdt,docking,gpu]"`), place `xtb` v6.8.0 and `vina` v1.2.7 in `bin/`, and execute:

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
python -m src.train_deploy_models
python verify_openadmet.py
```

---

## Repository Structure

```text
openadmet-physics/
├── verify_openadmet.py                  # Independent zero-trust verifier (full local & --ci modes)
├── pyproject.toml                       # Installable package metadata
├── docs/figures/
│   ├── tautomer_leakage_audit.svg       # Hero Figure 1: 3-tier leakage forensics & Hill calibration
│   ├── admet_win_matrix.svg             # Hero Figure 2: 29-endpoint win matrix & flagship benchmarks
│   └── generate_hero_svgs.py            # Reproducible hero SVG generator from verified JSONs
├── src/
│   ├── curate_datasets.py               # Download & certified 0/0/0 (Can/Conn/InChIKey-14) curation
│   ├── make_scaffold_folds.py           # Zero-overlap Bemis–Murcko 5-fold CV builder
│   ├── calibrate_openadmet_cyp_train.py # Train-only 3-parameter Hill isotherm calibration
│   ├── physics_features.py              # 144 2D/3D pKa, LogD, heme-Fe, SOM/TDI, Cavalli descriptors
│   ├── compute_xtb_qm.py                # GFN2-xTB v6.8.0 ALPB(water) + Fukui reactivity pipeline
│   ├── compute_vina_docking.py          # Batch AutoDock Vina v1.2.7 across 6 human PDBs
│   ├── featurizers.py                   # MapLight multi-resolution fingerprints + RDKit2D + MQN
│   ├── gpu_foundation_dmpnn.py          # CheMeleon, MoLFormer-XL, ChemBERTa & 5-fold D-MPNNs
│   ├── train_local_gbdt_and_stack.py    # 5-pillar OOF-calibrated meta-stack + 5,000-boot audit
│   ├── metrics_and_stats.py             # Official TDC/OpenADMET metrics & paired bootstrap tests
│   ├── structural_physics_analysis.py   # Zero-training biophysical & SiriusT3 pKa audits
│   ├── train_deploy_models.py           # 17 lightweight deployable CLI models
│   └── predict_cli.py                   # Reproducible CLI (inspect, featurize, predict)
├── tests/test_openadmet.py              # Unit & chemical-mechanism invariant tests
├── data/curated/                        # Verified 0/0/0 audit, fold summary & Hill calibration JSONs
└── results/
    ├── benchmark_summary.json           # Full 17-suite / 29-endpoint metrics, 95% CIs & p-values
    ├── mechanistic_physics_audit.json   # Zero-training biophysical, docking & SiriusT3 audit
    ├── per_benchmark/*.json             # Per-suite detailed breakdown JSONs
    └── preds/*.npz                      # Archived predictions for live 29/29 metric recomputation
```

---

## Author & License

- **Author:** Chimdindu Denalex Orakwue ([ORCID: 0009-0003-9851-042X](https://orcid.org/0009-0003-9851-042X))
- **License:** [MIT License](LICENSE)
