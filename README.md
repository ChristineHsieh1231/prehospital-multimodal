# Anti-Shortcut Multimodal Pre-Hospital Deterioration Prediction (`v4.3`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0007--3125--5048-A6CE39.svg)](https://orcid.org/0009-0007-3125-5048)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](https://pytorch.org/)

Official reference implementation for:

> **Anti-Shortcut Multimodal Pre-Hospital Deterioration Prediction from 12-Lead ECG and Minimal Triage Vitals: Stress Testing, Informative-Missingness Recalibration, Fusion Ablation, and Multi-Level Explainability**  
> **Ming-Yen Hsieh** — Independent Researcher, Taipei, Taiwan  
> ORCID: [0009-0007-3125-5048](https://orcid.org/0009-0007-3125-5048) | Email: hsiehmingyen1231@gmail.com

---

## Overview

Most multimodal emergency department (ED) deterioration benchmarks rely on hundreds of hospital-only features (45+ laboratory trends, serial vitals, Emergency Severity Index [ESI] scores, and missingness flags) that are unavailable during ambulance transport and can induce **missing-not-at-random (MNAR) shortcuts**.

**`v4.3`** restricts inputs strictly to **10-second 12-lead ECG waveforms (500 Hz)** and **13 ambulance-available tabular features** (age, NTDS acute trauma flag proxy, seven initial vitals/glucose, and four derived physiological indices), excludes labs, ESI, and binary `*_nan` flags, and blinds sex and ethnicity at inference.

<p align="center">
  <img src="assets/mds_ed_vs_v4_3_ecg_pipeline_en.png" alt="MDS-ED vs v4.3 ECG Pipeline Comparison" width="95%">
</p>

### Key Highlights
- **Signal-Preserving ECG Frontend**: Einthoven/Goldberger lead-order verification, embedded zero-phase notch/high-pass/baseline filtering (`GPUZeroPhaseFilter`), frozen self-supervised QRS-gated 1D denoising autoencoder (`QRS-Gated DAE v2`), and a 24-dim physical voltage amplitude side-branch (`log std`, `log p2p`).
- **Multimodal Architecture (`v4.3`)**: ResNet-SE + Multi-Scale Dilated Convolutions + 2-layer Transformer + Robust Quantile-Attention Pooling, fused with gated Periodic-Linear-ReLU (PLR) tabular embeddings via **4-head Cross-Attention + Bounded Residual FiLM (`0.35 tanh`)**.
- **Anti-Shortcut Training & Probability-Space Calibration**: Patient-level 80/20 split (`subject_id`, zero overlap, `N = 129,057` records / `71,098` patients), 5-fold `StratifiedGroupKFold`, natural-prevalence batching, delayed adversarial/covariance debiasing, OOF logit calibration, probability-space ensembling (`prob_avg_after_fold_cal`), and hard clinical monotonicity projection across 15 deterioration endpoints + an 8-task 24-hour acute composite.
- **Cross-Architecture Stress Testing & OOF MNAR Recalibration**: Four-model (`XGB_NoNaN`, `XGB_NativeNaN`, parameter-matched `Late Concatenation`, `v4.3`) × three-slice (`R0` Full Test, Complete All-6 Vitals clean subgroup, `R2` Pre-Hospital No-Vitals) audit with single-parameter fixed-temperature OOF intercept recalibration (`Δb_OOF`).
- **Triangulated Explainability & Interactive CDSS**: 5-fold dual-layer TCAV (limb-artifact invariance, orthogonalized `SI ⊥ HR` shock decoupling, relative bradycardia, and elderly DNR/DNI ceiling bias), population-level generative counterfactual ECG auditing (GCX, `N = 140` cardiac arrests), and a bilingual Streamlit CDSS prototype.

<p align="center">
  <img src="assets/v4_3_4models_3slices_overview_en.png" alt="Four-Model Three-Slice Same-Benchmark Audit" width="95%">
</p>

### Benchmark Summary (Locked Hold-out Test, `N = 25,896`, 14,224 unique patients)

| Evaluation Slice | Model | Macro ROC-AUC | Macro PR-AUC | Macro Adap-ECE | 24h Comp. AUC | Macro DCA / 1k | T06 FP (at 5%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Slice 1: Full Test (`R0`)** | `XGB_NoNaN` | 0.7900 | 0.1615 | 0.368% | 0.7887 | +3.84 | 358 |
| | `XGB_NativeNaN` | 0.7926 | 0.1603 | 0.377% | 0.7905 | +3.75 | 369 |
| | `Late Concatenation` | **0.8413** | 0.2234 | 0.572% | 0.8269 | **+7.70** | 438 |
| | **`v4.3` (Ours)** | 0.8406 | **0.2241** | **0.427%** | **0.8283** | +7.66 | 502 |
| **Slice 2: Complete All-6 Vitals (`n = 14,400`)** | `XGB_NoNaN` | 0.7813 | 0.1646 | 0.486% | 0.8030 | +4.66 | 5 |
| | `XGB_NativeNaN` | 0.7822 | 0.1634 | 0.448% | 0.8048 | +4.61 | 3 |
| | `Late Concatenation` | **0.8232** | 0.1800 | 0.687% | 0.8120 | **+7.08** | 145 |
| | **`v4.3` (Ours)** | 0.8211 | **0.1815** | **0.538%** | **0.8132** | +7.03 | 175 |
| **Slice 3: Pre-Hospital No-Vitals (`R2`)** | `XGB_NoNaN` | 0.7210 | 0.1043 | 0.945% | 0.7102 | +0.35 | 2,003 |
| | `XGB_NativeNaN` | 0.7245 | 0.1045 | 0.917% | 0.7139 | +0.32 | 2,007 |
| | `Late Concat` (OOF Recal) | 0.8216 | **0.1858** | 0.381% | 0.8029 | **+5.67** | 628 |
| | **`v4.3` (OOF Recal)** | **0.8220** | **0.1858** | **0.349%** | **0.8038** | +5.62 | **575** |

---

## Repository Structure

```text
prehospital-multimodal-ecg/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── .gitignore
├── assets/                                  # Aggregate paper overview figures (no patient data)
├── configs/
│   ├── morphology_dae_qrs_gate_v2_config.json
│   └── v4_3_hyperparameters.json            # Consolidated Table S1 hyperparameters
├── scripts/
│   ├── tabular_data.py                      # Step 1: Patient-level 80/20 split & 13-feature builder
│   ├── audit_patient_split_and_table1.py    # Step 1b: Zero-overlap split & Table 1 / CI audit
│   ├── pretrain_morphology_dae_v2.py        # Step 2: Self-supervised QRS-Gated DAE v2 pretraining
│   ├── train_atten_film_1DAE_v4_3.py        # Step 3: 5-Fold v4.3 training & OOF calibration
│   ├── train_ablation_late_concat_v4_3.py   # Step 4a: Parameter-matched Late Concatenation ablation
│   ├── compare_tabular_xgb_v4_3.py          # Step 4b: XGB_NoNaN & XGB_NativeNaN 3-slice baselines
│   ├── train_vitals_only_xgb_v4_3.py        # Step 4c: Vitals-only XGBoost fallback bundle for CDSS
│   ├── fit_novitals_calibrator_v4_3.py      # Step 5a: Single-parameter OOF intercept recalibration (R2)
│   ├── run_modality_stress_test_v4_3.py     # Step 5b: R0–R5 modality stress test & ECG compensation
│   ├── run_flag0_and_calib_check_v4_3.py    # Step 5c: Implicit MNAR & calibration audit
│   ├── tcav_v4_2_trauma_5fold.py            # Step 6a: 5-Fold dual-layer TCAV concept audit
│   ├── tcav_plot_dual_layer_5fold.py        # Step 6b: Dual-layer TCAV publication figure generator
│   ├── diagnose_trauma_cav_5fold_v4_3.py    # Step 6c: 5-Fold CAV separability diagnostics
│   └── run_gcx_cardiac_arrest_v4_3.py       # Step 6d: Population counterfactual ECG (GCX) audit (T06)
├── app/                                     # Interactive Pre-Hospital CDSS (Streamlit)
│   ├── .streamlit/
│   │   ├── config.toml
│   │   └── secrets.toml.example
│   ├── app_prehospital_cdss.py
│   ├── ecg_3layer_xai_tab.py
│   ├── gcx_population_tab.py
│   ├── vitals_only_triage.py
│   └── audit_logger.py
├── demo/
│   └── run_synthetic_smoke_test.py          # Zero-MIMIC synthetic 12-lead ECG forward-pass smoke test
├── data/                                    # Place credentialed MIMIC-IV-Ext-MDS-ED files locally (gitignored)
│   └── README.md
└── weights/                                 # Trained checkpoints saved here locally (gitignored)
    └── README.md
```

---

## Installation & Quick Verification

```bash
git clone https://github.com/<your-username>/prehospital-multimodal-ecg.git
cd prehospital-multimodal-ecg

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Zero-Data Synthetic Smoke Test

Verify Einthoven/Goldberger lead physics, `GPUZeroPhaseFilter`, `MorphologyPreservingDAE`, `DebiasedPrehospitalCrossAttnNetV41` forward pass, and hard clinical monotonicity projection **without** needing MIMIC-IV data:

```bash
python demo/run_synthetic_smoke_test.py
```

---

## Data Access & PhysioNet DUA Compliance

**No patient records, ECG waveforms, or MIMIC-derived tables are distributed in this repository.**

To reproduce the experiments:
1. Complete the CITI Program *"Data or Specimens Only Research"* course and sign the PhysioNet Credentialed Health Data Use Agreement (DUA).
2. Download **MIMIC-IV-Ext-MDS-ED v1.0.0** (linking `MIMIC-IV`, `MIMIC-IV-ED`, and `MIMIC-IV-ECG`) from [PhysioNet](https://physionet.org/).
3. Place the preprocessed artifacts inside `./data` (or point `ECG_DATA_DIR` to your local directory; see [data/README.md](data/README.md)).

Optional environment variables supported across all scripts and the Streamlit app:

```bash
export ECG_DATA_DIR="/path/to/your/local/data"
export ECG_WEIGHTS_DIR="/path/to/your/local/weights"
```

---

## End-to-End Reproduction Pipeline

Run scripts from the repository root (all scripts in `scripts/` resolve `ECG_DATA_DIR` / `ECG_WEIGHTS_DIR` automatically):

```bash
# 1. Patient-level 80/20 split & leak-free 13-feature ambulance table
python scripts/tabular_data.py
python scripts/audit_patient_split_and_table1.py --data "$ECG_DATA_DIR/mds_ed.csv"

# 2. Self-supervised QRS-Gated DAE v2 pretraining (strictly on TrainVal)
python scripts/pretrain_morphology_dae_v2.py

# 3. 5-Fold v4.3 Multimodal Training + Probability-Space OOF Calibration
python scripts/train_atten_film_1DAE_v4_3.py

# 4. Same-Benchmark Baselines & Single-Variable Fusion Ablation
python scripts/compare_tabular_xgb_v4_3.py
python scripts/train_ablation_late_concat_v4_3.py
python scripts/train_vitals_only_xgb_v4_3.py

# 5. Pre-Hospital No-Vitals (R2) Stress Testing & Single-Parameter OOF Recalibration
python scripts/run_modality_stress_test_v4_3.py
python scripts/fit_novitals_calibrator_v4_3.py
python scripts/run_flag0_and_calib_check_v4_3.py

# 6. Multi-Level Explainability (5-Fold Dual-Layer TCAV & Population GCX)
python scripts/tcav_v4_2_trauma_5fold.py
python scripts/tcav_plot_dual_layer_5fold.py
python scripts/diagnose_trauma_cav_5fold_v4_3.py
python scripts/run_gcx_cardiac_arrest_v4_3.py
```

---

## Interactive Pre-Hospital CDSS (Streamlit)

Once trained weights and evaluation artifacts are generated under `$ECG_DATA_DIR` and `$ECG_WEIGHTS_DIR`:

```bash
streamlit run app/app_prehospital_cdss.py
```

- By default, local execution opens directly without a password gate.
- To enable optional password protection when hosting on an internal server, set `export CDSS_APP_PASSWORD="your-strong-password"` or copy `app/.streamlit/secrets.toml.example` to `app/.streamlit/secrets.toml` (gitignored).

---

## Clinical & Research Disclaimer

This software and accompanying experimental artifacts are intended **solely for academic research and retrospective benchmarking**. They have **not** been cleared or approved by any medical device regulatory authority (e.g., FDA, CE, TFDA) and must **not** be used for real-time clinical triage, diagnosis, or patient management.

---

## Citation

If you use this codebase or methodology in your research, please cite:

```bibtex
@article{hsieh2026prehospital,
  title   = {Anti-Shortcut Multimodal Pre-Hospital Deterioration Prediction from 12-Lead ECG and Minimal Triage Vitals: Stress Testing, Informative-Missingness Recalibration, Fusion Ablation, and Multi-Level Explainability},
  author  = {Hsieh, Ming-Yen},
  year    = {2026},
  note    = {Independent Researcher, Taipei, Taiwan. ORCID: 0009-0007-3125-5048}
}
```

## License

Released under the [MIT License](LICENSE).
