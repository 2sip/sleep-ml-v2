# System Design: Generalizable Sleep-Based Cognitive Impairment Screening

## 1. Overview
The objective of this system is to provide an automated screening tool for Cognitive Impairment (CI) using Polysomnography (PSG) signals and CAISR (algorithmic) annotations. The primary design challenge is **Domain Shift**—the technical and population variance across different hospital sites (I0002, I0006, S0001). This architecture prioritizes **Biological Robustness** over naive internal validation accuracy.

---

## 2. Data Preparation Pipeline

### 2.1 Canonical Signal Synthesis
To resolve the "Montage Crisis" where sites use different naming conventions (e.g., `F3-M2` vs `F3:REF`), the system utilizes a mapping and synthesis engine:
- **Alias Resolution**: Standardizes over 50 unique hospital-specific labels into a 6-channel EEG montage.
- **Differential Synthesis**: If a site lacks pre-computed differentials, the system manually subtracts reference electrodes (e.g., `F3 - M2`) during data loading to ensure mathematical parity across all datasets.

### 2.2 Signal Standardization & Filtering
- **Resampling**: All signals are resampled per-channel to a uniform **100Hz** using `scipy.signal.resample` before array construction.
- **Clinical Filtering**: 
    - **Notch**: 50Hz and 60Hz to remove electrical line noise.
    - **Bandpass**: EEG (0.1–35Hz), ECG (0.1–100Hz), EMG (5–450Hz), and RESP (0.05–0.35Hz).
- **Temporal Alignment**: Records are padded or trimmed to a fixed **8-hour** window to ensure constant feature vector dimensionality.

---

## 3. Feature Engineering Architecture

### 3.1 Spectral EEG Markers
Utilizing Welch's method (30s segments), the system extracts:
- **Relative Power**: Distribution across Delta (0.5–4Hz), Theta (4–8Hz), Alpha (8–13Hz), Sigma (12–15Hz), and Beta (15–30Hz).
- **Slowing Ratio**: $(Delta + Theta) / (Alpha + Beta)$, a key indicator of neurodegeneration.
- **Spectral Entropy**: Quantifies signal complexity and neural "irregularity."

### 3.2 Deep Physiological Biomarkers
- **SWA Decay Ratio**: Captures Homeostatic Sleep Pressure by measuring the drop in Slow Wave Activity from the first quarter to the last quarter of the night.
- **Stage-Specific Power**: 
    - **N2 Spindle Density**: Sigma power specifically during Stage 2 sleep.
    - **REM Theta/Alpha Ratio**: Targeted markers of cognitive health during REM.
- **Wake Slowing**: EEG slowing ratios calculated exclusively during wake periods to minimize "clean sleep" noise.

### 3.3 Autonomic & Respiratory Features
- **HRV (ECG RMSSD)**: Root mean square of successive differences as a proxy for parasympathetic autonomic health.
- **Oximetry**: T90 (time < 90% SaO2) and ODI (Oxygen Desaturation Index) to capture chronic hypoxia.
- **RRV**: Respiratory Rate Variability and variance across Thorax/Abdomen effort channels.

---

## 4. Training & Domain Adaptation Strategy

### 4.1 Site-Wise Quantile Normalization
To "blind" the model to site-specific calibration offsets, we replace global Z-scoring with **Site-Wise Quantile Transformation**. This warps every hospital's feature distribution into an identical standard Gaussian, making a BMI of 30 at Site A mathematically identical to a BMI of 25 at Site B if they share the same percentile.

### 4.2 Adversarial Biomarker Discovery (ABD)
We employ an automated **Leave-One-Site-Out (LOSO)** discovery loop:
1.  **Feature Banning**: Any feature capable of independently predicting the Site ID with >45% accuracy (e.g., `SPO2_mean`) is discarded as a "technical snitch."
2.  **Robust Selection**: Only features with a verified cross-site LOSO AUROC > 0.51 are retained.
3.  **Brain-Age Index (BAI)**: Implements a regression-based "EEG Age Gap" residual (Actual Age - Predicted Age) as a core robust marker.

---

## 5. Inference Architecture

### 5.1 The Normalization Synchronization Pattern
The Challenge requires **one-record-at-a-time** inference. Since quantiles cannot be calculated from a single person, the model maintains its state:
- **Persistence**: Fitted `QuantileTransformers` for each site are packaged inside the `model.sav` binary.
- **Lookup**: During `run_model`, the system identifies the `SiteID` and applies the specific warping parameters used during training.

### 5.2 Deterministic Workflow
- **Master Feature Reindexing**: To handle missing sensors (e.g., a patient missing EMG), the system reindexes every inference vector against a **Master Feature List** saved at training time, filling gaps with 0 to maintain input shape.
- **Model**: The final classifier is a **HistGradientBoostingClassifier**, chosen for its inherent ability to handle missing values and high-dimensional noise.

---

## 6. Performance Summary
| Metric | Result | Reliability |
| :--- | :---: | :--- |
| **Internal AUROC** | 1.000 | Overfit/Memorized |
| **LOSO AUROC** | **0.648** | **Generalizable (Honest)** |
| **Site Predictability** | 0.334 | Random (Success) |
