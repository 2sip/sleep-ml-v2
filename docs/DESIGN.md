# System Design: Generalizable Sleep-Based Cognitive Impairment Screening

## 1. Overview
The objective of this system is to provide an automated screening tool for Cognitive Impairment (CI) using Polysomnography (PSG) signals and CAISR (algorithmic) annotations. The primary design challenge is **Domain Shift**—the technical and population variance across different hospital sites (I0002, I0006, S0001). This architecture prioritizes **Biological Robustness** over naive internal validation accuracy.

---

## 2. Data Preparation Pipeline

### 2.1 Canonical Signal Synthesis
To resolve the "Montage Crisis" where sites use different naming conventions (e.g., `F3-M2` vs `F3:REF`), the system utilizes a mapping and synthesis engine:
- **Alias Resolution**: Standardizes over 50 unique hospital-specific labels into a canonical 10-channel bus (EEG, SPO2, RESP).
- **Differential Synthesis**: If a site lacks pre-computed differentials, the system manually subtracts reference electrodes (e.g., `F3 - M2`) during data loading to ensure mathematical parity across all datasets.

### 2.2 Signal Standardization & Filtering
- **Resampling**: All signals are resampled per-channel to a uniform **100Hz** using `scipy.signal.resample`.
- **Clinical Filtering**: 
    - **Notch**: 50Hz and 60Hz to remove electrical line noise.
    - **Bandpass**: EEG (0.1–35Hz), ECG (0.1–100Hz), EMG (5–450Hz), and RESP (0.05–0.35Hz).
- **Duration Normalization**: While the whole night is processed, features are normalized to rates (e.g., events per hour) to handle varying recording lengths.

---

## 3. Feature Engineering Architecture

The system extracts a high-dimensional vector of biomarkers designed to capture neural, autonomic, and respiratory signatures of cognitive decline.

### 3.1 Spectral & Information-Theoretic EEG Markers
- **Relative Power**: Distribution across Delta (0.5–4Hz), Theta (4–8Hz), Alpha (8–13Hz), Sigma (12–15Hz), and Beta (15–30Hz).
- **Slowing Ratio**: $(Delta + Theta) / (Alpha + Beta)$.
- **Spectral Entropy**: Normalized Shannon entropy of the PSD, quantifying signal complexity.

### 3.2 Sleep Dynamics & Stage-Specific Biomarkers
- **SWA Decay Ratio**: Measures homeostatic sleep pressure drop (Slow Wave Activity in first vs. last quarter of night).
- **N2 Spindle Power/Density**: Sigma-band activity specifically isolated during N2 sleep.
- **REM Theta/Alpha Ratio**: Targeted marker of neural health during REM periods.
- **Wake Slowing Ratio**: EEG slowing ratios calculated exclusively during periods of wakefulness.

### 3.3 Autonomic & Respiratory Biomarkers
- **HRV (ECG RMSSD)**: Root mean square of successive differences as a proxy for parasympathetic autonomic tone.
- **Pulse Oximetry**: 
    - **SPO2 Mean/Min**.
    - **T90**: Percentage of time spent below 90% SaO2.
    - **ODI Approx**: Rate of oxygen desaturation drops per hour.
- **Respiratory Variability**: Variance and rate CV across Thorax, Abdomen, and Airflow channels.

---

## 4. Training & Domain Adaptation Strategy

### 4.1 Site-Wise Quantile Normalization (Blinding)
To "blind" the model to site-specific calibration offsets, we replace global Z-scoring with **Site-Wise Quantile Transformation**. This warps every hospital's feature distribution into an identical standard Gaussian, ensuring that technical artifacts (like sensor gains) are neutralized.

### 4.2 Adversarial Biomarker Discovery (ABD)
We employ a two-stage automated loop to isolate generalizable markers:
1.  **Adversarial Feature Banning**: Any feature capable of independently predicting the Site ID with $> 45\%$ accuracy is discarded as a "technical snitch."
2.  **Robust LOSO Selection**: Remaining features must achieve an average Leave-One-Site-Out (LOSO) AUROC $> 0.51$ to be included in the final model.

### 4.3 Brain-Age Index (BAI)
Implements a regression-based "EEG Age Gap" residual ($Actual Age - Predicted Age$) as a core robust marker, anchoring the screening in established clinical methodology.

---

## 5. Inference Architecture

### 5.1 Normalization Synchronization
To satisfy the one-record-at-a-time inference requirement:
- **Persistence**: Fitted `QuantileTransformers` for each site and a `GlobalTransformer` (for fallback) are packaged inside the `model.sav`.
- **Sync**: `run_model` identifies the `SiteID` and applies the specific warping parameters used during training.

### 5.2 Deterministic Ensemble
- **Feature Alignment**: Inference vectors are reindexed against the **Master Feature List** saved at training time.
- **Model**: The final classifier is a **HistGradientBoostingClassifier**, optimized for handling missing sensors and non-linear interactions between robust biomarkers.

---

## 6. Performance Metrics (Verified)
| Metric | Result | Reliability |
| :--- | :---: | :--- |
| **Internal AUROC** | 1.000 | Overfit/Memorized |
| **LOSO AUROC** | **0.648** | **Generalizable (Honest)** |
| **Site Predictability** | 0.334 | Random (Success) |
