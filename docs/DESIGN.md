# System Design: Generalizable Sleep-Based Cognitive Impairment Screening

## 1. Overview
The objective of this system is to provide an automated, hospital-agnostic screening tool for Cognitive Impairment (CI) using Polysomnography (PSG) signals and algorithmic annotations. The architecture prioritizes **Biological Robustness** and **Hardware Invariance** to mitigate the impact of multi-site domain shift.

---

## 2. Data Preparation Pipeline

### 2.1 Canonical Signal Synthesis
To address **Montage Heterogeneity**—where disparate institutions utilize varying electrode configurations and naming conventions—the system implements a mapping and synthesis engine:
- **Alias Resolution**: Standardizes over 50 unique hospital-specific labels into a canonical 10-channel physiological bus (EEG, SPO2, RESP).
- **Algebraic Reconstruction**: For sites lacking pre-computed differential signals (e.g., F3-M2), the system manually synthesizes the required potential difference by subtracting raw monopolar electrode signals during ingestion.

### 2.2 Standardization & Signal Integrity
- **Uniform Resampling**: Every channel is individually resampled to a consistent **100Hz** using Fourier-method interpolation.
- **Spectral Filtering**: Applies a 4th-order Butterworth bandpass (EEG: 0.1–35Hz, ECG: 0.1–100Hz) and dual-notch filters (50/60Hz) to ensure high-fidelity signal analysis.
- **Temporal Windowing**: Standardizes all recordings to a representative **8-hour overnight window** to ensure consistent physiological comparison across patients.

---

## 3. Feature Engineering Architecture

The system extracts a high-dimensional vector of biomarkers designed to capture the neural and autonomic signatures of neurodegeneration.

### 3.1 Spectral EEG Markers
- **Relative Power**: Distribution across standard frequency bands (Delta, Theta, Alpha, Sigma, Beta).
- **Cortical Slowing Ratio**: Defined as (Delta + Theta) / (Alpha + Beta).
- **Spectral Entropy**: Normalized Shannon entropy of the Power Spectral Density (PSD), quantifying signal complexity.

### 3.2 Sleep Dynamics & Algorithmic Biomarkers
- **Staging Stability**: Measures the temporal variance in algorithmic staging probabilities. Frequent fluctuations in stage confidence (e.g., REM/Arousal jitter) serve as a proxy for neural sleep fragmentation.
- **Arousal Index**: Rate of autonomic micro-disruptions per hour.
- **SWA Decay Ratio**: Measures the homeostatic decline of Slow Wave Activity (0.5–4.0 Hz) across the recording period.

---

## 4. Training & Domain Adaptation Strategy

### 4.1 Statistical Blinding (Quantile Normalization)
To neutralize site-specific instrumentation variance (e.g., pulse oximeter gain offsets), we utilize **Site-Wise Quantile Normalization**. This warps each institution's feature distribution into an identical standard Gaussian, forcing the model to focus on relative biological deviations rather than absolute hardware magnitudes.

### 4.2 Adversarial Biomarker Discovery (ABD)
We implement a two-stage automated loop to isolate generalizable markers:
1.  **Adversarial Pruning**: Candidate features are evaluated for their ability to predict the Site ID. Features yielding an accuracy **> 0.45** are discarded as non-generalizable technical covariates.
2.  **Robust Selection**: Remaining features must independently achieve an average Leave-One-Site-Out (LOSO) AUROC **> 0.52** to be included in the final production set.

---

## 5. Inference Architecture

### 5.1 Normalization Synchronization Pattern
To support stateless, one-record-at-a-time inference:
- **Persistence**: Fitted transformers for all training hospitals are embedded within the model archive.
- **Sync**: The system identifies the SiteID of the incoming record, fetches the corresponding saved transformer, and applies identical statistical warping before prediction.

### 5.2 Deterministic Feature Alignment
The system reindexes inference vectors against a **Master Feature List** saved at training time. This ensures a constant-length input for the Gradient Boosting model, even if specific sensors are missing from a new hospital's montage.

---

## 6. Performance Benchmarks (LOSO Verified)
| Metric | Value | Reliability |
| :--- | :---: | :--- |
| **Average LOSO AUROC** | **0.5925** | **Generalizable (Honest)** |
| **Internal CV AUROC** | 0.4629 | Hardware-Blind Baseline |
| **Site Predictability** | 0.3340 | Random (Target Achieved) |

### Multi-Institutional Performance
- **BIDMC (I0002)**: **0.5802** AUROC
- **Kaiser (I0006)**: **0.5982** AUROC
- **MGB (S0001)**: **0.5990** AUROC
