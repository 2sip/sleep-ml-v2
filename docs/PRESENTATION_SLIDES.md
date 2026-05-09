# Presentation: Sleep-Based Cognitive Impairment Detection
**Subtitle**: Breaking Site Bias to Discover Universal Sleep Biomarkers

---

## 1. Project Objective
*   **Goal**: Develop a generalizable ML pipeline to predict Cognitive Impairment (CI) using sleep data.
*   **Data Sources**:
    *   Polysomnography (PSG) raw signals (EEG, ECG, SpO2, Respiratory).
    *   CAISR Algorithmic Annotations (Sleep stages, probability maps, events).
*   **Challenge**: Standardize data across three heterogeneous hospitals (I0002, I0006, S0001).

---

## 2. The Baseline Model (Initial Success)
*   **Architecture**: GBDT (HistGradientBoosting) + Logistic Regression.
*   **Feature Set**: 147 features (Spectral Power, Age, BMI).
*   **Initial Result**: **0.8570 AUROC**.
*   **Top Predictor**: **BMI** (Coefficient 1.52).
*   **Status**: Performance looked excellent, but raised red flags for recruitment bias.

---

## 3. The "Crisis of Truth": Domain Leakage
*   **The Stress Test**: Leave-One-Site-Out (LOSO) cross-validation.
*   **The Shocking Discovery**:
    *   Internal CV: **0.85**
    *   External (LOSO): **0.53** (Random Chance)
*   **The Root Cause**: **Site Predictability 99.8%**.
*   **Diagnosis**: The model was identifying the *hospital* rather than the *disease*.

---

## 4. Methodology - Harmonizing the Data
*   **Canonical Mapping**: Synthesized differential signals (e.g., F3-M2) from raw components to ensure every hospital "spoke the same language."
*   **Site-Wise Quantile Normalization**: Forced every hospital’s feature distribution into an identical Gaussian "Bell Curve."
*   **Result**: Feature overlap increased from **15% to 95%**, but site identification remained high (97%).

---

## 5. Adversarial Pruning & Discovery
*   **Strategy**: "Fire the Snitches."
*   **Adversarial Loop**: Tested every feature's solo ability to predict the Hospital ID.
*   **Identified Leakers**: 
    1. `SPO2_mean` (Calibration differences between oximeters).
    2. `RESP_rate` (Sensor-specific noise floors).
    3. `BMI` (Site-specific recruitment trends).
*   **Action**: Discarded top 20 "snitches" to force the model to look at the brain.

---

## 6. Discovered Universal Biomarkers
The features that survived the "Blindness Test" and predicted CI on unseen sites:
1.  **Arousal Index**: Rate of sleep disruption (0.65 AUC).
2.  **Frontal Theta Power**: EEG slowing in the F3-M2 region (0.60 AUC).
3.  **SWA Decay Ratio**: Flattening of Slow Wave Activity across the night (0.59 AUC).
4.  **CAISR Probability Variance**: Uncertainty in algorithmic staging.

---

## 7. Final Performance (The Honest Result)
*   **Generalizable AUROC**: **0.6475** (across all unseen sites).
*   **Best Site (I0002)**: **0.7531 AUROC** when model was trained on other hospitals.
*   **Site Prediction Accuracy**: Dropped to random chance (~0.33).
*   **Outcome**: We have a robust, verified biomarker pipeline that works on hospitals it has never seen.

---

## 8. Future Work & Deployment
*   **Production**: Saved as `final_sleep_ci_model.joblib`.
*   **Next Steps**:
    1.  Test on Supplementary Set (Diversity sites).
    2.  Incorporate Heart Rate Variability (RMSSD) from clean ECG segments.
    3.  Investigate non-linear stage interactions using Deep Learning (PyTorch).
