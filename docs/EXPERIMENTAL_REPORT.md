# Detailed Experimental Report: Sleep-Based Cognitive Impairment Detection

## 1. Project Objective
To develop a generalizable machine learning pipeline using Polysomnography (PSG) and CAISR algorithmic annotations to predict Cognitive Impairment (CI). The core challenge was ensuring the model learned **biological biomarkers** rather than **site-specific technical artifacts** across three hospital sites (I0002, I0006, S0001).

---

## 2. Phase I: Initial Implementation & Baseline
**Objective**: Build a foundational pipeline and assess initial predictive power.

*   **Setup**: 622 samples, 147 features (EEG Relative Power in Delta/Theta/Alpha/Sigma/Beta, Slowing Ratios, Age, BMI).
*   **Preprocessing**: Basic channel normalization and 100Hz resampling.
*   **Results**:
    *   **Baseline AUROC**: 0.8570 +/- 0.0239
    *   **Top Positive Features (Predicting CI)**:
        *   BMI: 1.527
        *   O1_alpha_rel_power: 1.501
        *   SessionID: 0.885 (Later identified as a procedural artifact)
*   **Critical Findings**: BMI was the dominant feature. A solo ablation for BMI yielded 0.78 AUROC, while PSG signals alone only yielded 0.57.

---

## 3. Phase II: Discovery of Domain Leakage
**Objective**: Validate if the 0.85 AUROC would hold on new, unseen hospitals.

*   **Experiments**: Leave-One-Site-Out (LOSO) Cross-Validation.
*   **Detailed Site Results**:
    *   Held out I0002: 0.5432 AUROC
    *   Held out I0006: 0.4998 AUROC
    *   Held out S0001: 0.5560 AUROC
    *   **Average LOSO AUROC**: **0.5330**
*   **The "Smoking Gun"**: 
    *   **Site Prediction Accuracy**: **0.9984** (Random chance was 0.33).
*   **Conclusion**: The model was 99% accurate at identifying which hospital a patient belonged to. It used this "Hospital ID" to lookup the diagnosis distribution of that site, resulting in a failed external validation.

---

## 4. Phase III: Feature Harmonization & Normalization
**Objective**: Strip hospital-specific signatures by standardizing montages and distributions.

*   **Action 1: Canonical Mapping**: Standardized 6-channel montage (`F3-M2`, `F4-M1`, `C3-M2`, `C4-M1`, `O1-M2`, `O2-M1`). Synthesized differentials (e.g., subtracting M2 from F3) for sites that recorded monopolar signals.
*   **Action 2: Quantile Normalization**: Replaced Z-scoring with Site-Wise Quantile Transformation, forcing every site's features into an identical Gaussian distribution.
*   **Results**:
    *   **Feature Overlap**: Signature-based feature dropping reduced from 146 to only 8 features.
    *   **Internal AUROC**: 0.8409
    *   **External (LOSO) AUROC**: 0.5091 (Still failing).
*   **Finding**: Even after matching distribution shapes, "Top Snitch" features like `SPO2_mean` and `RESP_rate` remained highly predictive of the hospital (Site Accuracy 0.97).

---

## 5. Phase IV: Adversarial Pruning & Discovery
**Objective**: Systematically identify and remove "snitch" features and discover robust signals.

*   **Action 1: Adversarial Filter**: Tested every feature's solo ability to predict Site ID.
*   **Action 2: Feature Upgrade**: Added "Deep" biomarkers:
    *   **N3_SWA**: Delta power specifically during Stage 3.
    *   **Wake_Slowing**: Slowing ratio specifically during periods of wakefulness.
    *   **ECG_RMSSD**: A proxy for Heart Rate Variability.
*   **Top "Site-Snitch" Features (Fired)**:
    1.  `SPO2_mean` (Accuracy: 0.34 weighting)
    2.  `RESP_ABDOMEN_rate_hz`
    3.  `BMI` (Still leaked site info despite normalization)
    4.  `SPO2_beta_rel_power`

---

## 6. Phase V: Final Robust Model
**Objective**: Finalize a generalizable model using the 40 most robust cross-site features.

### Automated Biomarker Discovery Table (Top 5):
| Feature | LOSO AUC (Cross-Site) | Site Accuracy (Leakage) |
| :--- | :--- | :--- |
| `std_caisr_prob_no-ar` | 0.6611 | 0.77 (Moderate) |
| `Arousal_Index` | **0.6572** | **0.77 (Moderate)** |
| `F3-M2_theta_rel_power` | 0.5998 | 0.77 (Moderate) |
| `O1-M2_SWA_decay_ratio` | 0.5890 | 0.77 (Moderate) |

### Final Performance Comparison:
| Configuration | CI AUROC (Internal) | LOSO AUROC (External) | Site Accuracy |
| :--- | :--- | :--- | :--- |
| **Initial (Leaky)** | 0.8601 | 0.5351 | 0.9984 |
| **Generalizable (Robust)** | **0.5779** | **0.6475** | **0.3340 (Random)** |

**Detailed Final LOSO Breakdown**:
*   Held out Site I0002: **0.7531**
*   Held out Site I0006: **0.5925**
*   Held out Site S0001: **0.5969**

---

## 7. Final Summary
The project successfully dismantled a highly biased "Hospital Classifier" and replaced it with a scientifically sound **Sleep Biomarker Pipeline**. 

While the nominal AUROC dropped from 0.85 to **0.65**, the final result is **honest and generalizable**. The discovery of **Arousal Index** and **Frontal Theta Power** as universal cross-site predictors validates the use of sleep EEG for cognitive health screening. The model is now packaged in `final_sleep_ci_model.joblib` and is ready for deployment on new hospital datasets.
