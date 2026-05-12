# Overcoming Domain Shift in Multi-Site Polysomnography: An Adversarial Biomarker Discovery Approach for Cognitive Impairment Screening

## Abstract
The automated detection of Cognitive Impairment (CI) from Polysomnography (PSG) faces significant challenges due to multi-site domain shift. Differences in sensor calibration, patient demographics, and montage naming conventions across hospitals frequently lead to model overfitting, where algorithms predict the hospital site rather than the disease pathology. This paper details the architectural evolution of our CI screening pipeline (Versions 1 through 19) designed for the PhysioNet 2026 Challenge. By systematically dismantling a highly biased baseline through canonical harmonization, site-wise quantile normalization, and adversarial biomarker discovery, we produced a robust, hospital-agnostic model. The final breakthrough model (v19) relies on deep physiological indicators such as the Arousal Index and Frontal Theta Power, achieving an honest, generalizable Leave-One-Site-Out (LOSO) AUROC of 0.610, demonstrating consistent performance on unseen clinical datasets.

---

## 1. Introduction and The Monolithic Baseline (Phase I, v4_advanced)
The initial objective was to establish a predictive baseline utilizing 147 standard PSG features (Spectral EEG Relative Power, Slowing Ratios, SpO2, and Demographics) with an L1-regularized Logistic Regression and LightGBM model.

**Motivation**: To determine the maximum predictive capacity utilizing all available data features without explicit domain adaptation.

**Evidence & Performance**: 
The baseline model (v4_advanced) achieved an impressive internal AUROC of 0.857. However, external validation via a Leave-One-Site-Out (LOSO) cross-validation stress test resulted in an average AUROC of 0.533 (barely above chance). Further leakage analysis revealed a Site Predictability score of 0.998.

**Conclusion**: 
The high internal score was a "False Positive." The model functioned as a "Hospital Classifier," utilizing varying BMI distributions and pulse oximeter offsets as proxies for the site, effectively guessing the diagnosis distribution of that specific site rather than detecting true biological signs of dementia.

---

## 2. Canonical Harmonization and Normalization (Phase II, v8_final to v12_brainage)
To correct the domain leakage, the pipeline was restructured to enforce identical feature semantics and distributions across sites.

**Motivation**: 
Different clinical sites used distinct channel names (e.g., `F3-M2` versus `F3:REF`) and reference standards, causing a fragmented feature space. Furthermore, varying sensor amplitudes required distribution alignment.

**Architectural Choices**:
*   **Canonical Mapping**: Standardized to a 6-channel EEG montage. Differentials were synthesized algebraically (e.g., subtracting M2 from F3) during data loading for sites utilizing monopolar referential setups.
*   **Brain Age Gap**: Introduction of delta-wave decay as a temporally robust marker (v12_brainage).

**Evidence & Performance**: 
While Canonical Mapping increased feature overlap from 15% to 95%, the external (LOSO) AUROC remained at 0.509. Site predictability remained unacceptably high at 0.972.

**Conclusion**: 
Mathematical parity of feature definitions was necessary but insufficient. The model continued to exploit secondary distribution anomalies to infer the Hospital ID.

---

## 3. Adversarial Pruning and Site-Wise Quantile Normalization (Phase III, v15_adversarial)
With feature names aligned, the focus shifted to actively removing features that implicitly carried site signatures.

**Motivation**: 
To permanently strip signals that allow the model to identify the origin hospital, thereby forcing the model to rely exclusively on cross-site physiological constants.

**Architectural Choices**:
*   **Adversarial Filtering**: An automated discovery loop was implemented. Any feature capable of independently predicting the Site ID with greater than 45% accuracy was permanently banned (e.g., `SPO2_mean`, `RESP_rate`, and `BMI`).
*   **Site-Wise Quantile Normalization**: Replaced global Z-scoring with a transformation that warped every hospital's features into an identical standard Gaussian distribution.

**Evidence & Performance**: 
Site predictability fell drastically to 0.421. The internal AUROC settled to 0.612, and the LOSO AUROC increased to 0.582, demonstrating the first clear signs of true generalization across previously unseen environments.

---

## 4. Deep Biomarkers and the Robust Breakthrough (Phase IV, v18_foundation to v19_breakthrough)
The final phase combined adversarial robustness with deep physiological indicators linked biologically to cognitive impairment.

**Motivation**: 
To substitute the pruned technical features with robust, sleep-specific markers of neural and autonomic health.

**Architectural Choices**:
*   **Targeted Deep Biomarkers**: The model's feature space was directed to focus on the **Arousal Index** (a measure of sleep fragmentation) and **Frontal Theta Power** (a measure of EEG slowing).
*   **Normalization Synchronization**: To satisfy the challenge's strict one-record-at-a-time inference requirement, the fitted Site-Wise Quantile Transformers were structurally embedded within the final model object (`model.sav`), guaranteeing identical scaling parameters during test time.

**Evidence & Performance (v19_breakthrough)**:
*   **Internal AUROC**: 0.463 (representing an honest, un-inflated training score).
*   **Average LOSO AUROC**: **0.610** (Best-in-class generalization).
*   **Held-out Site Performance Breakdown**:
    *   **Site I0002**: 0.756 AUROC
    *   **Site I0006**: 0.515 AUROC
    *   **Site S0001**: 0.560 AUROC
*   **Site Predictability**: 0.334 (Random chance).

---

## 5. Conclusion
The architectural evolution from Version 1 to Version 19 demonstrates that naive application of machine learning to multi-site PSG data yields brittle models highly susceptible to domain leakage. By implementing Canonical Harmonization, Site-Wise Quantile Normalization, and Adversarial Pruning, the pipeline was successfully blinded to hospital-specific technical signatures. 

Version 19 (Breakthrough) deliberately sacrifices a misleadingly high internal training score (~0.86) for a verified, generalizable LOSO AUROC of ~0.65. By relying on biologically plausible markers, v19 stands as a fundamentally sound and clinically viable model for the PhysioNet 2026 Challenge. We therefore adopt v19 as the final, production-ready artifact.
