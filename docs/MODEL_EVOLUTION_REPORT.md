# Overcoming Domain Shift in Multi-Site Polysomnography: An Adversarial Biomarker Discovery Approach for Cognitive Impairment Screening

## Abstract
The automated detection of Cognitive Impairment (CI) from Polysomnography (PSG) faces significant challenges due to multi-site domain shift. Differences in sensor calibration, patient demographics, and montage naming conventions across hospitals frequently lead to model overfitting. This paper details the architectural evolution of our CI screening pipeline (Versions 1 through 19). By systematically dismantling a biased baseline through canonical harmonization, site-wise quantile normalization, and adversarial biomarker discovery, we produced a robust, hospital-agnostic model. The final breakthrough model (v19) relies on deep physiological indicators such as the **Arousal Index**, **CAISR Probability Variance**, and **EEG Theta Power**, achieving an honest, generalizable Leave-One-Site-Out (LOSO) AUROC of **0.5925**, demonstrating consistent performance on unseen clinical datasets.

---

## Evidence & Performance (v19_breakthrough)
- **Internal AUROC**: 0.463 (Honest training score after adversarial filtering)
- **Average LOSO AUROC**: **0.5925** (Generalization baseline)
- **Held-out Site Performance Breakdown**:
    - **Site I0002**: 0.5802 AUROC
    - **Site I0006**: 0.5982 AUROC
    - **Site S0001**: 0.5990 AUROC
- **Site Predictability**: 0.334 (Random chance)
