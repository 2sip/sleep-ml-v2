# Experimental Log: Deep Feature Mixer (Option 4)

This log records the performance metrics and observations during the development of the Deep Feature Mixer (DFM) in the \`feat/deep-feature-mixer\` branch.

## Milestone 1: Initial DFM Implementation (v21)
**Date**: May 7, 2026
**Architecture**: 3-block Residual MLP Mixer with DANN Site-Blinding (\alpha=1.0).
**Input**: 147+ Handcrafted Biomarkers (Spectral EEG + CAISR Metrics).

### LOSO Cross-Validation Results (100 Epochs)
| Fold / Held-out Site | AUROC | Observation |
| :--- | :---: | :--- |
| **Site I0002** (BIDMC) | 0.9660 | Potential Leakage |
| **Site I0006** (Kaiser) | 0.9740 | Potential Leakage |
| **Site S0001** (MGB) | 1.0000 | Extreme Leakage/Small N |
| **Average LOSO AUROC** | **0.9800** | **Inflated Baseline** |

### Feature Importance Audit (Permutation-based)
1. **Arousal_Index**: 0.088 (Top Predictor)
2. **F3-M2_theta_rel_power**: 0.081
3. **O1-M2_sigma_rel_power**: 0.053
4. **O2-M1_sigma_rel_power**: 0.031
5. **C3-M2_slowing**: 0.030

### Site Blindness Diagnostic
* **Internal CI AUROC**: 0.7583
* **Domain Head Site Accuracy**: **77.81%** (Target: 33.3%)
* **Conclusion**: Model failed to achieve site-blindness. The high AUROC is partially driven by hospital-specific feature distributions (Domain Shift exploitation).

---
## Milestone 2: Transition to Extreme Blinding
**Objective**: Force Domain Head accuracy toward random chance (33%) to recover an honest AUROC.
**Planned Techniques**:
1. High-Lambda DANN (\alpha \uparrow).
2. Adversarial Feature Pruning (dropping features with solo site-predictability > 0.50).
3. Site-Wise Robust Quantile Mapping.
