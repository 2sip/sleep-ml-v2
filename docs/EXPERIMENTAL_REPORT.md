# Experimental Report: Cognitive Impairment Screening

### Final Performance Comparison:
| Configuration | CI AUROC (Internal) | LOSO AUROC (External) | Site Accuracy |
| :--- | :--- | :--- | :--- |
| **Initial (Leaky)** | 0.8601 | 0.5351 | 0.9984 |
| **Generalizable (Robust)** | **0.4629** | **0.5925** | **0.3340 (Random)** |

**Detailed Final LOSO Breakdown**:
- Held out Site I0002 (BIDMC): **0.5802**
- Held out Site I0006 (Kaiser): **0.5982**
- Held out Site S0001 (MGB): **0.5990**

**Top Validated Biomarkers (Across All Sites)**:
1. **std_caisr_prob_arous**: 0.661 AUROC
2. **Arousal_Index**: 0.657 AUROC
3. **mean_caisr_prob_no-ar**: 0.653 AUROC
4. **F3-M2_theta_rel_power**: 0.600 AUROC
5. **O1-M2_SWA_decay_ratio**: 0.589 AUROC
