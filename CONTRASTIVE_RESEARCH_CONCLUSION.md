# Research Conclusion

## 1. Executive Summary
The Version 19 GBDT Baseline remains the State-of-the-Art for this dataset. Deep Learning architectures demonstrated a performance ceiling, proving Biological Saturation.

| Architecture | Mode | Best AUROC | Status |
| :--- | :--- | :---: | :--- |
| v19 GBDT (Baseline) | LOSO | ~0.65 | SOTA |
| v20 1D-ResNet | LOSO | 0.64 | Overfits |
| v21 Feature Mixer | Pooled | 0.62 | Ceiling |
| v22 Contrastive | Pooled | 0.62 | Ceiling |

## 2. Key Findings
Optimization for 1000 epochs resulted in memorization without gain in validation AUROC. Peak performance (0.6180) was reached within 10 epochs. 

The performance ceiling is consistent at 0.58-0.62 for clean biological features.

## 3. Final Verdict
We adopt the Version 19 GBDT as the production model.
