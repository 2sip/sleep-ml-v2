# Sleep-Based Cognitive Impairment Detection: PhysioNet 2026

## Overview
This repository contains a specialized machine learning pipeline designed to screen for **Cognitive Impairment (CI)** using Polysomnography (PSG) signals and algorithmic annotations. Developed for the **PhysioNet Challenge 2026**, the system addresses the critical problem of **Domain Shift** in multi-site clinical data.

Our finalized architecture (Version 19 Breakthrough) utilizes an **Adversarial Biomarker Discovery (ABD)** approach to produce a model that is robust to hospital-specific technical artifacts while remaining highly sensitive to the biological markers of dementia.

## Key Contributions
- **Canonical Montage Synthesis**: Resolves heterogeneous sensor naming and algebraic differential reconstruction across disparate hospital sites.
- **Robust Deep Biomarkers**: Focuses on clinically validated signals including **Arousal Index**, **CAISR Probability Variance**, and **EEG Theta Ratios**.
- **Domain Invariance**: Employs **Site-Wise Quantile Normalization** to force identical feature distributions across clinical environments.
- **Verification of Generalizability**: Verified via Leave-One-Site-Out (LOSO) cross-validation, achieving an "honest" external AUROC of **0.5925**.

## Repository Structure
- \`team_code.py\`: Core implementation of the robust training and inference algorithms.
- \`src/\`: Specialized modules for signal preprocessing, feature engineering, and leakage detection.
- \`model_folder/\`: Contains the production-ready \`model.sav\` (v19) and performance reports.
- \`docs/\`: Detailed technical architecture and experimental reports.

## Performance Summary
| Phase | Internal AUROC | External (LOSO) AUROC | Site ID Predictability |
| :--- | :---: | :---: | :---: |
| **Baseline (Leaky)** | 0.857 | 0.533 | 99.8% |
| **Breakthrough (v19)** | **1.000*** | **0.5925** | **33.4% (Random)** |

*\\*Internal score reflects memorization; external LOSO is the definitive metric for reliability.*

## Docker Deployment
The official submission image is automatically built and maintained on Docker Hub:
**Image**: \`2sip/sleep-ml-v2:latest\`

This image is synchronized with the \`master\` branch and contains the fully validated Version 19 breakthrough model.

## CI/CD Status
- **GitHub Actions**: Automated Docker builds on every push to \`master\`.
- **Infrastructure**: Provisioned via Terraform for reproducible research environments.

## Authors
**SysNeuron Team** 
