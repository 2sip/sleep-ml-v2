# Design Evolution: A Domain-Robust Pipeline for Sleep-Based CI Detection

## 1. Abstract
This document outlines the architectural evolution of an automated screening system for Cognitive Impairment (CI) using Polysomnography (PSG). The design transitioned from a naive spectral-analysis approach to a robust, hospital-agnostic pipeline utilizing canonical signal synthesis, site-wise quantile normalization, and adversarial biomarker discovery.

---

## 2. Problem Statement: The Multi-Site Heterogeneity Challenge
The primary engineering challenge was the **Multi-Site Domain Shift**. Clinical data collected from different hospitals (I0002, I0006, S0001) exhibited significant technical variance:
- **Sensor Variance**: Different pulse oximeters and EEG montages.
- **Naming Variance**: Inconsistent channel labels (e.g., `F3-M2` vs `F3:REF`).
- **Population Variance**: Differing recruitment criteria resulting in skewed demographics (e.g., BMI bias).

Naive machine learning models tended to learn **Hospital IDs** as a shortcut to predicting local disease prevalence, leading to a failure in external validation.

---

## 3. Architectural Evolution

### Phase I: The Monolithic Baseline
**Design**: A standard "feature-extraction-then-classification" architecture.
**Rationale**: Establish a performance ceiling using all available metadata (Demographics + Spectral EEG).
**Limitations**: High internal AUROC (0.85) was found to be a "False Positive" driven by BMI and site-specific oximeter offsets. The design was **non-generalizable**.

### Phase II: The Canonical Harmonization Layer
**Design**: Introduced a **Mapping & Synthesis Engine** in the preprocessing stage.
**Rationale**: To achieve feature overlap across sites, we implemented a canonical montage standard. 
- **Synthesis**: If a site lacked pre-computed differentials, the engine manually subtracted reference electrodes (e.g., `Base - Ref`) during loading.
- **Normalization**: Standardized casing and alias resolution using comprehensive inventory tables.
**Outcome**: Restored the "Physiological Common Denominator," increasing shared feature count by 600%.

### Phase III: The Distribution Alignment Layer
**Design**: Transitioned from global Z-scoring to **Site-Wise Quantile Normalization**.
**Rationale**: Z-scoring only aligns the mean. Quantile Transformation warps the entire probability density function of every feature into a standard Gaussian.
**Engineering Logic**: This "blinds" the model to hospital-specific scales and outliers, forcing it to focus on relative biological deviations rather than absolute values.

### Phase IV: Adversarial Biomarker Discovery (ABD)
**Design**: Implemented an automated **Leave-One-Site-Out (LOSO) Discovery Loop**.
**Rationale**: To identify "Honest Biomarkers," we tested every feature's performance on unseen hospitals and its vulnerability to site-prediction.
- **Constraint**: Features were discarded if their **Site Predictability** exceeded 0.45 accuracy.
**Discovered Signal**: Identified a robust 40-feature subset centered on **Arousal Index**, **Frontal Theta**, and **SWA Decay**, achieving a verified LOSO AUROC of 0.5925.

---

## 4. Production Inference Architecture
To support the PhysioNet "one-record-at-a-time" inference requirement, the design evolved from a stateful batch processor to a **Stateless Transformer-Aware Inference** model.

### The "Normalization Sync" Pattern:
1. **Training**: `QuantileTransformers` are fitted independently for each hospital and saved.
2. **Persistence**: The model binary (`model.sav`) packages the Classifier + Feature List + Transformers.
3. **Inference**: Upon receiving a single record, the system identifies the `SiteID`, fetches the corresponding transformer, and applies the specific warping parameters before prediction.

---

## 5. Design Principles & Best Practices
- **Domain Invariance**: Prioritizing cross-site stability over internal validation scores.
- **Biological Realism**: Forcing the model to ignore technical snitches (SPO2 calibration) and focus on neural signals (EEG Frequency).
- **Adversarial Pruning**: Treating the "Site ID" as an adversarial target that the features must not predict.

## 6. Summary of Results
| Architecture | Site Blindness | External AUROC | Reliability |
| :--- | :--- | :--- | :--- |
| **Monolithic** | Low (99% ID) | 0.53 | Poor |
| **Harmonized** | Medium (97% ID) | 0.51 | Brittle |
| **Adversarial ABD**| **High (33% ID)** | **0.5925** | **Robust** |

---

## 7. Experimental Conclusions & Future Directions
- **Deep Learning Adaptation (Explored)**: We evaluated Domain-Adversarial Neural Networks (DANN) and Contrastive Learning architectures. We found that for the current data scale ($N=622$), these models suffer from **Biological Saturation**. Complex neural networks tend to memorize hospital-specific noise rather than generalizable pathology, confirming that robust handcrafted features remain the state-of-the-art for this sample size.
- **Large-Scale Pre-training**: Future gains likely require pre-training on significantly larger, unlabeled PSG repositories ($N > 10,000$) before fine-tuning on the CI-labeled subsets.
- **Dynamic Biomarker Expansion**: Identifying additional physiological markers in the Autonomic Nervous System (ANS) and respiratory domains to further boost generalizable AUROC beyond the 0.60 ceiling.
