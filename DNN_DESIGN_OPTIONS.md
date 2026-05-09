# Brainstormed DNN Design Options for Sleep-Based CI Detection

This document records the deep neural network (DNN) architectural options considered to move beyond the GBDT baseline.

## Option 1: Domain-Adversarial Neural Networks (DANN)
**Goal**: Explicitly "blind" the DNN to the hospital site during representation learning.
*   **Architecture**: 
    *   **Feature Extractor**: 1D-CNN or ResNet.
    *   **CI Predictor**: Label Head for Cognitive Impairment.
    *   **Site Classifier**: Domain Head for Hospital ID.
*   **Mechanism**: Uses Gradient Reversal Layer (GRL) to force the extractor to learn site-invariant features.
*   **Pros**: Inherently hospital-agnostic; minimizes "technical snitching."
*   **Cons**: Training can be unstable; requires careful tuning of \lambda.

## Option 2: Hierarchical Attention Transformer (HAT)
**Goal**: Model the relationship between "Micro-Events" (arousals) and "Macro-Structure" (sleep cycles).
*   **Architecture**:
    *   **Level 1 (Epoch Encoder)**: 1D-CNN + Attention for 30s windows.
    *   **Level 2 (Sequence Encoder)**: Transformer over ~1,000 epoch embeddings.
*   **Mechanism**: Captures non-linear temporal patterns in sleep-stage transitions and homeostatic decay.
*   **Pros**: Highly expressive; captures long-range dependencies; interpretable via attention maps.
*   **Cons**: High risk of overfitting on small datasets (\$N=622\$).

## Option 3: Expert-Informed Hybrid Model (Deep Expert Fusion)
**Goal**: Use verified v19 markers as an "Anchor" for a Deep Learning backbone.
*   **Architecture**:
    *   **Stream A (Signal Expert)**: Deep ResNet processing raw waveforms.
    *   **Stream B (Handcrafted Expert)**: MLP processing 40+ robust engineered features.
    *   **Fusion Layer**: Concatenates vectors for final classification.
*   **Mechanism**: Combines high-reliability clinical priors with non-linear discovery potential.
*   **Pros**: Highest performance potential; safe fallback; incorporates DANN for site-blindness.
*   **Cons**: Architectural complexity; risk of stream dominance.

---
**Selection**: **Option 3** was chosen for implementation due to its balance of reliability and discovery potential.

## Option 4: Deep Feature Mixer
**Goal**: Discover synergistic, non-linear interactions between high-confidence handcrafted biomarkers.
*   **Architecture**: 
    *   **Input**: Full 147+ spectral EEG + CAISR metric vector.
    *   **Mixer Blocks**: Residual MLP blocks (Linear -> GroupNorm -> GELU -> Dropout).
    *   **DANN Head**: Retains adversarial site-blindness.
*   **Mechanism**: Operates at the "Semantic Level" rather than the "Waveform Level," reducing noise and overfitting.
*   **Pros**: Blazing fast training; robust to sensor-specific waveform artifacts; focuses on clinically validated signals.
*   **Cons**: May miss subtle micro-events only present in raw signals.
