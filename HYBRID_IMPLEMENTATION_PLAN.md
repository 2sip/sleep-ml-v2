# Implementation Plan: Deep Expert Fusion (Hybrid Model)

## Background & Motivation
The project has successfully achieved a hospital-agnostic Cognitive Impairment (CI) classifier using a GBDT and robust handcrafted features (Version 19). However, relying solely on spectral analysis limits the ability to capture complex, non-linear micro-events (e.g., specific arousal morphologies, spindle timing) within the raw PSG waveforms. 

This plan details the implementation of **Option 3: Expert-Informed Hybrid Model**, which fuses a deep neural network (DNN) analyzing raw signals with the established v19 handcrafted features, while using adversarial techniques to prevent domain leakage.

## Scope & Impact
*   **New Dependencies**: Explicitly requires \`torch\` and \`torchvision\`.
*   **New Code**: Creates new PyTorch-specific data loaders and training scripts in \`src/\`.
*   **Existing Code**: Updates \`team_code.py\` and \`run_model.py\` to support PyTorch model inference.
*   **Workflow Constraints**: 
    *   Tests MUST be written for each phase.
    *   Each phase MUST be committed and a Pull Request (PR) MUST be created against the remote branch upon completion.
    *   Local documentation of the options and this plan will be created prior to code changes.

## Proposed Solution: Deep Expert Fusion Architecture
1.  **Signal Expert**: A 1D-ResNet processing sub-sampled 30-second raw EEG/Resp epochs to extract high-level representations.
2.  **Feature Expert**: A lightweight Multi-Layer Perceptron (MLP) processing the 40+ robust engineered features from v19.
3.  **Domain-Adversarial Head (DANN)**: A Gradient Reversal Layer (GRL) attached to the Signal Expert to penalize site predictability.
4.  **Fusion Layer**: Concatenates representations from both experts and feeds them into a final decision classifier.

## Implementation Steps

### Phase 0: Documentation
*   **Task**: Record the brainstormed DNN design options in a local markdown file (\`DNN_DESIGN_OPTIONS.md\`). Record this Implementation Plan in another local markdown file (\`HYBRID_IMPLEMENTATION_PLAN.md\`). Add these to \`.gitignore\` to prevent checking them into the remote repository.
*   **Deliverable**: Local documentation files created.

### Phase 1: PyTorch Data Infrastructure
*   **Task**: Implement a \`torch.utils.data.Dataset\` in \`src/deep_dataset.py\` that lazy-loads EDF files. It will apply canonical mapping and extract random 30-second epochs alongside the pre-calculated v19 feature vector and Site ID.
*   **Tests**: Write unit tests in \`tests/test_deep_dataset.py\` to verify data loading, shape consistency, and correct canonical mapping.
*   **Deliverable**: Commit and create a PR for Phase 1.

### Phase 2: Neural Network Construction
*   **Task**: Implement \`GradientReversalLayer\`, \`SignalExpert\` (1D-ResNet), \`FeatureExpert\` (MLP), and \`HybridFusionClassifier\` in \`src/deep_models.py\`.
*   **Tests**: Write unit tests in \`tests/test_deep_models.py\` to verify forward passes, loss computations, and GRL gradient reversal behavior.
*   **Deliverable**: Commit and create a PR for Phase 2.

### Phase 3: Adversarial Training Loop
*   **Task**: Implement the PyTorch training loop in \`src/train_hybrid.py\` with combined loss (\`L_ci - lambda * L_site\`).
*   **Tests**: Write integration tests in \`tests/test_train_hybrid.py\` to verify loss reduction on a dummy dataset and correct metric logging.
*   **Deliverable**: Commit and create a PR for Phase 3.

### Phase 4: Inference Integration
*   **Task**: Update \`team_code.py\`, \`run_model.py\`, and \`train_model.py\` to save and load PyTorch weights alongside the GBDT model, and route raw epochs through the PyTorch model at inference.
*   **Tests**: Write end-to-end tests to verify that \`run_model.py\` executes successfully using the hybrid architecture.
*   **Deliverable**: Commit and create a PR for Phase 4.

## Verification & Testing
*   **Adversarial Success**: Monitor the Site Predictability loss during training. The Domain Head accuracy must drop to ~33% (random chance across 3 sites).
*   **LOSO Evaluation**: Run a full Leave-One-Site-Out cross-validation. Success is defined as an AUROC > 0.65 on held-out sites.

## Migration & Rollback
*   If the DNN fails to converge or exhibits severe domain leakage, \`team_code.py\` will fall back to routing predictions through the v19 GBDT alone.
