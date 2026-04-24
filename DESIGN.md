# Design Document

## Architecture
1. **Data Ingestion**: Reads EDF files and `demographics.csv`.
2. **Preprocessing**: 
   - Channel normalization.
   - Filtering (Notch, Butterworth).
   - Downsampling and padding.
   - Caching to `.npz`.
3. **Feature Engineering**: Extracts domain-specific features from physiological signals and annotations.
4. **Model**:
   - Baseline: Logistic Regression with L1.
   - Main: LightGBM.
5. **Evaluation**: Group-wise cross-validation by patient.

## Data Structure
- `./data/training_set/`
- `./data/supplementary_set/`
- `cache/`
