# HOWTO: Build, Run, and Evaluate

This document provides step-by-step instructions for reproducing the results of the breakthrough Sleep-CI model (v19) and running inference on new clinical data.

## 1. Environment Setup
The project utilizes \`uv\` for lightning-fast, reproducible dependency management.

1. **Install uv**: \`curl -LsSf https://astral.sh/uv/install.sh | sh\`
2. **Initialize Environment**: \`uv venv && source .venv/bin/activate\`
3. **Install Dependencies**: \`uv pip install -r requirements.txt\`

---

## 2. Obtaining Data
Training data can be obtained from Kaggle: [PhysioNet Challenge 2026 Data](https://www.kaggle.com/datasets/physionet/physionetchallenge2026data/data)

---

## 3. The Research Pipeline (Standard Step-by-Step)

To perform research validation (like LOSO), you must follow three distinct phases. If using Docker, ensure you mount a persistent **cache** directory so data is not lost between steps.

### Phase 1: Preprocessing (Raw EDF -> Standardized NPZ)
Standardizes signals to 100Hz, applies clinical filters, and pads to 8 hours.
\`\`\`bash
docker run \
    -v <absolute_path_to_data>:/physionet/data \
    -v <absolute_path_to_cache>:/physionet/cache \
    2sip/sleep-ml-v2:latest \
    python3 src/preprocess.py --data_dir /physionet/data --cache_dir /physionet/cache
\`\`\`

### Phase 2: Feature Extraction (NPZ -> Features CSV)
Calculates all biological biomarkers and consolidates them into a master table.
\`\`\`bash
docker run \
    -v <absolute_path_to_data>:/physionet/data \
    -v <absolute_path_to_cache>:/physionet/cache \
    2sip/sleep-ml-v2:latest \
    python3 src/extract_features.py --data_dir /physionet/data --cache_dir /physionet/cache --output /physionet/data/all_patients_features.csv
\`\`\`

### Phase 3: LOSO Validation (CSV -> Metrics)
Runs the Leave-One-Site-Out loop to verify hospital-agnostic performance.
\`\`\`bash
docker run \
    -v <absolute_path_to_data>:/physionet/data \
    2sip/sleep-ml-v2:latest \
    python3 src/train.py --feature_file /physionet/data/all_patients_features.csv
\`\`\`

---

## 4. Official Challenge Execution (Production)

The official scripts combine the above logic into unified commands as required by the judges.

### Model Training
\`\`\`bash
docker run \
    -v <absolute_path_to_data>:/physionet/data \
    -v <absolute_path_to_model>:/physionet/model \
    2sip/sleep-ml-v2:latest \
    python train_model.py -d /physionet/data -m /physionet/model -v
\`\`\`

### Model Inference
\`\`\`bash
docker run \
    -v <absolute_path_to_data>:/physionet/data \
    -v <absolute_path_to_model>:/physionet/model \
    -v <absolute_path_to_output>:/physionet/output \
    2sip/sleep-ml-v2:latest \
    python run_model.py -d /physionet/data -m /physionet/model -o /physionet/output -v
\`\`\`

---

## 5. Directory Mounting Tips
- **Root Mounting**: Ideally, map the parent directory that contains the \`training_set\` folder. The code will automatically resolve the subdirectories.
- **Cache Persistence**: In research mode, always map a local folder to \`/physionet/cache\` to reuse preprocessed signals.
- **Absolute Paths**: Docker requires absolute paths for the \`-v\` flag (e.g., \`/home/user/data\` instead of \`./data\`).

---

## 6. Key Configuration Notes
- **Sampling Rate**: Resampled to 100Hz for all signals.
- **Input Dimensions**: Records are standardized to exactly 8 hours.
- **Site-Blindness**: Model uses Site-Wise Quantile Normalization and Adversarial Pruning.
