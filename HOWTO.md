# HOWTO: Build, Run, and Evaluate

This document provides step-by-step instructions for reproducing the results of the breakthrough Sleep-CI model (v19) and running inference on new clinical data.

## 1. Environment Setup
The project utilizes \`uv\` for lightning-fast, reproducible dependency management.

1. **Install uv** (if not already present):
   \`curl -LsSf https://astral.sh/uv/install.sh | sh\`

2. **Initialize Environment**:
   \`uv venv && source .venv/bin/activate\`

3. **Install Dependencies**:
   \`uv pip install -r requirements.txt\`

---

## 2. Running the Research Pipeline
If you wish to reproduce the biomarker discovery and training phase locally:

### Step A: Data Preprocessing
Converts raw clinical EDF files into standardized, filtered, and resampled signals.
\`uv run python3 src/preprocess.py --data_dir ./data --cache_dir ./cache\`

### Step B: Robust Feature Extraction
Calculates spectral markers, deep biomarkers, and CAISR metrics.
\`uv run python3 src/extract_features.py --cache_dir ./cache --data_dir ./data --output features.csv\`

### Step C: Site-Blind Training
Executes the training loop with Adversarial Pruning and Site-Wise Quantile Normalization.
\`uv run python3 src/train.py --feature_file features.csv\`

---

## 3. Official Challenge Execution
To run the model using the official PhysioNet Challenge framework (matching the final submission):

### Model Training
\`uv run python3 train_model.py -d <data_folder> -m <model_folder> -v\`

### Model Inference
\`uv run python3 run_model.py -d <data_folder> -m <model_folder> -o <output_folder> -v\`

### Model Evaluation
To compute the final metrics (AUROC, AUPRC) using the Challenge's evaluation tool:
\`uv run python3 evaluate_model.py -d <data_folder> -o <output_folder>\`

---

## 4. Docker Build and Execution
To verify the production environment exactly as it will run on the PhysioNet servers, use the following commands.

### A. Build the Image
\`\`\`bash
docker build -t 2sip/sleep-ml-v2:latest .
\`\`\`

### B. Run Training in Docker
To train the model inside the container, you must mount your local data and model directories using the \`-v\` flag.
\`\`\`bash
docker run \\
    -v /absolute/path/to/local/data:/physionet/data \\
    -v /absolute/path/to/local/model:/physionet/model \\
    2sip/sleep-ml-v2:latest \\
    python train_model.py -d /physionet/data -m /physionet/model -v
\`\`\`

### C. Run Inference in Docker
To generate predictions, map an additional output directory.
\`\`\`bash
docker run \\
    -v /absolute/path/to/local/data:/physionet/data \\
    -v /absolute/path/to/local/model:/physionet/model \\
    -v /absolute/path/to/local/output:/physionet/output \\
    2sip/sleep-ml-v2:latest \\
    python run_model.py -d /physionet/data -m /physionet/model -o /physionet/output -v
\`\`\`

### D. Verification (Interactive Shell)
To inspect the environment manually:
\`\`\`bash
docker run -it 2sip/sleep-ml-v2:latest /bin/bash
\`\`\`

---

## 5. Key Configuration Notes
- **Sampling Rate**: All physiological signals are resampled to **100Hz** for consistency.
- **Normalization**: The system utilizes **QuantileTransformers** saved within the model binary. If a new \`SiteID\` is encountered during inference, a global fallback transformer is applied.
- **Input Dimensions**: Input EDFs are automatically padded or trimmed to exactly **8 hours**.
- **Container Pathing**: Inside the container, always use \`/physionet/...\` paths for mounted volumes.
