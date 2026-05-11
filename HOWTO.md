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

## 2. Obtaining Data
The training data for the PhysioNet Challenge 2026 can be obtained from Kaggle:
**Link**: [PhysioNet Challenge 2026 Data](https://www.kaggle.com/datasets/physionet/physionetchallenge2026data/data)

### Data Directory Structure
The scripts expect the data folder (e.g., \`/physionet/data\`) to point to the directory **immediately above** the \`training_set\` and \`supplementary_set\` directories.

Example:
\`\`\`
/Users/2sip/sleep-data/
├── training_set/
│   ├── demographics.csv
│   └── physiological_data/
└── supplementary_set/
    ├── demographics.csv
    └── physiological_data/
\`\`\`

---

## 3. Official Challenge Execution

### Model Training
\`uv run python3 train_model.py -d <data_folder> -m <model_folder> -v\`

### Model Inference
**Note**: This requires \`model.sav\` to exist in the \`<model_folder>\`.
\`uv run python3 run_model.py -d <data_folder> -m <model_folder> -o <output_folder> -v\`

---

## 4. Docker Build and Execution

The model runs inside a Docker container. You must **map** your local directories to specific paths **inside** the container using the \`-v\` (volume) flag.

### A. Volume Mapping Logic
| Resource | Your Local Path (Example) | Container Internal Path |
| :--- | :--- | :--- |
| **Input Data** | \`/home/pikachu/sleep-data\` | \`/physionet/data\` |
| **Model Weights**| \`/home/pikachu/sleep-models\` | \`/physionet/model\` |
| **Predictions** | \`/home/pikachu/sleep-outputs\`| \`/physionet/output\` |

### B. Build the Image
\`\`\`bash
docker build -t 2sip/sleep-ml-v2:latest .
\`\`\`

### C. Run Training in Docker
The following command maps your local directories and starts training. This will generate the \`model.sav\` file in your local \`/home/pikachu/sleep-models\` folder.
\`\`\`bash
docker run \
    -v /home/pikachu/sleep-data:/physionet/data \
    -v /home/pikachu/sleep-models:/physionet/model \
    2sip/sleep-ml-v2:latest \
    python train_model.py -d /physionet/data -m /physionet/model -v
\`\`\`

### D. Run Inference in Docker
**CRITICAL**: You must have a trained \`model.sav\` file in your local model folder before running this. Ensure your volume mount (\`: /physionet/output\`) matches your script argument (\`-o /physionet/output\`).

\`\`\`bash
docker run \
    -v /home/pikachu/sleep-data:/physionet/data \
    -v /home/pikachu/sleep-models:/physionet/model \
    -v /home/pikachu/sleep-outputs:/physionet/output \
    2sip/sleep-ml-v2:latest \
    python run_model.py -d /physionet/data -m /physionet/model -o /physionet/output -v
\`\`\`

---

## 5. Troubleshooting & Key Notes

### Common Errors
*   **FileNotFoundError: [Errno 2] No such file or directory: '/physionet/model/model.sav'**:
    *   This happens if you attempt inference before training. You must run \`train_model.py\` first, OR manually place a valid \`model.sav\` file in your local mounted directory.
*   **Mismatched Output Paths**:
    *   Ensure the path after the colon in your volume mount (e.g., \`...:/physionet/output\`) is **exactly identical** to the path provided to the \`-o\` flag.

### Configuration
- **Sampling Rate**: All physiological signals are resampled to **100Hz**.
- **Normalization**: The system utilizes **QuantileTransformers** saved within the model binary.
- **Input Dimensions**: Input EDFs are automatically padded or trimmed to exactly **8 hours**.
