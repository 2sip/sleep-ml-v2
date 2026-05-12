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

---

## 3. Official Challenge Execution

### Model Training
**Command**: \`uv run python3 train_model.py -d <data_folder> -m <model_folder> -v\`
**Note**: The \`<data_folder>\` is the directory containing \`demographics.csv\`.

### Model Inference
**Command**: \`uv run python3 run_model.py -d <data_folder> -m <model_folder> -o <output_folder> -v\`

---

## 4. Docker Build and Execution

The model runs inside a Docker container. You must **map** your local directories to specific paths **inside** the container using the \`-v\` flag.

### A. Volume Mapping Logic
| Resource | Your Local Path (Example) | Container Internal Path |
| :--- | :--- | :--- |
| **Input Data** | \`<absolute_path_to_local_folder>/sleep-data\` | \`/physionet/data\` |
| **Model Weights**| \`<absolute_path_to_local_folder>/sleep-models\` | \`/physionet/model\` |
| **Predictions** | \`<absolute_path_to_local_folder>/sleep-outputs\`| \`/physionet/output\` |

**Note on Data Path**: \`/physionet/data\` should point to the directory containing the \`training_set\` and \`supplementary_set\` folders, or directly to one of those folders. The code automatically resolves the path to find \`demographics.csv\`.

### B. Build the Image
\`\`\`bash
docker build -t 2sip/sleep-ml-v2:latest .
\`\`\`

### C. Run Training in Docker
The following command maps your local directories and starts training. This will generate the \`model.sav\` file in your local \`sleep-models\` folder.
\`\`\`bash
docker run \\
    -v <absolute_path_to_local_folder>/sleep-data:/physionet/data \\
    -v <absolute_path_to_local_folder>/sleep-models:/physionet/model \\
    2sip/sleep-ml-v2:latest \\
    python train_model.py -d /physionet/data -m /physionet/model -v
\`\`\`

### D. Run Inference in Docker
\`\`\`bash
docker run \\
    -v <absolute_path_to_local_folder>/sleep-data:/physionet/data \\
    -v <absolute_path_to_local_folder>/sleep-models:/physionet/model \\
    -v <absolute_path_to_local_folder>/sleep-outputs:/physionet/output \\
    2sip/sleep-ml-v2:latest \\
    python run_model.py -d /physionet/data -m /physionet/model -o /physionet/output -v
\`\`\`

### E. Run LOSO Evaluation in Docker
To perform the **Leave-One-Site-Out (LOSO)** validation inside the container to verify generalizability across hospitals:
\`\`\`bash
docker run \\
    -v <absolute_path_to_local_folder>/sleep-data:/physionet/data \\
    2sip/sleep-ml-v2:latest \\
    python src/train.py --feature_file /physionet/data/training_set/all_patients_features.csv
\`\`\`
**Note**: This requires \`all_patients_features.csv\` to exist in your mounted data folder.

### F. Manual Debugging
To enter the container and inspect the environment:
\`\`\`bash
docker run -it 2sip/sleep-ml-v2:latest /bin/bash
\`\`\`

---

## 5. Troubleshooting & Key Notes

### Common Errors
*   **FileNotFoundError: [Errno 2] No such file or directory: '/physionet/model/model.sav'**:
    *   This is now handled by auto-resolution logic. Ensure that your mounted \`/physionet/data\` folder contains \`demographics.csv\` OR has a subfolder (like \`training_set/\`) that contains it.
*   **Mismatched Output Paths**:
    *   Ensure the path after the colon in your volume mount (e.g., \`...:/physionet/output\`) is **exactly identical** to the path provided to the \`-o\` flag.

### Configuration
- **Sampling Rate**: All physiological signals are resampled to **100Hz**.
- **Normalization**: The system utilizes **QuantileTransformers** saved within the model binary.
- **Input Dimensions**: Input EDFs are automatically padded or trimmed to exactly **8 hours**.
- **Important**: Always use **absolute paths** when using the \`-v\` flag in Docker.
