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

---

## 5. Research Validation & LOSO

Beyond official training, this repository provides a dedicated **Leave-One-Site-Out (LOSO)** evaluation framework. 

### Why provide LOSO?
In clinical machine learning, models often overfit to the technical artifacts of a specific hospital (e.g., sensor brands, montage types). **LOSO is the "Ultimate Stress Test"** for generalizability. It proves that the model learns actual biological markers that work on hospitals it has never seen before—mimicking how the competition judges will evaluate your model on hidden data.

### Step 1: Generate the Feature Table
Before running LOSO, you must process the raw EDF files into a master feature table.
\`\`\`bash
docker run \\
    -v <absolute_path_to_local_folder>/sleep-data:/physionet/data \\
    2sip/sleep-ml-v2:latest \\
    python src/extract_features.py --data_dir /physionet/data --output /physionet/data/all_patients_features.csv
\`\`\`

### Step 2: Run LOSO Evaluation
Execute the cross-site validation loop using the generated feature table.
\`\`\`bash
docker run \\
    -v <absolute_path_to_local_folder>/sleep-data:/physionet/data \\
    2sip/sleep-ml-v2:latest \\
    python src/train.py --feature_file /physionet/data/all_patients_features.csv
\`\`\`

---

## 6. Troubleshooting & Key Notes

### Common Errors
*   **FileNotFoundError: [Errno 2] No such file or directory: '/physionet/model/model.sav'**:
    *   This happens if you attempt inference before training. You must run \`train_model.py\` first.
*   **Mismatched Output Paths**:
    *   Ensure the path after the colon in your volume mount (e.g., \`...:/physionet/output\`) is **exactly identical** to the path provided to the \`-o\` flag.

### Configuration
- **Sampling Rate**: All physiological signals are resampled to **100Hz**.
- **Normalization**: The system utilizes **QuantileTransformers** saved within the model binary.
- **Input Dimensions**: Input EDFs are automatically padded or trimmed to exactly **8 hours**.
- **Important**: Always use **absolute paths** when using the \`-v\` flag in Docker.
