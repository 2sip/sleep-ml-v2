# HOWTO: Build and Run

## Prerequisites
- Python 3.10+
- [uv](https://github.com/astral-sh/uv) installed

## Setup
1. Create and activate a virtual environment: `uv venv && source .venv/bin/activate`
2. Install dependencies: `uv pip install -r requirements.txt`

## Running the Pipeline

### 1. Data Preprocessing
Converts raw EDF files to filtered, resampled `.npz` files in the cache.
`uv run src/preprocess.py --data_dir ./data --cache_dir ./cache`

### 2. Feature Extraction
Extracts domain-specific features from the cached `.npz` files into a single CSV.
`uv run src/extract_features.py --cache_dir ./cache --data_dir ./data --output features.csv`

### 3. Training
Trains the model using the extracted features.
`uv run src/train.py --feature_file features.csv`
