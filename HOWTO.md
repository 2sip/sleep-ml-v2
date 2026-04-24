# HOWTO: Build and Run

## Prerequisites
- Python 3.10+
- [uv](https://github.com/astral-sh/uv) installed

## Setup
1. Create and activate a virtual environment: `uv venv && source .venv/bin/activate`
2. Install dependencies: `uv pip install -r requirements.txt`

## Running Data Processing
`python src/preprocess.py --data_dir ./data`

## Running Training
`python src/train.py --cache_dir ./cache`
