# Sleep-Based Cognitive Impairment Detection
**PhysioNet Challenge 2026 Submission**

## Overview
This repository implements a robust machine learning pipeline for screening cognitive impairment using Polysomnography (PSG) recordings. It utilizes a GBDT-based approach with automated biomarker discovery and domain generalization techniques to ensure accuracy across diverse hospital sites.

## Structure
- `team_code.py`: Core implementation of training and inference logic.
- `train_model.py`: Entry point for model training (PhysioNet standard).
- `run_model.py`: Entry point for model inference (PhysioNet standard).
- `helper_code.py`: Utility functions for data I/O.
- `Dockerfile`: Environment definition for containerized execution.
- `requirements.txt`: Python dependencies.

## Usage

### Training
`python train_model.py -d <data_folder> -m <model_folder> -v`

### Inference
`python run_model.py -d <data_folder> -m <model_folder> -o <output_folder> -v`

## Authors
Team Pikachu
