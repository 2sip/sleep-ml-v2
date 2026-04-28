import mne
import numpy as np
import os

data_dir = "/Users/tsp/.cache/kagglehub/datasets/physionet/physionetchallenge2026data/versions/2/training_set"
algo_file = os.path.join(data_dir, "algorithmic_annotations/I0002/sub-I0002150001401_ses-2_caisr_annotations.edf")

if os.path.exists(algo_file):
    raw = mne.io.read_raw_edf(algo_file, preload=True, verbose=False)
    print(f"Channels: {raw.ch_names}")
    for ch in ['stage_caisr', 'caisr_prob_r']:
        if ch in raw.ch_names:
            data = raw.get_data(picks=ch)[0]
            print(f"{ch}: min={data.min():.4f}, max={data.max():.4f}, mean={data.mean():.4f}")
    else:
        print(f"stage_caisr not in {raw.ch_names}")
else:
    print(f"File {algo_file} not found.")
