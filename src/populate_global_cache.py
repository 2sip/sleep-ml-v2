import os, numpy as np, pandas as pd, mne, sys
from tqdm import tqdm
from .deep_dataset import SleepDeepDataset
from team_code import get_robust_bus, PHYSIOLOGICAL_DATA_SUBFOLDER, DEMOGRAPHICS_FILE

def populate():
    data_folder = "/Users/tsp/.cache/kagglehub/datasets/physionet/physionetchallenge2026data/versions/2/training_set"
    cache_dir = "/Users/tsp/sleep-ml-v2/global_signal_cache"
    os.makedirs(cache_dir, exist_ok=True)
    df = pd.read_csv(os.path.join(data_folder, DEMOGRAPHICS_FILE))
    print(f"Populating global cache for {len(df)} patients...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        p_id, s_id, ses_id = row['BidsFolder'], row['SiteID'], row['SessionID']
        out_path = os.path.join(cache_dir, f"{p_id}.npy")
        if os.path.exists(out_path): continue
        try:
            edf_path = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER, s_id, f"{p_id}_ses-{ses_id}.edf")
            if not os.path.exists(edf_path): edf_path = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER, s_id, f"{p_id}.edf")
            raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
            raw.resample(100)
            bus_data = get_robust_bus(raw)
            segments = []
            for _ in range(20):
                if bus_data.shape[1] > 3000:
                    start = np.random.randint(0, bus_data.shape[1] - 3000)
                    segments.append(bus_data[:, start:start+3000])
                else:
                    segments.append(np.pad(bus_data, ((0, 0), (0, 3000 - bus_data.shape[1])), mode='constant'))
            np.save(out_path, np.array(segments).astype(np.float32))
        except Exception as e:
            print(f"Error caching {p_id}: {e}")

if __name__ == "__main__":
    populate()
