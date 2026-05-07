import os, numpy as np, pandas as pd, torch, sys
from .deep_dataset import SleepDeepDataset

def run_audit():
    data_folder = "/Users/tsp/.cache/kagglehub/datasets/physionet/physionetchallenge2026data/versions/2/training_set"
    cache_folder = "/Users/tsp/sleep-ml-v2/global_signal_cache"
    df = pd.read_csv(os.path.join(data_folder, "demographics.csv"))
    
    audit_results = []
    
    print("Starting Site-Wise Diagnostic Audit...")
    for site in df['SiteID'].unique():
        site_df = df[df['SiteID'] == site]
        site_signals = []
        
        for _, row in site_df.iterrows():
            b_folder = row['BidsFolder']
            cache_path = os.path.join(cache_folder, f"{b_folder}.npy")
            if os.path.exists(cache_path):
                # Load (20, 13, 3000)
                segments = np.load(cache_path)
                site_signals.append(segments[0]) # Take first segment
        
        if not site_signals: continue
        
        # Convert to (N, 13, 3000)
        site_signals = np.stack(site_signals)
        
        # 1. Calculate Fill Rate (How many channels are NOT all zeros?)
        # A channel is "populated" if its variance > 0
        populated = np.var(site_signals, axis=2) > 1e-9 # (N, 13)
        fill_rate = np.mean(populated, axis=0)
        
        # 2. Calculate Signal Magnitude (RMS)
        rms = np.sqrt(np.mean(site_signals**2, axis=2))
        avg_rms = np.mean(rms, axis=0)
        
        audit_results.append({
            'Site': site,
            'Fill_Rate': fill_rate,
            'Avg_RMS': avg_rms,
            'N': len(site_signals)
        })

    print("\n--- AUDIT RESULT: PHYSIOLOGICAL BUS POPURATION ---")
    print(f"{'Channel Slot':15} | {'I0002':^8} | {'I0006':^8} | {'S0001':^8}")
    print("-" * 50)
    
    slots = {v: k for k, v in SleepDeepDataset.CANONICAL_SLOTS.items()}
    for i in range(13):
        row_str = f"{slots[i]:15} | "
        for res in audit_results:
            row_str += f"{res['Fill_Rate'][i]:.2f}     | "
        print(row_str)

    print("\n--- AUDIT RESULT: SIGNAL AMPLITUDE (RMS) ---")
    print(f"{'Channel Slot':15} | {'I0002':^8} | {'I0006':^8} | {'S0001':^8}")
    print("-" * 50)
    for i in range(13):
        row_str = f"{slots[i]:15} | "
        for res in audit_results:
            row_str += f"{res['Avg_RMS'][i]:.4f}   | "
        print(row_str)

if __name__ == "__main__":
    run_audit()
