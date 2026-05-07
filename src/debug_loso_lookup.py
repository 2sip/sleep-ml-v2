import os, numpy as np, pandas as pd, torch
from .deep_models import HybridFusionClassifier

def debug():
    data_folder = "/Users/tsp/.cache/kagglehub/datasets/physionet/physionetchallenge2026data/versions/2/training_set"
    base_model_folder = "/Users/tsp/sleep-ml-v2/model_v20_hybrid"
    cache_folder = "/Users/tsp/sleep-ml-v2/global_signal_cache"
    
    df = pd.read_csv(os.path.join(data_folder, "demographics.csv"))
    feat_df = pd.read_csv(os.path.join(base_model_folder, "temp_features.csv")).fillna(0)
    
    print(f"Demographics shape: {df.shape}")
    print(f"Features shape: {feat_df.shape}")
    
    # Check one patient
    p_id = df.iloc[0]['BDSPPatientID']
    b_folder = df.iloc[0]['BidsFolder']
    
    print(f"Testing Patient: ID={p_id}, Folder={b_folder}")
    
    # Check Cache
    cache_path = os.path.join(cache_folder, f"{b_folder}.npy")
    if os.path.exists(cache_path):
        print(f"  [OK] Cache file exists: {cache_path}")
        segments = np.load(cache_path)
        print(f"  [OK] Signal shape: {segments.shape}")
    else:
        print(f"  [FAIL] Cache file missing: {cache_path}")
        
    # Check Handcrafted Features
    # Try ID lookup
    id_col = 'BDSPPatientID' if 'BDSPPatientID' in feat_df.columns else 'PatientID'
    try:
        h_row = feat_df[feat_df[id_col] == p_id]
        if not h_row.empty:
            print(f"  [OK] Feature ID lookup success")
            h_feats = h_row.iloc[0]
            # Verify drop
            h_feats_clean = h_feats.drop(["label", "Cognitive_Impairment", "SessionID", "SiteID", "BidsFolder", "CreationTime", "Time_to_Event", "Last_Known_Visit_Date", "Time_to_Last_Visit"], errors="ignore")
            print(f"  [OK] Feature clean shape: {h_feats_clean.shape}")
        else:
            print(f"  [FAIL] Feature ID lookup returned empty")
    except Exception as e:
        print(f"  [FAIL] Feature lookup error: {e}")

if __name__ == "__main__":
    debug()
