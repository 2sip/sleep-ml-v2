"""
MIT License
Copyright (c) 2026
Consolidates signal cache into a master feature CSV.
"""
import os, glob, numpy as np, pandas as pd, mne, argparse
from src.features import get_all_features

def load_caisr_data(data_dir, site, bids_folder):
    # Try all common paths for annotations
    search_paths = [
        os.path.join(data_dir, "algorithmic_annotations", site, f"{bids_folder}_caisr_annotations.edf"),
        os.path.join(data_dir, "..", "algorithmic_annotations", site, f"{bids_folder}_caisr_annotations.edf"),
        os.path.join(data_dir, "training_set", "algorithmic_annotations", site, f"{bids_folder}_caisr_annotations.edf")
    ]
    for path in search_paths:
        if os.path.exists(path):
            try:
                raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
                return {ch: raw.get_data(picks=ch)[0] for ch in raw.ch_names}, raw.ch_names
            except: continue
    return {}, []

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--cache_dir", default="./cache"); parser.add_argument("--data_dir", default="./data"); parser.add_argument("--output", default="features.csv"); args = parser.parse_args()
    
    # Find demographics
    demog_files = glob.glob(os.path.join(args.data_dir, "**/demographics.csv"), recursive=True)
    if not demog_files: 
        print(f"ERROR: Could not find demographics.csv in {args.data_dir}"); return
    
    all_demog = pd.concat([pd.read_csv(f) for f in demog_files], ignore_index=True)
    all_features = []
    
    # Find all .npz files recursively in cache_dir
    npz_files = glob.glob(os.path.join(args.cache_dir, "**/*.npz"), recursive=True)
    print(f"Found {len(npz_files)} signal files in cache. Calculating biomarkers...")
    
    for i, npz_file in enumerate(npz_files):
        try:
            data_npz = np.load(npz_file); physio_data, physio_ch_names = data_npz['data'], data_npz['ch_names']
            base_name = os.path.basename(npz_file).replace('.npz', '')
            bids_folder = base_name.split('_')[0]
            site = os.path.basename(os.path.dirname(npz_file))
            
            patient_row = all_demog[all_demog['BidsFolder'] == bids_folder]
            if patient_row.empty: continue
            
            demographics = patient_row.iloc[0].to_dict()
            caisr_data, caisr_ch_names = load_caisr_data(args.data_dir, site, base_name)
            
            feats = get_all_features(physio_data, physio_ch_names, caisr_data, caisr_ch_names, demographics)
            feats['PatientID'] = demographics.get('BDSPPatientID', bids_folder)
            feats['SiteID'] = site
            all_features.append(feats)
            if (i+1) % 50 == 0: print(f"  Processed {i+1}/{len(npz_files)} patients...")
        except Exception as e: print(f"Error at {npz_file}: {e}")

    if all_features:
        pd.DataFrame(all_features).to_csv(args.output, index=False)
        print(f"SUCCESS: Saved {len(all_features)} patients to {args.output}")
    else: print("FAILURE: No features were extracted.")

if __name__ == "__main__": main()
