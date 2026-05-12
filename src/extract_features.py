"""
MIT License

Copyright (c) 2026

This script orchestrates the feature extraction pipeline. It iterates through the 
preprocessed .npz signals, matches them with demographic metadata and algorithmic 
annotations (CAISR), and produces a master features.csv for model training.
"""

import os
import glob
import numpy as np
import pandas as pd
import mne
from src.features import get_all_features
import argparse

def load_caisr_data(data_dir, subset, site, bids_folder):
    """
    Locates and loads the CAISR algorithmic annotation EDF file for a specific patient.
    """
    # Robust pathing for CAISR
    # Option 1: data_dir/subset/algorithmic_annotations/...
    # Option 2: data_dir/algorithmic_annotations/... (if data_dir is already the subset)
    caisr_file = os.path.join(data_dir, subset, "algorithmic_annotations", site, f"{bids_folder}_caisr_annotations.edf")
    if not os.path.exists(caisr_file):
        caisr_file = os.path.join(data_dir, "algorithmic_annotations", site, f"{bids_folder}_caisr_annotations.edf")
        
    if not os.path.exists(caisr_file):
        return {}, []
    
    try:
        raw = mne.io.read_raw_edf(caisr_file, preload=True, verbose=False)
        data = {ch: raw.get_data(picks=ch)[0] for ch in raw.ch_names}
        return data, raw.ch_names
    except Exception as e:
        print(f"Error loading CAISR file {caisr_file}: {e}")
        return {}, []

def main():
    parser = argparse.ArgumentParser(description="Extract features from preprocessed signal cache.")
    parser.add_argument("--cache_dir", default="./cache")
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--output", default="features.csv")
    args = parser.parse_args()
    
    # Robust Demographics Discovery
    demog_files = []
    
    # 1. Direct check in data_dir
    direct_demog = os.path.join(args.data_dir, "demographics.csv")
    if os.path.exists(direct_demog):
        demog_files.append(direct_demog)
    
    # 2. Check in subfolders
    for sub in ['training_set', 'supplementary_set']:
        sub_demog = os.path.join(args.data_dir, sub, "demographics.csv")
        if os.path.exists(sub_demog) and sub_demog not in demog_files:
            demog_files.append(sub_demog)
            
    if not demog_files:
        raise FileNotFoundError(f"Could not find demographics.csv in {args.data_dir} or its common subdirectories.")

    all_demographics = pd.concat([pd.read_csv(f) for f in demog_files], ignore_index=True)
    if 'Cognitive_Impairment' in all_demographics.columns:
        all_demographics = all_demographics.dropna(subset=['Cognitive_Impairment'])
    
    leaky_cols = ['Time_to_Event', 'Time_to_Last_Visit']
    all_features = []
    
    # Traverse Cache
    # We look for signal files in cache_dir. Structure usually: cache_dir/{subset}/{site}/*.npz
    # But might be cache_dir/{site}/*.npz if user processed only one subset.
    
    found_any = False
    search_paths = [args.cache_dir]
    for sub in ['training_set', 'supplementary_set']:
        search_paths.append(os.path.join(args.cache_dir, sub))
        
    for base_path in search_paths:
        if not os.path.exists(base_path): continue
        
        for site in os.listdir(base_path):
            site_dir = os.path.join(base_path, site)
            if not os.path.isdir(site_dir) or site in ['training_set', 'supplementary_set']: continue
            
            # Determine subset context for CAISR lookup
            subset_context = os.path.basename(base_path) if os.path.basename(base_path) in ['training_set', 'supplementary_set'] else ""
            
            for npz_file in sorted(glob.glob(os.path.join(site_dir, "*.npz"))):
                found_any = True
                try:
                    data_npz = np.load(npz_file)
                    physio_data, physio_ch_names = data_npz['data'], data_npz['ch_names']
                    file_name = os.path.basename(npz_file)
                    base_name = file_name.replace('.npz', '')
                    
                    bids_folder = file_name.split('_')[0]
                    patient_row = all_demographics[all_demographics['BidsFolder'] == bids_folder]
                    
                    if patient_row.empty:
                        patient_id_part = bids_folder.replace(f'sub-{site}', '')
                        patient_row = all_demographics[all_demographics['BDSPPatientID'].astype(str) == patient_id_part]
                        
                    if patient_row.empty: continue
                        
                    demographics = patient_row.iloc[0].to_dict()
                    caisr_data, caisr_ch_names = load_caisr_data(args.data_dir, subset_context, site, base_name)
                    feats = get_all_features(physio_data, physio_ch_names, caisr_data, caisr_ch_names, demographics)
                    
                    for col in leaky_cols: feats.pop(col, None)
                    feats['PatientID'] = demographics['BDSPPatientID']
                    feats['SiteID'] = site
                    all_features.append(feats)
                except Exception as e:
                    print(f"Error extracting features from {npz_file}: {e}")

    if not found_any:
        print(f"Warning: No .npz files found in {args.cache_dir}. Did you run preprocess.py?")
        
    if all_features:
        df = pd.DataFrame(all_features)
        df.to_csv(args.output, index=False)
        print(f"Features extraction complete. Saved to {args.output} ({len(df)} patients)")
    else:
        print("No features extracted.")

if __name__ == "__main__":
    main()
