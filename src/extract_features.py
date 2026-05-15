"""
MIT License
Copyright (c) 2026
Consolidates signal cache into a master feature CSV with MANDATORY BIOLOGICAL FILTERING.
"""
import os, glob, numpy as np, pandas as pd, mne, argparse
from features import get_all_features

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--cache_dir", default="./cache"); parser.add_argument("--data_dir", default="./data"); parser.add_argument("--output", default="features.csv"); args = parser.parse_args()
    demog_files = glob.glob(os.path.join(args.data_dir, "**/demographics.csv"), recursive=True)
    if not demog_files: return
    all_demog = pd.concat([pd.read_csv(f) for f in demog_files], ignore_index=True)
    all_features = []
    npz_files = glob.glob(os.path.join(args.cache_dir, "**/*.npz"), recursive=True)
    
    # MANDATORY BIOLOGICAL CATEGORIES (Prevents Metadata Leaks)
    bio_patterns = ['rel_power', 'slowing', 'entropy', 'decay', 'Index', 'TST', 'mean', 'min', 'prob', 'ratio']

    for npz_file in npz_files:
        try:
            data_npz = np.load(npz_file); physio_data, physio_ch_names = data_npz['data'], data_npz['ch_names']
            base_name = os.path.basename(npz_file).replace('.npz', '')
            bids_folder = base_name.split('_')[0]
            site = os.path.basename(os.path.dirname(npz_file))
            patient_row = all_demog[all_demog['BidsFolder'] == bids_folder]
            if patient_row.empty: continue
            
            demographics = patient_row.iloc[0].to_dict()
            # Calculate full feature set
            raw_feats = get_all_features(physio_data, physio_ch_names, {}, [], demographics)
            
            # APPLY THE FILTER: Keep ONLY biology and target labels
            clean_feats = {k: v for k, v in raw_feats.items() if any(p in k for p in bio_patterns)}
            clean_feats['label'] = demographics.get('Cognitive_Impairment', -1)
            clean_feats['SiteID'] = site
            clean_feats['BidsFolder'] = bids_folder
            
            all_features.append(clean_feats)
        except: continue

    if all_features:
        pd.DataFrame(all_features).to_csv(args.output, index=False)
        print(f"SUCCESS: Saved {len(all_features)} patients with CLEAN BIOLOGY filters.")
