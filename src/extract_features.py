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
from features import get_all_features
import argparse

def load_caisr_data(data_dir, subset, site, bids_folder):
  """
  Locates and loads the CAISR algorithmic annotation EDF file for a specific patient.
  
  Returns:
    tuple: (data_dict, channel_names) where data_dict maps channel name to signal array.
  """
  caisr_file = os.path.join(data_dir, subset, "algorithmic_annotations", site, f"{bids_folder}_caisr_annotations.edf")
  if not os.path.exists(caisr_file):
    return {}, []
    
  try:
    # Load CAISR EDF - usually contains stage probabilities and event masks
    raw = mne.io.read_raw_edf(caisr_file, preload=True, verbose=False)
    data = {ch: raw.get_data(picks=ch)[0] for ch in raw.ch_names}
    return data, raw.ch_names
  except Exception as e:
    print(f"Error loading CAISR file {caisr_file}: {e}")
    return {}, []

def main():
  """
  Main execution loop for feature extraction.
  1. Loads all demographic files.
  2. Traverses the cache directory (training and supplementary).
  3. Matches each cached signal with its corresponding metadata.
  4. Discards leaky or unlabeled data.
  5. Aggregates all features into a final CSV.
  """
  parser = argparse.ArgumentParser(description="Extract features from preprocessed signal cache.")
  parser.add_argument("--cache_dir", default="./cache")
  parser.add_argument("--data_dir", default="./data")
  parser.add_argument("--output", default="features.csv")
  args = parser.parse_args()
  
  # Load and filter demographics: include only patients with valid labels
  train_demographics = pd.read_csv(os.path.join(args.data_dir, "training_set/demographics.csv"))
  if 'Cognitive_Impairment' in train_demographics.columns:
    train_demographics = train_demographics.dropna(subset=['Cognitive_Impairment'])
  
  supp_demog_path = os.path.join(args.data_dir, "supplementary_set/demographics.csv")
  if os.path.exists(supp_demog_path):
    supp_demographics = pd.read_csv(supp_demog_path)
    if 'Cognitive_Impairment' in supp_demographics.columns:
      supp_demographics = supp_demographics.dropna(subset=['Cognitive_Impairment'])
  else:
    supp_demographics = pd.DataFrame()
  
  # Leaky features identified in experimental phases - removed at source
  leaky_cols = ['Time_to_Event', 'Time_to_Last_Visit']
  
  # Master lookup table
  all_demographics = pd.concat([train_demographics, supp_demographics], ignore_index=True) if not supp_demographics.empty else train_demographics

  all_features = []
  
  # Iterate through available data sets
  for subset in ['training_set', 'supplementary_set']:
    subset_cache = os.path.join(args.cache_dir, subset)
    if not os.path.exists(subset_cache):
      continue
      
    for site in os.listdir(subset_cache):
      site_cache = os.path.join(subset_cache, site)
      if not os.path.isdir(site_cache):
        continue
        
      for npz_file in sorted(glob.glob(os.path.join(site_cache, "*.npz"))):
        try:
          # Load preprocessed physiological signals
          data_npz = np.load(npz_file)
          physio_data = data_npz['data']
          physio_ch_names = data_npz['ch_names']
          
          file_name = os.path.basename(npz_file)
          base_name = file_name.replace('.npz', '')
          
          # Robust Patient Matching
          # Try matching BidsFolder first (unique across study)
          bids_folder = file_name.split('_')[0]
          patient_row = all_demographics[all_demographics['BidsFolder'] == bids_folder]
          
          if patient_row.empty:
            # Fallback to hospital-specific ID
            patient_id_part = bids_folder.replace(f'sub-{site}', '')
            patient_row = all_demographics[all_demographics['BDSPPatientID'].astype(str) == patient_id_part]
            
          if patient_row.empty:
            continue
            
          demographics = patient_row.iloc[0].to_dict()
          
          # Skip training samples without targets
          if subset == 'training_set' and 'Cognitive_Impairment' not in demographics:
            continue
        
          # Load algorithmic sleep staging/events
          caisr_data, caisr_ch_names = load_caisr_data(args.data_dir, subset, site, base_name)
        
          # Calculate all biological and temporal features
          feats = get_all_features(physio_data, physio_ch_names, caisr_data, caisr_ch_names, demographics)
        
          # Remove clinical leakage
          for col in leaky_cols:
            feats.pop(col, None)
          
          # Add tracking IDs
          feats['PatientID'] = demographics['BDSPPatientID']
          feats['SiteID'] = site
          all_features.append(feats)
          
        except Exception as e:
          print(f"Error extracting features from {npz_file}: {e}")
        
  # Consolidate and save
  df = pd.DataFrame(all_features)
  df.to_csv(args.output, index=False)
  print(f"Features extraction complete. Saved to {args.output}")

if __name__ == "__main__":
  main()
