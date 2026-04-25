"""
MIT License

Copyright (c) 2026

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import os
import glob
import numpy as np
import pandas as pd
import mne
from features import get_all_features
import argparse

def load_caisr_data(data_dir, subset, site, bids_folder):
  """Loads CAISR annotation EDF and returns a dictionary of signals."""
  caisr_file = os.path.join(data_dir, subset, "algorithmic_annotations", site, f"{bids_folder}_caisr_annotations.edf")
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
  parser = argparse.ArgumentParser()
  parser.add_argument("--cache_dir", default="./cache")
  parser.add_argument("--data_dir", default="./data")
  parser.add_argument("--output", default="features.csv")
  args = parser.parse_args()
  
  train_demographics = pd.read_csv(os.path.join(args.data_dir, "training_set/demographics.csv"))
  # Filter only patients with a valid label if column exists
  if 'Cognitive_Impairment' in train_demographics.columns:
    train_demographics = train_demographics.dropna(subset=['Cognitive_Impairment'])
  
  supp_demog_path = os.path.join(args.data_dir, "supplementary_set/demographics.csv")
  if os.path.exists(supp_demog_path):
    supp_demographics = pd.read_csv(supp_demog_path)
    if 'Cognitive_Impairment' in supp_demographics.columns:
      supp_demographics = supp_demographics.dropna(subset=['Cognitive_Impairment'])
  else:
    supp_demographics = pd.DataFrame()
  
  leaky_cols = ['Time_to_Event', 'Time_to_Last_Visit']
  
  # Combine demographics for lookup
  all_demographics = pd.concat([train_demographics, supp_demographics], ignore_index=True) if not supp_demographics.empty else train_demographics

  all_features = []
  
  # Process all cache subdirectories (training_set, supplementary_set)
  for subset in ['training_set', 'supplementary_set']:
    subset_cache = os.path.join(args.cache_dir, subset)
    if not os.path.exists(subset_cache):
      continue
      
    for site in os.listdir(subset_cache):
      site_cache = os.path.join(subset_cache, site)
      if not os.path.isdir(site_cache):
        continue
        
      for npz_file in glob.glob(os.path.join(site_cache, "*.npz")):
        try:
          data_npz = np.load(npz_file)
          physio_data = data_npz['data']
          physio_ch_names = data_npz['ch_names']
          
          file_name = os.path.basename(npz_file)
          # More robust patient ID extraction: sub-<SiteId><BDSPPatientID>_ses...
          # The SiteId is the directory name.
          # We can try to find the BDSPPatientID by matching the filename.
          
          # Simplified: find row where BidsFolder matches sub-<SiteId><BDSPPatientID>
          bids_folder = file_name.split('_')[0]
          patient_row = all_demographics[all_demographics['BidsFolder'] == bids_folder]
          
          if patient_row.empty:
            # Fallback for different naming conventions
            patient_id_part = bids_folder.replace(f'sub-{site}', '')
            patient_row = all_demographics[all_demographics['BDSPPatientID'].astype(str) == patient_id_part]
            
          if patient_row.empty:
            continue
            
          demographics = patient_row.iloc[0].to_dict()
          
          # If we are in training and missing target, skip (already filtered in demographics but double check)
          if subset == 'training_set' and 'Cognitive_Impairment' not in demographics:
            continue
        
          # Load CAISR data
          caisr_data, caisr_ch_names = load_caisr_data(args.data_dir, subset, site, bids_folder)
        
          feats = get_all_features(physio_data, physio_ch_names, caisr_data, caisr_ch_names, demographics)
        
          # Remove leaky features
          for col in leaky_cols:
            feats.pop(col, None)
          
          feats['PatientID'] = demographics['BDSPPatientID']
          feats['SiteID'] = site
          all_features.append(feats)
        except Exception as e:
          print(f"Error extracting features from {npz_file}: {e}")
        
  df = pd.DataFrame(all_features)
  df.to_csv(args.output, index=False)
  print(f"Features saved to {args.output}")

if __name__ == "__main__":
  main()
