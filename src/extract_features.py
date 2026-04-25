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
from features import get_all_features
import argparse

def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--cache_dir", default="./cache")
  parser.add_argument("--data_dir", default="./data")
  parser.add_argument("--output", default="features.csv")
  args = parser.parse_args()
  
  train_demographics = pd.read_csv(os.path.join(args.data_dir, "training_set/demographics.csv"))
  # Filter only patients with a valid label
  train_demographics = train_demographics.dropna(subset=['Cognitive_Impairment'])
  
  supp_demographics = pd.read_csv(os.path.join(args.data_dir, "supplementary_set/demographics.csv"))
  supp_demographics = supp_demographics.dropna(subset=['Cognitive_Impairment'])
  
  leaky_cols = ['Time_to_Event', 'Time_to_Last_Visit']
  
  all_features = []
  
  # Process training set cache
  train_cache = os.path.join(args.cache_dir, "training_set")
  for site in os.listdir(train_cache):
    site_cache = os.path.join(train_cache, site)
    if not os.path.isdir(site_cache):
      continue
      
    for npz_file in glob.glob(os.path.join(site_cache, "*.npz")):
      try:
        data_npz = np.load(npz_file)
        physio_data = data_npz['data']
        physio_ch_names = data_npz['ch_names']
        
        # Extract PatientID from filename: sub-<SiteId><BDSPPatientID>_ses-<num>.npz
        file_name = os.path.basename(npz_file)
        patient_id_part = file_name.split('_')[0].replace('sub-', '')
        # This is a bit simplified, might need better parsing
        
        patient_row = train_demographics[train_demographics['BDSPPatientID'].astype(str).apply(lambda x: x in patient_id_part)]
        if patient_row.empty:
          continue
          
        demographics = patient_row.iloc[0].to_dict()
        
        # Placeholder for CAISR data
        caisr_data = {} 
        caisr_ch_names = []
        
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
