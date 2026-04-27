"""
MIT License

Copyright (c) 2026

This module handles the loading, cleaning, and standardization of Polysomnography (PSG) 
EDF files. It implements canonical channel mapping to ensure that heterogeneous 
hospital datasets are processed into a uniform feature space.
"""

import os
import glob
import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch
import argparse

# EEG frequency bands of interest for filtering
EEG_CHANNELS = ['F3', 'F4', 'C3', 'C4', 'O1', 'O2']

def normalize_channel_name(name):
  """
  Standardizes channel names by removing special characters and converting to uppercase.
  
  Args:
    name (str): The raw channel name from the EDF header.
    
  Returns:
    str: Normalized uppercase channel name.
  """
  return name.upper().replace(':', '-').strip()

def apply_filters(data, sfreq, ch_type):
  """
  Applies clinical-grade filters to the physiological signals.
  
  Logic:
  - Notch filters at 50Hz and 60Hz to remove electrical line noise.
  - Bandpass Butterworth filters specific to the signal type (EEG, ECG, etc.).
  - Automatic capping of high frequencies at the Nyquist frequency to avoid errors.
  """
  # Apply Notch filters if the sampling frequency allows
  for freq in [50, 60]:
    if freq < sfreq / 2:
      b, a = iirnotch(freq, 30, sfreq)
      data = filtfilt(b, a, data)
  
  # Define signal-specific passbands
  if ch_type == 'EEG':
    low, high = 0.1, 35
  elif ch_type == 'ECG':
    low, high = 0.1, 100
  elif ch_type == 'EMG':
    low, high = 5, 450
  elif ch_type == 'RESP':
    low, high = 0.05, 0.35
  else:
    return data

  # Adjust high-pass to be within Nyquist limits
  high = min(high, sfreq / 2 - 0.5)
  if low >= high:
    return data

  b, a = butter(4, [low, high], btype='bandpass', fs=sfreq)
  return filtfilt(b, a, data)

def get_canonical_channels(raw):
  """
  Maps diverse site-specific channel names to a canonical 6-channel montage.
  
  Strategy:
  1. Alias Matching: Look for pre-computed differentials (e.g., F3-M2, F3:A2).
  2. Synthesis: If only monopolar electrodes exist (e.g., F3 and M2), 
     calculate the differential signal manually (F3 minus M2).
  3. Standardization: Force all outputs into a common naming convention to 
     ensure feature overlap across hospital sites.
  """
  canonical_map = {
    'F3-M2': ['F3-M2', 'F3:M2', 'F3/M2', 'F3-A2', 'F3:A2', 'F3-REF', 'F3:REF'],
    'F4-M1': ['F4-M1', 'F4:M1', 'F4/M1', 'F4-A1', 'F4:A1', 'F4-REF', 'F4:REF'],
    'C3-M2': ['C3-M2', 'C3:M2', 'C3/M2', 'C3-A2', 'C3:A2', 'C3-REF', 'C3:REF'],
    'C4-M1': ['C4-M1', 'C4:M1', 'C4/M1', 'C4-A1', 'C4:A1', 'C4-REF', 'C4:REF'],
    'O1-M2': ['O1-M2', 'O1:M2', 'O1/M2', 'O1-A2', 'O1:A2', 'O1-REF', 'O1:REF'],
    'O2-M1': ['O2-M1', 'O2:M1', 'O2/M1', 'O2-A1', 'O2:A1', 'O2-REF', 'O2:REF'],
    'SPO2': ['SPO2', 'SAO2', 'SPO2_AVG', 'SPO2-REF', 'SAO2_AVG'],
    'RESP_THORAX': ['THORAX', 'CHEST', 'THROAT', 'CHEST_EFFORT', 'THORAX_EFFORT'],
    'RESP_ABDOMEN': ['ABDOMINAL', 'ABDOMEN', 'ABD', 'ABDO_EFFORT', 'ABD_EFFORT'],
    'RESP_AIRFLOW': ['AIRFLOW', 'C-FLOW', 'CFLOW', 'FLOW_DR', 'NASAL PRESSURE', 'NPT', 'THERM', 'THERMISTOR', 'PTAF', 'FLOW']
  }
  
  # Sub-component aliases for differential synthesis
  comp_aliases = {
    'F3': ['F3', 'EEG F3', 'F3-REF'], 'F4': ['F4', 'EEG F4', 'F4-REF'],
    'C3': ['C3', 'EEG C3', 'C3-REF'], 'C4': ['C4', 'EEG C4', 'C4-REF'],
    'O1': ['O1', 'EEG O1', 'O1-REF'], 'O2': ['O2', 'EEG O2', 'O2-REF'],
    'M1': ['M1', 'A1', 'EEG M1', 'EEG A1', 'REF', 'M1-REF'],
    'M2': ['M2', 'A2', 'EEG M2', 'EEG A2', 'REF', 'M2-REF']
  }
  
  existing_chs = [ch.upper() for ch in raw.ch_names]
  data_list = []
  found_names = []
  
  for target, aliases in canonical_map.items():
    # 1. Look for direct match (pre-computed differential)
    match = next((a for a in aliases if a in existing_chs), None)
    if match:
      data_list.append(raw.get_data(picks=raw.ch_names[existing_chs.index(match)]))
      found_names.append(target)
      continue
    
    # 2. Synthesize from components (e.g., base F3 and reference M2)
    if '-' in target:
      base_key, ref_key = target.split('-')
      base_match = next((a for a in comp_aliases.get(base_key, []) if a in existing_chs), None)
      ref_match = next((a for a in comp_aliases.get(ref_key, []) if a in existing_chs), None)
      
      if base_match and ref_match:
        d_base = raw.get_data(picks=raw.ch_names[existing_chs.index(base_match)])
        d_ref = raw.get_data(picks=raw.ch_names[existing_chs.index(ref_match)])
        data_list.append(d_base - d_ref)
        found_names.append(target)
        
  if not data_list:
    return None, []
    
  return np.concatenate(data_list, axis=0), found_names

def preprocess_edf(edf_path, target_sfreq=100, duration_hrs=8):
  """
  Full preprocessing pipeline for a single EDF file.
  
  Steps:
  1. Load EDF and apply canonical mapping/synthesis.
  2. Resample all signals to a uniform 100Hz.
  3. Apply signal-specific bandpass and notch filters.
  4. Pad or trim the recording to exactly 8 hours to ensure constant feature vector size.
  """
  raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
  
  # Standardize channels
  data, ch_names = get_canonical_channels(raw)
  if data is None:
    # Fallback to standard normalization if no canonicals found
    raw.resample(target_sfreq)
    data = raw.get_data()
    ch_names = [normalize_channel_name(ch) for ch in raw.ch_names]
  else:
    # Build new array with standardized channels and resample
    info = mne.create_info(ch_names=ch_names, sfreq=raw.info['sfreq'], ch_types='eeg')
    raw_std = mne.io.RawArray(data, info, verbose=False)
    raw_std.resample(target_sfreq)
    data = raw_std.get_data()

  # Apply clinical filters
  for i, ch_name in enumerate(ch_names):
    if any(eeg in ch_name for eeg in ['F3', 'F4', 'C3', 'C4', 'O1', 'O2']):
      data[i] = apply_filters(data[i], target_sfreq, 'EEG')
    elif 'RESP' in ch_name:
      data[i] = apply_filters(data[i], target_sfreq, 'RESP')
    elif 'EKG' in ch_name or 'ECG' in ch_name:
      data[i] = apply_filters(data[i], target_sfreq, 'ECG')
    elif 'EMG' in ch_name or 'CHIN' in ch_name:
      data[i] = apply_filters(data[i], target_sfreq, 'EMG')
      
  # Ensure constant length: 8 hours @ 100Hz
  target_samples = int(duration_hrs * 3600 * target_sfreq)
  if data.shape[1] > target_samples:
    data = data[:, :target_samples]
  else:
    padding = target_samples - data.shape[1]
    data = np.pad(data, ((0, 0), (0, padding)), mode='constant')
    
  return data, ch_names

def process_site(site_path, cache_dir, demographics_df):
  """Iterates through all EDF files in a hospital site and caches them as compressed NPZs."""
  os.makedirs(cache_dir, exist_ok=True)
  edf_files = sorted(glob.glob(os.path.join(site_path, "*.edf")))
  print(f"  Found {len(edf_files)} files in {site_path}")
  
  for i, edf_file in enumerate(edf_files):
    file_name = os.path.basename(edf_file)
    cache_path = os.path.join(cache_dir, file_name.replace('.edf', '.npz'))
    
    if os.path.exists(cache_path):
      continue
      
    print(f"    [{i+1}/{len(edf_files)}] Processing {file_name}...")
    try:
      data, ch_names = preprocess_edf(edf_file)
      np.savez_compressed(cache_path, data=data, ch_names=ch_names)
    except Exception as e:
      print(f"Error processing {edf_file}: {e}")

if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Preprocess clinical EDF files into standardized cache.")
  parser.add_argument("--data_dir", default="./data", help="Root directory containing training_set and supplementary_set.")
  parser.add_argument("--cache_dir", default="./cache", help="Output directory for processed .npz files.")
  args = parser.parse_args()
  
  # Process Training Set
  train_physio = os.path.join(args.data_dir, "training_set/physiological_data")
  if os.path.exists(train_physio):
    print(f"Processing Training Set: {train_physio}")
    train_demographics = pd.read_csv(os.path.join(args.data_dir, "training_set/demographics.csv"))
    for site in sorted(os.listdir(train_physio)):
      site_path = os.path.join(train_physio, site)
      if os.path.isdir(site_path):
        print(f"Site: {site}")
        process_site(site_path, os.path.join(args.cache_dir, "training_set", site), train_demographics)

  # Process Supplementary Set
  supp_physio = os.path.join(args.data_dir, "supplementary_set/physiological_data")
  supp_demog_path = os.path.join(args.data_dir, "supplementary_set/demographics.csv")
  if os.path.exists(supp_physio) and os.path.exists(supp_demog_path):
    print(f"\nProcessing Supplementary Set: {supp_physio}")
    supp_demographics = pd.read_csv(supp_demog_path)
    for site in sorted(os.listdir(supp_physio)):
      site_path = os.path.join(supp_physio, site)
      if os.path.isdir(site_path):
        print(f"Site: {site}")
        process_site(site_path, os.path.join(args.cache_dir, "supplementary_set", site), supp_demographics)
  else:
    print("\nSupplementary set not found or incomplete, skipping.")
