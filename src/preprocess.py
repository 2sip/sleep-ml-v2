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

def normalize_channel_name(name):
  return name.upper().replace(':', '-').strip()

def apply_filters(data, sfreq, ch_type):
  for freq in [50, 60]:
    if freq < sfreq / 2:
      b, a = iirnotch(freq, 30, sfreq)
      data = filtfilt(b, a, data)
  if ch_type == 'EEG': low, high = 0.1, 35
  elif ch_type == 'ECG': low, high = 0.1, 100
  elif ch_type == 'EMG': low, high = 5, 450
  elif ch_type == 'RESP': low, high = 0.05, 0.35
  else: return data
  high = min(high, sfreq / 2 - 0.5)
  if low >= high: return data
  b, a = butter(4, [low, high], btype='bandpass', fs=sfreq)
  return filtfilt(b, a, data)

def get_canonical_channels(raw):
  canonical_map = {
    'F3-M2': ['F3-M2', 'F3:M2', 'F3/M2', 'F3-A2', 'F3:A2', 'F3-REF', 'F3:REF'],
    'F4-M1': ['F4-M1', 'F4:M1', 'F4/M1', 'F4-A1', 'F4:A1', 'F4-REF', 'F4:REF'],
    'C3-M2': ['C3-M2', 'C3:M2', 'C3/M2', 'C3-A2', 'C3:A2', 'C3-REF', 'C3:REF'],
    'C4-M1': ['C4-M1', 'C4:M1', 'C4/M1', 'C4-A1', 'C4-A1', 'C4-REF', 'C4:REF'],
    'O1-M2': ['O1-M2', 'O1:M2', 'O1/M2', 'O1-A2', 'O1:A2', 'O1-REF', 'O1:REF'],
    'O2-M1': ['O2-M1', 'O2:M1', 'O2/M1', 'O2-A1', 'O2:A1', 'O2-REF', 'O2:REF'],
    'SPO2': ['SPO2', 'SAO2', 'SPO2_AVG', 'SPO2-REF', 'SAO2_AVG'],
    'RESP_THORAX': ['THORAX', 'CHEST', 'THROAT', 'CHEST_EFFORT', 'THORAX_EFFORT'],
    'RESP_ABDOMEN': ['ABDOMINAL', 'ABDOMEN', 'ABD', 'ABDO_EFFORT', 'ABD_EFFORT'],
    'RESP_AIRFLOW': ['AIRFLOW', 'C-FLOW', 'CFLOW', 'FLOW_DR', 'NASAL PRESSURE', 'NPT', 'THERM', 'THERMISTOR', 'PTAF', 'FLOW']
  }
  comp_aliases = {
    'F3': ['F3', 'EEG F3', 'F3-REF'], 'F4': ['F4', 'EEG F4', 'F4-REF'],
    'C3': ['C3', 'EEG C3', 'C3-REF'], 'C4': ['C4', 'EEG C4', 'C4-REF'],
    'O1': ['O1', 'EEG O1', 'O1-REF'], 'O2': ['O2', 'EEG O2', 'O2-REF'],
    'M1': ['M1', 'A1', 'EEG M1', 'EEG A1', 'REF', 'M1-REF'],
    'M2': ['M2', 'A2', 'EEG M2', 'EEG A2', 'REF', 'M2-REF']
  }
  existing_chs = [ch.upper() for ch in raw.ch_names]
  data_list, found_names = [], []
  for target, aliases in canonical_map.items():
    match = next((a for a in aliases if a in existing_chs), None)
    if match:
      data_list.append(raw.get_data(picks=raw.ch_names[existing_chs.index(match)]))
      found_names.append(target); continue
    if '-' in target:
      base_k, ref_k = target.split('-')
      base_m = next((a for a in comp_aliases.get(base_k, []) if a in existing_chs), None)
      ref_m = next((a for a in comp_aliases.get(ref_k, []) if a in existing_chs), None)
      if base_m and ref_m:
        d_base = raw.get_data(picks=raw.ch_names[existing_chs.index(base_m)])
        d_ref = raw.get_data(picks=raw.ch_names[existing_chs.index(ref_m)])
        data_list.append(d_base - d_ref); found_names.append(target)
  if not data_list: return None, []
  return np.concatenate(data_list, axis=0), found_names

def preprocess_edf(edf_path, target_sfreq=100, duration_hrs=8):
  raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
  data, ch_names = get_canonical_channels(raw)
  if data is None:
    raw.resample(target_sfreq); data = raw.get_data()
    ch_names = [normalize_channel_name(ch) for ch in raw.ch_names]
  else:
    info = mne.create_info(ch_names=ch_names, sfreq=raw.info['sfreq'], ch_types='eeg')
    raw_std = mne.io.RawArray(data, info, verbose=False); raw_std.resample(target_sfreq)
    data = raw_std.get_data()
  for i, ch_name in enumerate(ch_names):
    if any(eeg in ch_name for eeg in ['F3', 'F4', 'C3', 'C4', 'O1', 'O2']): data[i] = apply_filters(data[i], target_sfreq, 'EEG')
    elif 'RESP' in ch_name: data[i] = apply_filters(data[i], target_sfreq, 'RESP')
    elif 'EKG' in ch_name or 'ECG' in ch_name: data[i] = apply_filters(data[i], target_sfreq, 'ECG')
    elif 'EMG' in ch_name or 'CHIN' in ch_name: data[i] = apply_filters(data[i], target_sfreq, 'EMG')
  target_samples = int(duration_hrs * 3600 * target_sfreq)
  if data.shape[1] > target_samples: data = data[:, :target_samples]
  else: data = np.pad(data, ((0, 0), (0, target_samples - data.shape[1])), mode='constant')
  return data, ch_names

def process_site(site_path, cache_dir):
  os.makedirs(cache_dir, exist_ok=True)
  edf_files = sorted(glob.glob(os.path.join(site_path, "*.edf")))
  for i, edf_file in enumerate(edf_files):
    cache_path = os.path.join(cache_dir, os.path.basename(edf_file).replace('.edf', '.npz'))
    if os.path.exists(cache_path): continue
    try:
      data, ch_names = preprocess_edf(edf_file)
      np.savez_compressed(cache_path, data=data, ch_names=ch_names)
    except Exception as e: print(f"Error processing {edf_file}: {e}")

if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Preprocess clinical EDF files into standardized cache.")
  parser.add_argument("--data_dir", default="./data")
  parser.add_argument("--cache_dir", default="./cache")
  args = parser.parse_args()
  
  # Robust subset discovery
  # Check if data_dir contains training_set/supplementary_set OR is itself the subset folder
  found = False
  for subset in ['training_set', 'supplementary_set']:
      physio_path = os.path.join(args.data_dir, subset, "physiological_data")
      if not os.path.exists(physio_path):
          # Try direct check if data_dir IS the subset folder
          if os.path.basename(args.data_dir.rstrip('/')) == subset:
              physio_path = os.path.join(args.data_dir, "physiological_data")
          else: continue
          
      if os.path.exists(physio_path):
          found = True
          print(f"Processing {subset} in {physio_path}")
          for site in sorted(os.listdir(physio_path)):
              site_path = os.path.join(physio_path, site)
              if os.path.isdir(site_path):
                  process_site(site_path, os.path.join(args.cache_dir, subset, site))
                  
  if not found:
      # Final attempt: just assume all folders in data_dir/physiological_data are sites
      physio_path = os.path.join(args.data_dir, "physiological_data")
      if os.path.exists(physio_path):
          print(f"Processing physiological_data in {physio_path}")
          for site in sorted(os.listdir(physio_path)):
              site_path = os.path.join(physio_path, site)
              if os.path.isdir(site_path):
                  process_site(site_path, os.path.join(args.cache_dir, site))
      else:
          print(f"Error: Could not find physiological_data in {args.data_dir} or its subsets.")
