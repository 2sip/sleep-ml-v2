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
import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch
import argparse

# Channel groupings for filtering
EEG_CHANNELS = ['F3', 'F4', 'C3', 'C4', 'O1', 'O2', 'M1', 'M2']
ECG_CHANNELS = ['ECG', 'EKG']
EMG_CHANNELS = ['EMG']
RESP_CHANNELS = ['RESP', 'AIRFLOW', 'THORAX', 'ABDOMEN']

def normalize_channel_name(name):
  """Normalizes channel names to upper case and removes special characters."""
  return name.upper().replace(':', '-').strip()

def apply_filters(data, sfreq, ch_type):
  """Applies filters based on channel type."""
  # Notch filters at 50Hz and 60Hz
  for freq in [50, 60]:
    if freq < sfreq / 2:
      b, a = iirnotch(freq, 30, sfreq)
      data = filtfilt(b, a, data)
  
  # Butterworth filters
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

  high = min(high, sfreq / 2 - 0.5)
  if low >= high:
    return data

  b, a = butter(4, [low, high], btype='bandpass', fs=sfreq)
  return filtfilt(b, a, data)

def preprocess_edf(edf_path, target_sfreq=100, duration_hrs=8):
  """Loads and preprocesses an EDF file."""
  raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
  
  # Normalize channel names
  rename_dict = {ch: normalize_channel_name(ch) for ch in raw.ch_names}
  raw.rename_channels(rename_dict)
  
  # Handle differential channels if needed (e.g., F3-M2 if F3 and M2 exist separately)
  # This part is complex and depends on specific site naming conventions.
  # For now, we assume channels are mostly ready or named as differentials.
  
  # Resample
  raw.resample(target_sfreq)
  
  # Filter
  data = raw.get_data()
  for i, ch_name in enumerate(raw.ch_names):
    if any(eeg in ch_name for eeg in EEG_CHANNELS):
      data[i] = apply_filters(data[i], target_sfreq, 'EEG')
    elif any(ecg in ch_name for ecg in ECG_CHANNELS):
      data[i] = apply_filters(data[i], target_sfreq, 'ECG')
    elif any(emg in ch_name for emg in EMG_CHANNELS):
      data[i] = apply_filters(data[i], target_sfreq, 'EMG')
    elif any(resp in ch_name for resp in RESP_CHANNELS):
      data[i] = apply_filters(data[i], target_sfreq, 'RESP')
      
  # Padding/Trimming to duration_hrs
  target_samples = int(duration_hrs * 3600 * target_sfreq)
  if data.shape[1] > target_samples:
    data = data[:, :target_samples]
  else:
    padding = target_samples - data.shape[1]
    data = np.pad(data, ((0, 0), (0, padding)), mode='constant')
    
  return data, raw.ch_names

def process_site(site_path, cache_dir, demographics_df):
  """Processes all EDF files in a site directory."""
  os.makedirs(cache_dir, exist_ok=True)
  edf_files = glob.glob(os.path.join(site_path, "*.edf"))
  
  for edf_file in edf_files:
    file_name = os.path.basename(edf_file)
    # Extract PatientID and Session from filename
    # sub-<SiteId><BDSPPatientID>_ses-<num>.edf
    cache_path = os.path.join(cache_dir, file_name.replace('.edf', '.npz'))
    
    if os.path.exists(cache_path):
      continue
      
    try:
      data, ch_names = preprocess_edf(edf_file)
      np.savez_compressed(cache_path, data=data, ch_names=ch_names)
    except Exception as e:
      print(f"Error processing {edf_file}: {e}")

if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--data_dir", default="./data")
  parser.add_argument("--cache_dir", default="./cache")
  args = parser.parse_args()
  
  # Process training set
  train_physio = os.path.join(args.data_dir, "training_set/physiological_data")
  train_demographics = pd.read_csv(os.path.join(args.data_dir, "training_set/demographics.csv"))
  
  for site in os.listdir(train_physio):
    site_path = os.path.join(train_physio, site)
    if os.path.isdir(site_path):
      process_site(site_path, os.path.join(args.cache_dir, "training_set", site), train_demographics)

  # Process supplementary set
  supp_physio = os.path.join(args.data_dir, "supplementary_set/physiological_data")
  supp_demographics = pd.read_csv(os.path.join(args.data_dir, "supplementary_set/demographics.csv"))
  
  for site in os.listdir(supp_physio):
    site_path = os.path.join(supp_physio, site)
    if os.path.isdir(site_path):
      process_site(site_path, os.path.join(args.cache_dir, "supplementary_set", site), supp_demographics)
