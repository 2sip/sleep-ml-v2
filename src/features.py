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

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import entropy

def extract_eeg_features(data, sfreq, ch_names):
  """Extracts EEG spectral features."""
  features = {}
  eeg_indices = [i for i, ch in enumerate(ch_names) if any(e in ch for e in ['F3', 'F4', 'C3', 'C4', 'O1', 'O2'])]
  
  if not eeg_indices:
    return features
    
  for idx in eeg_indices:
    ch_name = ch_names[idx]
    signal = data[idx]
    
    # Power spectral density
    f, psd = welch(signal, sfreq, nperseg=int(sfreq * 30)) # 30s epochs
    
    # Define frequency bands
    bands = {
      'delta': (0.5, 4),
      'theta': (4, 8),
      'alpha': (8, 13),
      'sigma': (12, 15),
      'beta': (15, 30)
    }
    
    total_power = np.sum(psd[(f >= 0.5) & (f <= 30)])
    
    for band, (low, high) in bands.items():
      band_power = np.sum(psd[(f >= low) & (f <= high)])
      features[f'{ch_name}_{band}_rel_power'] = band_power / total_power if total_power > 0 else 0
      
    # EEG slowing ratio: (delta + theta) / (alpha + beta)
    delta_theta = np.sum(psd[(f >= 0.5) & (f <= 8)])
    alpha_beta = np.sum(psd[(f >= 8) & (f <= 30)])
    features[f'{ch_name}_slowing_ratio'] = delta_theta / alpha_beta if alpha_beta > 0 else 0
    
  return features

def extract_hrv_features(data, sfreq, ch_names):
  """Extracts HRV features from ECG."""
  features = {}
  ecg_indices = [i for i, ch in enumerate(ch_names) if any(e in ch for e in ['ECG', 'EKG'])]
  
  if not ecg_indices:
    return features
    
  # Simple HRV extraction (placeholder for more complex R-peak detection)
  # In a real scenario, use biosppy or neurokit2
  return features

def extract_sleep_architecture(caisr_data, sfreq):
  """Extracts sleep architecture features from CAISR annotations."""
  features = {}
  # caisr_data channels: 'stage_caisr', etc.
  # Stages: 0=W, 1=N1, 2=N2, 3=N3, 4=R
  stages = caisr_data['stage_caisr']
  
  total_epochs = len(stages)
  features['TST'] = np.sum(stages > 0) / (2 * 60) # 2Hz sfreq, convert to minutes
  features['SE'] = features['TST'] / (total_epochs / (2 * 60)) if total_epochs > 0 else 0
  
  for stage in [0, 1, 2, 3, 4]:
    stage_name = ['W', 'N1', 'N2', 'N3', 'REM'][stage]
    features[f'pct_{stage_name}'] = np.sum(stages == stage) / total_epochs if total_epochs > 0 else 0
    
  return features

def get_all_features(physio_data, physio_ch_names, caisr_data, caisr_ch_names, demographics):
  """Combines all features into a single vector."""
  features = {}
  features.update(extract_eeg_features(physio_data, 100, physio_ch_names))
  # features.update(extract_hrv_features(physio_data, 100, physio_ch_names))
  # features.update(extract_sleep_architecture(caisr_data, 2))
  
  # Demographics
  features.update(demographics)
  
  return features
