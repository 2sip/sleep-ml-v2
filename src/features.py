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

def extract_spo2_features(data, sfreq, ch_names):
  """Extracts SpO2 (Oxygenation) features."""
  features = {}
  spo2_idx = next((i for i, ch in enumerate(ch_names) if ch == 'SPO2'), None)
  
  if spo2_idx is None:
    return features
    
  signal = data[spo2_idx]
  # Assuming signal is percentage 0-100. If it's 0-1, multiply by 100.
  if np.nanmean(signal) < 1.0:
    signal = signal * 100
    
  features['SPO2_mean'] = np.nanmean(signal)
  features['SPO2_min'] = np.nanmin(signal)
  features['SPO2_T90'] = np.sum(signal < 90) / (sfreq * 60) # minutes below 90%
  
  # Approximate ODI (Oxygen Desaturation Index): 3% drops lasting > 10s
  # Simplified version for baseline
  diff = np.diff(signal)
  drops = np.sum(diff < -3.0) 
  duration_hrs = len(signal) / (sfreq * 3600)
  features['SPO2_ODI_approx'] = drops / duration_hrs if duration_hrs > 0 else 0

  return features

def extract_resp_features(data, sfreq, ch_names):
  """Extracts basic Respiratory features from Thorax/Abdomen/Airflow."""
  features = {}
  resp_channels = ['RESP_THORAX', 'RESP_ABDOMEN', 'RESP_AIRFLOW']
  
  for resp_ch in resp_channels:
    idx = next((i for i, ch in enumerate(ch_names) if ch == resp_ch), None)
    if idx is not None:
      signal = data[idx]
      # Variance of the respiratory signal as a basic proxy for effort/variability
      features[f'{resp_ch}_variance'] = np.var(signal)
      # Spectral peak to estimate respiratory rate
      f, psd = welch(signal, sfreq, nperseg=int(sfreq * 60))
      valid_f_idx = (f >= 0.05) & (f <= 0.5) # Typical breathing range 3-30 breaths/min
      if np.sum(valid_f_idx) > 0:
        peak_freq = f[valid_f_idx][np.argmax(psd[valid_f_idx])]
        features[f'{resp_ch}_rate_hz'] = peak_freq
  return features

def extract_hrv_features(data, sfreq, ch_names):
  """Extracts basic HRV features from ECG."""
  features = {}
  ecg_indices = [i for i, ch in enumerate(ch_names) if any(e in ch for e in ['ECG', 'EKG'])]
  
  if not ecg_indices:
    return features
    
  signal = data[ecg_indices[0]]
  # Very simplified variance of ECG signal as a placeholder for SDNN/RMSSD
  features['ECG_variance'] = np.var(signal)
  return features

def extract_sleep_architecture(caisr_data, sfreq):
  """Extracts sleep architecture features from CAISR annotations."""
  features = {}
  # Stages: 0=W, 1=N1, 2=N2, 3=N3, 4=R (standard mapping)
  if 'stage_caisr' not in caisr_data:
    return features
    
  stages = caisr_data['stage_caisr']
  total_epochs = len(stages)
  if total_epochs == 0:
    return features

  # TST in minutes (assuming 30s epochs if sfreq=1/30, but instructions say 2Hz)
  # If sfreq is 2Hz, 1 epoch is 0.5s. 
  tst_seconds = np.sum(stages > 0) / sfreq
  features['TST_hours'] = tst_seconds / 3600
  features['Sleep_Efficiency'] = np.sum(stages > 0) / total_epochs
  
  for s_val, s_name in enumerate(['W', 'N1', 'N2', 'N3', 'REM']):
    features[f'pct_{s_name}'] = np.sum(stages == s_val) / total_epochs
    
  return features

def extract_caisr_probs(caisr_data):
  """Extracts mean probabilities from CAISR model output."""
  features = {}
  prob_cols = [c for c in caisr_data.keys() if 'caisr_prob' in c]
  for col in prob_cols:
    features[f'mean_{col}'] = np.mean(caisr_data[col])
    features[f'std_{col}'] = np.std(caisr_data[col])
  return features

def extract_caisr_events(caisr_data, sfreq):
  """Extracts event indices (Arousals, Respiratory, Limb Movements)."""
  features = {}
  duration_hrs = len(next(iter(caisr_data.values()))) / (sfreq * 3600) if caisr_data else 0
  if duration_hrs == 0:
    return features

  # Arousal Index
  if 'arousal_caisr' in caisr_data:
    # Arousal is usually a binary mask or event marker
    events = np.diff((caisr_data['arousal_caisr'] > 0).astype(int)) > 0
    features['Arousal_Index'] = np.sum(events) / duration_hrs

  # Respiratory Events (AHI)
  if 'resp_caisr' in caisr_data:
    # Instructions mention OA, CA, MA, HY. 
    # Usually these are encoded as different non-zero values.
    events = np.diff((caisr_data['resp_caisr'] > 0).astype(int)) > 0
    features['AHI'] = np.sum(events) / duration_hrs

  # Limb Movements
  if 'limb_caisr' in caisr_data:
    events = np.diff((caisr_data['limb_caisr'] > 0).astype(int)) > 0
    features['PLM_Index'] = np.sum(events) / duration_hrs

  return features

def get_all_features(physio_data, physio_ch_names, caisr_data, caisr_ch_names, demographics):
  """Combines all features into a single vector."""
  features = {}
  features.update(extract_eeg_features(physio_data, 100, physio_ch_names))
  features.update(extract_spo2_features(physio_data, 100, physio_ch_names))
  features.update(extract_resp_features(physio_data, 100, physio_ch_names))
  features.update(extract_hrv_features(physio_data, 100, physio_ch_names))
  
  if caisr_data:
    features.update(extract_sleep_architecture(caisr_data, 2))
    features.update(extract_caisr_probs(caisr_data))
    features.update(extract_caisr_events(caisr_data, 2))
  
  # Demographics
  features.update(demographics)
  
  return features
