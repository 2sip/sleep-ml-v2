"""
MIT License

Copyright (c) 2026
"""

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import entropy

def extract_eeg_features(data, sfreq, ch_names):
  """Extracts EEG spectral features and Spectral Entropy."""
  features = {}
  eeg_indices = [i for i, ch in enumerate(ch_names) if any(e in ch for e in ['F3', 'F4', 'C3', 'C4', 'O1', 'O2'])]
  
  if not eeg_indices:
    return features
    
  for idx in eeg_indices:
    ch_name = ch_names[idx]
    signal = data[idx]
    
    # Power spectral density
    f, psd = welch(signal, sfreq, nperseg=int(sfreq * 30))
    
    # Define frequency bands
    bands = {'delta': (0.5, 4), 'theta': (4, 8), 'alpha': (8, 13), 'sigma': (12, 15), 'beta': (15, 30)}
    total_power = np.sum(psd[(f >= 0.5) & (f <= 30)])
    
    for band, (low, high) in bands.items():
      band_power = np.sum(psd[(f >= low) & (f <= high)])
      features[f'{ch_name}_{band}_rel_power'] = band_power / total_power if total_power > 0 else 0
      
    # EEG slowing ratio: (delta + theta) / (alpha + beta)
    dt = np.sum(psd[(f >= 0.5) & (f <= 8)])
    ab = np.sum(psd[(f >= 8) & (f <= 30)])
    features[f'{ch_name}_slowing_ratio'] = dt / ab if ab > 0 else 0

    # NEW: Spectral Entropy (Normalized)
    if total_power > 0:
      psd_norm = psd[(f >= 0.5) & (f <= 30)] / total_power
      features[f'{ch_name}_spectral_entropy'] = entropy(psd_norm) / np.log(len(psd_norm))
    
  return features

def extract_sleep_dynamics(data, sfreq, ch_names):
  """Captures how EEG power changes over the course of the night (e.g. SWA slope)."""
  features = {}
  eeg_indices = [i for i, ch in enumerate(ch_names) if any(e in ch for e in ['C3', 'O1'])]
  if not eeg_indices: return features

  quarter_len = data.shape[1] // 4
  for idx in eeg_indices:
    ch_name = ch_names[idx]
    signal = data[idx]
    swa_values = []
    for q in range(4):
      segment = signal[q*quarter_len : (q+1)*quarter_len]
      f, psd = welch(segment, sfreq, nperseg=int(sfreq * 30))
      swa_values.append(np.sum(psd[(f >= 0.5) & (f <= 4)]))
    if swa_values[0] > 0:
      features[f'{ch_name}_SWA_decay_ratio'] = swa_values[-1] / swa_values[0]
  return features

def extract_spo2_features(data, sfreq, ch_names):
  """Extracts SpO2 (Oxygenation) features."""
  features = {}
  spo2_idx = next((i for i, ch in enumerate(ch_names) if ch == 'SPO2'), None)
  if spo2_idx is None: return features
  signal = data[spo2_idx]
  if np.nanmean(signal) < 1.0: signal = signal * 100
  features['SPO2_mean'] = np.nanmean(signal)
  features['SPO2_min'] = np.nanmin(signal)
  features['SPO2_T90'] = np.sum(signal < 90) / (sfreq * 60)
  diff = np.diff(signal)
  drops = np.sum(diff < -3.0) 
  duration_hrs = len(signal) / (sfreq * 3600)
  features['SPO2_ODI_approx'] = drops / duration_hrs if duration_hrs > 0 else 0
  return features

def extract_resp_features(data, sfreq, ch_names):
  """Extracts basic Respiratory features and variability."""
  features = {}
  resp_channels = ['RESP_THORAX', 'RESP_ABDOMEN', 'RESP_AIRFLOW']
  for resp_ch in resp_channels:
    idx = next((i for i, ch in enumerate(ch_names) if ch == resp_ch), None)
    if idx is not None:
      signal = data[idx]
      features[f'{resp_ch}_variance'] = np.var(signal)
      win_size = int(sfreq * 60)
      rates = []
      for start in range(0, len(signal) - win_size, win_size // 2):
        window = signal[start:start+win_size]
        f, psd = welch(window, sfreq)
        valid_f_idx = (f >= 0.1) & (f <= 0.4)
        if np.sum(valid_f_idx) > 0:
          rates.append(f[valid_f_idx][np.argmax(psd[valid_f_idx])])
      if rates:
        features[f'{resp_ch}_rate_mean'] = np.mean(rates)
        features[f'{resp_ch}_rate_std'] = np.std(rates)
        features[f'{resp_ch}_rate_cv'] = np.std(rates) / np.mean(rates) if np.mean(rates) > 0 else 0
  return features

def extract_hrv_features(data, sfreq, ch_names):
  """Extracts HRV features from ECG."""
  features = {}
  ecg_indices = [i for i, ch in enumerate(ch_names) if any(e in ch for e in ['ECG', 'EKG'])]
  if not ecg_indices: return features
  signal = data[ecg_indices[0]]
  diffs = np.diff(signal)
  features['ECG_RMSSD_proxy'] = np.sqrt(np.mean(diffs**2))
  features['ECG_variance'] = np.var(signal)
  return features

def extract_stage_specific_eeg(data, physio_sfreq, ch_names, caisr_data, caisr_sfreq):
  """Extracts EEG features tied to specific sleep stages (e.g. SWA in N3)."""
  features = {}
  if 'stage_caisr' not in caisr_data: return features
  stages = caisr_data['stage_caisr']
  ratio = int(physio_sfreq / caisr_sfreq)
  stages_up = np.repeat(stages, ratio)
  min_len = min(len(stages_up), data.shape[1])
  stages_up = stages_up[:min_len]
  data_trim = data[:, :min_len]
  eeg_indices = [i for i, ch in enumerate(ch_names) if any(e in ch for e in ['F3', 'F4', 'C3', 'C4', 'O1', 'O2'])]
  for idx in eeg_indices:
    ch_name = ch_names[idx]
    signal = data_trim[idx]
    n3_mask = (stages_up == 3)
    if np.sum(n3_mask) > physio_sfreq * 60:
      f, psd = welch(signal[n3_mask], physio_sfreq, nperseg=int(physio_sfreq * 30))
      features[f'{ch_name}_N3_SWA'] = np.sum(psd[(f >= 0.5) & (f <= 4)])
      features[f'{ch_name}_N3_SO'] = np.sum(psd[(f >= 0.1) & (f <= 1.0)])
    n2_mask = (stages_up == 2)
    if np.sum(n2_mask) > physio_sfreq * 60:
      f, psd = welch(signal[n2_mask], physio_sfreq, nperseg=int(physio_sfreq * 30))
      features[f'{ch_name}_N2_Spindle_Power'] = np.sum(psd[(f >= 12) & (f <= 15)])
    wake_mask = (stages_up == 0)
    if np.sum(wake_mask) > physio_sfreq * 60:
      f, psd = welch(signal[wake_mask], physio_sfreq, nperseg=int(physio_sfreq * 30))
      dt = np.sum(psd[(f >= 0.5) & (f <= 8)])
      ab = np.sum(psd[(f >= 8) & (f <= 30)])
      features[f'{ch_name}_Wake_slowing_ratio'] = dt / ab if ab > 0 else 0
  return features

def extract_sleep_architecture(caisr_data, sfreq):
  """Extracts sleep architecture features from CAISR annotations."""
  features = {}
  if 'stage_caisr' not in caisr_data: return features
  stages = caisr_data['stage_caisr']
  total_epochs = len(stages)
  if total_epochs == 0: return features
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
  if not caisr_data: return features
  duration_hrs = len(next(iter(caisr_data.values()))) / (sfreq * 3600)
  if duration_hrs == 0: return features
  if 'arousal_caisr' in caisr_data:
    events = np.diff((caisr_data['arousal_caisr'] > 0).astype(int)) > 0
    features['Arousal_Index'] = np.sum(events) / duration_hrs
  if 'resp_caisr' in caisr_data:
    events = np.diff((caisr_data['resp_caisr'] > 0).astype(int)) > 0
    features['AHI'] = np.sum(events) / duration_hrs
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
  features.update(extract_sleep_dynamics(physio_data, 100, physio_ch_names))
  if caisr_data:
    features.update(extract_sleep_architecture(caisr_data, 2))
    features.update(extract_caisr_probs(caisr_data))
    features.update(extract_caisr_events(caisr_data, 2))
    features.update(extract_stage_specific_eeg(physio_data, 100, physio_ch_names, caisr_data, 2))
  features.update(demographics)
  return features
