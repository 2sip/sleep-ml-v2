"""
MIT License

Copyright (c) 2026

This module contains the domain-specific feature engineering logic for sleep analysis.
It extracts spectral, temporal, and algorithmic features from physiological
signals (EEG, ECG, SpO2, Resp) and CAISR annotations.
"""

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import entropy

# Survival variables and identifiers that must never enter the feature vector.
# These columns are present in the raw demographics dict but encode the label
# directly (Time_to_Event) or carry patient/site identity (BidsFolder, SiteID).
_LEAKY_DEMO_COLS = frozenset({
    'Cognitive_Impairment', 'Time_to_Event', 'Time_to_Last_Visit',
    'BidsFolder', 'BDSPPatientID', 'SiteID', 'SessionID',
    'CreationTime', 'Last_Known_Visit_Date',
})

def extract_eeg_features(data, sfreq, ch_names):
  """
  Extracts standard EEG spectral features and Spectral Entropy.
  
  Biomarkers:
  - Relative Power: Percentage of total power in Delta, Theta, Alpha, Sigma, Beta bands.
  - Slowing Ratio: (Delta + Theta) / (Alpha + Beta). A classic marker for neurodegeneration.
  - Spectral Entropy: Measure of signal complexity. Lower entropy is often associated with impairment.
  """
  features = {}
  eeg_indices = [i for i, ch in enumerate(ch_names) if any(e in ch for e in ['F3', 'F4', 'C3', 'C4', 'O1', 'O2'])]
  
  if not eeg_indices:
    return features
    
  for idx in eeg_indices:
    ch_name = ch_names[idx]
    signal = data[idx]
    
    # Calculate Power Spectral Density (PSD) using Welch's method with 30s segments
    f, psd = welch(signal, sfreq, nperseg=int(sfreq * 30))
    
    # Define clinical frequency bands
    bands = {'delta': (0.5, 4), 'theta': (4, 8), 'alpha': (8, 13), 'sigma': (12, 15), 'beta': (15, 30)}
    total_power = np.sum(psd[(f >= 0.5) & (f <= 30)])
    
    for band, (low, high) in bands.items():
      band_power = np.sum(psd[(f >= low) & (f <= high)])
      features[f'{ch_name}_{band}_rel_power'] = band_power / total_power if total_power > 0 else 0
      
    # EEG slowing ratio
    dt = np.sum(psd[(f >= 0.5) & (f <= 8)])
    ab = np.sum(psd[(f >= 8) & (f <= 30)])
    features[f'{ch_name}_slowing_ratio'] = dt / ab if ab > 0 else 0

    # Normalized Spectral Entropy
    if total_power > 0:
      psd_norm = psd[(f >= 0.5) & (f <= 30)] / total_power
      features[f'{ch_name}_spectral_entropy'] = entropy(psd_norm) / np.log(len(psd_norm))
    
  return features

def extract_sleep_dynamics(data, sfreq, ch_names):
  """
  Captures the temporal evolution of sleep (Homeostatic Sleep Pressure).
  
  Biomarker: 
  - SWA Decay Ratio: Ratio of Slow Wave Activity (0.5-4Hz) in the last quarter 
    of the night vs the first quarter. Flattened decay is a marker for poor sleep quality.
  """
  features = {}
  eeg_indices = [i for i, ch in enumerate(ch_names) if any(e in ch for e in ['C3', 'O1'])]
  if not eeg_indices: return features

  # Partition the recording into 4 temporal windows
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
  """
  Extracts oxygenation and desaturation biomarkers.
  
  Biomarkers:
  - T90: Total time spent below 90% oxygen saturation (marker for hypoxia).
  - ODI Approx: Rate of significant drops (>3%) per hour.
  """
  features = {}
  spo2_idx = next((i for i, ch in enumerate(ch_names) if ch == 'SPO2'), None)
  if spo2_idx is None: return features
  signal = data[spo2_idx]
  # Scale normalization
  if np.nanmean(signal) < 1.0: signal = signal * 100
  features['SPO2_mean'] = np.nanmean(signal)
  features['SPO2_min'] = np.nanmin(signal)
  # TODO(Task 7): SPO2_T90 is computed over the full padded signal length rather
  # than the actual (non-padded) recording length. If the EDF was zero-padded to a
  # standard epoch boundary, the denominator includes padding samples which dilutes
  # T90 for shorter recordings. Fixing this requires propagating actual record-length
  # metadata through preprocess_edf; deferred to a follow-up PR.
  features['SPO2_T90'] = np.sum(signal < 90) / (sfreq * 60)
  
  # Calculate desaturation drops
  diff = np.diff(signal)
  drops = np.sum(diff < -3.0) 
  duration_hrs = len(signal) / (sfreq * 3600)
  features['SPO2_ODI_approx'] = drops / duration_hrs if duration_hrs > 0 else 0
  return features

def extract_resp_features(data, sfreq, ch_names):
  """
  Extracts respiratory effort and rate variability (RRV).
  
  Biomarkers:
  - Rate Mean/CV: Physical breathing frequency and its variability.
  """
  features = {}
  resp_channels = ['RESP_THORAX', 'RESP_ABDOMEN', 'RESP_AIRFLOW']
  for resp_ch in resp_channels:
    idx = next((i for i, ch in enumerate(ch_names) if ch == resp_ch), None)
    if idx is not None:
      signal = data[idx]
      features[f'{resp_ch}_variance'] = np.var(signal)
      
      # Use 1-min sliding windows to track instantaneous rate
      win_size = int(sfreq * 60)
      rates = []
      for start in range(0, len(signal) - win_size, win_size // 2):
        window = signal[start:start+win_size]
        f, psd = welch(window, sfreq)
        valid_f_idx = (f >= 0.1) & (f <= 0.4) # Typical human breathing range
        if np.sum(valid_f_idx) > 0:
          rates.append(f[valid_f_idx][np.argmax(psd[valid_f_idx])])
      if rates:
        features[f'{resp_ch}_rate_mean'] = np.mean(rates)
        features[f'{resp_ch}_rate_std'] = np.std(rates)
        features[f'{resp_ch}_rate_cv'] = np.std(rates) / np.mean(rates) if np.mean(rates) > 0 else 0
  return features

def extract_hrv_features(data, sfreq, ch_names):
  """
  Extracts Heart Rate Variability (HRV) metrics.
  
  Biomarkers:
  - RMSSD Proxy: Root mean square of successive differences (proxy for parasympathetic activity).
  """
  features = {}
  ecg_indices = [i for i, ch in enumerate(ch_names) if any(e in ch for e in ['ECG', 'EKG'])]
  if not ecg_indices: return features
  signal = data[ecg_indices[0]]
  diffs = np.diff(signal)
  features['ECG_RMSSD_proxy'] = np.sqrt(np.mean(diffs**2))
  features['ECG_variance'] = np.var(signal)
  return features

def extract_stage_specific_eeg(data, physio_sfreq, ch_names, caisr_data, caisr_sfreq):
  """
  Extracts stage-conditional EEG biomarkers.
  
  Biomarkers:
  - N3 SWA: Slow Wave Activity specifically during deep sleep.
  - N2 Spindle Power: Sigma power (12-15Hz) specifically during N2 sleep.
  - Wake Slowing: EEG slowing markers calculated only during periods of wakefulness.
  """
  features = {}
  if 'stage_caisr' not in caisr_data: return features
  stages = caisr_data['stage_caisr']
  # Synchronize annotation sampling rate (2Hz) with signal rate (100Hz)
  ratio = int(physio_sfreq / caisr_sfreq)
  stages_up = np.repeat(stages, ratio)
  min_len = min(len(stages_up), data.shape[1])
  stages_up = stages_up[:min_len]
  data_trim = data[:, :min_len]
  
  eeg_indices = [i for i, ch in enumerate(ch_names) if any(e in ch for e in ['F3', 'F4', 'C3', 'C4', 'O1', 'O2'])]
  for idx in eeg_indices:
    ch_name = ch_names[idx]
    signal = data_trim[idx]
    
    # Deep Sleep (N3) Markers
    n3_mask = (stages_up == 3)
    if np.sum(n3_mask) > physio_sfreq * 60:
      f, psd = welch(signal[n3_mask], physio_sfreq, nperseg=int(physio_sfreq * 30))
      features[f'{ch_name}_N3_SWA'] = np.sum(psd[(f >= 0.5) & (f <= 4)])
      features[f'{ch_name}_N3_SO'] = np.sum(psd[(f >= 0.1) & (f <= 1.0)])
      
    # Spindle (N2) Markers
    n2_mask = (stages_up == 2)
    if np.sum(n2_mask) > physio_sfreq * 60:
      f, psd = welch(signal[n2_mask], physio_sfreq, nperseg=int(physio_sfreq * 30))
      features[f'{ch_name}_N2_Spindle_Power'] = np.sum(psd[(f >= 12) & (f <= 15)])
      
    # Wakefulness Markers
    wake_mask = (stages_up == 0)
    if np.sum(wake_mask) > physio_sfreq * 60:
      f, psd = welch(signal[wake_mask], physio_sfreq, nperseg=int(physio_sfreq * 30))
      dt = np.sum(psd[(f >= 0.5) & (f <= 8)])
      ab = np.sum(psd[(f >= 8) & (f <= 30)])
      features[f'{ch_name}_Wake_slowing_ratio'] = dt / ab if ab > 0 else 0
  return features

def extract_sleep_architecture(caisr_data, sfreq):
  """Extracts standard sleep macrostructure (Architecture) metrics."""
  features = {}
  if 'stage_caisr' not in caisr_data: return features
  stages = caisr_data['stage_caisr']
  total_epochs = len(stages)
  if total_epochs == 0: return features
  tst_seconds = np.sum(stages > 0) / sfreq
  features['TST_hours'] = tst_seconds / 3600
  features['Sleep_Efficiency'] = np.sum(stages > 0) / total_epochs
  # Percentage of time in each stage (W, N1, N2, N3, REM)
  for s_val, s_name in enumerate(['W', 'N1', 'N2', 'N3', 'REM']):
    features[f'pct_{s_name}'] = np.sum(stages == s_val) / total_epochs
  return features

def extract_caisr_probs(caisr_data):
  """Extracts probability statistics from the CAISR algorithm's internal model."""
  features = {}
  prob_cols = [c for c in caisr_data.keys() if 'caisr_prob' in c]
  for col in prob_cols:
    features[f'mean_{col}'] = np.mean(caisr_data[col])
    features[f'std_{col}'] = np.std(caisr_data[col])
  return features

def extract_caisr_events(caisr_data, sfreq):
  """Extracts index rates for discrete sleep events (Arousals, Apnea, Movements)."""
  features = {}
  if not caisr_data: return features
  duration_hrs = len(next(iter(caisr_data.values()))) / (sfreq * 3600)
  if duration_hrs == 0: return features
  
  event_keys = {'arousal_caisr': 'Arousal_Index', 'resp_caisr': 'AHI', 'limb_caisr': 'PLM_Index'}
  for key, feat_name in event_keys.items():
    if key in caisr_data:
      events = np.diff((caisr_data[key] > 0).astype(int)) > 0
      features[feat_name] = np.sum(events) / duration_hrs
  return features

def _get_standardized_race(data, headers):
  """Maps raw race string to one of: White, Black, Asian, Others, Unavailable."""
  race_raw = str(data.get(headers['race'], '')).lower()
  if any(w in race_raw for w in ['white', 'caucasian']):
    return 'White'
  if any(w in race_raw for w in ['black', 'african american']):
    return 'Black'
  if 'asian' in race_raw:
    return 'Asian'
  unavailable = ['unknown', 'unavailable', 'declined', 'unreported', 'nan',
                 'none', 'not specified', 'prefer not to say']
  if not race_raw.strip() or any(w == race_raw or w in race_raw for w in unavailable):
    return 'Unavailable'
  return 'Others'


def _get_standardized_ethnicity(data, headers):
  """Maps raw ethnicity string to one of: Hispanic, Not Hispanic, Unavailable."""
  ethnic_raw = str(data.get(headers['ethnicity'], '')).lower().strip()
  not_hispanic = ['not hispanic', 'non-hispanic', 'non hispanic', 'not latino', 'non-latino']
  if any(w in ethnic_raw for w in not_hispanic):
    return 'Not Hispanic'
  if 'hispanic' in ethnic_raw or 'latino' in ethnic_raw:
    return 'Hispanic'
  unavailable = ['unknown', 'unavailable', 'declined', 'unreported', 'nan',
                 'none', 'not specified', 'prefer not to say']
  if not ethnic_raw or any(w == ethnic_raw or w in ethnic_raw for w in unavailable):
    return 'Unavailable'
  return 'Unavailable'


def extract_demographic_features(demographics):
  """
  Extracts a safe, explicitly-named set of demographic predictors.

  Only the fields listed here enter the feature vector. Survival variables
  (Time_to_Event, Time_to_Last_Visit), the label (Cognitive_Impairment), and
  all identifiers (SiteID, BidsFolder, SessionID) are never included.

  Uses the typed accessors from helper_code so the extraction logic is not
  duplicated here.
  """
  # Import here to keep src/features.py usable as a standalone module during
  # unit tests that mock helper_code, while still resolving correctly at
  # runtime when the challenge root is on sys.path.
  from helper_code import load_sex, HEADERS

  feats = {}
  feats['demo_sex_male']         = 1.0 if load_sex(demographics) == 'Male' else 0.0

  race = _get_standardized_race(demographics, HEADERS)
  feats['demo_race_white']       = 1.0 if race == 'White' else 0.0
  feats['demo_race_black']       = 1.0 if race == 'Black' else 0.0
  feats['demo_race_asian']       = 1.0 if race == 'Asian' else 0.0

  ethnicity = _get_standardized_ethnicity(demographics, HEADERS)
  feats['demo_ethnicity_hispanic'] = 1.0 if ethnicity == 'Hispanic' else 0.0

  return feats


def get_all_features(physio_data, physio_ch_names, caisr_data, caisr_ch_names,
                     demographics, caisr_sfreq=2):
  """Master function that orchestrates all feature extraction modules.

  Args:
    physio_data: EEG/physio signal array, always resampled to 100 Hz by
      preprocess_edf before this call.
    physio_ch_names: channel names for physio_data.
    caisr_data: dict of CAISR annotation signals keyed by lowercase channel name.
    caisr_ch_names: channel name list matching caisr_data.
    demographics: demographics dict from helper_code.
    caisr_sfreq: actual sample rate of the CAISR annotation EDF in Hz.
      Defaults to 2 for backward compatibility but callers should pass
      a_raw.info['sfreq'] so duration/index arithmetic is correct for EDFs
      not sampled at exactly 2 Hz.
  """
  features = {}
  # Extract from raw signals (physio is always 100 Hz after preprocess_edf)
  features.update(extract_eeg_features(physio_data, 100, physio_ch_names))
  features.update(extract_spo2_features(physio_data, 100, physio_ch_names))
  features.update(extract_resp_features(physio_data, 100, physio_ch_names))
  features.update(extract_hrv_features(physio_data, 100, physio_ch_names))
  features.update(extract_sleep_dynamics(physio_data, 100, physio_ch_names))

  # Extract from CAISR annotations using the actual CAISR sample rate
  if caisr_data:
    features.update(extract_sleep_architecture(caisr_data, caisr_sfreq))
    features.update(extract_caisr_probs(caisr_data))
    features.update(extract_caisr_events(caisr_data, caisr_sfreq))
    features.update(extract_stage_specific_eeg(
        physio_data, 100, physio_ch_names, caisr_data, caisr_sfreq))

  # Include only safe demographic features — never the raw dict.
  features.update(extract_demographic_features(demographics))
  return features
