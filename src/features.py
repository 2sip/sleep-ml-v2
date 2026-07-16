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

# CAISR stage-code semantics (verified against CAISR's own probability-channel
# argmax at all five sites, incl. the test site). The true map is
#   1 = N3, 2 = N2, 3 = N1, 4 = REM, 5 = W.
# The unscored sentinel is 9 at the training sites and 0 at I0007, so it is not
# hardcoded: any code outside {1,2,3,4,5} (including 0 and 9) is treated as
# unscored. All denominators are taken over SCORED epochs, never total epochs.
_STAGE_SCORED = frozenset({1, 2, 3, 4, 5})
_STAGE_SLEEP = frozenset({1, 2, 3, 4})
_STAGE_CODE = {'W': 5, 'N1': 3, 'N2': 2, 'N3': 1, 'REM': 4}

# Canonical EEG channel names for EXACT-match typing. physio_ch_names arrive
# already renamed to canonical form by get_canonical_channels(), so substring
# tests like `'O2' in ch` mis-classified 'SPO2' as an EEG channel and emitted
# spurious SPO2_*_rel_power / SPO2_slowing_ratio features. Exact membership
# structurally prevents that at every EEG dispatch site.
_EEG_CANONICAL = frozenset({'F3-M2', 'F4-M1', 'C3-M2', 'C4-M1', 'O1-M2', 'O2-M1'})
# Central/occipital subset used by extract_sleep_dynamics (C3, O1 only).
_EEG_CANONICAL_C3O1 = frozenset({'C3-M2', 'O1-M2'})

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
  eeg_indices = [i for i, ch in enumerate(ch_names) if ch in _EEG_CANONICAL]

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
  eeg_indices = [i for i, ch in enumerate(ch_names) if ch in _EEG_CANONICAL_C3O1]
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

# SpO2 unit scales seen across sites and the physiological percent window we
# rescale each recording's MEDIAN into. Raw SpO2 arrives on three different
# scales: a fraction (~0.92), already-percent (~97), or a mislabelled-uV
# artifact (~9e-5, S0001 tags SaO2 as 'uV' so MNE applies the uV->V factor).
# Multiplying by 1e6 / 100 / 1 lands each into percent. Scales are tried in
# ascending order so the smallest factor that yields a plausible median wins.
_SPO2_SCALES = (1.0, 100.0, 1e6)
_SPO2_MEDIAN_RANGE = (85.0, 100.0)


def _normalize_spo2_scale(signal):
  """Rescale an SpO2 waveform to percent by inferring its physical scale.

  Uses the median (robust to desaturation dips and any zero-padding tail) to
  pick the multiplier from _SPO2_SCALES that lands the median in the
  physiological percent range. Returns the rescaled signal, or None if no scale
  is plausible (all-NaN input, or a median that no factor brings into range) —
  in which case the caller emits NaN features rather than garbage.

  Placed in the feature layer, not preprocess, so a single code path normalises
  identically for training and inference on the same record, and the cached
  physio signal stays in its raw units.
  """
  finite = signal[np.isfinite(signal)]
  if finite.size == 0:
    return None
  median = float(np.median(finite))
  lo, hi = _SPO2_MEDIAN_RANGE
  for scale in _SPO2_SCALES:
    if lo <= median * scale <= hi:
      return signal * scale
  return None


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
  signal = _normalize_spo2_scale(data[spo2_idx])
  # No plausible scale -> emit NaN for every SpO2 feature (consistent columns)
  # instead of numbers computed on un-normalised / all-NaN data.
  if signal is None:
    return {'SPO2_mean': np.nan, 'SPO2_min': np.nan,
            'SPO2_T90': np.nan, 'SPO2_ODI_approx': np.nan}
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
      # No {resp_ch}_variance: raw-amplitude variance scales with belt gain /
      # site instrumentation and is a site fingerprint, not a biomarker. The
      # respiratory RATE below is amplitude-invariant and is kept.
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

  Intentionally emits nothing yet. The former ECG_RMSSD_proxy and ECG_variance
  were computed on the RAW ECG waveform, not on R-peak-to-R-peak (RR) intervals:
    - RMSSD on raw samples is sqrt(mean(sample_diffs**2)) — a high-frequency
      amplitude statistic, not successive-RR-difference HRV. Meaningless as HRV.
    - Both scaled with amplifier gain (absolute amplitude), so they were site
      fingerprints, not biomarkers.
  Real HRV requires R-peak detection -> RR intervals; that is added in PR-3
  (real R-peak -> RR-interval HRV, or no HRV). Until then, emit no HRV feature.
  """
  return {}

def extract_stage_specific_eeg(data, physio_sfreq, ch_names, caisr_data):
  """
  Extracts stage-conditional EEG biomarkers.

  Biomarkers:
  - N3 SWA: Slow Wave Activity specifically during deep sleep.
  - N2 Spindle Power: Sigma power (12-15Hz) specifically during N2 sleep.
  - Wake Slowing: EEG slowing markers calculated only during periods of wakefulness.

  The stage series is stored at ~0.0333 Hz (one label per 30-s epoch). Each
  label is expanded to cover its full 30-s window at the physio rate
  (physio_sfreq / stage_sfreq samples per epoch) so masks select exactly the
  samples belonging to each stage, using the correct CAISR stage codes.
  """
  features = {}
  if 'stage_caisr' not in caisr_data: return features
  stages, stage_sfreq = caisr_data['stage_caisr']
  # Expand each 30-s epoch label to the physio sampling rate. samples_per_epoch
  # = physio_sfreq / stage_sfreq (e.g. 100 / 0.0333 = 3000 samples per epoch).
  samples_per_epoch = int(round(physio_sfreq / stage_sfreq))
  if samples_per_epoch <= 0: return features
  stages_up = np.repeat(stages, samples_per_epoch)
  min_len = min(len(stages_up), data.shape[1])
  stages_up = stages_up[:min_len]
  data_trim = data[:, :min_len]

  eeg_indices = [i for i, ch in enumerate(ch_names) if ch in _EEG_CANONICAL]
  for idx in eeg_indices:
    ch_name = ch_names[idx]
    signal = data_trim[idx]

    # Deep Sleep (N3) Markers — CAISR code 1 is N3.
    # Emit RELATIVE power (fraction of the stage's own analysed power), never
    # absolute np.sum(psd): an absolute power sum scales with amplifier gain and
    # is a per-site fingerprint. A within-stage ratio cancels that gain.
    n3_mask = (stages_up == _STAGE_CODE['N3'])
    if np.sum(n3_mask) > physio_sfreq * 60:
      f, psd = welch(signal[n3_mask], physio_sfreq, nperseg=int(physio_sfreq * 30))
      n3_total = np.sum(psd[(f >= 0.1) & (f <= 30)])
      if n3_total > 0:
        features[f'{ch_name}_N3_delta_rel'] = np.sum(psd[(f >= 0.5) & (f <= 4)]) / n3_total
        features[f'{ch_name}_N3_SO_rel'] = np.sum(psd[(f >= 0.1) & (f <= 1.0)]) / n3_total

    # Spindle (N2) Markers — CAISR code 2 is N2.
    n2_mask = (stages_up == _STAGE_CODE['N2'])
    if np.sum(n2_mask) > physio_sfreq * 60:
      f, psd = welch(signal[n2_mask], physio_sfreq, nperseg=int(physio_sfreq * 30))
      n2_total = np.sum(psd[(f >= 0.5) & (f <= 30)])
      if n2_total > 0:
        features[f'{ch_name}_N2_sigma_rel'] = np.sum(psd[(f >= 12) & (f <= 15)]) / n2_total

    # Wakefulness Markers — CAISR code 5 is W.
    wake_mask = (stages_up == _STAGE_CODE['W'])
    if np.sum(wake_mask) > physio_sfreq * 60:
      f, psd = welch(signal[wake_mask], physio_sfreq, nperseg=int(physio_sfreq * 30))
      dt = np.sum(psd[(f >= 0.5) & (f <= 8)])
      ab = np.sum(psd[(f >= 8) & (f <= 30)])
      features[f'{ch_name}_Wake_slowing_ratio'] = dt / ab if ab > 0 else 0
  return features

def extract_sleep_architecture(caisr_data):
  """Extracts standard sleep macrostructure (Architecture) metrics.

  Stages are one label per 30-s epoch. Sleep-time and stage percentages are
  computed over SCORED epochs only (codes 1-5); unscored sentinels (0 or 9)
  are excluded from the denominator so they neither inflate TST nor dilute the
  stage fractions. pct_{W,N1,N2,N3,REM} therefore sum to 1 over scored epochs.
  """
  features = {}
  if 'stage_caisr' not in caisr_data: return features
  stages, _ = caisr_data['stage_caisr']
  if len(stages) == 0: return features

  stages_int = np.rint(stages).astype(int)
  scored_mask = np.isin(stages_int, list(_STAGE_SCORED))
  n_scored = int(scored_mask.sum())
  if n_scored == 0: return features

  n_sleep = int(np.isin(stages_int, list(_STAGE_SLEEP)).sum())
  # TST = scored-sleep epochs x 30 s (each epoch is a fixed 30-s window).
  features['TST_hours'] = n_sleep * 30.0 / 3600.0
  features['Sleep_Efficiency'] = n_sleep / n_scored
  # Percentage of time in each stage over scored epochs (sums to 1 over scored).
  for s_name, code in _STAGE_CODE.items():
    features[f'pct_{s_name}'] = int((stages_int == code).sum()) / n_scored
  return features

def extract_caisr_probs(caisr_data):
  """Extracts probability statistics from the CAISR algorithm's internal model.

  The caisr_prob_* channels carry an out-of-range sentinel (9.0 at four sites,
  0.0 at I0007) on unscored epochs. Clip to [0, 1] before computing mean/std so
  the sentinel does not poison the statistics.
  """
  features = {}
  prob_cols = [c for c in caisr_data.keys() if 'caisr_prob' in c]
  for col in prob_cols:
    values, _ = caisr_data[col]
    clipped = np.clip(values, 0.0, 1.0)
    features[f'mean_{col}'] = np.mean(clipped)
    features[f'std_{col}'] = np.std(clipped)
  return features

def extract_caisr_events(caisr_data):
  """Extracts index rates for discrete sleep events (Arousals, Apnea, Movements).

  Each event channel is stored at its own native rate (arousal 2 Hz, resp/limb
  1 Hz), so the recording duration is computed per channel from that channel's
  own length and sampling frequency — there is no single shared sfreq. Each
  index is emitted only if its source channel is present.
  """
  features = {}
  if not caisr_data: return features

  event_keys = {'arousal_caisr': 'Arousal_Index', 'resp_caisr': 'AHI', 'limb_caisr': 'PLM_Index'}
  for key, feat_name in event_keys.items():
    if key not in caisr_data:
      continue
    values, ch_sfreq = caisr_data[key]
    duration_hrs = len(values) / (ch_sfreq * 3600.0)
    if duration_hrs == 0:
      continue
    events = np.diff((values > 0).astype(int)) > 0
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
                     demographics):
  """Master function that orchestrates all feature extraction modules.

  Args:
    physio_data: EEG/physio signal array, always resampled to 100 Hz by
      preprocess_edf before this call.
    physio_ch_names: channel names for physio_data.
    caisr_data: native-rate CAISR annotations — a dict keyed by lowercase
      channel name mapping to a ``(data, sampling_frequency)`` tuple (see
      src.annotations.read_caisr_annotations), or None/empty when no usable
      annotation EDF exists. Each channel carries its own sample rate; there is
      no single scalar CAISR sfreq.
    caisr_ch_names: channel name list (kept for backward-compatible call sites).
    demographics: demographics dict from helper_code.
  """
  features = {}
  # Extract from raw signals (physio is always 100 Hz after preprocess_edf)
  features.update(extract_eeg_features(physio_data, 100, physio_ch_names))
  features.update(extract_spo2_features(physio_data, 100, physio_ch_names))
  features.update(extract_resp_features(physio_data, 100, physio_ch_names))
  features.update(extract_hrv_features(physio_data, 100, physio_ch_names))
  features.update(extract_sleep_dynamics(physio_data, 100, physio_ch_names))

  # Extract from CAISR annotations at each channel's own native rate.
  if caisr_data:
    features.update(extract_sleep_architecture(caisr_data))
    features.update(extract_caisr_probs(caisr_data))
    features.update(extract_caisr_events(caisr_data))
    features.update(extract_stage_specific_eeg(
        physio_data, 100, physio_ch_names, caisr_data))

  # Include only safe demographic features — never the raw dict.
  features.update(extract_demographic_features(demographics))
  return features
