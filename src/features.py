"""
MIT License

Copyright (c) 2026

This module contains the domain-specific feature engineering logic for sleep analysis.
It extracts spectral, temporal, and algorithmic features from physiological
signals (EEG, ECG, SpO2, Resp) and CAISR annotations.
"""

import numpy as np
import pandas as pd
from scipy.signal import welch, butter, filtfilt, iirnotch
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
  finite = signal[np.isfinite(signal)]
  # Guard very short recordings: rates/fractions over < 0.5 h are unreliable.
  # (The 8 h zero-pad was removed in the preprocess step, so len(signal) is now
  # the true recording length.)
  duration_hrs = len(signal) / (sfreq * 3600)
  if finite.size == 0 or duration_hrs < 0.5:
    return {'SPO2_mean': np.nan, 'SPO2_min': np.nan,
            'SPO2_T90': np.nan, 'SPO2_ODI_approx': np.nan}
  features['SPO2_mean'] = np.mean(finite)
  features['SPO2_min'] = np.min(finite)
  # T90 as a duration-invariant FRACTION of valid time below 90% (not raw minutes),
  # over finite samples only — so it no longer scales with recording length or the
  # former zero-pad.
  features['SPO2_T90'] = np.sum(finite < 90) / finite.size
  # Desaturation drops per hour over the TRUE recording duration.
  drops = np.sum(np.diff(signal) < -3.0)
  features['SPO2_ODI_approx'] = drops / duration_hrs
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
  tst_hours = n_sleep * 30.0 / 3600.0
  arch_keys = ['TST_hours', 'Sleep_Efficiency'] + \
      [f'pct_{s_name}' for s_name in _STAGE_CODE]
  # Guard very short recordings: under 0.5 h of scored sleep the macrostructure
  # is unreliable. Emit NaN for the whole block (consistent columns) rather than
  # a spuriously precise number.
  if tst_hours < 0.5:
    return {k: np.nan for k in arch_keys}
  features['TST_hours'] = tst_hours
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

def extract_transition_dynamics(caisr_data):
  """Sleep-stage TRANSITION / fragmentation dynamics from stage_caisr.

  Pure label-math on the stage series (montage/gain/reference-free, available at
  every site including the test source), and genuinely new: the existing pipeline
  emits only static stage percentages, never the temporal dynamics. Sleep
  instability/fragmentation rises in prodromal neurodegeneration.

  All rates are per-hour-of-sleep so they do not scale with recording length.
  Bouts are runs of the same scored stage; unscored epochs (codes 0/9) break the
  temporal sequence and are dropped, so a transition is only counted between two
  consecutive SCORED epochs.
  """
  keys = ['transitions_per_hr', 'wake_transitions_per_hr', 'transition_entropy',
          'n_rem_periods', 'n_awakenings',
          'bout_mean_W', 'bout_mean_N1', 'bout_mean_N2', 'bout_mean_N3', 'bout_mean_REM',
          'bout_cv_W', 'bout_cv_N1', 'bout_cv_N2', 'bout_cv_N3', 'bout_cv_REM',
          # v2 additions (positive-trend on LOSO; mechanistically montage-free):
          # sleep-onset/REM latencies, specific pathological transition rates, and
          # first-vs-second-half wake fraction (circadian sleep instability).
          'sol_epochs', 'rem_latency', 'wake_frac_1st', 'wake_frac_2nd',
          'tr_N2_W_per_hr', 'tr_REM_W_per_hr', 'tr_N3_W_per_hr',
          'tr_N2_N1_per_hr', 'tr_N2_REM_per_hr']
  features = {k: np.nan for k in keys}
  if 'stage_caisr' not in caisr_data:
    return {}
  stages, _ = caisr_data['stage_caisr']
  stages_int = np.rint(np.asarray(stages)).astype(int)
  scored = stages_int[np.isin(stages_int, list(_STAGE_SCORED))]
  # Under ~0.5 h of scored epochs (60 epochs) dynamics are unreliable.
  if scored.size < 60:
    return features

  # Latencies use the FULL stage sequence (position matters): epochs from record
  # start to first sleep, and first-sleep to first REM.
  sleep_pos = np.where(np.isin(stages_int, list(_STAGE_SLEEP)))[0]
  if sleep_pos.size:
    features['sol_epochs'] = float(sleep_pos[0])
    rem_pos = np.where(stages_int == _STAGE_CODE['REM'])[0]
    if rem_pos.size and rem_pos[0] > sleep_pos[0]:
      features['rem_latency'] = float(rem_pos[0] - sleep_pos[0])
  # First- vs second-half wake fraction over scored epochs (circadian instability).
  half = scored.size // 2
  features['wake_frac_1st'] = float((scored[:half] == _STAGE_CODE['W']).mean())
  features['wake_frac_2nd'] = float((scored[half:] == _STAGE_CODE['W']).mean())

  sleep_hours = int(np.isin(scored, list(_STAGE_SLEEP)).sum()) * 30.0 / 3600.0
  if sleep_hours <= 0:
    return features

  changes = scored[1:] != scored[:-1]
  n_trans = int(changes.sum())
  features['transitions_per_hr'] = n_trans / sleep_hours
  # Transitions INTO wake (code 5) per hour of sleep — fragmentation/arousability.
  into_wake = int(((scored[1:] == _STAGE_CODE['W']) & changes).sum())
  features['wake_transitions_per_hr'] = into_wake / sleep_hours
  features['n_awakenings'] = float(into_wake)

  # Specific clinically-meaningful transition rates per hour of sleep (v2):
  # arousability out of consolidated sleep (N2->W, REM->W, N3->W) and shallowing/
  # early-REM pressure (N2->N1, N2->REM).
  for a, b, nm in [(2, 5, 'N2_W'), (4, 5, 'REM_W'), (1, 5, 'N3_W'),
                   (2, 3, 'N2_N1'), (2, 4, 'N2_REM')]:
    features[f'tr_{nm}_per_hr'] = int(((scored[:-1] == a) & (scored[1:] == b)).sum()) / sleep_hours

  # Shannon entropy of the transition-type distribution (which from->to pairs
  # occur), normalized to [0,1] by log(#observed pair types). Higher = less
  # stereotyped, more disorganized cycling.
  if n_trans > 0:
    pairs = scored[:-1][changes] * 10 + scored[1:][changes]
    _, counts = np.unique(pairs, return_counts=True)
    p = counts / counts.sum()
    h = -np.sum(p * np.log(p))
    features['transition_entropy'] = float(h / np.log(len(p))) if len(p) > 1 else 0.0

  # Number of distinct REM periods (proxy for NREM-REM ultradian cycles).
  rem = (scored == _STAGE_CODE['REM']).astype(int)
  features['n_rem_periods'] = float(np.sum(np.diff(rem) == 1) + (rem[0] == 1))

  # Per-stage bout-length statistics (bout = consecutive same-stage epochs * 30 s).
  boundaries = np.flatnonzero(np.diff(scored)) + 1
  seg_stages = scored[np.concatenate(([0], boundaries))]
  seg_lens = np.diff(np.concatenate(([0], boundaries, [scored.size]))) * 30.0
  for s_name, code in _STAGE_CODE.items():
    lens = seg_lens[seg_stages == code]
    if lens.size > 0:
      m = float(np.mean(lens))
      features[f'bout_mean_{s_name}'] = m
      features[f'bout_cv_{s_name}'] = float(np.std(lens) / m) if m > 0 else 0.0
  return features


def extract_softprob_microstructure(caisr_data):
  """Soft-probability microstructure from caisr_prob_{n1,n2,n3,r,w}.

  Distinct from the existing extract_caisr_probs (which emits only per-channel
  mean/std). Here we treat the five per-epoch stage probabilities as a
  distribution and measure (a) staging AMBIGUITY via per-epoch entropy and (b)
  temporal INSTABILITY via epoch-to-epoch Jensen-Shannon divergence. Ambiguous /
  unstable automated staging is a montage-robust proxy for degraded NREM
  grapho-elements. Pure label-math; gain/montage-free; available at every site.
  """
  keys = ['softprob_entropy_mean', 'softprob_entropy_p90', 'softprob_ambig_frac',
          'softprob_js_mean', 'softprob_js_p90']
  features = {k: np.nan for k in keys}
  prob_keys = ['caisr_prob_n1', 'caisr_prob_n2', 'caisr_prob_n3',
               'caisr_prob_r', 'caisr_prob_w']
  if not all(k in caisr_data for k in prob_keys):
    return {}
  cols = [np.clip(np.asarray(caisr_data[k][0], dtype=float), 0.0, 1.0) for k in prob_keys]
  n = min(len(c) for c in cols)
  if n < 60:
    return features
  P = np.stack([c[:n] for c in cols], axis=1)  # [n_epochs, 5]
  # Keep only epochs the model actually scored (some prob mass), renormalize to a
  # proper distribution per epoch.
  row_sum = P.sum(axis=1)
  keep = row_sum > 1e-6
  P = P[keep] / row_sum[keep, None]
  if P.shape[0] < 60:
    return features

  eps = 1e-12
  ent = -np.sum(P * np.log(P + eps), axis=1) / np.log(5)  # per-epoch entropy in [0,1]
  features['softprob_entropy_mean'] = float(np.mean(ent))
  features['softprob_entropy_p90'] = float(np.percentile(ent, 90))
  features['softprob_ambig_frac'] = float(np.mean(ent > 0.5))

  # Jensen-Shannon divergence between consecutive epochs (temporal instability).
  A, B = P[:-1], P[1:]
  M = 0.5 * (A + B)
  def _kl(x, y):
    return np.sum(x * (np.log(x + eps) - np.log(y + eps)), axis=1)
  js = 0.5 * _kl(A, M) + 0.5 * _kl(B, M)
  js = js / np.log(2)  # normalize to [0,1]
  features['softprob_js_mean'] = float(np.mean(js))
  features['softprob_js_p90'] = float(np.percentile(js, 90))
  return features


def _resp_event_epoch_mask(airflow, air_sfreq, n_epochs, epoch_sec=30, drop_frac=0.4):
  """Per-epoch boolean: True where a respiratory event (airflow envelope drop
  >drop_frac vs a local 2-min baseline) contaminates the epoch. Computed IDENTICALLY
  at every site from RAW airflow/effort (never CAISR resp, which is absent at the
  test source) so REM-atonia cleaning is symmetric train/test. Returns all-False if
  airflow is unusable."""
  mask = np.zeros(n_epochs, dtype=bool)
  if airflow is None or air_sfreq <= 0:
    return mask
  a = np.abs(np.asarray(airflow, dtype=float))
  spe = int(round(epoch_sec * air_sfreq))
  if spe <= 0:
    return mask
  # per-epoch envelope (mean rectified), local 2-min (4-epoch each side) baseline
  ep_env = np.array([np.nanmean(a[i*spe:(i+1)*spe]) if a[i*spe:(i+1)*spe].size else np.nan
                     for i in range(min(n_epochs, len(a)//spe))])
  for i in range(len(ep_env)):
    lo = max(0, i-4); hi = min(len(ep_env), i+5)
    base = np.nanmedian(ep_env[lo:hi])
    if np.isfinite(base) and base > 0 and np.isfinite(ep_env[i]) and ep_env[i] < (1-drop_frac)*base:
      mask[i] = True
  return mask


def extract_rswa(emg_1d, emg_sfreq, stage_caisr, resp_event_mask=None):
  """REM-without-atonia (RSWA) from chin EMG — the RBD/synucleinopathy prodrome
  marker. All features are within-recording RATIOS / relative-threshold counts
  (gain-invariant: EDF units are unreliable). REM/N2 epochs from CAISR stage codes
  4/2. REM epochs flagged by resp_event_mask (raw-airflow respiratory events) are
  excluded to kill OSA/CPAP pseudo-RSWA. NaN (consistent columns) when chin EMG or
  REM is insufficient."""
  keys = ['REM_tonic_ratio', 'REM_phasic_burst_rate', 'REM_tone_spread']
  features = {k: np.nan for k in keys}
  if emg_1d is None or emg_sfreq is None or emg_sfreq <= 0 or stage_caisr is None:
    return features
  emg = np.asarray(emg_1d, dtype=float)
  emg = np.nan_to_num(emg, nan=0.0, posinf=0.0, neginf=0.0)
  if emg.size < emg_sfreq * 60:
    return features
  nyq = emg_sfreq / 2.0
  hi = min(95.0, nyq - 1.0)
  if hi <= 10.0:
    return features
  try:
    b, a = butter(4, [10.0/nyq, hi/nyq], btype='band')
    x = filtfilt(b, a, emg)
    for f0 in (50.0, 60.0):
      if f0 < nyq:
        bn, an = iirnotch(f0/nyq, 30.0)
        x = filtfilt(bn, an, x)
  except Exception:
    return features
  rect = np.abs(x)

  stages = np.rint(np.asarray(stage_caisr)).astype(int)
  spe = int(round(30 * emg_sfreq))  # EMG samples per 30-s epoch
  if spe <= 0:
    return features
  n_ep = min(len(stages), len(rect) // spe)
  if n_ep < 2:
    return features

  # 3-s RMS windows tagged by their epoch's stage; drop REM epochs with resp events.
  w = int(round(3 * emg_sfreq))
  rem_rms, n2_rms = [], []
  for e in range(n_ep):
    st = stages[e]
    if st == 4 and resp_event_mask is not None and e < len(resp_event_mask) and resp_event_mask[e]:
      continue  # respiratory-event-contaminated REM epoch
    if st not in (2, 4):
      continue
    seg = rect[e*spe:(e+1)*spe]
    rms = [np.sqrt(np.mean(seg[s:s+w]**2)) for s in range(0, len(seg)-w+1, w)]
    (rem_rms if st == 4 else n2_rms).extend(rms)
  rem_rms = np.array(rem_rms); n2_rms = np.array(n2_rms)
  if rem_rms.size < 10 or n2_rms.size < 10:
    return features

  features['REM_tonic_ratio'] = float(np.median(rem_rms) / (np.median(n2_rms) + 1e-9))
  p10, p90 = np.percentile(rem_rms, [10, 90])
  features['REM_tone_spread'] = float(p90 / (p10 + 1e-9))
  # phasic bursts: 3-s REM windows exceeding k x (REM 5th-pct baseline), per REM min.
  baseline = np.percentile(rem_rms, 5)
  n_burst = int(np.sum(rem_rms > 4.0 * (baseline + 1e-9)))
  rem_minutes = rem_rms.size * 3.0 / 60.0
  features['REM_phasic_burst_rate'] = float(n_burst / rem_minutes) if rem_minutes > 0 else np.nan
  return features


def extract_demographic_features(demographics):
  """
  Extracts a safe, explicitly-named set of demographic predictors.

  Only the fields listed here enter the feature vector. Survival variables
  (Time_to_Event, Time_to_Last_Visit), the label (Cognitive_Impairment), and
  all identifiers (SiteID, BidsFolder, SessionID) are never included.

  Race and ethnicity are deliberately EXCLUDED. The metric is age-conditioned
  AUROC and the hidden sites differ from training: measured, all three training
  sites are ~90% "Not Hispanic" while the test site I0007 is 0/10 "Not Hispanic"
  and 70% "Unavailable" (p ~= 6e-10 under the training rate). ABD's site-ban is
  structurally blind to this because it only measures site-predictability ACROSS
  TRAINING SITES, where ethnicity looks invariant. Whatever CI risk the model
  attaches to a rare training category would then be applied to most of the test
  set. Sex is retained (no comparable measured train/test shift).

  Uses the typed accessors from helper_code so the extraction logic is not
  duplicated here.
  """
  # Import here to keep src/features.py usable as a standalone module during
  # unit tests that mock helper_code, while still resolving correctly at
  # runtime when the challenge root is on sys.path.
  from helper_code import load_sex

  feats = {}
  feats['demo_sex_male'] = 1.0 if load_sex(demographics) == 'Male' else 0.0
  return feats


def get_all_features(physio_data, physio_ch_names, caisr_data, caisr_ch_names,
                     demographics, emg_native=None, resp_event_mask=None):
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
    # New (Step-0) montage/gain-free CAISR dynamics — genuinely untried families.
    features.update(extract_transition_dynamics(caisr_data))
    features.update(extract_softprob_microstructure(caisr_data))

  # RSWA (REM-without-atonia) from native-rate chin EMG (read outside this pure
  # function, via emg_native=(emg_1d, sfreq)). REM epochs from CAISR stage; guarded
  # so records without chin EMG or CAISR degrade to NaN (not a crash).
  if emg_native is not None and caisr_data and 'stage_caisr' in caisr_data:
    features.update(extract_rswa(emg_native[0], emg_native[1],
                                 caisr_data['stage_caisr'][0], resp_event_mask))

  # Include only safe demographic features — never the raw dict.
  features.update(extract_demographic_features(demographics))

  # Per-block validity masks (0/1). Computed over the base features above, at
  # both train and inference, so a clean record and a degraded test record with
  # the same missing block get identical masks. Lazy import to match the
  # path-robust helper_code pattern used elsewhere in this module.
  try:
    from src.degradation import compute_validity_masks
  except ImportError:
    from degradation import compute_validity_masks
  features.update(compute_validity_masks(features))
  return features
