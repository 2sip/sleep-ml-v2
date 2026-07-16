"""
MIT License

Copyright (c) 2026

Unit tests for advanced sleep biomarkers (Entropy, Decay, HRV).
"""

import unittest
import numpy as np
from src.features import extract_eeg_features, extract_sleep_dynamics, extract_hrv_features

class TestBiomarkers(unittest.TestCase):
  
  def test_spectral_entropy(self):
    sfreq = 100
    # Case 1: Pure Sine Wave (Low Entropy)
    t = np.linspace(0, 10, 10*sfreq)
    signal = np.sin(2 * np.pi * 10 * t)
    data = np.array([signal])
    # Canonical EEG name required after PR-3 exact-match typing (short 'F3'
    # no longer matches _EEG_CANONICAL = {'F3-M2', ...}).
    features = extract_eeg_features(data, sfreq, ['F3-M2'])
    low_entropy = features['F3-M2_spectral_entropy']

    # Case 2: White Noise (High Entropy)
    noise = np.random.randn(10*sfreq)
    data_noise = np.array([noise])
    features_noise = extract_eeg_features(data_noise, sfreq, ['F3-M2'])
    high_entropy = features_noise['F3-M2_spectral_entropy']
    
    self.assertLess(low_entropy, high_entropy)
    self.assertTrue(0 <= high_entropy <= 1)

  def test_swa_decay(self):
    sfreq = 100
    # Create signal where SWA (1Hz) decays by half
    t = np.linspace(0, 4000, 4000*sfreq)
    # High amplitude at start, low at end
    env = np.linspace(1.0, 0.1, len(t))
    signal = env * np.sin(2 * np.pi * 1 * t)
    data = np.array([signal])

    # Canonical name required after PR-3 exact-match typing; extract_sleep_dynamics
    # uses the C3/O1 subset _EEG_CANONICAL_C3O1 = {'C3-M2', 'O1-M2'}.
    features = extract_sleep_dynamics(data, sfreq, ['O1-M2'])
    decay = features['O1-M2_SWA_decay_ratio']
    self.assertLess(decay, 1.0)
    self.assertGreater(decay, 0)

  def test_hrv_emits_nothing_until_real_rr_intervals(self):
    """PR-9: extract_hrv_features is intentionally a no-op.

    The former ECG_RMSSD_proxy / ECG_variance were computed on the RAW ECG
    waveform (not R-peak-to-R-peak intervals): they were high-frequency
    amplitude statistics that scaled with amplifier gain -- site fingerprints,
    not HRV. Real RR-interval HRV arrives in PR-3. Until then the function
    emits {} regardless of the input signal.
    """
    sfreq = 100
    # Constant signal and high-variability signal alike yield no features.
    data_const = np.array([np.ones(1000)])
    self.assertEqual(extract_hrv_features(data_const, sfreq, ['ECG']), {})

    data_var = np.array([np.random.randn(1000)])
    self.assertEqual(extract_hrv_features(data_var, sfreq, ['ECG']), {})

    # And no ECG channel present -> still {} (no crash on missing ECG).
    self.assertEqual(extract_hrv_features(data_var, sfreq, ['F3']), {})

if __name__ == '__main__':
  unittest.main()
