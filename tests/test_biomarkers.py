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
    features = extract_eeg_features(data, sfreq, ['F3'])
    low_entropy = features['F3_spectral_entropy']
    
    # Case 2: White Noise (High Entropy)
    noise = np.random.randn(10*sfreq)
    data_noise = np.array([noise])
    features_noise = extract_eeg_features(data_noise, sfreq, ['F3'])
    high_entropy = features_noise['F3_spectral_entropy']
    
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
    
    features = extract_sleep_dynamics(data, sfreq, ['O1'])
    decay = features['O1_SWA_decay_ratio']
    self.assertLess(decay, 1.0)
    self.assertGreater(decay, 0)

  def test_hrv_rmssd(self):
    sfreq = 100
    # Case 1: Constant signal (Zero RMSSD)
    data_const = np.array([np.ones(1000)])
    feats_const = extract_hrv_features(data_const, sfreq, ['ECG'])
    self.assertEqual(feats_const['ECG_RMSSD_proxy'], 0)
    
    # Case 2: High variability
    data_var = np.array([np.random.randn(1000)])
    feats_var = extract_hrv_features(data_var, sfreq, ['ECG'])
    self.assertGreater(feats_var['ECG_RMSSD_proxy'], 0)

if __name__ == '__main__':
  unittest.main()
