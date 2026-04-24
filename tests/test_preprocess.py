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

import unittest
import numpy as np
from src.preprocess import normalize_channel_name, apply_filters

class TestPreprocess(unittest.TestCase):
  def test_normalize_channel_name(self):
    self.assertEqual(normalize_channel_name('f3-m2'), 'F3-M2')
    self.assertEqual(normalize_channel_name('F3:M2'), 'F3-M2')
    self.assertEqual(normalize_channel_name(' EMG '), 'EMG')
    
  def test_apply_filters(self):
    sfreq = 100
    data = np.random.randn(1000)
    # Test if it runs without error
    filtered_eeg = apply_filters(data, sfreq, 'EEG')
    self.assertEqual(len(filtered_eeg), len(data))
    
    filtered_ecg = apply_filters(data, sfreq, 'ECG')
    self.assertEqual(len(filtered_ecg), len(data))

if __name__ == '__main__':
  unittest.main()
