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
import unittest
import numpy as np
import mne

from src.preprocess import (
    normalize_channel_name,
    apply_filters,
    _find_needed_picks,
    preprocess_edf,
    _CANONICAL_MAP,
    _COMP_ALIASES,
)

# Real EDF for regression tests; skip if not present (CI without dataset).
_SAMPLE_EDF = os.environ.get(
    'SLEEP_ML_SAMPLE_EDF',
    '/Users/tsp/.cache/kagglehub/datasets/physionet/physionetchallenge2026data'
    '/versions/2/training_set/physiological_data/S0001/sub-S0001118139481_ses-1.edf',
)
_HAS_EDF = os.path.exists(_SAMPLE_EDF)


class TestNormalize(unittest.TestCase):
    def test_normalize_channel_name(self):
        self.assertEqual(normalize_channel_name('f3-m2'), 'F3-M2')
        self.assertEqual(normalize_channel_name('F3:M2'), 'F3-M2')
        self.assertEqual(normalize_channel_name(' EMG '), 'EMG')


class TestApplyFilters(unittest.TestCase):
    def test_apply_filters(self):
        sfreq = 100
        data = np.random.randn(1000)
        self.assertEqual(len(apply_filters(data, sfreq, 'EEG')), len(data))
        self.assertEqual(len(apply_filters(data, sfreq, 'ECG')), len(data))


class TestFindNeededPicks(unittest.TestCase):
    def test_direct_canonical_channel_matched(self):
        ch_names = ['F3-M2', 'C3-M2', 'EMG1', 'ECG', 'SPO2', 'UNUSED_CHAN']
        picks = _find_needed_picks(ch_names)
        # F3-M2 -> index 0, C3-M2 -> index 1, SPO2 -> index 4
        self.assertIn(0, picks)
        self.assertIn(1, picks)
        self.assertIn(4, picks)
        # UNUSED_CHAN should not appear
        self.assertNotIn(5, picks)

    def test_differential_channel_both_halves_included(self):
        # When component channels exist AND both halves of a pair are present,
        # both indices appear in picks.
        # F3+M2 → F3-M2 pair complete; C3+M2 → C3-M2 pair complete.
        # M1 is NOT picked: no F4/C4/O2 present, so no complete pair uses M1.
        ch_names = ['F3', 'M2', 'C3', 'M1', 'NOISE']
        picks = _find_needed_picks(ch_names)
        self.assertIn(0, picks)  # F3 — base of F3-M2
        self.assertIn(1, picks)  # M2 — ref of F3-M2 and C3-M2
        self.assertIn(2, picks)  # C3 — base of C3-M2
        self.assertNotIn(3, picks)  # M1 — no complete pair (F4/C4/O2 absent)

    def test_no_canonical_channels_returns_empty(self):
        # Channels with no recognizable names → selective loading not applied.
        ch_names = ['RANDOM_A', 'RANDOM_B', 'RANDOM_C']
        picks = _find_needed_picks(ch_names)
        self.assertEqual(picks, [])

    def test_result_is_sorted(self):
        ch_names = ['SPO2', 'F3-M2', 'C3-M2']
        picks = _find_needed_picks(ch_names)
        self.assertEqual(picks, sorted(picks))

    def test_subset_of_total_channels(self):
        # With 20 channels where only 5 are canonical, picks should be fewer than total.
        filler = [f'CHAN_{i}' for i in range(15)]
        ch_names = ['F3-M2', 'C3-M2', 'SPO2', 'RESP_THORAX', 'RESP_AIRFLOW'] + filler
        picks = _find_needed_picks(ch_names)
        self.assertLess(len(picks), len(ch_names))

    def test_partial_differential_pair_not_picked(self):
        # Only one half of a differential pair present: do NOT pick it.
        # If we picked F3 alone (no M2), get_canonical_channels would return None
        # and the fallback raw.get_data() would see only [F3] instead of all channels.
        ch_names = ['F3', 'NOISE_A', 'NOISE_B']  # F3 but no M2/A2/REF
        picks = _find_needed_picks(ch_names)
        self.assertEqual(picks, [], 'Partial differential component must not be picked')

    def test_complete_differential_pair_both_picked(self):
        # Both halves present: pick both (differential can be formed).
        ch_names = ['F3', 'M2', 'NOISE']
        picks = _find_needed_picks(ch_names)
        self.assertIn(0, picks)  # F3
        self.assertIn(1, picks)  # M2


@unittest.skipUnless(_HAS_EDF, 'Sample EDF not present; set SLEEP_ML_SAMPLE_EDF to enable')
class TestPreprocessEdfRegression(unittest.TestCase):
    """Regression: selective loading (preload=False + pick) must produce identical
    output to the old full-load path (preload=True, no pick).

    The old path is reconstructed inline so we don't need to keep dead code in
    production; this test is the safety net for the refactor.
    """

    @classmethod
    def setUpClass(cls):
        cls.new_data, cls.new_chs = preprocess_edf(_SAMPLE_EDF)

        # Old path: preload=True, no selective pick, same downstream logic.
        import mne
        from src.preprocess import get_canonical_channels, apply_filters, normalize_channel_name
        raw = mne.io.read_raw_edf(_SAMPLE_EDF, preload=True, verbose=False)
        orig_sfreq = raw.info['sfreq']
        data, ch_names = get_canonical_channels(raw)
        target_sfreq, duration_hrs = 100, 8
        if data is None:
            raw.resample(target_sfreq)
            data = raw.get_data()
            ch_names = [normalize_channel_name(ch) for ch in raw.ch_names]
        else:
            info = mne.create_info(ch_names=ch_names, sfreq=orig_sfreq, ch_types='eeg')
            raw_std = mne.io.RawArray(data, info, verbose=False)
            raw_std.resample(target_sfreq)
            data = raw_std.get_data()
        for i, ch_name in enumerate(ch_names):
            if any(eeg in ch_name for eeg in ['F3', 'F4', 'C3', 'C4', 'O1', 'O2']):
                data[i] = apply_filters(data[i], target_sfreq, 'EEG')
            elif 'RESP' in ch_name:
                data[i] = apply_filters(data[i], target_sfreq, 'RESP')
            elif 'EKG' in ch_name or 'ECG' in ch_name:
                data[i] = apply_filters(data[i], target_sfreq, 'ECG')
            elif 'EMG' in ch_name or 'CHIN' in ch_name:
                data[i] = apply_filters(data[i], target_sfreq, 'EMG')
        target_samples = int(duration_hrs * 3600 * target_sfreq)
        if data.shape[1] > target_samples:
            data = data[:, :target_samples]
        else:
            data = np.pad(data, ((0, 0), (0, max(0, target_samples - data.shape[1]))), mode='constant')
        cls.old_data, cls.old_chs = data, ch_names

    def test_channel_names_identical(self):
        self.assertEqual(self.new_chs, self.old_chs)

    def test_data_shape_identical(self):
        self.assertEqual(self.new_data.shape, self.old_data.shape)

    def test_data_values_identical(self):
        # Selective pick vs full load should produce numerically identical arrays.
        np.testing.assert_array_equal(
            self.new_data, self.old_data,
            err_msg='Selective channel loading changed data values — refactor is broken',
        )

    def test_new_path_does_not_return_none(self):
        self.assertIsNotNone(self.new_data)
        self.assertGreater(len(self.new_chs), 0)


if __name__ == '__main__':
    unittest.main()
