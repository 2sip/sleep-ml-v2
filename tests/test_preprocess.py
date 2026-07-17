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
from unittest.mock import patch
import numpy as np
import mne
import pytest

from src.preprocess import (
    normalize_channel_name,
    apply_filters,
    get_canonical_channels,
    _find_needed_picks,
    preprocess_edf,
    _CANONICAL_MAP,
    _COMP_ALIASES,
    _EEG_CANONICAL,
)

# Real EDF for regression tests; skip if not present (CI without dataset).
_SAMPLE_EDF = os.environ.get(
    'SLEEP_ML_SAMPLE_EDF',
    '/Users/tsp/.cache/kagglehub/datasets/physionet/physionetchallenge2026data'
    '/versions/2/training_set/physiological_data/S0001/sub-S0001118139481_ses-1.edf',
)
_HAS_EDF = os.path.exists(_SAMPLE_EDF)


def _make_raw_array(ch_names, sfreq=100.0, n_samples=3600, seed=0):
    """Synthetic MNE RawArray for unit tests (always preloaded)."""
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((len(ch_names), n_samples)) * 1e-5
    info = mne.create_info(ch_names=ch_names, sfreq=float(sfreq), ch_types='eeg')
    return mne.io.RawArray(data, info, verbose=False)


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

    def test_apply_filters_emg(self):
        sfreq = 100
        data = np.random.default_rng(1).standard_normal(5000)
        result = apply_filters(data, sfreq, 'EMG')
        self.assertEqual(len(result), len(data))
        # Filter must alter the signal (EMG 5–49.5 Hz bandpass at 100 Hz)
        self.assertFalse(np.allclose(result, data))

    def test_apply_filters_resp(self):
        sfreq = 100
        # 100 s of signal; RESP filter needs a long signal (0.05 Hz = 20 s period)
        data = np.random.default_rng(2).standard_normal(10000)
        result = apply_filters(data, sfreq, 'RESP')
        self.assertEqual(len(result), len(data))
        # RESP bandpass (0.05–0.35 Hz) must change the signal.
        self.assertFalse(np.allclose(result, data))
        # ...but "changed" is not enough: np.allclose() is False for an all-NaN
        # array too, which is exactly how the RESP all-NaN bug (PR-8) survived
        # this test. Output must be finite and bounded, not merely different.
        # Full coverage of the fix lives in tests/test_resp_filter.py.
        self.assertTrue(np.isfinite(result).all())
        self.assertLessEqual(np.max(np.abs(result)), 5.0 * np.max(np.abs(data)))

    def test_apply_filters_unknown_returns_input_unchanged(self):
        sfreq = 100
        data = np.arange(200, dtype=float)
        result = apply_filters(data, sfreq, 'UNKNOWN_MODALITY')
        np.testing.assert_array_equal(result, data)

    def test_apply_filters_notch_at_high_sfreq(self):
        # Notch filter (lines 76-77) only fires when sfreq > 2*notch_freq.
        # At sfreq=200 both 50 Hz and 60 Hz notches are within Nyquist.
        sfreq = 200
        data = np.random.default_rng(9).standard_normal(4000)
        result = apply_filters(data, sfreq, 'EEG')
        self.assertEqual(len(result), len(data))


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


class TestGetCanonicalChannels(unittest.TestCase):
    def test_direct_match_returns_channel(self):
        # F3-M2 is a direct alias → returned with canonical name
        raw = _make_raw_array(['F3-M2', 'SPO2', 'NOISE'], n_samples=3000, seed=1)
        data, chs = get_canonical_channels(raw)
        self.assertIsNotNone(data)
        self.assertIn('F3-M2', chs)
        self.assertIn('SPO2', chs)
        self.assertNotIn('NOISE', chs)

    def test_differential_path_computes_subtraction(self):
        # Component channels F3 + M2 → differential F3-M2 = F3 - M2
        n = 500
        rng = np.random.default_rng(42)
        f3 = rng.standard_normal(n) * 1e-5
        m2 = rng.standard_normal(n) * 1e-5
        info = mne.create_info(ch_names=['F3', 'M2'], sfreq=100.0, ch_types='eeg')
        raw = mne.io.RawArray(np.vstack([f3, m2]), info, verbose=False)
        data, chs = get_canonical_channels(raw)
        self.assertIsNotNone(data)
        self.assertIn('F3-M2', chs)
        idx = chs.index('F3-M2')
        # Independently derived expectation: the differential is the element-wise difference
        np.testing.assert_allclose(data[idx], f3 - m2, rtol=1e-10)

    def test_no_canonical_channels_returns_none(self):
        raw = _make_raw_array(['WEIRD_A', 'WEIRD_B'], n_samples=100)
        data, chs = get_canonical_channels(raw)
        self.assertIsNone(data)
        self.assertEqual(chs, [])


class TestPreprocessEdfSynthetic(unittest.TestCase):
    """Unit tests for preprocess_edf using a mocked mne.io.read_raw_edf."""

    def test_bad_file_returns_none(self):
        with patch('mne.io.read_raw_edf', side_effect=OSError('no such file')):
            data, chs = preprocess_edf('/no/such/file.edf')
        self.assertIsNone(data)
        self.assertEqual(chs, [])

    def test_fallback_path_no_canonical_channels(self):
        # NOISE channels → _find_needed_picks returns [] → fallback: raw.get_data()
        # This covers lines 138-141 (data is None branch).
        target_sfreq, duration_hrs = 100, 0.01  # 3600 target samples
        target_samples = int(duration_hrs * 3600 * target_sfreq)
        raw = _make_raw_array(['NOISE_A', 'NOISE_B'], sfreq=float(target_sfreq),
                               n_samples=target_samples + 100, seed=3)
        with patch('mne.io.read_raw_edf', return_value=raw):
            data, chs = preprocess_edf('/fake.edf', target_sfreq=target_sfreq,
                                       duration_hrs=duration_hrs)
        self.assertIsNotNone(data)
        self.assertEqual(data.shape[0], 2)
        self.assertEqual(data.shape[1], target_samples)  # cropped to target
        self.assertEqual(chs, ['NOISE_A', 'NOISE_B'])

    def test_crop_path(self):
        # Signal longer than target → output is cropped to exactly target_samples.
        target_sfreq, duration_hrs = 100, 0.01
        target_samples = int(duration_hrs * 3600 * target_sfreq)  # 3600
        raw = _make_raw_array(['THORAX'], sfreq=float(target_sfreq),
                               n_samples=target_samples + 200, seed=4)
        with patch('mne.io.read_raw_edf', return_value=raw):
            data, chs = preprocess_edf('/fake.edf', target_sfreq=target_sfreq,
                                       duration_hrs=duration_hrs)
        self.assertEqual(data.shape[1], target_samples)

    def test_short_record_returns_true_length_not_padded(self):
        # PR-5 contract (regression): a record SHORTER than the duration window is
        # returned at its TRUE length, NOT zero-padded up to target_samples. On
        # master this padded to target_samples; here the output must equal the
        # input length so downstream features stay duration-aware.
        target_sfreq, duration_hrs = 100, 0.01
        target_samples = int(duration_hrs * 3600 * target_sfreq)  # 3600
        input_samples = target_samples - 200  # 3400: shorter than the window
        raw = _make_raw_array(['THORAX'], sfreq=float(target_sfreq),
                               n_samples=input_samples, seed=5)
        with patch('mne.io.read_raw_edf', return_value=raw):
            data, chs = preprocess_edf('/fake.edf', target_sfreq=target_sfreq,
                                       duration_hrs=duration_hrs)
        # True length preserved; NOT grown to the padded target.
        self.assertEqual(data.shape[1], input_samples)
        self.assertLess(data.shape[1], target_samples)
        # No zero-pad tail was appended (the corrupting behaviour PR-5 removed).
        self.assertFalse(np.all(data[:, -200:] == 0.0))

    def test_ecg_filter_branch(self):
        # ECG channel → fallback path (not in _CANONICAL_MAP) → ECG filter executed.
        # Covers `elif 'ECG' in ch_name` branch in preprocess_edf.
        target_sfreq, duration_hrs = 100, 0.01
        target_samples = int(duration_hrs * 3600 * target_sfreq)
        raw = _make_raw_array(['ECG', 'NOISE'], sfreq=float(target_sfreq),
                               n_samples=target_samples, seed=6)
        with patch('mne.io.read_raw_edf', return_value=raw):
            data, chs = preprocess_edf('/fake.edf', target_sfreq=target_sfreq,
                                       duration_hrs=duration_hrs)
        self.assertIsNotNone(data)
        self.assertIn('ECG', chs)

    def test_emg_filter_branch(self):
        # EMG channel → fallback path → EMG filter executed.
        # Covers `elif 'EMG' in ch_name` branch in preprocess_edf.
        target_sfreq, duration_hrs = 100, 0.01
        target_samples = int(duration_hrs * 3600 * target_sfreq)
        raw = _make_raw_array(['EMG1', 'NOISE'], sfreq=float(target_sfreq),
                               n_samples=target_samples, seed=7)
        with patch('mne.io.read_raw_edf', return_value=raw):
            data, chs = preprocess_edf('/fake.edf', target_sfreq=target_sfreq,
                                       duration_hrs=duration_hrs)
        self.assertIsNotNone(data)
        self.assertIn('EMG1', chs)

    def test_resp_filter_branch(self):
        # THORAX → canonical RESP_THORAX → RESP filter branch executed.
        # Covers `elif 'RESP' in ch_name` in the filter loop.
        target_sfreq, duration_hrs = 100, 0.01
        target_samples = int(duration_hrs * 3600 * target_sfreq)
        raw = _make_raw_array(['THORAX'], sfreq=float(target_sfreq),
                               n_samples=target_samples, seed=8)
        with patch('mne.io.read_raw_edf', return_value=raw):
            data, chs = preprocess_edf('/fake.edf', target_sfreq=target_sfreq,
                                       duration_hrs=duration_hrs)
        self.assertIsNotNone(data)
        self.assertIn('RESP_THORAX', chs)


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
            if ch_name in _EEG_CANONICAL:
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
