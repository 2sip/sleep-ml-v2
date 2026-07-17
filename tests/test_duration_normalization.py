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

Duration-aware normalization (PR-5).

Before PR-5, ``preprocess_edf`` zero-padded every record to a fixed 8 h window.
Those padded zeros silently corrupted every duration-normalized feature: they
were counted as SpO2 < 90 % (dragging the SpO2 normalizer's median toward 0 so
short records were rejected to all-NaN), diluted per-hour event rates, and filled
whole quarters of the SWA-decay window. PR-5 removed the pad (the record keeps its
TRUE length) and made the duration-sensitive features either duration-invariant
(SPO2_T90 is a FRACTION) or explicitly NaN-guarded below 0.5 h.

This file locks in the resulting contract:

  * TestPadInvariance    -- the pad broke SpO2 (NaN when padded) and the SWA-decay
    quarters (0 when padded); features that do NOT depend on the padded physio
    length are unchanged. This is the direct before/after of the fix.
  * TestSpo2T90Fraction  -- SPO2_T90 is a fraction in [0, 1] that depends only on
    the fraction of finite samples below 90 %, not on record length.
  * TestShortRecordGuards -- both sides of the 0.5 h boundary for the SpO2 block
    and the sleep-architecture block.
  * TestShortRecordEndToEnd -- a genuinely short record whose guarded features are
    NaN still returns a prediction through the trained model (PR-2 lets NaN pass
    and the PR-#30 imputation cascade holds).
"""

import unittest

import numpy as np

from src.features import extract_spo2_features, get_all_features

_PHYSIO_SFREQ = 100
_STAGE_SFREQ = 1.0 / 30.0
_N3, _N2, _N1, _REM, _W = 1, 2, 3, 4, 5


def _build_physio(hours, seed=0):
    """Synthetic multi-channel physio array (EEG x3, RESP, SpO2) of ``hours``.

    EEG carries delta + sigma + noise so band-ratio features are well defined;
    SpO2 is a ~95 % baseline with periodic 88 % desaturations.
    """
    rng = np.random.default_rng(seed)
    n = int(hours * 3600 * _PHYSIO_SFREQ)
    t = np.arange(n) / _PHYSIO_SFREQ
    ch_names = ['F3-M2', 'C3-M2', 'O1-M2', 'RESP_THORAX', 'SPO2']
    rows = []
    for _ in range(3):
        rows.append(np.sin(2 * np.pi * 2.0 * t)
                    + 0.5 * np.sin(2 * np.pi * 13.0 * t)
                    + 0.3 * rng.standard_normal(n))
    rows.append(10.0 + np.sin(2 * np.pi * 0.25 * t)
                + 0.05 * rng.standard_normal(n))
    spo2 = np.full(n, 95.0)
    spo2[::500] = 88.0  # periodic desaturations
    rows.append(spo2)
    return np.vstack(rows).astype(float), ch_names


def _caisr_with_sleep_epochs(n_sleep, n_wake=20):
    """CAISR stage dict with exactly ``n_sleep`` scored-sleep epochs (N2) and
    ``n_wake`` wake epochs. TST = n_sleep * 30 s."""
    stages = np.concatenate([
        np.full(n_sleep, float(_N2)), np.full(n_wake, float(_W))])
    return {'stage_caisr': (stages, _STAGE_SFREQ)}


def _pad_to_hours(data, hours):
    """Zero-pad ``data`` on the right to ``hours`` (reproduces the removed pad)."""
    n = int(hours * 3600 * _PHYSIO_SFREQ)
    if data.shape[1] >= n:
        return data[:, :n]
    pad = np.zeros((data.shape[0], n - data.shape[1]))
    return np.hstack([data, pad])


_SPO2_KEYS = ('SPO2_mean', 'SPO2_min', 'SPO2_T90', 'SPO2_ODI_approx')


class TestPadInvariance(unittest.TestCase):
    """The removed 8 h zero-pad corrupted duration-sensitive features. Compare
    features at the TRUE length against the padded-to-8 h version."""

    def setUp(self):
        # 1 h true record; enough scored-sleep epochs that architecture is finite.
        self.data, self.ch = _build_physio(hours=1.0)
        self.caisr = _caisr_with_sleep_epochs(n_sleep=200)
        keys = list(self.caisr.keys())
        demo = {'Sex': 'Male'}
        self.true_feats = get_all_features(
            self.data, self.ch, self.caisr, keys, demo)
        self.pad_feats = get_all_features(
            _pad_to_hours(self.data, 8.0), self.ch, self.caisr, keys, demo)

    def test_spo2_block_is_nan_when_padded_but_finite_at_true_length(self):
        # The headline of the fix: the pad drove the SpO2 normalizer median to ~0
        # and the block collapsed to all-NaN. At the true length every SpO2
        # feature is finite. NaN(padded) -> finite(true) IS the fix.
        for k in _SPO2_KEYS:
            self.assertTrue(np.isfinite(self.true_feats[k]),
                            f'{k} must be finite at the true length')
            self.assertTrue(np.isnan(self.pad_feats[k]),
                            f'{k} must be NaN once the record is zero-padded')

    def test_swa_decay_ratio_corrupted_by_pad(self):
        # SWA decay = last-quarter / first-quarter SWA power. Padding a 1 h record
        # to 8 h makes the last quarter (6-8 h) entirely zero-pad, so the ratio
        # collapses to exactly 0; at the true length it is a real (nonzero) ratio.
        for ch in ('C3-M2', 'O1-M2'):
            key = f'{ch}_SWA_decay_ratio'
            self.assertIn(key, self.true_feats)
            self.assertGreater(self.true_feats[key], 0.0)
            self.assertEqual(self.pad_feats[key], 0.0,
                             f'{key} must collapse to 0 under the zero-pad')

    def test_features_independent_of_physio_length_are_unchanged(self):
        # Sleep-architecture fractions are derived from the CAISR stage array,
        # which the physio pad never touches -- so they SHOULD be pad-invariant.
        # Assert they match to prove the comparison has a stable control group and
        # the pad's damage is confined to the physio-length-dependent features.
        for k in ('TST_hours', 'Sleep_Efficiency',
                  'pct_N1', 'pct_N2', 'pct_N3', 'pct_REM', 'pct_W'):
            self.assertTrue(np.isfinite(self.true_feats[k]))
            np.testing.assert_allclose(
                self.pad_feats[k], self.true_feats[k], rtol=1e-9, atol=1e-12,
                err_msg=f'{k} should not depend on the padded physio length')


class TestSpo2T90Fraction(unittest.TestCase):
    """SPO2_T90 is a duration-INVARIANT fraction of finite samples below 90 %."""

    def _t90(self, hours, frac_below_90, sfreq=1):
        n = int(hours * 3600 * sfreq)
        n_below = int(round(frac_below_90 * n))
        signal = np.full(n, 95.0)
        signal[:n_below] = 85.0  # below 90 after any accepted scale
        feats = extract_spo2_features(signal.reshape(1, -1), sfreq, ['SPO2'])
        return feats['SPO2_T90']

    def test_t90_equals_fraction_below_90(self):
        # 10 % of finite samples below 90 -> T90 == 0.10 (a fraction, not minutes).
        t90 = self._t90(hours=1.0, frac_below_90=0.10)
        self.assertAlmostEqual(t90, 0.10, places=6)

    def test_t90_is_length_invariant(self):
        # Same fraction, different record length -> same T90. On master (T90 in
        # minutes) the 3 h record would report 3x the 1 h value.
        t90_1h = self._t90(hours=1.0, frac_below_90=0.10)
        t90_3h = self._t90(hours=3.0, frac_below_90=0.10)
        self.assertAlmostEqual(t90_1h, t90_3h, places=6)
        self.assertAlmostEqual(t90_3h, 0.10, places=6)

    def test_t90_bounded_in_unit_interval(self):
        self.assertEqual(self._t90(hours=1.0, frac_below_90=0.0), 0.0)
        self.assertAlmostEqual(
            self._t90(hours=1.0, frac_below_90=1.0), 1.0, places=6)


class TestShortRecordGuards(unittest.TestCase):
    """Both sides of the 0.5 h guard for the SpO2 and architecture blocks."""

    def test_spo2_block_all_nan_below_half_hour(self):
        # 0.4 h of finite SpO2 -> below the guard -> all four keys NaN.
        sfreq = 1
        n = int(0.4 * 3600 * sfreq)
        signal = np.full(n, 95.0)
        feats = extract_spo2_features(signal.reshape(1, -1), sfreq, ['SPO2'])
        self.assertEqual(set(feats), set(_SPO2_KEYS))
        self.assertTrue(all(np.isnan(v) for v in feats.values()))

    def test_spo2_block_finite_at_and_above_half_hour(self):
        # Exactly 0.5 h clears the strict `< 0.5` guard -> finite.
        sfreq = 1
        n = int(0.5 * 3600 * sfreq)  # 1800 samples == 0.5 h
        signal = np.full(n, 95.0)
        feats = extract_spo2_features(signal.reshape(1, -1), sfreq, ['SPO2'])
        self.assertTrue(all(np.isfinite(v) for v in feats.values()))

    def test_architecture_block_all_nan_when_tst_below_half_hour(self):
        # 59 scored-sleep epochs -> TST = 59*30/3600 = 0.4917 h < 0.5 -> NaN.
        data, ch = _build_physio(hours=1.0)
        caisr = _caisr_with_sleep_epochs(n_sleep=59)
        feats = get_all_features(data, ch, caisr, list(caisr), {'Sex': 'Male'})
        for k in ('TST_hours', 'Sleep_Efficiency',
                  'pct_N1', 'pct_N2', 'pct_N3', 'pct_REM', 'pct_W'):
            self.assertTrue(np.isnan(feats[k]), f'{k} must be NaN when TST < 0.5 h')

    def test_architecture_block_finite_at_half_hour_boundary(self):
        # 60 scored-sleep epochs -> TST = 0.5 h exactly -> NOT guarded -> finite.
        data, ch = _build_physio(hours=1.0)
        caisr = _caisr_with_sleep_epochs(n_sleep=60)
        feats = get_all_features(data, ch, caisr, list(caisr), {'Sex': 'Male'})
        self.assertAlmostEqual(feats['TST_hours'], 0.5, places=6)
        for k in ('Sleep_Efficiency', 'pct_N2'):
            self.assertTrue(np.isfinite(feats[k]),
                            f'{k} must be finite at the TST = 0.5 h boundary')


# ---------------------------------------------------------------------------
# End-to-end: a genuinely short record's guarded features are NaN, yet the
# record still scores. Reuse the shipped train/infer harness from the
# missingness suite. NOTE: the real 0.53 h I0007 record referenced in item 5 has
# no *physio* EDF fixture in this repo (only its CAISR annotation EDFs ship), so
# there is no real-EDF branch to run; the synthetic short record below carries
# the item-5 guarantee (guard fires -> NaN -> still scores through run_model).
# ---------------------------------------------------------------------------
from tests.test_missingness_nan import (  # noqa: E402
    _capture_inference_X,
    _train_capturing,
)

# A guarded column that is also label-correlated in the (long-record) training
# set, so it survives ABD selection and is genuinely exercised as NaN at
# inference. Same right-skewed positive distribution proven to survive ABD in
# tests/test_missingness_nan.py.
_GUARDED_COL = 'SPO2_T90'


def _train_dict(rng, label):
    """One training feature dict. Column NAMES match get_all_features output so
    the short inference record reindexes onto them; SPO2_T90 is finite and
    label-correlated here (long training records), NaN at short inference."""
    return {
        'C3-M2_alpha_rel_power': 0.3 + 0.15 * label + rng.normal(0, 0.05),
        'C3-M2_slowing_ratio': 1.0 + 0.5 * label + rng.normal(0, 0.1),
        'C3-M2_spectral_entropy': 0.2 + rng.normal(0, 0.05),
        _GUARDED_COL: float(np.exp(rng.normal(0.5 + 1.2 * label, 0.35))),
    }


def _build_training(n_per_site=12, sites=('S1', 'S2'), seed=0):
    rng = np.random.default_rng(seed)
    X_list, y_list, site_list, age_list = [], [], [], []
    for site in sites:
        for k in range(n_per_site):
            label = k % 2
            X_list.append(_train_dict(rng, label))
            y_list.append(label)
            site_list.append(site)
            age_list.append(65.0 + rng.uniform(-8, 8))
    return X_list, y_list, site_list, age_list


class TestShortRecordEndToEnd(unittest.TestCase):
    def test_short_synthetic_record_still_scores_with_guarded_nan(self):
        import tempfile

        from helper_code import HEADERS

        # 1. REAL guard: a genuinely short synthetic record (0.3 h physio, 56
        #    epochs < 60 sleep) -> SpO2 + architecture blocks come out NaN.
        short_data, ch = _build_physio(hours=0.3, seed=7)
        short_caisr = _caisr_with_sleep_epochs(n_sleep=42, n_wake=14)
        short_feats = get_all_features(
            short_data, ch, short_caisr, list(short_caisr), {'Sex': 'Male'})
        self.assertTrue(np.isnan(short_feats[_GUARDED_COL]),
                        'SpO2 guard must fire on the 0.3 h record')
        self.assertTrue(np.isnan(short_feats['TST_hours']),
                        'architecture guard must fire on < 60 sleep epochs')
        self.assertTrue(np.isfinite(short_feats['C3-M2_alpha_rel_power']),
                        'unguarded EEG features stay finite on the short record')

        # 2. Train on the (long-record-style) set where the guarded column is
        #    finite and label-correlated, so it survives ABD selection.
        collected = _build_training(seed=3)
        with tempfile.TemporaryDirectory() as tmp:
            model_dict, _, data_folder, _ = _train_capturing(tmp, collected)

            robust = model_dict['features']
            self.assertIn(_GUARDED_COL, robust,
                          'precondition: guarded column must survive ABD so the '
                          'NaN-survival path is actually exercised')

            record = {
                HEADERS['bids_folder']: 'sub-000',
                HEADERS['site_id']: 'S1',
                HEADERS['session_id']: 1,
            }
            # 3. Push the REAL short-record features through the model.
            X_final, pred, prob = _capture_inference_X(
                model_dict, record, data_folder, short_feats, age=70)

        # The guarded column reaches the classifier as NaN (not imputed to a
        # finite bound), and a prediction is still returned.
        self.assertTrue(np.isnan(X_final.iloc[0][_GUARDED_COL]),
                        'guarded NaN feature must reach the classifier as NaN')
        self.assertIsInstance(pred, bool)
        self.assertTrue(0.0 <= prob <= 1.0)


if __name__ == '__main__':
    unittest.main()
