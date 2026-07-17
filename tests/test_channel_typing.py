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

PR-3 channel-identity correctness tests. Four guards:

  1. Exact-match EEG typing -- 'SPO2' (which contains the 'O2' substring) must
     get NO EEG filtering and NO EEG spectral features at every dispatch site
     (preprocess filter loop, extract_eeg_features, extract_sleep_dynamics,
     extract_stage_specific_eeg); a canonical EEG channel still does.
  2. Airflow priority (issue #31) -- _find_needed_picks (selective load) and
     get_canonical_channels (full load) must resolve the SAME physical channel
     when several candidates for one canonical target are present.
  3. New RESP aliases -- RESPITRACE CHEST/THORACIC -> RESP_THORAX,
     RESPITRACE ABDOM -> RESP_ABDOMEN, NASAL -> RESP_AIRFLOW.
  4. SpO2 unit normalizer -- _normalize_spo2_scale lands the median in [85, 100]
     across the three measured scales, rejects an absurd median to NaN, and
     never crashes on all-NaN input; extract_spo2_features emits exactly the
     four SpO2 keys in both the accepted and rejected cases (consistent columns).
"""

import unittest
from unittest.mock import patch

import mne
import numpy as np

from src.features import (
    _EEG_CANONICAL as _FEAT_EEG_CANONICAL,
    _normalize_spo2_scale,
    extract_eeg_features,
    extract_sleep_dynamics,
    extract_spo2_features,
    extract_stage_specific_eeg,
)
from src.preprocess import (
    _CANONICAL_MAP,
    _EEG_CANONICAL,
    _find_needed_picks,
    apply_filters,
    get_canonical_channels,
    preprocess_edf,
)

# The exact set of SpO2 feature keys extract_spo2_features must always emit,
# whether the scale is accepted (real values) or rejected (all NaN). Callers
# concatenate feature dicts into a fixed-column matrix, so the key set must not
# depend on the input.
_SPO2_KEYS = {'SPO2_mean', 'SPO2_min', 'SPO2_T90', 'SPO2_ODI_approx'}


def _make_raw(ch_names, data, sfreq=100.0):
    """Preloaded MNE RawArray from an explicit (n_channels, n_samples) array."""
    info = mne.create_info(ch_names=ch_names, sfreq=float(sfreq), ch_types='eeg')
    return mne.io.RawArray(np.asarray(data, dtype=float), info, verbose=False)


def _canonical_resolution(ch_names):
    """Map each resolved canonical target -> the source physical index it used.

    Builds a raw whose channel ``i`` is the constant ``float(i)`` so the value
    returned by get_canonical_channels for a direct-alias target identifies the
    exact physical channel full-load selected. Differential targets are skipped
    (their row is base-ref, not a single index).
    """
    n = 256
    data = np.vstack([np.full(n, float(i)) for i in range(len(ch_names))])
    raw = _make_raw(ch_names, data)
    resolved_data, names = get_canonical_channels(raw)
    mapping = {}
    if resolved_data is None:
        return mapping
    for name in names:
        if '-' in name:  # differential (base - ref): not a single source index
            continue
        row = resolved_data[names.index(name)]
        mapping[name] = int(round(float(row[0])))
    return mapping


class TestExactMatchEegTyping(unittest.TestCase):
    """'SPO2' must never be typed as EEG at any dispatch site (kills 'O2' in 'SPO2')."""

    def test_spo2_gets_no_eeg_spectral_features(self):
        data = np.random.default_rng(0).standard_normal((2, 3000))
        feats = extract_eeg_features(data, 100, ['SPO2', 'C3-M2'])
        # The canonical EEG channel is analysed...
        self.assertIn('C3-M2_delta_rel_power', feats)
        # ...but SPO2 contributes nothing spectral.
        self.assertEqual([k for k in feats if k.startswith('SPO2')], [])

    def test_no_spurious_spo2_spectral_keys_ever_emitted(self):
        """The specific keys the old substring path produced must never appear."""
        data = np.random.default_rng(1).standard_normal((1, 3000))
        feats = extract_eeg_features(data, 100, ['SPO2'])
        for banned in ('SPO2_delta_rel_power', 'SPO2_theta_rel_power',
                       'SPO2_alpha_rel_power', 'SPO2_sigma_rel_power',
                       'SPO2_beta_rel_power', 'SPO2_slowing_ratio',
                       'SPO2_spectral_entropy'):
            self.assertNotIn(banned, feats)
        self.assertEqual(feats, {})

    def test_sleep_dynamics_ignores_spo2(self):
        # extract_sleep_dynamics uses the C3/O1 subset; SPO2 must not slip in.
        data = np.random.default_rng(2).standard_normal((2, 12000))
        feats = extract_sleep_dynamics(data, 100, ['SPO2', 'O1-M2'])
        self.assertIn('O1-M2_SWA_decay_ratio', feats)
        self.assertEqual([k for k in feats if k.startswith('SPO2')], [])

    def test_stage_specific_ignores_spo2(self):
        stages = np.full(8, 1)  # 8 N3 epochs -> mask exceeds sfreq*60
        data = np.zeros((2, len(stages) * 3000))
        # Inject delta into the EEG (index 1) N3 epochs only.
        t = np.arange(data.shape[1]) / 100.0
        data[1] += np.sin(2 * np.pi * 2.0 * t)
        caisr = {'stage_caisr': (stages.astype(float), 1.0 / 30.0)}
        feats = extract_stage_specific_eeg(data, 100, ['SPO2', 'C3-M2'], caisr)
        self.assertIn('C3-M2_N3_delta_rel', feats)
        self.assertEqual([k for k in feats if k.startswith('SPO2')], [])

    def test_spo2_is_not_eeg_filtered_in_preprocess(self):
        """A constant SpO2 trace survives preprocess unfiltered. The EEG 0.1 Hz
        high-pass would annihilate the DC level (-> ~0); no filter keeps it ~95.
        Proves 'SPO2' is not routed through the EEG bandpass despite 'O2 in SPO2'.
        """
        sfreq, duration_hrs = 100, 0.01
        target = int(duration_hrs * 3600 * sfreq)
        raw = _make_raw(['SPO2'], np.full((1, target), 95.0), sfreq=sfreq)
        with patch('mne.io.read_raw_edf', return_value=raw):
            out, chs = preprocess_edf('/fake.edf', target_sfreq=sfreq,
                                      duration_hrs=duration_hrs)
        self.assertEqual(chs, ['SPO2'])
        # Unfiltered constant stays ~95; an EEG high-pass would push the mean to 0.
        self.assertAlmostEqual(float(np.mean(out[0])), 95.0, places=3)
        # Sanity: the EEG filter WOULD have destroyed the DC (guards the test).
        eeg_filtered = apply_filters(np.full(target, 95.0), sfreq, 'EEG')
        self.assertLess(abs(float(np.mean(eeg_filtered))), 1.0)

    def test_eeg_canonical_sets_match_across_modules(self):
        # preprocess and features must agree on what counts as an EEG channel.
        self.assertEqual(_EEG_CANONICAL, _FEAT_EEG_CANONICAL)


class TestAirflowPriorityIssue31(unittest.TestCase):
    """Selective load and full load must select the identical physical channel."""

    def test_find_needed_picks_selects_priority_airflow(self):
        # RESP_AIRFLOW alias priority: AIRFLOW > ... > CFLOW > ... > PTAF.
        ch_names = ['CFLOW', 'AIRFLOW', 'PTAF']
        picks = _find_needed_picks(ch_names)
        self.assertEqual(picks, [1], 'must pick AIRFLOW (index 1) by priority')

    def test_selective_and_full_agree_on_airflow(self):
        ch_names = ['CFLOW', 'AIRFLOW', 'PTAF']
        full = _canonical_resolution(ch_names)
        self.assertEqual(full['RESP_AIRFLOW'], 1)  # full load resolves AIRFLOW
        self.assertIn(full['RESP_AIRFLOW'], _find_needed_picks(ch_names))

    def test_selective_and_full_resolve_identical_channel_property(self):
        """For every direct-alias canonical target with >=2 candidates present,
        the index full-load (get_canonical_channels) resolves must be among the
        indices selective-load (_find_needed_picks) picks -- the #31 invariant.
        """
        # A record with multiple candidates for airflow, abdomen, and SpO2.
        ch_names = ['CFLOW', 'AIRFLOW', 'PTAF', 'ABDOMEN', 'ABD', 'SPO2', 'SAO2']
        picks = set(_find_needed_picks(ch_names))
        resolved = _canonical_resolution(ch_names)
        ch_upper = [c.upper() for c in ch_names]
        checked = 0
        for target, aliases in _CANONICAL_MAP.items():
            if '-' in target:
                continue
            present = [a for a in aliases if a in ch_upper]
            if len(present) < 2:
                continue
            self.assertIn(target, resolved)
            self.assertIn(resolved[target], picks,
                          f'{target}: full-load index {resolved[target]} not in '
                          f'selective picks {sorted(picks)}')
            checked += 1
        self.assertGreaterEqual(checked, 2, 'property must exercise real cases')


class TestRespAliases(unittest.TestCase):
    """New PR-3 RESP aliases resolve to the correct canonical channels."""

    def test_alias_resolves_to_target(self):
        cases = [
            ('RESPITRACE CHEST', 'RESP_THORAX'),
            ('THORACIC', 'RESP_THORAX'),
            ('RESPITRACE ABDOM', 'RESP_ABDOMEN'),
            ('NASAL', 'RESP_AIRFLOW'),
        ]
        for alias, target in cases:
            with self.subTest(alias=alias, target=target):
                resolved = _canonical_resolution([alias, 'NOISE'])
                self.assertIn(target, resolved)
                self.assertEqual(resolved[target], 0)  # the alias is channel 0

    def test_full_respitrace_montage_resolves_all_three(self):
        resolved = _canonical_resolution(
            ['RESPITRACE CHEST', 'RESPITRACE ABDOM', 'NASAL'])
        self.assertEqual(resolved.get('RESP_THORAX'), 0)
        self.assertEqual(resolved.get('RESP_ABDOMEN'), 1)
        self.assertEqual(resolved.get('RESP_AIRFLOW'), 2)

    def test_nasal_does_not_capture_a_non_airflow_channel(self):
        # Exact-match guard: 'NASAL' must not grab the thorax/abdomen belts.
        resolved = _canonical_resolution(
            ['RESPITRACE CHEST', 'RESPITRACE ABDOM', 'NASAL'])
        # NASAL is the only airflow candidate -> RESP_AIRFLOW == its index (2),
        # never the belt indices 0/1.
        self.assertEqual(resolved['RESP_AIRFLOW'], 2)
        # And with NO airflow channel present, RESP_AIRFLOW must be absent, not
        # silently attached to a belt.
        no_airflow = _canonical_resolution(['RESPITRACE CHEST', 'RESPITRACE ABDOM'])
        self.assertNotIn('RESP_AIRFLOW', no_airflow)


class TestSpo2Normalizer(unittest.TestCase):
    """_normalize_spo2_scale and extract_spo2_features unit-scale handling."""

    def test_measured_scales_land_in_physiological_range(self):
        # The three unit scales seen across sites: uV-mistag (x1e6), fraction
        # (x100), already-percent (x1).
        for name, median in [('microvolt', 9.4e-5), ('fraction', 0.92),
                             ('percent', 97.25)]:
            with self.subTest(scale=name, median=median):
                rng = np.random.default_rng(3)
                # Small dispersion so the median stays the deciding statistic.
                signal = median + rng.standard_normal(2000) * (median * 1e-3)
                out = _normalize_spo2_scale(signal)
                self.assertIsNotNone(out, f'median {median} should be recoverable')
                self.assertTrue(85.0 <= float(np.median(out)) <= 100.0)

    def test_absurd_median_is_rejected(self):
        self.assertIsNone(_normalize_spo2_scale(np.full(500, 5000.0)))

    def test_all_nan_input_returns_none_without_crashing(self):
        self.assertIsNone(_normalize_spo2_scale(np.full(500, np.nan)))

    def test_negative_and_zero_are_rejected(self):
        # A zeroed / negative trace has no plausible SpO2 scale.
        self.assertIsNone(_normalize_spo2_scale(np.zeros(500)))

    # All four use sfreq=1, n=3600 (1 h) so the tested behaviour is the SCALE
    # decision, not the PR-5 short-record (< 0.5 h) duration guard.
    def test_extract_spo2_emits_exactly_four_keys_when_accepted(self):
        signal = np.full(3600, 0.95)  # fraction -> x100 -> 95 %
        feats = extract_spo2_features(signal.reshape(1, -1), 1, ['SPO2'])
        self.assertEqual(set(feats), _SPO2_KEYS)
        self.assertAlmostEqual(feats['SPO2_mean'], 95.0, places=1)
        self.assertTrue(all(np.isfinite(v) for v in feats.values()))

    def test_extract_spo2_emits_exactly_four_nan_keys_when_rejected(self):
        signal = np.full(3600, 5000.0)  # no scale lands in [85, 100]
        feats = extract_spo2_features(signal.reshape(1, -1), 1, ['SPO2'])
        # Consistent columns: same four keys, all NaN (not a different/empty set).
        self.assertEqual(set(feats), _SPO2_KEYS)
        self.assertTrue(all(np.isnan(v) for v in feats.values()))

    def test_extract_spo2_all_nan_signal_emits_four_nan_keys(self):
        signal = np.full(3600, np.nan)
        feats = extract_spo2_features(signal.reshape(1, -1), 1, ['SPO2'])
        self.assertEqual(set(feats), _SPO2_KEYS)
        self.assertTrue(all(np.isnan(v) for v in feats.values()))

    def test_microvolt_scale_threads_through_extract(self):
        # End-to-end: a uV-tagged SaO2 trace (~9.4e-5) is rescaled to percent.
        signal = np.full(3600, 9.4e-5)
        feats = extract_spo2_features(signal.reshape(1, -1), 1, ['SPO2'])
        self.assertEqual(set(feats), _SPO2_KEYS)
        self.assertAlmostEqual(feats['SPO2_mean'], 94.0, places=1)


if __name__ == '__main__':
    unittest.main()
