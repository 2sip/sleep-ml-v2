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
from pathlib import Path

import numpy as np
from src.annotations import read_caisr_annotations
from src.features import (
    extract_eeg_features,
    extract_spo2_features,
    extract_resp_features,
    extract_stage_specific_eeg,
    extract_sleep_architecture,
    extract_caisr_probs,
    extract_caisr_events,
    extract_demographic_features,
    get_all_features,
)

# Real S0001 CAISR fixture — the orchestrator-verified reference record.  Its
# corrected feature values (Sleep_Efficiency 0.7913, pct_N3 0.0339, AHI 42.87)
# are what master got WRONG (SE 1.0, pct_N3 0.0, AHI 1447) via MNE resampling +
# the transposed stage map; asserting them here pins the PR-4a fix.
_FIXTURE_DIR = Path(__file__).parent / 'fixtures' / 'caisr'
_S0001 = str(_FIXTURE_DIR / 'S0001_11ch_2Hz.edf')


def _native(key_to_array_sfreq):
    """Build a native-rate CAISR dict {label: (np.ndarray, sfreq)} inline."""
    return {k: (np.asarray(a, dtype=float), float(sf))
            for k, (a, sf) in key_to_array_sfreq.items()}


def _make_demo(race='White', ethnicity='Not Hispanic'):
    """Minimal demo dict with required fields for extract_demographic_features."""
    from helper_code import HEADERS
    return {
        HEADERS['age']: 65.0,
        HEADERS['bmi']: 25.0,
        HEADERS['sex']: 'Male',
        HEADERS['race']: race,
        HEADERS['ethnicity']: ethnicity,
    }


class TestExtractEegFeatures(unittest.TestCase):
    def test_extract_eeg_features(self):
        sfreq = 100
        data = np.random.randn(2, 1000)
        # Canonical EEG names after PR-3 exact-match typing (short 'F3'/'C4' no
        # longer match _EEG_CANONICAL = {'F3-M2', 'F4-M1', 'C3-M2', ...}).
        ch_names = ['F3-M2', 'C4-M1']
        features = extract_eeg_features(data, sfreq, ch_names)
        self.assertIn('F3-M2_delta_rel_power', features)
        self.assertIn('C4-M1_slowing_ratio', features)
        self.assertTrue(all(0 <= v <= 1 for k, v in features.items() if 'rel_power' in k))

    def test_no_eeg_channels_returns_empty(self):
        # PR-3 exact-match regression: 'SPO2' contains the substring 'O2' but is
        # NOT in _EEG_CANONICAL, so it must yield no EEG features (the old
        # substring dispatch mis-typed it as EEG). 'ECG' likewise returns {}.
        data = np.random.randn(2, 1000)
        self.assertEqual(extract_eeg_features(data, 100, ['SPO2', 'ECG']), {})


class TestExtractSpo2Features(unittest.TestCase):
    def test_no_spo2_channel_returns_empty(self):
        data = np.random.randn(1, 1000)
        features = extract_spo2_features(data, 100, ['F3-M2'])
        self.assertEqual(features, {})

    def test_spo2_channel_produces_expected_keys(self):
        # PR-5: record must clear the 0.5 h duration guard, else all keys are NaN.
        # sfreq=1, n=3600 → exactly 1 h of finite SpO2.
        sfreq = 1
        n = 3600
        signal = np.full(n, 0.95)  # in [0,1] → rescaled to 95
        data = signal.reshape(1, -1)
        features = extract_spo2_features(data, sfreq, ['SPO2'])
        self.assertIn('SPO2_mean', features)
        self.assertIn('SPO2_min', features)
        self.assertIn('SPO2_T90', features)
        self.assertIn('SPO2_ODI_approx', features)
        # Mean should be ~95 after rescaling
        self.assertAlmostEqual(features['SPO2_mean'], 95.0, places=1)

    def test_spo2_t90_is_fraction_below_90(self):
        # PR-5: T90 is now a duration-invariant FRACTION of finite samples below
        # 90 %, not raw minutes. 360 of 3600 samples < 90 → T90 == 0.10.
        sfreq = 1
        n = 3600
        signal = np.full(n, 0.95)
        signal[:360] = 0.85  # 10 % of samples below 90 after ×100
        data = signal.reshape(1, -1)
        features = extract_spo2_features(data, sfreq, ['SPO2'])
        self.assertGreater(features['SPO2_T90'], 0.0)
        self.assertAlmostEqual(features['SPO2_T90'], 0.10, places=6)
        # A fraction, never minutes: bounded to [0, 1].
        self.assertLessEqual(features['SPO2_T90'], 1.0)

    def test_spo2_odi_nonzero_when_drops_present(self):
        # Realistic smooth trace (flat 95 % baseline with brief 91 % dips), long
        # enough to clear the 0.5 h guard. 3 desaturation drops > 3 points present.
        sfreq = 1
        signal = np.concatenate([
            np.full(1200, 95.0), np.full(30, 91.0),
            np.full(1200, 95.0), np.full(30, 91.0),
            np.full(1200, 95.0), np.full(30, 91.0),
            np.full(1080, 95.0),
        ])  # 4770 samples ≈ 1.3 h; 3 drops > 3 percentage points
        data = signal.reshape(1, -1)
        features = extract_spo2_features(data, sfreq, ['SPO2'])
        # Mean is ~95 → not rescaled (already > 1.0); ODI counts drops per hour.
        self.assertGreater(features['SPO2_ODI_approx'], 0.0)


class TestExtractRespFeatures(unittest.TestCase):
    def test_no_resp_channel_returns_empty(self):
        data = np.random.randn(1, 1000)
        features = extract_resp_features(data, 10, ['SPO2'])
        self.assertEqual(features, {})

    def test_resp_thorax_produces_rate_features(self):
        """PR-9 removed the amplitude {resp}_variance (belt-gain fingerprint).
        The KEPT, amplitude-invariant respiratory RATE features are emitted and
        track the injected breathing frequency."""
        sfreq = 10
        win_size = int(sfreq * 60)  # 600 samples
        n = win_size * 3 + 1  # ensure multiple windows
        t = np.arange(n) / sfreq
        # 0.2 Hz breathing signal — in the valid rate range [0.1, 0.4]
        signal = np.sin(2 * np.pi * 0.2 * t)
        data = signal.reshape(1, -1)
        features = extract_resp_features(data, sfreq, ['RESP_THORAX'])
        # The banned absolute variance must NOT be emitted.
        self.assertNotIn('RESP_THORAX_variance', features)
        self.assertIn('RESP_THORAX_rate_mean', features)
        self.assertIn('RESP_THORAX_rate_std', features)
        self.assertIn('RESP_THORAX_rate_cv', features)
        # Dominant rate should be close to 0.2 Hz (injected frequency)
        self.assertAlmostEqual(features['RESP_THORAX_rate_mean'], 0.2, delta=0.05)


# CAISR stage-code map under test (GROUND_TRUTH.md §10e):
#   1 = N3, 2 = N2, 3 = N1, 4 = REM, 5 = W; anything else (0 or 9) is unscored.
_N3, _N2, _N1, _REM, _W = 1, 2, 3, 4, 5


class TestExtractStageSpecificEeg(unittest.TestCase):
    """New signature: extract_stage_specific_eeg(data, physio_sfreq, ch_names,
    caisr_data) with caisr_data = {label: (array, sfreq)}."""

    def test_missing_stage_key_returns_empty(self):
        data = np.random.randn(1, 3000)
        features = extract_stage_specific_eeg(data, 100, ['C3-M2'], {})
        self.assertEqual(features, {})

    def test_epoch_alignment_and_stage_codes(self):
        """PR-4a masks: each 0.0333 Hz stage label covers 3000 physio samples at
        100 Hz, and the N3 delta ratio is keyed to CODE 1 (not the transposed
        code 3).

        A distinctive delta-band signal is injected ONLY into the code-1 (N3)
        epochs.  If the mask is correct it surfaces as a large N3_delta_rel; if
        the stage codes were transposed the same epochs (relabelled code 3)
        would leave the N3 mask empty and drop the feature entirely.

        PR-9: the emitted feature is the within-stage RATIO C3-M2_N3_delta_rel
        (delta power / N3 total analysed power), a fraction in [0, 1], not the
        old absolute C3-M2_N3_SWA.
        """
        physio_sfreq, stage_sfreq = 100, 1.0 / 30.0
        samples_per_epoch = int(round(physio_sfreq / stage_sfreq))  # 3000
        self.assertEqual(samples_per_epoch, 3000)

        # 4 N3 epochs, then 4 Wake epochs (each mask = 12000 > physio*60 = 6000).
        stages = np.concatenate([np.full(4, _N3), np.full(4, _W)])
        n_physio = len(stages) * samples_per_epoch
        rng = np.random.default_rng(0)
        data = rng.standard_normal((1, n_physio)) * 1e-6
        # Inject a strong 2 Hz (delta) oscillation into the N3 epochs only.
        n3_span = slice(0, 4 * samples_per_epoch)
        t = np.arange(4 * samples_per_epoch) / physio_sfreq
        data[0, n3_span] += np.sin(2 * np.pi * 2.0 * t)

        correct = extract_stage_specific_eeg(
            data, physio_sfreq, ['C3-M2'], _native({'stage_caisr': (stages, stage_sfreq)})
        )
        self.assertIn('C3-M2_N3_delta_rel', correct)
        # A within-stage fraction in [0, 1]; with delta injected into N3 it is the
        # dominant band, so the ratio is large (not merely > 1e-3).
        self.assertGreaterEqual(correct['C3-M2_N3_delta_rel'], 0.0)
        self.assertLessEqual(correct['C3-M2_N3_delta_rel'], 1.0)
        self.assertGreater(correct['C3-M2_N3_delta_rel'], 0.5)

        # Relabel the SAME injected epochs as code 3 (N1). N3 mask (code 1) is now
        # empty -> the N3_delta_rel feature disappears: proof the mask follows the code.
        mislabelled = np.concatenate([np.full(4, _N1), np.full(4, _W)])
        transposed = extract_stage_specific_eeg(
            data, physio_sfreq, ['C3-M2'],
            _native({'stage_caisr': (mislabelled, stage_sfreq)})
        )
        self.assertNotIn('C3-M2_N3_delta_rel', transposed)

    def test_zero_signal_skips_ratio_features_via_total_guard(self):
        """PR-9 guards each within-stage ratio with `if total > 0`. A dead
        (all-zero) EEG channel has zero analysed power in every stage, so N3/N2
        totals are 0 and NO ratio feature is emitted -- no divide-by-zero, no
        spurious 0/0 value. Exercises the false branch of both total guards."""
        physio_sfreq, stage_sfreq = 100, 1.0 / 30.0
        spe = int(round(physio_sfreq / stage_sfreq))  # 3000
        # 4 N3 + 4 N2 epochs, each mask (12000) > physio*60 (6000) so the branch
        # is REACHED; the zero signal then makes total == 0 and the guard skips.
        stages = np.concatenate([np.full(4, _N3), np.full(4, _N2)])
        data = np.zeros((1, len(stages) * spe))
        feats = extract_stage_specific_eeg(
            data, physio_sfreq, ['C3-M2'],
            _native({'stage_caisr': (stages, stage_sfreq)}))
        for absent in ('C3-M2_N3_delta_rel', 'C3-M2_N3_SO_rel', 'C3-M2_N2_sigma_rel'):
            self.assertNotIn(absent, feats)

    def test_no_eeg_channels_returns_empty(self):
        # PR-3 exact-match: 'SPO2' contains the 'O2' substring but is not in
        # _EEG_CANONICAL, so the stage-specific EEG extractor must skip it (and
        # 'ECG'), emitting nothing.
        stages = np.full(300, _N3)
        data = np.zeros((2, 300 * 3000))
        features = extract_stage_specific_eeg(
            data, 100, ['SPO2', 'ECG'], _native({'stage_caisr': (stages, 1.0 / 30.0)})
        )
        self.assertEqual(features, {})


class TestExtractSleepArchitecture(unittest.TestCase):
    """New signature: extract_sleep_architecture(caisr_data)."""

    def test_missing_stage_key_returns_empty(self):
        features = extract_sleep_architecture({})
        self.assertEqual(features, {})

    def test_stage_map_uses_correct_codes_and_excludes_0_and_9(self):
        """The transposition-nailing test.  Counts are all DISTINCT so the
        correct map (1=N3, 5=W) cannot be confused with the old one (3=N3,
        0=W), and BOTH unscored sentinels (0 and 9) are excluded from scored.
        """
        counts = {_N3: 11, _N2: 22, _N1: 33, _REM: 44, _W: 55}
        n_unscored_0, n_unscored_9 = 7, 13
        stages = np.concatenate([np.full(c, code) for code, c in counts.items()]
                                + [np.zeros(n_unscored_0), np.full(n_unscored_9, 9)])
        n_scored = sum(counts.values())  # 165 — must exclude the 20 unscored
        n_sleep = counts[_N3] + counts[_N2] + counts[_N1] + counts[_REM]  # 110

        feats = extract_sleep_architecture(_native({'stage_caisr': (stages, 1.0 / 30.0)}))

        # pct_N3 keyed to CODE 1 (=11), NOT code 3 (=33 -> would be N1's count).
        self.assertAlmostEqual(feats['pct_N3'], 11 / n_scored, places=12)
        # pct_W keyed to CODE 5 (=55), NOT code 0 (=7 unscored).
        self.assertAlmostEqual(feats['pct_W'], 55 / n_scored, places=12)
        self.assertAlmostEqual(feats['pct_N1'], 33 / n_scored, places=12)
        # Denominator excludes 0 and 9: SE and pct sum prove it.
        self.assertAlmostEqual(feats['Sleep_Efficiency'], n_sleep / n_scored, places=12)
        total = sum(feats[f'pct_{s}'] for s in ['W', 'N1', 'N2', 'N3', 'REM'])
        self.assertAlmostEqual(total, 1.0, places=12)
        self.assertAlmostEqual(feats['TST_hours'], n_sleep * 30.0 / 3600.0, places=12)

    def test_real_s0001_corrected_values(self):
        """REGRESSION (master gives SE=1.0, pct_N3=0.0): the native reader + the
        corrected map produce the orchestrator-verified numbers."""
        caisr = read_caisr_annotations(_S0001)
        feats = extract_sleep_architecture(caisr)
        self.assertAlmostEqual(feats['Sleep_Efficiency'], 0.7913, places=4)
        self.assertAlmostEqual(feats['pct_N3'], 0.0339, places=4)
        total = sum(feats[f'pct_{s}'] for s in ['W', 'N1', 'N2', 'N3', 'REM'])
        self.assertAlmostEqual(total, 1.0, places=6)
        self.assertTrue(3.0 < feats['TST_hours'] < 12.0)


class TestExtractCaisrProbs(unittest.TestCase):
    def test_empty_caisr_data_returns_empty(self):
        features = extract_caisr_probs({})
        self.assertEqual(features, {})

    def test_sentinel_is_clipped_out_of_prob_stats(self):
        """A 9.0 unscored sentinel must not leak into mean/std: values are
        clipped to [0, 1] first.  clip(9)=1, so the sentinel cannot pull the
        mean above 1 the way the raw mean (>1) would."""
        vals = np.array([0.1, 0.2, 0.9, 9.0, 9.0])
        features = extract_caisr_probs(_native({'caisr_prob_w': (vals, 1.0 / 30.0)}))
        mean = features['mean_caisr_prob_w']
        self.assertIn('std_caisr_prob_w', features)
        self.assertTrue(0.0 <= mean <= 1.0)
        self.assertAlmostEqual(mean, float(np.mean(np.clip(vals, 0.0, 1.0))), places=12)
        # Proof the clip did something: the raw (unclipped) mean is out of range.
        self.assertGreater(float(np.mean(vals)), 1.0)

    def test_non_prob_keys_are_ignored(self):
        features = extract_caisr_probs(_native({'stage_caisr': (np.zeros(100), 1.0 / 30.0)}))
        self.assertEqual(features, {})


class TestExtractCaisrEvents(unittest.TestCase):
    """New signature: extract_caisr_events(caisr_data); each channel uses its OWN
    native duration (len / sfreq)."""

    def test_empty_dict_returns_empty(self):
        features = extract_caisr_events({})
        self.assertEqual(features, {})

    def test_each_channel_uses_its_own_native_denominator(self):
        """resp @1 Hz and arousal @2 Hz have the SAME array length but different
        durations, so the index denominators must differ per channel."""
        n = 7200  # same length for both channels
        resp = np.zeros(n)      # @1 Hz -> 2 h recording
        for onset in range(700, 11 * 700, 700):   # 10 apnea events (rising edges)
            resp[onset:onset + 5] = 1.0
        arousal = np.zeros(n)   # @2 Hz -> 1 h recording
        for onset in range(1000, 7 * 1000, 1000):  # 6 arousals (rising edges)
            arousal[onset:onset + 5] = 1.0

        feats = extract_caisr_events(_native({
            'resp_caisr': (resp, 1.0),      # duration = 7200/1/3600 = 2 h
            'arousal_caisr': (arousal, 2.0),  # duration = 7200/2/3600 = 1 h
        }))
        # AHI = 10 events / 2 h = 5.0 ; Arousal_Index = 6 / 1 h = 6.0.
        self.assertAlmostEqual(feats['AHI'], 5.0, places=6)
        self.assertAlmostEqual(feats['Arousal_Index'], 6.0, places=6)

    def test_real_s0001_ahi(self):
        """REGRESSION (master gives AHI≈1447 via the file-max denominator): the
        per-channel resp@1 Hz denominator yields the correct ~42.87/h."""
        caisr = read_caisr_annotations(_S0001)
        feats = extract_caisr_events(caisr)
        self.assertAlmostEqual(feats['AHI'], 42.87, places=1)

    def test_missing_event_key_produces_no_feature(self):
        feats = extract_caisr_events(_native({'stage_caisr': (np.zeros(900), 1.0 / 30.0)}))
        self.assertNotIn('Arousal_Index', feats)
        self.assertNotIn('AHI', feats)

    def test_zero_length_event_channel_is_skipped(self):
        """Defensive: a zero-duration channel (empty array) yields no index and
        does not divide by zero — the reader normally prevents this, but the
        feature fn must be safe if called directly."""
        feats = extract_caisr_events(_native({'resp_caisr': (np.array([]), 1.0)}))
        self.assertNotIn('AHI', feats)


class TestExtractDemographicFeatures(unittest.TestCase):
    """PR-7 contract: extract_demographic_features emits ONLY demo_sex_male.

    Race and ethnicity were removed because the metric is age-conditioned AUROC
    and the hidden test site differs from training on ethnicity (all three
    training sites ~90% "Not Hispanic"; test site I0007 0/10 "Not Hispanic",
    70% "Unavailable", p~=6e-10). The model would apply a rare-training-category
    risk to a test set dominated by a category it barely saw. Sex is kept (no
    comparable measured train/test shift). The old _get_standardized_race /
    _get_standardized_ethnicity helpers are deleted, so the prior race/ethnicity
    tests are genuinely obsolete and are replaced by the contract below.
    """

    def test_returns_exactly_sex_male_key(self):
        """The ONLY key emitted is demo_sex_male — even when race/ethnicity are
        populated in the input dict, no other feature is produced."""
        feats = extract_demographic_features(
            _make_demo(race='White', ethnicity='Hispanic'))
        self.assertEqual(set(feats.keys()), {'demo_sex_male'})

    def test_sex_male_encoding(self):
        """demo_sex_male is 1.0 for Male and 0.0 otherwise."""
        from helper_code import HEADERS
        male = _make_demo()
        male[HEADERS['sex']] = 'Male'
        self.assertEqual(
            extract_demographic_features(male)['demo_sex_male'], 1.0)
        for sex in ('Female', 'Unknown', ''):
            demo = _make_demo()
            demo[HEADERS['sex']] = sex
            self.assertEqual(
                extract_demographic_features(demo)['demo_sex_male'], 0.0,
                msg=f'sex={sex!r}')

    def test_no_race_or_ethnicity_key_ever_emitted(self):
        """REGRESSION for the PR-7 removal (fails on master, which emits
        demo_race_white/black/asian and demo_ethnicity_hispanic): NO key
        starting with demo_race or demo_ethnicity may appear, across every
        race/ethnicity input value the old helpers mapped to a positive flag."""
        for race in ('White', 'Black', 'Asian American', 'Native American',
                     'Unknown', ''):
            for eth in ('Hispanic', 'Not Hispanic', 'Unknown', ''):
                feats = extract_demographic_features(
                    _make_demo(race=race, ethnicity=eth))
                offenders = [k for k in feats
                             if k.startswith('demo_race')
                             or k.startswith('demo_ethnicity')]
                self.assertEqual(
                    offenders, [],
                    msg=f'race={race!r} eth={eth!r} emitted {offenders}')


class TestGetAllFeaturesWithCaisr(unittest.TestCase):
    """get_all_features emits CAISR features from the native-rate dict, and
    degrades to physio-only when caisr_data is None — with NO caisr_sfreq arg."""

    def test_with_native_caisr_data_includes_architecture_probs_events(self):
        caisr = read_caisr_annotations(_S0001)
        rng = np.random.default_rng(1)
        physio_data = rng.standard_normal((1, 1000)) * 1e-5
        features = get_all_features(
            physio_data, ['SPO2'], caisr, list(caisr.keys()), _make_demo(),
        )
        # Architecture + probs + events all come from the caisr_data branch.
        self.assertIn('TST_hours', features)
        self.assertIn('Sleep_Efficiency', features)
        self.assertIn('mean_caisr_prob_w', features)
        self.assertIn('AHI', features)
        # Correct value threads through the orchestrator, not just the unit fn.
        self.assertAlmostEqual(features['Sleep_Efficiency'], 0.7913, places=4)

    def test_without_caisr_data_skips_architecture(self):
        rng = np.random.default_rng(2)
        physio_data = rng.standard_normal((1, 1000)) * 1e-5
        features = get_all_features(
            physio_data, ['SPO2'],
            None, [],
            _make_demo(),
        )
        self.assertNotIn('TST_hours', features)
        self.assertNotIn('pct_N3', features)


if __name__ == '__main__':
    unittest.main()
