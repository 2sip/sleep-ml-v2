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
        ch_names = ['F3', 'C4']
        features = extract_eeg_features(data, sfreq, ch_names)
        self.assertIn('F3_delta_rel_power', features)
        self.assertIn('C4_slowing_ratio', features)
        self.assertTrue(all(0 <= v <= 1 for k, v in features.items() if 'rel_power' in k))

    def test_no_eeg_channels_returns_empty(self):
        # 'SPO2' contains the substring 'O2' which matches the EEG filter, so
        # use 'ECG' which has no EEG-name substrings.
        data = np.random.randn(1, 1000)
        features = extract_eeg_features(data, 100, ['ECG'])
        self.assertEqual(features, {})


class TestExtractSpo2Features(unittest.TestCase):
    def test_no_spo2_channel_returns_empty(self):
        data = np.random.randn(1, 1000)
        features = extract_spo2_features(data, 100, ['F3-M2'])
        self.assertEqual(features, {})

    def test_spo2_channel_produces_expected_keys(self):
        sfreq = 10
        n = 600
        signal = np.full(n, 0.95)  # in [0,1] → rescaled to 95
        data = signal.reshape(1, -1)
        features = extract_spo2_features(data, sfreq, ['SPO2'])
        self.assertIn('SPO2_mean', features)
        self.assertIn('SPO2_min', features)
        self.assertIn('SPO2_T90', features)
        self.assertIn('SPO2_ODI_approx', features)
        # Mean should be ~95 after rescaling
        self.assertAlmostEqual(features['SPO2_mean'], 95.0, places=1)

    def test_spo2_t90_nonzero_when_signal_dips_below_90(self):
        sfreq = 10
        n = 600
        signal = np.full(n, 0.95)
        signal[100:200] = 0.85  # 100 samples below 90 after ×100
        data = signal.reshape(1, -1)
        features = extract_spo2_features(data, sfreq, ['SPO2'])
        # T90 = 100 / (sfreq * 60) = 100/600 > 0
        self.assertGreater(features['SPO2_T90'], 0.0)

    def test_spo2_odi_nonzero_when_drops_present(self):
        sfreq = 10
        n = 600
        signal = np.concatenate([
            np.full(200, 95.0), np.full(5, 91.0), np.full(195, 95.0),
            np.full(5, 91.0), np.full(195, 95.0),
        ])  # 2 drops > 3 percentage points → 2 rising edges in diff
        data = signal.reshape(1, -1)
        features = extract_spo2_features(data, sfreq, ['SPO2'])
        # Mean is ~95 → not rescaled (already > 1.0); ODI counts drops
        self.assertGreater(features['SPO2_ODI_approx'], 0.0)


class TestExtractRespFeatures(unittest.TestCase):
    def test_no_resp_channel_returns_empty(self):
        data = np.random.randn(1, 1000)
        features = extract_resp_features(data, 10, ['SPO2'])
        self.assertEqual(features, {})

    def test_resp_thorax_produces_variance_and_rate(self):
        sfreq = 10
        win_size = int(sfreq * 60)  # 600 samples
        n = win_size * 3 + 1  # ensure multiple windows
        t = np.arange(n) / sfreq
        # 0.2 Hz breathing signal — in the valid rate range [0.1, 0.4]
        signal = np.sin(2 * np.pi * 0.2 * t)
        data = signal.reshape(1, -1)
        features = extract_resp_features(data, sfreq, ['RESP_THORAX'])
        self.assertIn('RESP_THORAX_variance', features)
        self.assertGreater(features['RESP_THORAX_variance'], 0.0)
        self.assertIn('RESP_THORAX_rate_mean', features)
        self.assertIn('RESP_THORAX_rate_cv', features)
        # Dominant rate should be close to 0.2 Hz (injected frequency)
        self.assertAlmostEqual(features['RESP_THORAX_rate_mean'], 0.2, delta=0.05)


class TestExtractStageSpecificEeg(unittest.TestCase):
    def test_missing_stage_key_returns_empty(self):
        data = np.random.randn(1, 1000)
        features = extract_stage_specific_eeg(data, 10, ['C3-M2'], {}, 2)
        self.assertEqual(features, {})

    def test_n3_n2_wake_markers_produced(self):
        # Use low sfreq to keep arrays small.
        physio_sfreq, caisr_sfreq = 10, 2
        ratio = physio_sfreq // caisr_sfreq  # 5
        min_stage_annot = (physio_sfreq * 60) // ratio + 1  # 121 per stage
        n_per_stage = 200  # well above minimum
        stages = np.concatenate([
            np.full(n_per_stage, 3),  # N3
            np.full(n_per_stage, 2),  # N2
            np.full(n_per_stage, 0),  # Wake
        ])
        n_physio = len(stages) * ratio
        rng = np.random.default_rng(0)
        data = rng.standard_normal((1, n_physio)) * 1e-5
        caisr_data = {'stage_caisr': stages}
        features = extract_stage_specific_eeg(
            data, physio_sfreq, ['C3-M2'], caisr_data, caisr_sfreq
        )
        self.assertIn('C3-M2_N3_SWA', features)
        self.assertIn('C3-M2_N2_Spindle_Power', features)
        self.assertIn('C3-M2_Wake_slowing_ratio', features)

    def test_no_eeg_channels_returns_empty(self):
        # 'SPO2' contains 'O2' substring; use 'ECG' which has no EEG channel prefix.
        stages = np.full(300, 3)
        data = np.zeros((1, 300 * 5))
        features = extract_stage_specific_eeg(
            data, 10, ['ECG'], {'stage_caisr': stages}, 2
        )
        self.assertEqual(features, {})


class TestExtractSleepArchitecture(unittest.TestCase):
    def test_missing_stage_key_returns_empty(self):
        features = extract_sleep_architecture({}, 2)
        self.assertEqual(features, {})

    def test_sleep_architecture_keys_and_values(self):
        n_wake, n_n1, n_n2, n_n3, n_rem = 100, 50, 200, 100, 50
        stages = np.concatenate([
            np.zeros(n_wake, dtype=int),
            np.ones(n_n1, dtype=int),
            np.full(n_n2, 2, dtype=int),
            np.full(n_n3, 3, dtype=int),
            np.full(n_rem, 4, dtype=int),
        ])
        caisr_data = {'stage_caisr': stages}
        features = extract_sleep_architecture(caisr_data, sfreq=2)
        self.assertIn('TST_hours', features)
        self.assertIn('Sleep_Efficiency', features)
        for stage in ['W', 'N1', 'N2', 'N3', 'REM']:
            self.assertIn(f'pct_{stage}', features)
        total = sum(features[f'pct_{s}'] for s in ['W', 'N1', 'N2', 'N3', 'REM'])
        self.assertAlmostEqual(total, 1.0, places=10)
        # Sleep efficiency: non-wake / total
        expected_eff = (n_n1 + n_n2 + n_n3 + n_rem) / len(stages)
        self.assertAlmostEqual(features['Sleep_Efficiency'], expected_eff, places=10)


class TestExtractCaisrProbs(unittest.TestCase):
    def test_empty_caisr_data_returns_empty(self):
        features = extract_caisr_probs({})
        self.assertEqual(features, {})

    def test_caisr_prob_keys_produce_mean_std(self):
        vals = np.array([0.1, 0.5, 0.9])
        features = extract_caisr_probs({'alpha_caisr_prob': vals, 'beta_caisr_prob': vals * 0.5})
        self.assertIn('mean_alpha_caisr_prob', features)
        self.assertIn('std_alpha_caisr_prob', features)
        self.assertIn('mean_beta_caisr_prob', features)
        self.assertAlmostEqual(features['mean_alpha_caisr_prob'], 0.5, places=10)

    def test_non_prob_keys_are_ignored(self):
        features = extract_caisr_probs({'stage_caisr': np.zeros(100)})
        self.assertEqual(features, {})


class TestExtractCaisrEvents(unittest.TestCase):
    def test_empty_dict_returns_empty(self):
        features = extract_caisr_events({}, sfreq=2)
        self.assertEqual(features, {})

    def test_arousal_index_computed_correctly(self):
        sfreq = 2
        n = sfreq * 3600  # 1 hour
        # 3 arousal events: 3 rising edges from 0→1
        signal = np.zeros(n)
        for onset in [100, 500, 1000]:
            signal[onset:onset + 10] = 1.0
        features = extract_caisr_events({'arousal_caisr': signal}, sfreq=sfreq)
        self.assertIn('Arousal_Index', features)
        # 3 events / 1 hour = 3.0
        self.assertAlmostEqual(features['Arousal_Index'], 3.0, places=1)

    def test_missing_event_key_produces_no_feature(self):
        n = 2 * 3600
        features = extract_caisr_events({'stage_caisr': np.zeros(n)}, sfreq=2)
        self.assertNotIn('Arousal_Index', features)
        self.assertNotIn('AHI', features)


class TestExtractDemographicFeatures(unittest.TestCase):
    def test_race_white_caucasian(self):
        for race in ['White', 'Caucasian', 'white']:
            feats = extract_demographic_features(_make_demo(race=race))
            self.assertEqual(feats['demo_race_white'], 1.0, msg=f'race={race!r}')

    def test_race_black(self):
        for race in ['Black', 'African American']:
            feats = extract_demographic_features(_make_demo(race=race))
            self.assertEqual(feats['demo_race_black'], 1.0, msg=f'race={race!r}')

    def test_race_asian(self):
        feats = extract_demographic_features(_make_demo(race='Asian American'))
        self.assertEqual(feats['demo_race_asian'], 1.0)

    def test_race_others(self):
        # Neither white/black/asian nor unavailable → 'Others' → all race flags 0
        feats = extract_demographic_features(_make_demo(race='Native American'))
        self.assertEqual(feats['demo_race_white'], 0.0)
        self.assertEqual(feats['demo_race_black'], 0.0)
        self.assertEqual(feats['demo_race_asian'], 0.0)

    def test_race_unavailable(self):
        for race in ['Unknown', 'Unavailable', '', 'Prefer not to say']:
            feats = extract_demographic_features(_make_demo(race=race))
            self.assertEqual(feats['demo_race_white'], 0.0, msg=f'race={race!r}')

    def test_ethnicity_hispanic(self):
        feats = extract_demographic_features(_make_demo(ethnicity='Hispanic'))
        self.assertEqual(feats['demo_ethnicity_hispanic'], 1.0)

    def test_ethnicity_not_hispanic(self):
        for eth in ['Not Hispanic', 'Non-Hispanic', 'non hispanic']:
            feats = extract_demographic_features(_make_demo(ethnicity=eth))
            self.assertEqual(feats['demo_ethnicity_hispanic'], 0.0, msg=f'eth={eth!r}')

    def test_ethnicity_unavailable(self):
        feats = extract_demographic_features(_make_demo(ethnicity='Unknown'))
        self.assertEqual(feats['demo_ethnicity_hispanic'], 0.0)


class TestGetAllFeaturesWithCaisr(unittest.TestCase):
    """Verify that caisr_data triggers the caisr extraction branches."""

    def test_with_caisr_data_includes_architecture_and_probs(self):
        sfreq_physio, sfreq_caisr = 10, 2
        ratio = sfreq_physio // sfreq_caisr
        n_per_stage = 200
        stages = np.concatenate([
            np.full(n_per_stage, 3), np.full(n_per_stage, 2), np.full(n_per_stage, 0),
        ])
        n_physio = len(stages) * ratio
        rng = np.random.default_rng(1)
        physio_data = rng.standard_normal((1, n_physio)) * 1e-5
        caisr_data = {
            'stage_caisr': stages,
            'alpha_caisr_prob': rng.uniform(0, 1, len(stages)),
        }
        features = get_all_features(
            physio_data, ['SPO2'],
            caisr_data, list(caisr_data.keys()),
            _make_demo(),
        )
        # Architecture features come from caisr_data branch
        self.assertIn('TST_hours', features)
        self.assertIn('Sleep_Efficiency', features)
        self.assertIn('mean_alpha_caisr_prob', features)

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
