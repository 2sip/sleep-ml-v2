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

CAISR channel-name casing regression tests.

MNE reads EDF signal labels in the file's native case.  CAISR annotation
EDFs from the competition use uppercase labels (STAGE_CAISR, AROUSAL_CAISR,
…).  All feature-extraction functions check lowercase literals.  Without the
.lower() normalisation in team_code.py the mismatch silently produces empty
feature dicts — no exception, no warning, just missing features.

These tests pin that contract so a future refactor can't regress it.
"""

import numpy as np
import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest

_REAL_EXISTS = os.path.exists


def _edf_exists(path):
    """Return True only for .edf paths; delegate everything else to the real
    os.path.exists so that MNE's matplotlib/matplotlibrc lookup is unaffected."""
    if isinstance(path, str) and path.lower().endswith('.edf'):
        return True
    return _REAL_EXISTS(path)


# ---------------------------------------------------------------------------
# 1. Document the silent-failure mode — feature functions require lowercase
# ---------------------------------------------------------------------------

class TestFeatureFunctionsRequireLowercaseKeys:
    """Specification: every CAISR feature function checks lowercase key literals.
    Passing uppercase keys must silently return {}.  This is the contract that
    makes the .lower() normalisation in team_code.py load-bearing.
    """

    def _make_stages(self, n=7200):
        stages = np.zeros(n, dtype=int)
        stages[1800:3600] = 3  # N3
        stages[3600:5400] = 2  # N2
        stages[5400:7200] = 4  # REM
        return stages

    def test_extract_sleep_architecture_uppercase_returns_empty(self):
        from src.features import extract_sleep_architecture
        result = extract_sleep_architecture({'STAGE_CAISR': self._make_stages()}, sfreq=2)
        assert result == {}, (
            "extract_sleep_architecture must return {} for uppercase key STAGE_CAISR; "
            "it checks 'stage_caisr' (lowercase)"
        )

    def test_extract_sleep_architecture_lowercase_returns_features(self):
        from src.features import extract_sleep_architecture
        result = extract_sleep_architecture({'stage_caisr': self._make_stages()}, sfreq=2)
        assert 'TST_hours' in result
        assert 'Sleep_Efficiency' in result

    def test_extract_stage_specific_eeg_uppercase_returns_empty(self):
        from src.features import extract_stage_specific_eeg
        stages = self._make_stages(n=7200)
        physio = np.random.default_rng(0).standard_normal((1, 7200 * 50)) * 1e-5
        result = extract_stage_specific_eeg(
            physio, 100, ['C3-M2'], {'STAGE_CAISR': stages}, 2
        )
        assert result == {}

    def test_extract_stage_specific_eeg_lowercase_returns_features(self):
        from src.features import extract_stage_specific_eeg
        stages = self._make_stages(n=7200)
        physio = np.random.default_rng(0).standard_normal((1, 7200 * 50)) * 1e-5
        result = extract_stage_specific_eeg(
            physio, 100, ['C3-M2'], {'stage_caisr': stages}, 2
        )
        assert 'C3-M2_N3_SWA' in result

    def test_extract_caisr_probs_uppercase_returns_empty(self):
        from src.features import extract_caisr_probs
        vals = np.array([0.1, 0.5, 0.9])
        # 'CAISR_PROB' does not contain the substring 'caisr_prob'
        result = extract_caisr_probs({'AROUSAL_CAISR_PROB': vals})
        assert result == {}

    def test_extract_caisr_probs_lowercase_returns_features(self):
        from src.features import extract_caisr_probs
        vals = np.array([0.1, 0.5, 0.9])
        result = extract_caisr_probs({'arousal_caisr_prob': vals})
        assert 'mean_arousal_caisr_prob' in result

    def test_extract_caisr_events_uppercase_key_not_matched(self):
        from src.features import extract_caisr_events
        n = 2 * 3600  # 1 hour at 2 Hz
        signal = np.zeros(n)
        signal[100:110] = 1.0
        # 'AROUSAL_CAISR' != 'arousal_caisr' → event not counted
        result = extract_caisr_events({'AROUSAL_CAISR': signal}, sfreq=2)
        assert 'Arousal_Index' not in result

    def test_extract_caisr_events_lowercase_key_matched(self):
        from src.features import extract_caisr_events
        n = 2 * 3600
        signal = np.zeros(n)
        signal[100:110] = 1.0
        result = extract_caisr_events({'arousal_caisr': signal}, sfreq=2)
        assert 'Arousal_Index' in result
        assert result['Arousal_Index'] > 0


# ---------------------------------------------------------------------------
# 2. _extract_patient_features lowercases keys before calling get_all_features
# ---------------------------------------------------------------------------

class TestExtractPatientFeaturesLowercasesCaisrKeys:
    """When MNE returns uppercase channel names from the CAISR EDF,
    _extract_patient_features must lowercase them before passing to
    get_all_features.  Verified by capturing the algo_data dict that
    get_all_features receives.
    """

    def _make_mock_raw(self, ch_names, sfreq=2):
        """Return a mock MNE Raw with given channel names and zero data."""
        mock_raw = MagicMock()
        mock_raw.ch_names = ch_names
        mock_raw.info = {'sfreq': sfreq}
        n = 7200  # 1 hour at 2 Hz
        mock_raw.get_data.side_effect = lambda picks: np.zeros((1, n))
        return mock_raw

    def test_uppercase_caisr_channels_are_lowercased(self):
        """MNE returns STAGE_CAISR; get_all_features must receive stage_caisr."""
        import team_code
        from helper_code import HEADERS

        uppercase_ch_names = ['STAGE_CAISR', 'AROUSAL_CAISR', 'RESP_CAISR',
                              'AROUSAL_CAISR_PROB', 'RESP_CAISR_PROB']
        captured = {}

        def capture_get_all_features(physio_data, physio_names, algo_data, algo_names, demo, **kwargs):
            captured['algo_data_keys'] = list(algo_data.keys()) if algo_data else []
            captured['algo_names'] = list(algo_names) if algo_names else []
            captured['caisr_sfreq'] = kwargs.get('caisr_sfreq')
            return {'dummy_feat': 1.0}

        record = {
            HEADERS['bids_folder']: 'sub-001',
            HEADERS['site_id']: 'S01',
            HEADERS['session_id']: 1,
        }
        demo = {HEADERS['age']: 65.0}

        with patch('team_code.os.path.exists', side_effect=_edf_exists), \
             patch('team_code.mne.io.read_raw_edf',
                   return_value=self._make_mock_raw(uppercase_ch_names)), \
             patch('team_code.preprocess_edf',
                   return_value=(np.zeros((1, 100)), ['F3-M2'])), \
             patch('team_code.get_all_features', side_effect=capture_get_all_features):
            result = team_code._extract_patient_features(record, '/data', 1, demo)

        assert result['ok'], f"Expected ok=True, got: {result}"
        for key in captured['algo_data_keys']:
            assert key == key.lower(), (
                f"algo_data key '{key}' is not lowercase — "
                f"feature functions will silently miss it"
            )
        for name in captured['algo_names']:
            assert name == name.lower(), f"algo_names entry '{name}' is not lowercase"

        # Verify the specific expected lowercase keys are present
        assert 'stage_caisr' in captured['algo_data_keys']
        assert 'arousal_caisr' in captured['algo_data_keys']

    def test_mixed_case_caisr_channels_are_lowercased(self):
        """Some sites may use mixed case (Stage_Caisr); still must be lowercased."""
        import team_code
        from helper_code import HEADERS

        mixed_case_ch_names = ['Stage_Caisr', 'Arousal_Caisr', 'Resp_Caisr_Prob']
        captured = {}

        def capture(physio_data, physio_names, algo_data, algo_names, demo, **kwargs):
            captured['keys'] = list(algo_data.keys()) if algo_data else []
            return {}

        record = {HEADERS['bids_folder']: 'sub-002', HEADERS['site_id']: 'S01',
                  HEADERS['session_id']: 1}

        with patch('team_code.os.path.exists', side_effect=_edf_exists), \
             patch('team_code.mne.io.read_raw_edf',
                   return_value=self._make_mock_raw(mixed_case_ch_names)), \
             patch('team_code.preprocess_edf',
                   return_value=(np.zeros((1, 100)), ['F3-M2'])), \
             patch('team_code.get_all_features', side_effect=capture):
            team_code._extract_patient_features(
                record, '/data', 0, {HEADERS['age']: 70.0}
            )

        for key in captured['keys']:
            assert key == key.lower(), f"Key '{key}' not lowercased"


# ---------------------------------------------------------------------------
# 3. run_model lowercases CAISR keys in the inference path
# ---------------------------------------------------------------------------

class TestRunModelLowercasesCaisrKeys:
    """The same normalisation must apply in run_model (inference).
    A model trained with correct features would produce wrong predictions
    if inference silently drops all CAISR features due to casing.
    """

    def test_run_model_lowercases_caisr_channel_names(self):
        import team_code
        from helper_code import HEADERS

        uppercase_ch_names = ['STAGE_CAISR', 'AROUSAL_CAISR', 'AROUSAL_CAISR_PROB']
        captured = {}

        mock_raw = MagicMock()
        mock_raw.ch_names = uppercase_ch_names
        mock_raw.info = {'sfreq': 2}
        mock_raw.get_data.side_effect = lambda picks: np.zeros((1, 7200))

        def capture(physio_data, physio_names, algo_data, algo_names, demo, **kwargs):
            if algo_data:
                captured['keys'] = list(algo_data.keys())
            return {'C3-M2_alpha_rel_power': 0.3, 'C3-M2_slowing_ratio': 1.2}

        # Build a minimal but internally consistent model dict.
        from sklearn.preprocessing import QuantileTransformer
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import Ridge

        age_feats = ['C3-M2_alpha_rel_power', 'C3-M2_slowing_ratio']
        all_features = ['C3-M2_alpha_rel_power', 'C3-M2_slowing_ratio', 'demo_age', 'BAI']
        numeric_cols = all_features  # QT is fit on all_features including BAI
        n = 20
        rng = np.random.default_rng(0)
        ages = rng.uniform(50, 80, n)
        # QT fit on 4 numeric cols (excl BAI at transform time via raw_numeric_cols)
        X4 = rng.standard_normal((n, 4))
        qt = QuantileTransformer(n_quantiles=10, random_state=0).fit(X4[:, :3])
        # age_reg fit on the 2 age_feats
        age_reg = Ridge().fit(X4[:, :2], ages)
        # clf fit on final features (age_feats + BAI)
        X_final = np.column_stack([X4[:, :2], ages - age_reg.predict(X4[:, :2])])
        y = (rng.random(n) > 0.5).astype(int)
        clf = HistGradientBoostingClassifier(random_state=0).fit(X_final, y)

        model_dict = {
            'model': clf,
            'age_reg': age_reg,
            'age_feats': age_feats,
            'features': age_feats + ['BAI'],
            'all_features': all_features,
            'transformers': {},
            'global_transformer': qt,
            'numeric_cols': numeric_cols,
            'threshold': 0.5,
            'age_residualizers': {},
        }

        record = {HEADERS['bids_folder']: 'sub-001', HEADERS['site_id']: 'S01',
                  HEADERS['session_id']: 1}

        with patch('team_code.os.path.exists', side_effect=_edf_exists), \
             patch('team_code.resolve_data_folder', return_value='/data'), \
             patch('team_code.load_demographics',
                   return_value={HEADERS['age']: 65.0}), \
             patch('team_code.mne.io.read_raw_edf', return_value=mock_raw), \
             patch('team_code.preprocess_edf',
                   return_value=(np.zeros((1, 100)), ['F3-M2'])), \
             patch('team_code.get_all_features', side_effect=capture):
            label, prob = team_code.run_model(model_dict, record, '/data', verbose=False)

        assert 'keys' in captured, "get_all_features was never called with algo_data"
        for key in captured['keys']:
            assert key == key.lower(), (
                f"run_model passed non-lowercase CAISR key '{key}' to get_all_features"
            )
        assert 'stage_caisr' in captured['keys']
        assert isinstance(label, (bool, np.bool_))
        assert 0.0 <= prob <= 1.0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
