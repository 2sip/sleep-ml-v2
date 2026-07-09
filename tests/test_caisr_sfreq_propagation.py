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

Tests for CAISR sfreq propagation (PR #29).

The CAISR annotation EDF sample rate was previously hardcoded to 2 Hz in
get_all_features and its callers.  If a site produces annotation EDFs at a
different rate (e.g. 1 Hz or 4 Hz), all duration and index arithmetic in
extract_sleep_architecture, extract_caisr_events, and extract_stage_specific_eeg
would be wrong — silently producing incorrect feature values rather than errors.

Fix: capture a_raw.info['sfreq'] at both call sites in team_code.py and pass
it as caisr_sfreq= to get_all_features, which threads it through to the three
CAISR feature functions.
"""

from __future__ import annotations

import os
import tempfile
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


_REAL_EXISTS = os.path.exists


def _edf_exists(path):
    if isinstance(path, str) and path.lower().endswith('.edf'):
        return True
    return _REAL_EXISTS(path)


def _make_mock_raw(ch_names, sfreq=2):
    mock_raw = MagicMock()
    mock_raw.ch_names = ch_names
    mock_raw.info = {'sfreq': sfreq}
    n = int(3600 * sfreq)
    mock_raw.get_data.side_effect = lambda picks: np.zeros((1, n))
    return mock_raw


# ---------------------------------------------------------------------------
# 1. get_all_features forwards caisr_sfreq to each CAISR sub-function
# ---------------------------------------------------------------------------

class TestGetAllFeaturesCaisrSfreq:

    def test_caisr_sfreq_reaches_extract_sleep_architecture(self):
        """caisr_sfreq passed to get_all_features must reach extract_sleep_architecture."""
        from src.features import get_all_features

        captured = {}
        orig = __import__('src.features', fromlist=['extract_sleep_architecture']).extract_sleep_architecture

        def spy(caisr_data, sfreq):
            captured['sfreq'] = sfreq
            return orig(caisr_data, sfreq)

        physio = np.zeros((1, 300))
        caisr = {'stage_caisr': np.zeros(4)}  # 4 samples at 4 Hz = 1 second

        with patch('src.features.extract_sleep_architecture', side_effect=spy):
            get_all_features(physio, ['C3-M2'], caisr, ['stage_caisr'], {}, caisr_sfreq=4)

        assert captured.get('sfreq') == 4, (
            f"extract_sleep_architecture received sfreq={captured.get('sfreq')}, expected 4"
        )

    def test_caisr_sfreq_reaches_extract_caisr_events(self):
        """caisr_sfreq passed to get_all_features must reach extract_caisr_events."""
        from src.features import get_all_features

        captured = {}
        orig = __import__('src.features', fromlist=['extract_caisr_events']).extract_caisr_events

        def spy(caisr_data, sfreq):
            captured['sfreq'] = sfreq
            return orig(caisr_data, sfreq)

        physio = np.zeros((1, 300))
        caisr = {'arousal_caisr': np.zeros(4)}

        with patch('src.features.extract_caisr_events', side_effect=spy):
            get_all_features(physio, ['C3-M2'], caisr, ['arousal_caisr'], {}, caisr_sfreq=1)

        assert captured.get('sfreq') == 1, (
            f"extract_caisr_events received sfreq={captured.get('sfreq')}, expected 1"
        )

    def test_caisr_sfreq_reaches_extract_stage_specific_eeg(self):
        """caisr_sfreq passed to get_all_features must reach extract_stage_specific_eeg."""
        from src.features import get_all_features

        captured = {}
        orig = __import__('src.features', fromlist=['extract_stage_specific_eeg']).extract_stage_specific_eeg

        def spy(data, physio_sfreq, ch_names, caisr_data, caisr_sfreq):
            captured['caisr_sfreq'] = caisr_sfreq
            return orig(data, physio_sfreq, ch_names, caisr_data, caisr_sfreq)

        physio = np.zeros((1, 300))
        caisr = {'stage_caisr': np.zeros(3)}

        with patch('src.features.extract_stage_specific_eeg', side_effect=spy):
            get_all_features(physio, ['C3-M2'], caisr, ['stage_caisr'], {}, caisr_sfreq=3)

        assert captured.get('caisr_sfreq') == 3, (
            f"extract_stage_specific_eeg received caisr_sfreq={captured.get('caisr_sfreq')}, expected 3"
        )

    def test_default_caisr_sfreq_is_2(self):
        """Omitting caisr_sfreq must default to 2 for backward compatibility."""
        from src.features import get_all_features

        captured = {}

        def spy(caisr_data, sfreq):
            captured['sfreq'] = sfreq
            return {}

        physio = np.zeros((1, 300))
        caisr = {'stage_caisr': np.zeros(4)}

        with patch('src.features.extract_sleep_architecture', side_effect=spy):
            get_all_features(physio, ['C3-M2'], caisr, ['stage_caisr'], {})

        assert captured.get('sfreq') == 2


# ---------------------------------------------------------------------------
# 2. _extract_patient_features reads sfreq from a_raw.info and passes it
# ---------------------------------------------------------------------------

class TestExtractPatientFeaturesSfreqPropagation:

    def test_sfreq_from_mock_raw_is_passed_to_get_all_features(self):
        """When a_raw.info['sfreq'] = 4, get_all_features must receive caisr_sfreq=4."""
        import team_code
        from helper_code import HEADERS

        captured = {}

        def capture(physio_data, physio_names, algo_data, algo_names, demo, **kwargs):
            captured['caisr_sfreq'] = kwargs.get('caisr_sfreq')
            return {'dummy': 1.0}

        record = {HEADERS['bids_folder']: 'sub-001',
                  HEADERS['site_id']: 'S01',
                  HEADERS['session_id']: 1}

        with patch('team_code.os.path.exists', side_effect=_edf_exists), \
             patch('team_code.mne.io.read_raw_edf',
                   return_value=_make_mock_raw(['STAGE_CAISR'], sfreq=4)), \
             patch('team_code.preprocess_edf',
                   return_value=(np.zeros((1, 100)), ['C3-M2'])), \
             patch('team_code.get_all_features', side_effect=capture):
            result = team_code._extract_patient_features(record, '/data', 1,
                                                          {HEADERS['age']: 65.0})

        assert result['ok'], f"Expected ok=True, got: {result}"
        assert captured.get('caisr_sfreq') == 4, (
            f"_extract_patient_features passed caisr_sfreq={captured.get('caisr_sfreq')}, "
            f"expected 4 from a_raw.info['sfreq']"
        )

    def test_sfreq_1hz_propagated(self):
        """1 Hz annotation EDFs (some sites may produce these) must propagate correctly."""
        import team_code
        from helper_code import HEADERS

        captured = {}

        def capture(*a, **kw):
            captured['caisr_sfreq'] = kw.get('caisr_sfreq')
            return {}

        record = {HEADERS['bids_folder']: 'sub-002',
                  HEADERS['site_id']: 'S02',
                  HEADERS['session_id']: 1}

        with patch('team_code.os.path.exists', side_effect=_edf_exists), \
             patch('team_code.mne.io.read_raw_edf',
                   return_value=_make_mock_raw(['stage_caisr'], sfreq=1)), \
             patch('team_code.preprocess_edf',
                   return_value=(np.zeros((1, 100)), ['C3-M2'])), \
             patch('team_code.get_all_features', side_effect=capture):
            team_code._extract_patient_features(record, '/data', 0,
                                                 {HEADERS['age']: 70.0})

        assert captured.get('caisr_sfreq') == 1

    def test_no_caisr_edf_uses_default_sfreq(self):
        """When no CAISR EDF is present, caisr_sfreq must default to 2 (backward compat)."""
        import team_code
        from helper_code import HEADERS

        captured = {}

        def capture(*a, **kw):
            captured['caisr_sfreq'] = kw.get('caisr_sfreq')
            return {}

        record = {HEADERS['bids_folder']: 'sub-003',
                  HEADERS['site_id']: 'S01',
                  HEADERS['session_id']: 1}

        def _physio_only(path):
            return path.lower().endswith('.edf') and 'caisr' not in path.lower()

        with patch('team_code.os.path.exists', side_effect=_physio_only), \
             patch('team_code.preprocess_edf',
                   return_value=(np.zeros((1, 100)), ['C3-M2'])), \
             patch('team_code.get_all_features', side_effect=capture):
            team_code._extract_patient_features(record, '/data', 0,
                                                 {HEADERS['age']: 60.0})

        assert captured.get('caisr_sfreq') == 2, (
            f"Without a CAISR EDF, caisr_sfreq should default to 2, "
            f"got {captured.get('caisr_sfreq')}"
        )


# ---------------------------------------------------------------------------
# 3. run_model reads sfreq from a_raw.info and passes it
# ---------------------------------------------------------------------------

class TestRunModelSfreqPropagation:

    def _build_model_dict(self):
        from sklearn.preprocessing import QuantileTransformer
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import Ridge

        rng = np.random.default_rng(0)
        n = 20
        ages = rng.uniform(50, 80, n)
        X = rng.standard_normal((n, 2))
        age_reg = Ridge().fit(X, ages)
        X_final = np.column_stack([X, ages - age_reg.predict(X)])
        y = (rng.random(n) > 0.5).astype(int)
        clf = HistGradientBoostingClassifier(random_state=0).fit(X_final, y)
        qt = QuantileTransformer(n_quantiles=10, random_state=0).fit(X)

        return {
            'model': clf,
            'age_reg': age_reg,
            'age_feats': ['feat_a', 'feat_b'],
            'features': ['feat_a', 'feat_b', 'BAI'],
            'all_features': ['feat_a', 'feat_b'],
            'transformers': {},
            'global_transformer': qt,
            'numeric_cols': ['feat_a', 'feat_b'],
            'threshold': 0.5,
            'age_residualizers': {},
        }

    def test_run_model_propagates_sfreq_to_get_all_features(self):
        """run_model must read a_raw.info['sfreq'] and pass it as caisr_sfreq."""
        import team_code
        from helper_code import HEADERS

        captured = {}

        def capture(*a, **kw):
            captured['caisr_sfreq'] = kw.get('caisr_sfreq')
            return {'feat_a': 0.5, 'feat_b': 0.3}

        record = {HEADERS['bids_folder']: 'sub-001',
                  HEADERS['site_id']: 'S01',
                  HEADERS['session_id']: 1}

        with patch('team_code.os.path.exists', side_effect=_edf_exists), \
             patch('team_code.resolve_data_folder', return_value='/data'), \
             patch('team_code.load_demographics',
                   return_value={HEADERS['age']: 65.0}), \
             patch('team_code.mne.io.read_raw_edf',
                   return_value=_make_mock_raw(['STAGE_CAISR'], sfreq=4)), \
             patch('team_code.preprocess_edf',
                   return_value=(np.zeros((1, 100)), ['C3-M2'])), \
             patch('team_code.get_all_features', side_effect=capture):
            label, prob = team_code.run_model(
                self._build_model_dict(), record, '/data', verbose=False
            )

        assert captured.get('caisr_sfreq') == 4, (
            f"run_model passed caisr_sfreq={captured.get('caisr_sfreq')}, expected 4"
        )
        assert 0.0 <= prob <= 1.0
