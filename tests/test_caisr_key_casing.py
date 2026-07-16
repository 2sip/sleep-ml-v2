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

CAISR channel-name casing regression tests (PR-4a mechanism).

HISTORY: master read CAISR EDFs with MNE and lowercased channel labels in
team_code before calling the feature functions.  PR-4a removes MNE entirely;
``src.annotations.read_caisr_annotations`` (edfio) is now the SINGLE place that
lowercases labels.  The invariant did not go away — the feature functions still
check lowercase literals ('stage_caisr', 'caisr_prob', 'arousal_caisr'), so an
uppercase key still silently produces empty feature dicts.  This file pins:

  (1) the feature functions' lowercase-key contract (updated to the new
      native-rate ``{label: (array, sfreq)}`` signatures); and
  (2) that team_code's loader (via the reader) hands lowercase keys downstream.

The reader's own lowercasing over the four REAL fixtures is covered in
tests/test_annotations.py::test_real_fixture_labels_are_lowercased.
"""

from pathlib import Path

import numpy as np
import pytest

from src.features import (
    extract_caisr_events,
    extract_caisr_probs,
    extract_sleep_architecture,
    extract_stage_specific_eeg,
)

FIXTURE_DIR = Path(__file__).parent / 'fixtures' / 'caisr'
STAGE_SFREQ = 1.0 / 30.0


def _stages(n=900):
    # 1=N3, 2=N2, 3=N1, 4=REM, 5=W under the PR-4a map.
    stages = np.full(n, 5)      # wake
    stages[100:300] = 1         # N3
    stages[300:500] = 2         # N2
    stages[500:700] = 4         # REM
    return (stages.astype(float), STAGE_SFREQ)


# ---------------------------------------------------------------------------
# 1. Feature functions require lowercase keys — the contract that makes the
#    reader's .lower() load-bearing (updated to native-rate signatures).
# ---------------------------------------------------------------------------

class TestFeatureFunctionsRequireLowercaseKeys:

    def test_sleep_architecture_uppercase_returns_empty(self):
        result = extract_sleep_architecture({'STAGE_CAISR': _stages()})
        assert result == {}, "must check lowercase 'stage_caisr'"

    def test_sleep_architecture_lowercase_returns_features(self):
        result = extract_sleep_architecture({'stage_caisr': _stages()})
        assert 'TST_hours' in result
        assert 'Sleep_Efficiency' in result

    def test_stage_specific_eeg_uppercase_returns_empty(self):
        stages, sf = _stages()
        physio = np.random.default_rng(0).standard_normal((1, 900 * 3000)) * 1e-5
        result = extract_stage_specific_eeg(
            physio, 100, ['C3-M2'], {'STAGE_CAISR': (stages, sf)}
        )
        assert result == {}

    def test_stage_specific_eeg_lowercase_returns_features(self):
        stages, sf = _stages()
        physio = np.random.default_rng(0).standard_normal((1, 900 * 3000)) * 1e-5
        result = extract_stage_specific_eeg(
            physio, 100, ['C3-M2'], {'stage_caisr': (stages, sf)}
        )
        # PR-9: stage-specific EEG emits within-stage RATIO features (dimensionless),
        # replacing the old absolute C3-M2_N3_SWA.
        assert 'C3-M2_N3_delta_rel' in result

    def test_caisr_probs_uppercase_returns_empty(self):
        vals = (np.array([0.1, 0.5, 0.9]), STAGE_SFREQ)
        # 'CAISR_PROB' does not contain the lowercase substring 'caisr_prob'.
        result = extract_caisr_probs({'AROUSAL_CAISR_PROB': vals})
        assert result == {}

    def test_caisr_probs_lowercase_returns_features(self):
        vals = (np.array([0.1, 0.5, 0.9]), STAGE_SFREQ)
        result = extract_caisr_probs({'arousal_caisr_prob': vals})
        assert 'mean_arousal_caisr_prob' in result

    def test_caisr_events_uppercase_key_not_matched(self):
        signal = np.zeros(7200)
        signal[100:110] = 1.0
        result = extract_caisr_events({'AROUSAL_CAISR': (signal, 2.0)})
        assert 'Arousal_Index' not in result

    def test_caisr_events_lowercase_key_matched(self):
        signal = np.zeros(7200)
        signal[100:110] = 1.0
        result = extract_caisr_events({'arousal_caisr': (signal, 2.0)})
        assert 'Arousal_Index' in result
        assert result['Arousal_Index'] > 0


# ---------------------------------------------------------------------------
# 2. team_code's loader (via the reader) yields lowercase keys downstream.
#    Real fixtures already carry lowercase labels; the reader guarantees it
#    regardless, so a future site shipping uppercase labels stays safe.
# ---------------------------------------------------------------------------

class TestLoaderLowercasesCaisrKeys:

    @pytest.mark.parametrize('filename,n_ch', [
        ('S0001_11ch_2Hz.edf', 11),
        ('I0007_10ch_2Hz.edf', 10),
        ('I0007_7ch_1Hz.edf', 7),
        ('I0007_6ch_0.033Hz.edf', 6),
    ])
    def test_load_caisr_annotations_returns_lowercase_keys(self, tmp_path, filename, n_ch):
        import shutil
        import team_code
        from helper_code import ALGORITHMIC_ANNOTATIONS_SUBFOLDER

        s_id, p_id, ses_id = 'S01', 'sub-001', 1
        adir = tmp_path / ALGORITHMIC_ANNOTATIONS_SUBFOLDER / s_id
        adir.mkdir(parents=True)
        shutil.copyfile(FIXTURE_DIR / filename,
                        adir / f'{p_id}_ses-{ses_id}_caisr_annotations.edf')

        algo_data, algo_names = team_code._load_caisr_annotations(
            str(tmp_path), s_id, p_id, ses_id
        )

        assert algo_data is not None
        assert len(algo_names) == n_ch
        for key in algo_data:
            assert key == key.lower(), f'{filename}: key {key!r} not lowercased'
        for name in algo_names:
            assert name == name.lower()
        assert 'stage_caisr' in algo_data


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
