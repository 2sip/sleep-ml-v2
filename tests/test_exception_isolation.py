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

Tests for per-record exception isolation in run_model (PR-1).

Two defects are under test:

1.  ZeroDivisionError on a real test-site record (GROUND_TRUTH.md §10c).
    team_code did ``caisr_sfreq = int(a_raw.info['sfreq'])``.  At test site
    I0007 one real CAISR annotation EDF reports sfreq = 0.0333 Hz (one sample
    per 30-s epoch).  ``int(0.0333) == 0`` and src/features.py:243
    (extract_caisr_events) then computes ``len(x) / (sfreq * 3600)`` →
    ZeroDivisionError.  Fix: ``float()``, not ``int()``.

2.  No exception isolation.  The organizers' run_model.py:72-82 re-raises any
    exception from run_model unless the driver is run with --allow_failures
    (off by default), so a single malformed record kills the entire scoring
    run.  Fix: a three-level cascade — (1) CAISR + physio, (2) physio-only
    retry, (3) training base rate — so run_model never raises and always
    returns a pair satisfying ``is_boolean(binary) and is_number(prob)``.

The CAISR fixtures under tests/fixtures/caisr/ are REAL annotation EDFs
(the 0.033 Hz one is the exact file that crashes master).  The physiological
EDFs are 100-500 MB and are not in the repo, so preprocess_edf is stubbed.
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import team_code
from helper_code import (
    ALGORITHMIC_ANNOTATIONS_SUBFOLDER,
    DEMOGRAPHICS_FILE,
    HEADERS,
    PHYSIOLOGICAL_DATA_SUBFOLDER,
    is_boolean,
    is_nan,
    is_number,
)
from src.features import get_all_features

# ---------------------------------------------------------------------------
# Fixtures: real CAISR annotation EDFs committed under tests/fixtures/caisr/.
# ---------------------------------------------------------------------------

FIXTURE_DIR = Path(__file__).parent / 'fixtures' / 'caisr'

# (filename, true sfreq in Hz, n_channels).  The first entry is the file that
# crashes master.
REAL_CAISR_FIXTURES = [
    ('I0007_6ch_0.033Hz.edf', 1.0 / 30.0, 6),
    ('I0007_7ch_1Hz.edf', 1.0, 7),
    ('I0007_10ch_2Hz.edf', 2.0, 10),
    ('S0001_11ch_2Hz.edf', 2.0, 11),
]

CRASHING_FIXTURE = REAL_CAISR_FIXTURES[0][0]
CRASHING_SFREQ = REAL_CAISR_FIXTURES[0][1]

P_ID = 'sub-I0007007'
S_ID = 'I0007'
SES_ID = 1


def _record(p_id: str = P_ID, s_id: str = S_ID, ses_id: int = SES_ID) -> dict:
    """Build the record dict the organizers' driver hands to run_model."""
    return {
        HEADERS['bids_folder']: p_id,
        HEADERS['site_id']: s_id,
        HEADERS['session_id']: ses_id,
    }


def _build_data_folder(root, caisr_fixture=None, physio=True, caisr_bytes=None):
    """Lay out a BIDS-ish data folder the way the challenge data is shipped.

    Args:
      root: directory to populate (a tmp_path).
      caisr_fixture: filename under tests/fixtures/caisr to copy in as this
        record's annotation EDF, or None for "no CAISR file".
      physio: whether to create the physiological EDF path.  Its *content* is
        irrelevant: preprocess_edf is always stubbed (real physio EDFs are
        100-500 MB and are not committed).  Only os.path.exists matters.
      caisr_bytes: raw bytes to write as the annotation EDF instead of copying
        a fixture (used for the corrupt-file case).

    Returns:
      The data folder path as a str.
    """
    root = Path(root)
    (root / ALGORITHMIC_ANNOTATIONS_SUBFOLDER / S_ID).mkdir(parents=True, exist_ok=True)
    (root / PHYSIOLOGICAL_DATA_SUBFOLDER / S_ID).mkdir(parents=True, exist_ok=True)

    pd.DataFrame([{
        HEADERS['bids_folder']: P_ID,
        HEADERS['site_id']: S_ID,
        HEADERS['session_id']: SES_ID,
        HEADERS['age']: 71.0,
        HEADERS['sex']: 'Male',
        HEADERS['label']: False,
    }]).to_csv(root / DEMOGRAPHICS_FILE, index=False)

    a_path = (root / ALGORITHMIC_ANNOTATIONS_SUBFOLDER / S_ID /
              f'{P_ID}_ses-{SES_ID}_caisr_annotations.edf')
    if caisr_bytes is not None:
        a_path.write_bytes(caisr_bytes)
    elif caisr_fixture is not None:
        shutil.copyfile(FIXTURE_DIR / caisr_fixture, a_path)

    if physio:
        (root / PHYSIOLOGICAL_DATA_SUBFOLDER / S_ID /
         f'{P_ID}_ses-{SES_ID}.edf').write_bytes(b'')

    return str(root)


def _synthetic_physio(n_seconds: int = 600):
    """Stand-in for preprocess_edf output: 100 Hz, canonical channel names."""
    rng = np.random.default_rng(0)
    names = ['c3-m2', 'o1-m2', 'spo2', 'ecg']
    return rng.normal(size=(len(names), 100 * n_seconds)), names


# ---------------------------------------------------------------------------
# A stub model whose predict_proba is a constant far from the base rate, so a
# real prediction (0.7 / True) is never confusable with the Level-3 fallback
# (0.0755 / False).
# ---------------------------------------------------------------------------

STUB_PROB = 0.7


class _IdentityTransformer:
    def transform(self, X):
        return np.asarray(X, dtype=float)


class _ConstantAgeRegressor:
    def predict(self, X):
        return np.full(len(np.asarray(X)), 60.0)


class _ConstantClassifier:
    def predict_proba(self, X):
        return np.array([[1.0 - STUB_PROB, STUB_PROB]] * len(X))


def _stub_model_data() -> dict:
    """A model dict with the exact key set load_model returns."""
    return {
        'model': _ConstantClassifier(),
        'age_reg': _ConstantAgeRegressor(),
        'age_feats': ['Sleep_Efficiency'],
        'features': ['TST_hours', 'BAI'],
        'all_features': ['TST_hours', 'Sleep_Efficiency'],
        'transformers': {},
        'global_transformer': _IdentityTransformer(),
        'numeric_cols': ['TST_hours', 'Sleep_Efficiency'],
        'threshold': 0.5,
        'age_residualizers': {},
    }


@pytest.fixture(name='model_data')
def model_data_fixture():
    return _stub_model_data()


@pytest.fixture(name='stub_preprocess')
def stub_preprocess_fixture():
    """Patch preprocess_edf; the physio EDFs are too large to commit."""
    with patch('team_code.preprocess_edf', return_value=_synthetic_physio()) as m:
        yield m


def _load_fixture_caisr(filename):
    """Load a real fixture the way team_code does: lowercase keys, float sfreq."""
    import mne
    raw = mne.io.read_raw_edf(str(FIXTURE_DIR / filename), preload=True, verbose=False)
    algo_data = {ch.lower(): raw.get_data(picks=ch)[0] for ch in raw.ch_names}
    return algo_data, list(algo_data), float(raw.info['sfreq'])


# ===========================================================================
# 0. Fixture sanity — these EDFs are the evidence the rest of the file rests on
# ===========================================================================

@pytest.mark.parametrize('filename,expected_sfreq,n_ch', REAL_CAISR_FIXTURES)
def test_real_fixtures_have_expected_sfreq_and_shape(filename, expected_sfreq, n_ch):
    """The committed CAISR EDFs are real and carry the sample rates we claim."""
    algo_data, algo_names, sfreq = _load_fixture_caisr(filename)
    assert len(algo_names) == n_ch
    assert sfreq == pytest.approx(expected_sfreq, rel=1e-3)
    assert all(name == name.lower() for name in algo_names)
    assert 'stage_caisr' in algo_data


# ===========================================================================
# 1. REGRESSION: sfreq must be float, not int-truncated to zero
# ===========================================================================

class TestSfreqTruncationRegression:
    """GROUND_TRUTH §10c: int(0.0333) == 0 → ZeroDivisionError on a real record."""

    def test_crashing_fixture_would_truncate_to_zero_under_int(self):
        """Characterization: the old int() cast really does produce 0 here.

        Not a fail-on-master test (features.py is unchanged); it pins *why* the
        cast was fatal, so a future 'int() is fine, just clamp it' change is
        caught.
        """
        _, _, sfreq = _load_fixture_caisr(CRASHING_FIXTURE)
        assert sfreq == pytest.approx(CRASHING_SFREQ, rel=1e-3)
        assert int(sfreq) == 0, 'fixture no longer reproduces the truncation bug'

    def test_feature_path_raises_zero_division_with_int_truncated_sfreq(self):
        """Characterization: sfreq=0 → src/features.py:243 divides by zero."""
        algo_data, algo_names, sfreq = _load_fixture_caisr(CRASHING_FIXTURE)
        physio, physio_names = _synthetic_physio()

        with pytest.raises(ZeroDivisionError):
            get_all_features(physio, physio_names, algo_data, algo_names,
                             {HEADERS['age']: 71.0}, caisr_sfreq=int(sfreq))

    def test_feature_path_survives_crashing_fixture_with_float_sfreq(self):
        """The full feature path must survive the 0.0333 Hz record."""
        algo_data, algo_names, sfreq = _load_fixture_caisr(CRASHING_FIXTURE)
        physio, physio_names = _synthetic_physio()

        feats = get_all_features(physio, physio_names, algo_data, algo_names,
                                 {HEADERS['age']: 71.0}, caisr_sfreq=sfreq)

        # CAISR features present, and physically plausible (a night's sleep,
        # not the 0-second night that int() truncation implies).
        assert 'TST_hours' in feats
        assert 0.5 < feats['TST_hours'] < 16.0

    def test_load_caisr_annotations_returns_float_sfreq(self, tmp_path):
        """_load_caisr_annotations must hand back float 0.0333, not int 0."""
        data_folder = _build_data_folder(tmp_path, caisr_fixture=CRASHING_FIXTURE)

        algo_data, algo_names, sfreq = team_code._load_caisr_annotations(
            data_folder, S_ID, P_ID, SES_ID
        )

        assert algo_data is not None, 'a valid 0.0333 Hz EDF must not be dropped'
        assert isinstance(sfreq, float)
        assert not isinstance(sfreq, int)
        assert sfreq == pytest.approx(CRASHING_SFREQ, rel=1e-3)
        assert len(algo_names) == 6

    def test_run_model_passes_float_sfreq_and_needs_no_retry(
            self, tmp_path, model_data, stub_preprocess):
        """REGRESSION (fails on master): run_model must feed the true 0.0333 Hz.

        On master run_model computes int(sfreq) == 0 and get_all_features raises
        ZeroDivisionError, which propagates out of run_model (no try/except) and
        would kill the organizers' scoring loop.  Asserting the spy saw ~0.0333
        AND was called exactly once proves the fix is at the source — not the
        Level-2 physio-only retry silently papering over a still-broken cast.
        """
        data_folder = _build_data_folder(tmp_path, caisr_fixture=CRASHING_FIXTURE)
        seen = []

        def spy(*args, **kwargs):
            seen.append(kwargs.get('caisr_sfreq'))
            return get_all_features(*args, **kwargs)

        with patch('team_code.get_all_features', side_effect=spy):
            binary, prob = team_code.run_model(
                model_data, _record(), data_folder, verbose=False
            )

        assert len(seen) == 1, f'expected no physio-only retry, got {len(seen)} calls'
        assert seen[0] == pytest.approx(CRASHING_SFREQ, rel=1e-3), (
            f'run_model passed caisr_sfreq={seen[0]!r}; master passes int(...) == 0'
        )
        # A real prediction from the stub model, not the Level-3 base rate.
        assert (binary, prob) == (True, STUB_PROB)

    def test_extract_patient_features_passes_float_sfreq(self, tmp_path, stub_preprocess):
        """REGRESSION (fails on master): the training path had the same int() cast."""
        data_folder = _build_data_folder(tmp_path, caisr_fixture=CRASHING_FIXTURE)
        seen = []

        def spy(*args, **kwargs):
            seen.append(kwargs.get('caisr_sfreq'))
            return get_all_features(*args, **kwargs)

        with patch('team_code.get_all_features', side_effect=spy):
            result = team_code._extract_patient_features(
                _record(), data_folder, 0, {HEADERS['age']: 71.0}
            )

        assert result['ok'], f'featurization failed: {result}'
        assert seen == [pytest.approx(CRASHING_SFREQ, rel=1e-3)]
        assert 'TST_hours' in result['features']


# ===========================================================================
# 2. CONTRACT: satisfy the organizers' driver (run_model.py:74-75)
# ===========================================================================

def _assert_driver_contract(binary, prob):
    """Replay run_model.py:74-75 verbatim, using the REAL helper_code checks."""
    assert is_boolean(binary) or is_nan(binary)
    assert is_number(prob)


class TestOrganizerDriverContract:

    def test_level3_fallback_output_passes_driver_assertions(self, tmp_path, model_data):
        """Everything raises → the fallback pair still satisfies the driver."""
        data_folder = _build_data_folder(tmp_path, caisr_fixture=CRASHING_FIXTURE)

        with patch('team_code.preprocess_edf', side_effect=RuntimeError('boom')):
            binary, prob = team_code.run_model(
                model_data, _record(), data_folder, verbose=False
            )

        _assert_driver_contract(binary, prob)
        assert 0.0 <= prob <= 1.0
        # Exact Python types: a numpy scalar would still pass is_boolean(), but
        # update_demographics_table writes these to CSV, so keep them native.
        assert type(binary) is bool
        assert type(prob) is float
        assert not isinstance(binary, np.generic)
        assert not isinstance(prob, np.generic)

    @pytest.mark.parametrize('filename,expected_sfreq,n_ch', REAL_CAISR_FIXTURES)
    def test_organizer_loop_over_every_real_fixture(
            self, tmp_path, model_data, stub_preprocess, filename, expected_sfreq, n_ch):
        """Simulate run_model.py's loop: no raise, driver-valid pair, every site."""
        data_folder = _build_data_folder(tmp_path, caisr_fixture=filename)

        binary, prob = team_code.run_model(
            model_data, _record(), data_folder, verbose=False
        )

        _assert_driver_contract(binary, prob)
        assert 0.0 <= prob <= 1.0
        # None of the four real fixtures may trip the fallback cascade.
        assert (binary, prob) == (True, STUB_PROB), (
            f'{filename} did not produce a real prediction — the cascade fired'
        )

    def test_run_model_never_raises_on_a_totally_broken_record(self, tmp_path, model_data):
        """A record dict missing every key must still return, not raise."""
        binary, prob = team_code.run_model(model_data, {}, str(tmp_path), verbose=False)

        _assert_driver_contract(binary, prob)
        assert (binary, prob) == (False, team_code.FALLBACK_PROBABILITY)


# ===========================================================================
# 3. The three-level cascade
# ===========================================================================

class TestCascade:

    def test_level1_caisr_present_no_retry(self, tmp_path, model_data, stub_preprocess):
        """Happy path: CAISR is used and get_all_features is called once."""
        data_folder = _build_data_folder(tmp_path, caisr_fixture='S0001_11ch_2Hz.edf')
        calls = []

        def spy(physio, names, algo_data, algo_names, demo, **kw):
            calls.append(algo_data)
            return {'TST_hours': 6.0, 'Sleep_Efficiency': 0.9}

        with patch('team_code.get_all_features', side_effect=spy):
            binary, prob = team_code.run_model(
                model_data, _record(), data_folder, verbose=False
            )

        assert len(calls) == 1
        assert calls[0] is not None and 'stage_caisr' in calls[0]
        assert (binary, prob) == (True, STUB_PROB)

    def test_level2_retries_physio_only_and_returns_real_prediction(
            self, tmp_path, model_data, stub_preprocess):
        """get_all_features raises WITH CAISR present → retry with algo_data=None."""
        data_folder = _build_data_folder(tmp_path, caisr_fixture='S0001_11ch_2Hz.edf')
        calls = []

        def flaky(physio, names, algo_data, algo_names, demo, **kw):
            calls.append({'algo_data': algo_data, 'algo_names': algo_names,
                          'caisr_sfreq': kw.get('caisr_sfreq')})
            if len(calls) == 1:
                raise ValueError('malformed CAISR channel')
            return {'TST_hours': 6.0, 'Sleep_Efficiency': 0.9}

        with patch('team_code.get_all_features', side_effect=flaky):
            binary, prob = team_code.run_model(
                model_data, _record(), data_folder, verbose=False
            )

        # The retry actually happened, and it was physio-only.
        assert len(calls) == 2, 'Level-2 retry did not fire'
        assert calls[0]['algo_data'] is not None
        assert calls[1]['algo_data'] is None
        assert calls[1]['algo_names'] == []
        assert calls[1]['caisr_sfreq'] == team_code.DEFAULT_CAISR_SFREQ
        # A real prediction, NOT the Level-3 base rate.
        assert (binary, prob) == (True, STUB_PROB)
        assert prob != team_code.FALLBACK_PROBABILITY

    def test_level2_does_not_retry_when_caisr_absent(self, tmp_path, model_data,
                                                     stub_preprocess):
        """No CAISR file → a physio failure is not retriable; fall to Level 3."""
        data_folder = _build_data_folder(tmp_path, caisr_fixture=None)
        calls = []

        def always_raises(*args, **kwargs):
            calls.append(args)
            raise ValueError('bad physio')

        with patch('team_code.get_all_features', side_effect=always_raises):
            binary, prob = team_code.run_model(
                model_data, _record(), data_folder, verbose=False
            )

        assert len(calls) == 1, 'retried physio-only when there was nothing to drop'
        assert (binary, prob) == (False, team_code.FALLBACK_PROBABILITY)

    def test_level3_returns_base_rate_when_retry_also_fails(
            self, tmp_path, model_data, stub_preprocess):
        """Both feature attempts raise → base rate, no exception escapes."""
        data_folder = _build_data_folder(tmp_path, caisr_fixture='S0001_11ch_2Hz.edf')

        with patch('team_code.get_all_features', side_effect=ValueError('always')):
            binary, prob = team_code.run_model(
                model_data, _record(), data_folder, verbose=False
            )

        assert (binary, prob) == (False, 0.0755)
        assert team_code.FALLBACK_PROBABILITY == 0.0755

    @pytest.mark.parametrize('target,exc', [
        ('team_code.load_demographics', RuntimeError('demographics unreadable')),
        ('team_code.preprocess_edf', MemoryError('physio EDF too large')),
        ('team_code.resolve_data_folder', OSError('mount vanished')),
    ])
    def test_level3_catches_failures_from_any_stage(self, tmp_path, model_data,
                                                    target, exc):
        """Any stage of _run_model_impl may blow up; run_model still returns."""
        data_folder = _build_data_folder(tmp_path, caisr_fixture='S0001_11ch_2Hz.edf')

        with patch(target, side_effect=exc):
            binary, prob = team_code.run_model(
                model_data, _record(), data_folder, verbose=False
            )

        _assert_driver_contract(binary, prob)
        assert (binary, prob) == (False, team_code.FALLBACK_PROBABILITY)

    def test_level3_catches_a_broken_classifier(self, tmp_path, model_data,
                                                stub_preprocess):
        """A model that raises at predict time must not kill the run."""
        data_folder = _build_data_folder(tmp_path, caisr_fixture='S0001_11ch_2Hz.edf')
        model_data['model'] = object()  # no predict_proba → AttributeError

        binary, prob = team_code.run_model(
            model_data, _record(), data_folder, verbose=False
        )

        assert (binary, prob) == (False, team_code.FALLBACK_PROBABILITY)

    def test_impl_still_raises_so_bugs_stay_visible(self, tmp_path, model_data):
        """_run_model_impl itself must NOT swallow: isolation lives in run_model."""
        with pytest.raises(Exception):
            team_code._run_model_impl(model_data, {}, str(tmp_path), False)


# ===========================================================================
# 4. _load_caisr_annotations guard
# ===========================================================================

class _FakeRaw:
    """Minimal stand-in for an mne Raw object with a chosen sfreq."""

    def __init__(self, sfreq, ch_names=('STAGE_CAISR',), n=64):
        self.ch_names = list(ch_names)
        self.info = {'sfreq': sfreq}
        self._n = n

    def get_data(self, picks):
        return np.zeros((1, self._n))


class TestCaisrGuard:

    @pytest.mark.parametrize('bad_sfreq', [
        0, 0.0, -2, -2.0, float('nan'), float('inf'), float('-inf'),
    ])
    def test_unusable_sfreq_disables_caisr(self, tmp_path, bad_sfreq):
        """0 / negative / NaN / inf sfreq → CAISR treated as unavailable."""
        data_folder = _build_data_folder(tmp_path, caisr_fixture=CRASHING_FIXTURE)

        with patch('team_code.mne.io.read_raw_edf', return_value=_FakeRaw(bad_sfreq)):
            algo_data, algo_names, sfreq = team_code._load_caisr_annotations(
                data_folder, S_ID, P_ID, SES_ID
            )

        assert algo_data is None
        assert algo_names == []
        assert sfreq == team_code.DEFAULT_CAISR_SFREQ
        assert sfreq > 0 and np.isfinite(sfreq), 'the default must itself be usable'

    def test_missing_file_disables_caisr_without_reading(self, tmp_path):
        """No annotation EDF → unavailable, and mne is never invoked."""
        data_folder = _build_data_folder(tmp_path, caisr_fixture=None)

        with patch('team_code.mne.io.read_raw_edf') as reader:
            algo_data, algo_names, sfreq = team_code._load_caisr_annotations(
                data_folder, S_ID, P_ID, SES_ID
            )

        reader.assert_not_called()
        assert (algo_data, algo_names, sfreq) == (None, [], team_code.DEFAULT_CAISR_SFREQ)

    def test_corrupt_file_disables_caisr(self, tmp_path):
        """A truncated/garbage EDF makes real MNE raise → unavailable, no crash."""
        data_folder = _build_data_folder(
            tmp_path, caisr_bytes=b'not an edf header, not even close'
        )

        algo_data, algo_names, sfreq = team_code._load_caisr_annotations(
            data_folder, S_ID, P_ID, SES_ID
        )

        assert (algo_data, algo_names, sfreq) == (None, [], team_code.DEFAULT_CAISR_SFREQ)

    @pytest.mark.parametrize('filename,expected_sfreq,n_ch', REAL_CAISR_FIXTURES)
    def test_guard_does_not_over_trigger_on_real_files(
            self, tmp_path, filename, expected_sfreq, n_ch):
        """CATASTROPHIC FALSE NEGATIVE CHECK: every real EDF stays available.

        A guard that silently disabled CAISR everywhere would cost far more than
        the one record it was written to save.
        """
        data_folder = _build_data_folder(tmp_path, caisr_fixture=filename)

        algo_data, algo_names, sfreq = team_code._load_caisr_annotations(
            data_folder, S_ID, P_ID, SES_ID
        )

        assert algo_data is not None, f'{filename} was wrongly rejected'
        assert len(algo_names) == n_ch
        assert sfreq == pytest.approx(expected_sfreq, rel=1e-3)
        assert all(k == k.lower() for k in algo_data), 'keys must be lowercased'
        assert 'stage_caisr' in algo_data

    def test_run_model_uses_caisr_for_a_valid_2hz_file(self, tmp_path, model_data,
                                                       stub_preprocess):
        """End-to-end: the 2 Hz training-shape file really reaches the features."""
        data_folder = _build_data_folder(tmp_path, caisr_fixture='S0001_11ch_2Hz.edf')
        seen = {}

        def spy(physio, names, algo_data, algo_names, demo, **kw):
            seen['algo_names'] = algo_names
            seen['sfreq'] = kw.get('caisr_sfreq')
            return get_all_features(physio, names, algo_data, algo_names, demo, **kw)

        with patch('team_code.get_all_features', side_effect=spy):
            binary, prob = team_code.run_model(
                model_data, _record(), data_folder, verbose=False
            )

        assert len(seen['algo_names']) == 11
        assert seen['sfreq'] == 2.0
        assert (binary, prob) == (True, STUB_PROB)


# ===========================================================================
# 5. Diagnosability: a swallowed exception must still be loggable
# ===========================================================================

class TestVerboseLogging:

    def test_fallback_logs_when_verbose(self, tmp_path, model_data, caplog):
        data_folder = _build_data_folder(tmp_path, caisr_fixture=CRASHING_FIXTURE)

        with caplog.at_level(logging.WARNING, logger='team_code'), \
             patch('team_code.preprocess_edf', side_effect=RuntimeError('boom')):
            binary, prob = team_code.run_model(
                model_data, _record(), data_folder, verbose=True
            )

        assert (binary, prob) == (False, team_code.FALLBACK_PROBABILITY)
        text = caplog.text
        assert '[FALLBACK]' in text
        assert P_ID in text
        assert 'RuntimeError' in text and 'boom' in text, 'root cause must survive'

    def test_fallback_is_silent_when_not_verbose(self, tmp_path, model_data, caplog):
        data_folder = _build_data_folder(tmp_path, caisr_fixture=CRASHING_FIXTURE)

        with caplog.at_level(logging.WARNING, logger='team_code'), \
             patch('team_code.preprocess_edf', side_effect=RuntimeError('boom')):
            team_code.run_model(model_data, _record(), data_folder, verbose=False)

        assert caplog.text == ''

    def test_fallback_logger_survives_a_record_missing_its_id(self, model_data, caplog,
                                                              tmp_path):
        """The except block must not raise from its own logging (commit ed27075).

        The record dict is what failed; reading p_id out of it to log the failure
        can itself KeyError, which would escape run_model and defeat the whole
        point of the cascade.
        """
        with caplog.at_level(logging.WARNING, logger='team_code'):
            binary, prob = team_code.run_model(model_data, {}, str(tmp_path),
                                               verbose=True)

        assert (binary, prob) == (False, team_code.FALLBACK_PROBABILITY)
        assert '[FALLBACK]' in caplog.text
        assert '<unknown>' in caplog.text

    def test_unreadable_caisr_logs_when_verbose(self, tmp_path, caplog):
        data_folder = _build_data_folder(tmp_path, caisr_bytes=b'garbage')

        with caplog.at_level(logging.WARNING, logger='team_code'):
            team_code._load_caisr_annotations(data_folder, S_ID, P_ID, SES_ID,
                                              verbose=True)

        assert 'unreadable annotation EDF' in caplog.text
        assert P_ID in caplog.text

    def test_unusable_sfreq_logs_when_verbose(self, tmp_path, caplog):
        data_folder = _build_data_folder(tmp_path, caisr_fixture=CRASHING_FIXTURE)

        with caplog.at_level(logging.WARNING, logger='team_code'), \
             patch('team_code.mne.io.read_raw_edf', return_value=_FakeRaw(0.0)):
            team_code._load_caisr_annotations(data_folder, S_ID, P_ID, SES_ID,
                                              verbose=True)

        assert 'unusable sfreq' in caplog.text

    def test_caisr_guard_silent_when_not_verbose(self, tmp_path, caplog):
        data_folder = _build_data_folder(tmp_path, caisr_bytes=b'garbage')

        with caplog.at_level(logging.WARNING, logger='team_code'):
            team_code._load_caisr_annotations(data_folder, S_ID, P_ID, SES_ID,
                                              verbose=False)

        assert caplog.text == ''

    def test_level2_retry_logs_when_verbose(self, tmp_path, model_data, caplog,
                                            stub_preprocess):
        data_folder = _build_data_folder(tmp_path, caisr_fixture='S0001_11ch_2Hz.edf')
        calls = []

        def flaky(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise ValueError('malformed CAISR channel')
            return {'TST_hours': 6.0, 'Sleep_Efficiency': 0.9}

        with caplog.at_level(logging.WARNING, logger='team_code'), \
             patch('team_code.get_all_features', side_effect=flaky):
            binary, prob = team_code.run_model(
                model_data, _record(), data_folder, verbose=True
            )

        assert (binary, prob) == (True, STUB_PROB)
        assert 'retrying with physio-only features' in caplog.text
        assert 'ValueError' in caplog.text
        assert '[FALLBACK]' not in caplog.text, 'Level 2 succeeded; Level 3 must not fire'


# ===========================================================================
# 6. Constants
# ===========================================================================

def test_fallback_probability_is_the_training_base_rate():
    """498 / 6600 positives ≈ 0.0755; must be a valid in-range probability."""
    assert team_code.FALLBACK_PROBABILITY == pytest.approx(498 / 6600, abs=5e-5)
    assert 0.0 <= team_code.FALLBACK_PROBABILITY <= 1.0
    assert is_number(team_code.FALLBACK_PROBABILITY)


def test_default_caisr_sfreq_is_usable():
    assert team_code.DEFAULT_CAISR_SFREQ == 2.0
    assert isinstance(team_code.DEFAULT_CAISR_SFREQ, float)
    assert team_code.DEFAULT_CAISR_SFREQ > 0
