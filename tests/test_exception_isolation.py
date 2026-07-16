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

# (filename, n_channels).  The first entry is the file that crashes master:
# its stage/prob channels are 0.0333 Hz, so master's int(file_sfreq) == 0 and
# extract_caisr_events divides by zero.  PR-4a reads each channel at its native
# rate, so there is no single scalar to truncate — the crash is gone by design.
REAL_CAISR_FIXTURES = [
    ('I0007_6ch_0.033Hz.edf', 6),
    ('I0007_7ch_1Hz.edf', 7),
    ('I0007_10ch_2Hz.edf', 10),
    ('S0001_11ch_2Hz.edf', 11),
]

CRASHING_FIXTURE = REAL_CAISR_FIXTURES[0][0]
# The stage/probability channels' native rate; int() of it truncates to zero,
# which is exactly why master's file-level scalar was fatal here.
STAGE_SFREQ = 1.0 / 30.0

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
    """Load a real fixture the way team_code now does: native-rate reader.

    Returns (algo_data, algo_names) where algo_data maps lowercase labels to
    (array, sfreq) tuples — the PR-4a contract that replaced the MNE loop.
    """
    from src.annotations import read_caisr_annotations
    algo_data = read_caisr_annotations(str(FIXTURE_DIR / filename))
    return algo_data, list(algo_data)


# ===========================================================================
# 0. Fixture sanity — these EDFs are the evidence the rest of the file rests on
# ===========================================================================

@pytest.mark.parametrize('filename,n_ch', REAL_CAISR_FIXTURES)
def test_real_fixtures_have_expected_shape(filename, n_ch):
    """The committed CAISR EDFs are real; the stage channel keeps its native
    0.0333 Hz rate under the reader (not resampled to the file max)."""
    algo_data, algo_names = _load_fixture_caisr(filename)
    assert len(algo_names) == n_ch
    assert all(name == name.lower() for name in algo_names)
    assert 'stage_caisr' in algo_data
    _, stage_sfreq = algo_data['stage_caisr']
    assert stage_sfreq == pytest.approx(STAGE_SFREQ, rel=1e-3)


# ===========================================================================
# 1. REGRESSION: the 0.0333 Hz record no longer crashes (was §10c ZeroDivision)
# ===========================================================================

class TestNativeRateSurvivesCrashingFixture:
    """GROUND_TRUTH §10c: master did int(file_sfreq) == int(0.0333) == 0 and
    extract_caisr_events divided by zero on this exact file.  PR-4a reads each
    channel natively — there is no single scalar to truncate — so the record
    survives and produces plausible features."""

    def test_stage_sfreq_is_the_value_int_would_have_truncated(self):
        """Pins WHY the old scalar was fatal: the stage rate int()s to zero,
        but it now lives per-channel, never as one file-level divisor."""
        algo_data, _ = _load_fixture_caisr(CRASHING_FIXTURE)
        _, stage_sfreq = algo_data['stage_caisr']
        assert stage_sfreq == pytest.approx(STAGE_SFREQ, rel=1e-3)
        assert int(stage_sfreq) == 0

    def test_feature_path_survives_crashing_fixture(self):
        """The full feature path must survive the 0.0333 Hz record (no kwarg)."""
        algo_data, algo_names = _load_fixture_caisr(CRASHING_FIXTURE)
        physio, physio_names = _synthetic_physio()

        feats = get_all_features(physio, physio_names, algo_data, algo_names,
                                 {HEADERS['age']: 71.0})

        # A plausible night's sleep, not the 0-second night int() truncation gave.
        assert 'TST_hours' in feats
        assert 0.5 < feats['TST_hours'] < 16.0

    def test_load_caisr_annotations_returns_native_dict(self, tmp_path):
        """_load_caisr_annotations returns the 2-tuple (dict, names); the dict
        carries the stage channel at its native 0.0333 Hz rate."""
        data_folder = _build_data_folder(tmp_path, caisr_fixture=CRASHING_FIXTURE)

        algo_data, algo_names = team_code._load_caisr_annotations(
            data_folder, S_ID, P_ID, SES_ID
        )

        assert algo_data is not None, 'a valid 0.0333 Hz EDF must not be dropped'
        assert len(algo_names) == 6
        _, stage_sfreq = algo_data['stage_caisr']
        assert stage_sfreq == pytest.approx(STAGE_SFREQ, rel=1e-3)

    def test_run_model_survives_crashing_fixture_no_retry(
            self, tmp_path, model_data, stub_preprocess):
        """REGRESSION (master crashes here): run_model returns a real prediction
        and calls get_all_features exactly once — no ZeroDivisionError, and no
        Level-2 physio-only retry papering over a still-broken path."""
        data_folder = _build_data_folder(tmp_path, caisr_fixture=CRASHING_FIXTURE)
        calls = []

        def spy(*args, **kwargs):
            calls.append(1)
            return get_all_features(*args, **kwargs)

        with patch('team_code.get_all_features', side_effect=spy):
            binary, prob = team_code.run_model(
                model_data, _record(), data_folder, verbose=False
            )

        assert len(calls) == 1, f'expected no physio-only retry, got {len(calls)} calls'
        assert (binary, prob) == (True, STUB_PROB)

    def test_extract_patient_features_survives_crashing_fixture(
            self, tmp_path, stub_preprocess):
        """REGRESSION (master crashes here): the training path survives too."""
        data_folder = _build_data_folder(tmp_path, caisr_fixture=CRASHING_FIXTURE)
        calls = []

        def spy(*args, **kwargs):
            calls.append(1)
            return get_all_features(*args, **kwargs)

        with patch('team_code.get_all_features', side_effect=spy):
            result = team_code._extract_patient_features(
                _record(), data_folder, 0, {HEADERS['age']: 71.0}
            )

        assert result['ok'], f'featurization failed: {result}'
        assert len(calls) == 1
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

    @pytest.mark.parametrize('filename,n_ch', REAL_CAISR_FIXTURES)
    def test_organizer_loop_over_every_real_fixture(
            self, tmp_path, model_data, stub_preprocess, filename, n_ch):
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
            calls.append({'algo_data': algo_data, 'algo_names': algo_names})
            if len(calls) == 1:
                raise ValueError('malformed CAISR channel')
            return {'TST_hours': 6.0, 'Sleep_Efficiency': 0.9}

        with patch('team_code.get_all_features', side_effect=flaky):
            binary, prob = team_code.run_model(
                model_data, _record(), data_folder, verbose=False
            )

        # The retry actually happened, and it was physio-only (algo_data dropped
        # to None; PR-4a removed the caisr_sfreq scalar the retry used to reset).
        assert len(calls) == 2, 'Level-2 retry did not fire'
        assert calls[0]['algo_data'] is not None
        assert calls[1]['algo_data'] is None
        assert calls[1]['algo_names'] == []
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

class TestCaisrGuard:
    """PR-4a moved the per-channel rate validation into the reader; team_code's
    guard is now simply: reader returns falsy (None or {}) → CAISR disabled,
    yielding the (None, []) 2-tuple so the caller degrades to physio-only."""

    def test_reader_none_disables_caisr(self, tmp_path):
        """Unreadable/missing (reader → None) → (None, []) 2-tuple."""
        data_folder = _build_data_folder(tmp_path, caisr_fixture=CRASHING_FIXTURE)

        with patch('team_code.read_caisr_annotations', return_value=None):
            algo_data, algo_names = team_code._load_caisr_annotations(
                data_folder, S_ID, P_ID, SES_ID
            )

        assert (algo_data, algo_names) == (None, [])

    def test_reader_empty_dict_disables_caisr(self, tmp_path):
        """All channels unusable (reader → {}) is falsy → (None, [])."""
        data_folder = _build_data_folder(tmp_path, caisr_fixture=CRASHING_FIXTURE)

        with patch('team_code.read_caisr_annotations', return_value={}):
            algo_data, algo_names = team_code._load_caisr_annotations(
                data_folder, S_ID, P_ID, SES_ID
            )

        assert (algo_data, algo_names) == (None, [])

    def test_missing_file_disables_caisr(self, tmp_path):
        """No annotation EDF → (None, []); the reader's existence guard fires."""
        data_folder = _build_data_folder(tmp_path, caisr_fixture=None)

        algo_data, algo_names = team_code._load_caisr_annotations(
            data_folder, S_ID, P_ID, SES_ID
        )

        assert (algo_data, algo_names) == (None, [])

    def test_corrupt_file_disables_caisr(self, tmp_path):
        """A truncated/garbage EDF makes edfio raise → (None, []), no crash."""
        data_folder = _build_data_folder(
            tmp_path, caisr_bytes=b'not an edf header, not even close'
        )

        algo_data, algo_names = team_code._load_caisr_annotations(
            data_folder, S_ID, P_ID, SES_ID
        )

        assert (algo_data, algo_names) == (None, [])

    @pytest.mark.parametrize('filename,n_ch', REAL_CAISR_FIXTURES)
    def test_guard_does_not_over_trigger_on_real_files(self, tmp_path, filename, n_ch):
        """CATASTROPHIC FALSE NEGATIVE CHECK: every real EDF stays available.

        A guard that silently disabled CAISR everywhere would cost far more than
        the one record it was written to save.
        """
        data_folder = _build_data_folder(tmp_path, caisr_fixture=filename)

        algo_data, algo_names = team_code._load_caisr_annotations(
            data_folder, S_ID, P_ID, SES_ID
        )

        assert algo_data is not None, f'{filename} was wrongly rejected'
        assert len(algo_names) == n_ch
        assert all(k == k.lower() for k in algo_data), 'keys must be lowercased'
        assert 'stage_caisr' in algo_data
        _, stage_sfreq = algo_data['stage_caisr']
        assert stage_sfreq == pytest.approx(STAGE_SFREQ, rel=1e-3)

    def test_run_model_uses_caisr_for_a_valid_2hz_file(self, tmp_path, model_data,
                                                       stub_preprocess):
        """End-to-end: the 11-channel training-shape file really reaches the
        features, with native per-channel rates (no caisr_sfreq kwarg)."""
        data_folder = _build_data_folder(tmp_path, caisr_fixture='S0001_11ch_2Hz.edf')
        seen = {}

        def spy(physio, names, algo_data, algo_names, demo, **kw):
            seen['algo_names'] = algo_names
            seen['algo_data'] = algo_data
            return get_all_features(physio, names, algo_data, algo_names, demo, **kw)

        with patch('team_code.get_all_features', side_effect=spy):
            binary, prob = team_code.run_model(
                model_data, _record(), data_folder, verbose=False
            )

        assert len(seen['algo_names']) == 11
        # Native-rate dict: stage channel at 0.0333 Hz, arousal at 2 Hz.
        assert seen['algo_data']['stage_caisr'][1] == pytest.approx(STAGE_SFREQ, rel=1e-3)
        assert seen['algo_data']['arousal_caisr'][1] == pytest.approx(2.0, rel=1e-3)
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

    # NOTE: master's 'unusable sfreq' warning tested a file-level scalar guard
    # in team_code that PR-4a deleted (the reader now validates per channel).
    # That intent — bad/zero rates never crash and are surfaced — is re-covered
    # by tests/test_annotations.py (per-channel skip) and the reader's
    # 'unreadable annotation EDF' log asserted just above.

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


# NOTE: DEFAULT_CAISR_SFREQ was removed by PR-4a — there is no longer a single
# CAISR sfreq scalar to default, so its "usable default" test is obsolete. The
# native-rate reader carries a per-channel sfreq that is validated at read time
# (tests/test_annotations.py), which is what made the scalar unnecessary.
