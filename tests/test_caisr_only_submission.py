"""
MIT License

Copyright (c) 2026

End-to-end tests for the lean CAISR-only submission entry (SLEEP_ML_CAISR_ONLY).

Unlike the v19 pipeline, this entry reads ONLY the tiny algorithmic-annotation
EDFs and computes the 29-feature stage-transition + soft-prob core — the raw
physio EDF is never opened. That is the whole point (grader robustness: no
raw-signal processing, no torch, tiny I/O). These tests therefore build a
grader-format data folder from the REAL CAISR fixtures with NO physiological_data/
directory at all, and verify train_model -> load_model -> run_model round-trips
and returns a valid (bool, float) with physio absent.

The CAISR-only training path uses a ProcessPoolExecutor whose workers read the
real fixture EDFs, so no cross-process mocking is required.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from helper_code import (
    ALGORITHMIC_ANNOTATIONS_SUBFOLDER,
    DEMOGRAPHICS_FILE,
    HEADERS,
    PHYSIOLOGICAL_DATA_SUBFOLDER,
)

FIXTURE_DIR = Path(__file__).parent / 'fixtures' / 'caisr'
# Three fixtures that yield the full 29 non-null core features (all 5 prob channels).
_FULL_FIXTURES = ['S0001_11ch_2Hz.edf', 'I0007_10ch_2Hz.edf', 'I0007_7ch_1Hz.edf']


def _build_caisr_only_data(folder: str, n_per_class: int = 4) -> list[dict]:
    """Create a grader-format data folder with demographics.csv + CAISR EDFs and
    NO physiological_data/ dir. Returns the list of record dicts (for run_model).
    """
    algo_root = os.path.join(folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER)
    rows, records = [], []
    idx = 0
    for label in (0, 1):
        for k in range(n_per_class):
            fixture = _FULL_FIXTURES[idx % len(_FULL_FIXTURES)]
            site = fixture.split('_')[0]  # 'S0001' or 'I0007'
            bids = f'sub-{site}{idx:04d}'
            ses = 1
            site_dir = os.path.join(algo_root, site)
            os.makedirs(site_dir, exist_ok=True)
            shutil.copyfile(
                FIXTURE_DIR / fixture,
                os.path.join(site_dir, f'{bids}_ses-{ses}_caisr_annotations.edf'),
            )
            rows.append({
                HEADERS['site_id']: site,
                HEADERS['bids_folder']: bids,
                HEADERS['session_id']: ses,
                HEADERS['age']: 65.0 + idx,
                'Sex': 'M' if idx % 2 else 'F',
                HEADERS['label']: bool(label),
            })
            records.append({
                HEADERS['bids_folder']: bids,
                HEADERS['site_id']: site,
                HEADERS['session_id']: ses,
            })
            idx += 1
    pd.DataFrame(rows).to_csv(os.path.join(folder, DEMOGRAPHICS_FILE), index=False)
    return records


def test_caisr_only_env_toggle(monkeypatch):
    """_use_caisr_only_from_env recognizes {1,true,on} and nothing else."""
    import team_code
    for on in ('1', 'true', 'TRUE', 'on', ' On '):
        monkeypatch.setenv('SLEEP_ML_CAISR_ONLY', on)
        assert team_code._use_caisr_only_from_env() is True
    for off in ('0', 'false', '', 'yes', 'physio'):
        monkeypatch.setenv('SLEEP_ML_CAISR_ONLY', off)
        assert team_code._use_caisr_only_from_env() is False


def test_caisr_only_featurizer_shape():
    """The featurizer returns the 29-key core from a real fixture, {} on None."""
    import team_code
    from src.annotations import read_caisr_annotations

    assert team_code._extract_caisr_only_features(None) == {}
    ad = read_caisr_annotations(str(FIXTURE_DIR / 'S0001_11ch_2Hz.edf'))
    feats = team_code._extract_caisr_only_features(ad)
    assert len(feats) == 29
    assert 'transitions_per_hr' in feats and 'softprob_entropy_mean' in feats
    # A real ~900-epoch night -> the core is finite, not all-NaN.
    assert np.isfinite(feats['transitions_per_hr'])


def test_caisr_only_train_run_roundtrip_no_physio(monkeypatch):
    """train -> load -> run with SLEEP_ML_CAISR_ONLY set and NO physio present.

    Verifies: the model dict is the lean CAISR-only shape (caisr_only=True, no v19
    keys required), it trains on the 29-core, and run_model returns a valid
    (bool, float) reading only the annotation EDFs — proving the entry needs no
    raw physio.
    """
    import team_code

    monkeypatch.setenv('SLEEP_ML_CAISR_ONLY', '1')
    with tempfile.TemporaryDirectory() as tmp:
        data_folder = os.path.join(tmp, 'data')
        model_folder = os.path.join(tmp, 'model')
        os.makedirs(data_folder)
        records = _build_caisr_only_data(data_folder)

        # Sanity: there is genuinely no physiological_data directory.
        assert not os.path.exists(
            os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER)
        )

        team_code.train_model(data_folder, model_folder, verbose=False)
        model = team_code.load_model(model_folder, verbose=False)

        assert model.get('caisr_only') is True
        assert isinstance(model['threshold'], float)
        assert 0.0 <= model['threshold'] <= 1.0
        assert set(model['features']) <= {
            'transitions_per_hr', 'wake_transitions_per_hr', 'transition_entropy',
            'n_rem_periods', 'n_awakenings',
            'bout_mean_W', 'bout_mean_N1', 'bout_mean_N2', 'bout_mean_N3', 'bout_mean_REM',
            'bout_cv_W', 'bout_cv_N1', 'bout_cv_N2', 'bout_cv_N3', 'bout_cv_REM',
            'sol_epochs', 'rem_latency', 'wake_frac_1st', 'wake_frac_2nd',
            'tr_N2_W_per_hr', 'tr_REM_W_per_hr', 'tr_N3_W_per_hr',
            'tr_N2_N1_per_hr', 'tr_N2_REM_per_hr',
            'softprob_entropy_mean', 'softprob_entropy_p90', 'softprob_ambig_frac',
            'softprob_js_mean', 'softprob_js_p90',
        }

        for record in records:
            pred, prob = team_code.run_model(model, record, data_folder, verbose=False)
            assert isinstance(pred, bool)
            assert isinstance(prob, float)
            assert 0.0 <= prob <= 1.0


def test_caisr_only_run_returns_base_rate_when_annotation_missing(monkeypatch):
    """A record whose CAISR file is absent yields an all-NaN feature row and still
    returns a valid in-range probability (HGB native-NaN), not a crash."""
    import team_code

    monkeypatch.setenv('SLEEP_ML_CAISR_ONLY', '1')
    with tempfile.TemporaryDirectory() as tmp:
        data_folder = os.path.join(tmp, 'data')
        model_folder = os.path.join(tmp, 'model')
        os.makedirs(data_folder)
        _build_caisr_only_data(data_folder)
        team_code.train_model(data_folder, model_folder, verbose=False)
        model = team_code.load_model(model_folder, verbose=False)

        missing = {
            HEADERS['bids_folder']: 'sub-DOESNOTEXIST',
            HEADERS['site_id']: 'S0001',
            HEADERS['session_id']: 1,
        }
        pred, prob = team_code.run_model(model, missing, data_folder, verbose=False)
        assert isinstance(pred, bool)
        assert 0.0 <= prob <= 1.0
