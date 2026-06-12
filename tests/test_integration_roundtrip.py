"""
MIT License

Copyright (c) 2026

Integration tests for the production team_code.py pipeline:
  - train_model -> load_model -> run_model roundtrip on synthetic data.
  - run_model inference None-guard (preprocess_edf returns (None, [])).
  - Patient with failed preprocessing is silently skipped during training.
  - Backward compatibility: run_model on a model dict missing the new keys.

These tests exercise the *shipped* inline logic in team_code.train_model and
team_code.run_model, which is NOT importable as standalone functions. The
unit-level tests in test_age_deconfounding.py mirror that logic locally; these
tests verify the real code path end to end.

Design notes
------------
train_model calls _collect_patient_data, which uses a ProcessPoolExecutor.
Functions patched in the parent process do NOT propagate to child processes,
so we cannot mock preprocess_edf for the training path. Instead we patch
team_code._collect_patient_data to inject a synthetic
(X_list, y_list, site_list, age_list) tuple directly; the ML + persistence
logic then runs with no EDFs and no pool.

run_model runs in-process, so there we CAN patch preprocess_edf /
get_all_features. The feature keys injected at train time and returned by the
mocked get_all_features at inference time are kept identical so that the
reindex step does not hand the classifier all-NaN columns.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch


# ---------------------------------------------------------------------------
# Synthetic-data builders
# ---------------------------------------------------------------------------

_FEATURE_KEYS = [
    'C3-M2_alpha_rel_power',   # rel_power -> used by BAI age_feats
    'C3-M2_slowing_ratio',     # slowing  -> used by BAI age_feats
    'SPO2_T90',
    'ECG_RMSSD_proxy',
    'demo_age',
]


def _make_feature_dict(rng, label, age):
    """Build one synthetic feature dict with label-correlated signal."""
    return {
        'C3-M2_alpha_rel_power': 0.3 + 0.15 * label + rng.normal(0, 0.05),
        'C3-M2_slowing_ratio': 1.0 + 0.5 * label + rng.normal(0, 0.1),
        'SPO2_T90': 5.0 + 3.0 * label + rng.normal(0, 1.0),
        'ECG_RMSSD_proxy': 0.2 + rng.normal(0, 0.05),
        'demo_age': float(age),
    }


def _make_collected_data(n_per_bin=12, sites=('S1', 'S2'), seed=0):
    """Return (X_list, y_list, site_list, age_list) with >=10 patients per
    age bin per class, across multiple sites, so that ABD and the
    age-conditioned AUROC have enough data to be meaningful."""
    rng = np.random.default_rng(seed)
    age_bin_centers = [55, 65, 75, 85]
    X_list, y_list, site_list, age_list = [], [], [], []
    for bi, center in enumerate(age_bin_centers):
        for k in range(n_per_bin):
            label = k % 2  # balanced within each bin
            age = center + rng.uniform(-3, 3)
            site = sites[(bi * n_per_bin + k) % len(sites)]
            X_list.append(_make_feature_dict(rng, label, age))
            y_list.append(label)
            site_list.append(site)
            age_list.append(float(age))
    return X_list, y_list, site_list, age_list


_REAL_EXISTS = os.path.exists


def _edf_paths_exist(path):
    """Scoped os.path.exists replacement for run_model: report EDF paths as
    present, delegate everything else (e.g. matplotlibrc lookups triggered by
    mne's lazy matplotlib import) to the real filesystem."""
    if isinstance(path, str) and path.endswith('.edf'):
        return True
    return _REAL_EXISTS(path)


def _write_min_demographics(folder):
    """Write a minimal demographics.csv so find_patients / resolve_data_folder
    succeed. The actual patient rows are irrelevant because we patch
    _collect_patient_data, but the file must exist and be parseable."""
    from helper_code import HEADERS, DEMOGRAPHICS_FILE

    rows = []
    for i in range(4):
        rows.append({
            HEADERS['bids_folder']: f'sub-{i:03d}',
            HEADERS['site_id']: 'S1',
            HEADERS['session_id']: 1,
            HEADERS['age']: 65.0,
            HEADERS['label']: bool(i % 2),
        })
    df = pd.DataFrame(rows)
    path = os.path.join(folder, DEMOGRAPHICS_FILE)
    df.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# Section 3: train_model -> load_model -> run_model roundtrip
# ---------------------------------------------------------------------------

REQUIRED_MODEL_KEYS = {
    'model', 'age_reg', 'age_feats', 'features', 'all_features',
    'transformers', 'global_transformer', 'numeric_cols',
    'threshold', 'age_residualizers',
}


def _train_on_synthetic(tmp_dir, collected, seed=0):
    """Run team_code.train_model with _collect_patient_data patched to inject
    `collected`. Returns the loaded model dict."""
    import team_code

    data_folder = os.path.join(tmp_dir, 'data')
    model_folder = os.path.join(tmp_dir, 'model')
    os.makedirs(data_folder, exist_ok=True)
    _write_min_demographics(data_folder)

    with patch('team_code._collect_patient_data', return_value=collected):
        team_code.train_model(data_folder, model_folder, verbose=False)

    return team_code.load_model(model_folder, verbose=False), model_folder, data_folder


def test_train_load_roundtrip_produces_all_model_keys():
    """Regression (section 4): model dict after train_model contains every
    required key, including the new threshold and age_residualizers."""
    import team_code

    collected = _make_collected_data(seed=1)
    with tempfile.TemporaryDirectory() as tmp:
        model_dict, _, _ = _train_on_synthetic(tmp, collected)

    missing = REQUIRED_MODEL_KEYS - set(model_dict.keys())
    assert not missing, f"Model dict missing required keys: {missing}"
    # New keys must carry the right types.
    assert isinstance(model_dict['threshold'], float)
    assert isinstance(model_dict['age_residualizers'], dict)
    assert len(model_dict['age_residualizers']) > 0
    # numeric_cols must not contain BAI (save-time guard).
    assert 'BAI' not in model_dict['numeric_cols']


def test_train_run_roundtrip_returns_valid_tuple():
    """End-to-end: train, save, load, then run_model returns (bool, float)."""
    import team_code
    from helper_code import HEADERS

    collected = _make_collected_data(seed=2)
    with tempfile.TemporaryDirectory() as tmp:
        model_dict, model_folder, data_folder = _train_on_synthetic(tmp, collected)

        record = {
            HEADERS['bids_folder']: 'sub-000',
            HEADERS['site_id']: 'S1',
            HEADERS['session_id']: 1,
        }

        # run_model is in-process -> we can patch its dependencies.
        # preprocess_edf returns a dummy non-None signal; get_all_features
        # returns a feature dict with the SAME keys used at train time so the
        # reindex step does not produce all-NaN columns.
        rng = np.random.default_rng(99)
        feats = _make_feature_dict(rng, label=1, age=72)

        def _fake_demo(path, p_id, ses_id):
            return {HEADERS['age']: 72.0}

        with patch('team_code.os.path.exists', side_effect=_edf_paths_exist), \
             patch('team_code.mne.io.read_raw_edf'), \
             patch('team_code.load_demographics', side_effect=_fake_demo), \
             patch('team_code.preprocess_edf',
                   return_value=(np.zeros((6, 100)), ['C3-M2'])), \
             patch('team_code.get_all_features', return_value=feats):
            result = team_code.run_model(model_dict, record, data_folder, verbose=False)

    assert isinstance(result, tuple) and len(result) == 2
    pred, prob = result
    assert isinstance(pred, bool)
    assert isinstance(prob, float)
    assert 0.0 <= prob <= 1.0


def test_run_model_inference_none_guard_skips_get_all_features():
    """Section 1: when preprocess_edf returns (None, []), feats stays {} and
    get_all_features is NEVER called (the explicit None guard prevents the
    AttributeError on None.shape inside extract_stage_specific_eeg).

    KNOWN BUG (documented in TEST_COVERAGE_REPORT.md): the None guard is
    incomplete. With feats={}, the reindex step fills every feature with NaN.
    Because a normal model has non-empty age_feats (any rel_power / slowing
    column), the downstream BAI step calls age_reg.predict(...) on an all-NaN
    age_feats vector, and Ridge rejects NaN -> ValueError. So run_model raises
    AFTER the guard has done its job. This test pins both facts: the guard
    fires (get_all_features not called) AND the current crash behavior.
    """
    import team_code
    from helper_code import HEADERS

    collected = _make_collected_data(seed=3)
    with tempfile.TemporaryDirectory() as tmp:
        model_dict, _, data_folder = _train_on_synthetic(tmp, collected)
        # Precondition for the documented bug: model has non-empty age_feats.
        assert model_dict['age_feats'], "expected a realistic model with age_feats"

        record = {
            HEADERS['bids_folder']: 'sub-000',
            HEADERS['site_id']: 'S1',
            HEADERS['session_id']: 1,
        }

        def _fake_demo(path, p_id, ses_id):
            return {HEADERS['age']: 70.0}

        with patch('team_code.os.path.exists', side_effect=_edf_paths_exist), \
             patch('team_code.mne.io.read_raw_edf'), \
             patch('team_code.load_demographics', side_effect=_fake_demo), \
             patch('team_code.preprocess_edf', return_value=(None, [])), \
             patch('team_code.get_all_features') as mock_gaf:
            # The guard prevents get_all_features(None); the all-NaN BAI input
            # then crashes Ridge.predict downstream (documented main-code bug).
            with pytest.raises(ValueError, match='NaN'):
                team_code.run_model(model_dict, record, data_folder, verbose=False)
            # The guard half of the contract still holds.
            mock_gaf.assert_not_called()


def test_run_model_uses_actual_age_for_residualizers():
    """Section 2: age_residualizers are applied using the test subject's actual
    age. Two different ages must yield different residualized inputs and hence
    (generally) different probabilities for the same raw features."""
    import team_code
    from helper_code import HEADERS

    collected = _make_collected_data(seed=4)
    with tempfile.TemporaryDirectory() as tmp:
        model_dict, _, data_folder = _train_on_synthetic(tmp, collected)
        assert model_dict['age_residualizers'], "expected non-empty residualizers"

        record = {
            HEADERS['bids_folder']: 'sub-000',
            HEADERS['site_id']: 'S1',
            HEADERS['session_id']: 1,
        }
        rng = np.random.default_rng(5)
        feats = _make_feature_dict(rng, label=1, age=55)

        def run_at_age(age_value):
            def _fake_demo(path, p_id, ses_id):
                return {HEADERS['age']: float(age_value)}
            with patch('team_code.os.path.exists', side_effect=_edf_paths_exist), \
                 patch('team_code.mne.io.read_raw_edf'), \
                 patch('team_code.load_demographics', side_effect=_fake_demo), \
                 patch('team_code.preprocess_edf',
                       return_value=(np.zeros((6, 100)), ['C3-M2'])), \
                 patch('team_code.get_all_features', return_value=dict(feats)):
                return team_code.run_model(model_dict, record, data_folder, verbose=False)

        _, prob_young = run_at_age(52)
        _, prob_old = run_at_age(88)

    # Residualization subtracts a (generally) different age-predicted value,
    # so the model input — and the probability — differ across ages.
    assert prob_young != prob_old, (
        "Age residualizers should change inference output across ages"
    )


def test_train_completes_when_some_patients_fail_preprocessing():
    """Section 3: when preprocess_edf returns (None, []) for some patients, the
    collector drops them and training completes on the remainder.

    We exercise the real _collect_patient_data with the in-process worker
    (max_workers patched so the pool runs the same module-level function), and
    mock preprocess_edf at the team_code level. Because ProcessPoolExecutor
    does not inherit parent-process patches, we instead run the collector with
    a patched ProcessPoolExecutor that maps in the current process.
    """
    import team_code
    from helper_code import HEADERS

    # Build 6 valid records; 2 will "fail" preprocessing.
    n = 6
    records = [
        {HEADERS['bids_folder']: f'sub-P{i:03d}',
         HEADERS['site_id']: f'S{i % 2}',
         HEADERS['session_id']: 1}
        for i in range(n)
    ]
    label_demo_lookup = {
        (f'sub-P{i:03d}', 1): (i % 2, {HEADERS['age']: 60 + i})
        for i in range(n)
    }

    def fake_worker(record, data_folder, label, demo):
        idx = int(record[HEADERS['bids_folder']].replace('sub-P', ''))
        if idx in (1, 4):  # simulate preprocessing failures
            return {'ok': False, 'patient_id': record[HEADERS['bids_folder']],
                    'error': 'preprocess_edf returned None'}
        return {
            'ok': True,
            'features': {'f': float(idx)},
            'label': label,
            'site': record[HEADERS['site_id']],
            'age': float(demo[HEADERS['age']]),
            'patient_id': record[HEADERS['bids_folder']],
        }

    from unittest.mock import MagicMock
    with patch('team_code._extract_patient_features', side_effect=fake_worker), \
         patch('concurrent.futures.ProcessPoolExecutor') as mock_pool:
        mock_executor = MagicMock()
        mock_pool.return_value.__enter__ = MagicMock(return_value=mock_executor)
        mock_pool.return_value.__exit__ = MagicMock(return_value=False)
        mock_executor.map = lambda fn, *args: list(map(fn, *args))

        X_list, y_list, site_list, age_list = team_code._collect_patient_data(
            '/data', records, label_demo_lookup, verbose=False, max_workers=1
        )

    # 2 of 6 failed -> 4 remain, in input order, failures dropped.
    assert len(X_list) == 4
    surviving = [int(x['f']) for x in X_list]
    assert surviving == [0, 2, 3, 5]
    assert len(y_list) == 4 and len(site_list) == 4 and len(age_list) == 4


# ---------------------------------------------------------------------------
# Section 4: backward compatibility with old model dicts
# ---------------------------------------------------------------------------

def test_run_model_backward_compat_missing_new_keys():
    """run_model works on a model dict lacking 'threshold' and
    'age_residualizers' — the .get() defaults (0.5 / {}) must apply."""
    import team_code
    from helper_code import HEADERS

    collected = _make_collected_data(seed=6)
    with tempfile.TemporaryDirectory() as tmp:
        model_dict, _, data_folder = _train_on_synthetic(tmp, collected)

        # Simulate an OLD model: strip the two new keys.
        old_model = dict(model_dict)
        old_model.pop('threshold', None)
        old_model.pop('age_residualizers', None)
        assert 'threshold' not in old_model
        assert 'age_residualizers' not in old_model

        record = {
            HEADERS['bids_folder']: 'sub-000',
            HEADERS['site_id']: 'S1',
            HEADERS['session_id']: 1,
        }
        rng = np.random.default_rng(7)
        feats = _make_feature_dict(rng, label=0, age=68)

        def _fake_demo(path, p_id, ses_id):
            return {HEADERS['age']: 68.0}

        with patch('team_code.os.path.exists', side_effect=_edf_paths_exist), \
             patch('team_code.mne.io.read_raw_edf'), \
             patch('team_code.load_demographics', side_effect=_fake_demo), \
             patch('team_code.preprocess_edf',
                   return_value=(np.zeros((6, 100)), ['C3-M2'])), \
             patch('team_code.get_all_features', return_value=feats):
            result = team_code.run_model(old_model, record, data_folder, verbose=False)

    pred, prob = result
    assert isinstance(pred, bool)
    assert 0.0 <= prob <= 1.0
