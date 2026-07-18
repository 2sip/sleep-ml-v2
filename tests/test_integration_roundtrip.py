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
from unittest.mock import patch


# ---------------------------------------------------------------------------
# Synthetic-data builders
# ---------------------------------------------------------------------------

_FEATURE_KEYS = [
    'C3-M2_alpha_rel_power',   # rel_power -> used by BAI age_feats
    'C3-M2_slowing_ratio',     # slowing  -> used by BAI age_feats
    'SPO2_T90',
    'C3-M2_spectral_entropy',   # neutral kept feature (PR-9 removed ECG_RMSSD_proxy)
    'demo_age',
]


def _make_feature_dict(rng, label, age):
    """Build one synthetic feature dict with label-correlated signal."""
    return {
        'C3-M2_alpha_rel_power': 0.3 + 0.15 * label + rng.normal(0, 0.05),
        'C3-M2_slowing_ratio': 1.0 + 0.5 * label + rng.normal(0, 0.1),
        'SPO2_T90': 5.0 + 3.0 * label + rng.normal(0, 1.0),
        'C3-M2_spectral_entropy': 0.2 + rng.normal(0, 0.05),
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


def _make_mixed_site_data(n_total=48, n_sites=3, seed=10):
    """Non-degenerate data: mixed labels within each site so LOSO folds are
    never single-class. Includes a deliberately label-correlated feature
    ('good_feat') and a deliberately site-correlated feature ('site_feat')."""
    rng = np.random.default_rng(seed)
    site_names = [f'S{i}' for i in range(n_sites)]
    X_list, y_list, site_list, age_list = [], [], [], []
    for i in range(n_total):
        site = site_names[i % n_sites]  # round-robin by site
        label = (i // n_sites) % 2     # flips every n_sites patients
        X_list.append({
            'good_feat': float(label) + rng.normal(0, 0.2),
            'site_feat': float(i % n_sites),  # encodes site perfectly
            'noise_feat': rng.normal(0, 1.0),
        })
        y_list.append(label)
        site_list.append(site)
        age_list.append(65.0 + rng.uniform(-5, 5))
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
    # age_residualizers is kept for backward-compat (PR #17 removed residualization)
    # but is always an empty dict in the current implementation.
    assert isinstance(model_dict['age_residualizers'], dict)
    assert len(model_dict['age_residualizers']) == 0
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
             patch('team_code.read_caisr_annotations', return_value=None), \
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

    run_model must degrade gracefully: BAI falls back to 0.0 when the
    all-NaN age_feats guard fires (fix/run-model-nan-guard, PR #14), so the
    function returns a valid (bool, float) instead of raising ValueError.
    """
    import team_code
    from helper_code import HEADERS

    collected = _make_collected_data(seed=3)
    with tempfile.TemporaryDirectory() as tmp:
        model_dict, _, data_folder = _train_on_synthetic(tmp, collected)
        # Precondition: model has non-empty age_feats so the NaN path is exercised.
        assert model_dict['age_feats'], "expected a realistic model with age_feats"

        record = {
            HEADERS['bids_folder']: 'sub-000',
            HEADERS['site_id']: 'S1',
            HEADERS['session_id']: 1,
        }

        def _fake_demo(path, p_id, ses_id):
            return {HEADERS['age']: 70.0}

        with patch('team_code.os.path.exists', side_effect=_edf_paths_exist), \
             patch('team_code.read_caisr_annotations', return_value=None), \
             patch('team_code.load_demographics', side_effect=_fake_demo), \
             patch('team_code.preprocess_edf', return_value=(None, [])), \
             patch('team_code.get_all_features') as mock_gaf:
            pred, prob = team_code.run_model(model_dict, record, data_folder, verbose=False)
            # Guard fires — get_all_features never called with None physio.
            mock_gaf.assert_not_called()
            # Degrades gracefully: valid (bool, float) with prob in [0, 1].
            assert isinstance(pred, bool)
            assert isinstance(prob, float)
            assert 0.0 <= prob <= 1.0


def test_run_model_bai_changes_with_age(monkeypatch):
    """BAI = actual_age - age_reg.predict(age_feats) changes when age changes.

    age_residualizers were removed in PR #17 (pooled LOSO reverted to no
    residualization). The BAI computation via global Ridge regression is the
    remaining mechanism that makes inference age-dependent. Two very different
    ages must yield different BAI values and hence different probabilities.

    This test isolates BAI age-dependence from PR-6 degradation augmentation
    (factor=0). The synthetic _make_feature_dict has no validity masks, so with
    augmentation on the degraded copies add valid_* columns the originals lack;
    the resulting DataFrame widening perturbs ABD feature selection (ABD selects
    0 -> top-10 fallback) and can push BAI out of final_cols, making inference
    age-independent for reasons unrelated to the BAI mechanism under test. The
    augmentation path itself is covered end-to-end in tests/test_degradation.py.
    """
    import team_code
    from helper_code import HEADERS

    monkeypatch.setenv('SLEEP_ML_AUGMENT_FACTOR', '0')
    collected = _make_collected_data(seed=4)
    with tempfile.TemporaryDirectory() as tmp:
        model_dict, _, data_folder = _train_on_synthetic(tmp, collected)
        assert model_dict['age_feats'], "need a model with non-empty age_feats"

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
                 patch('team_code.read_caisr_annotations', return_value=None), \
                 patch('team_code.load_demographics', side_effect=_fake_demo), \
                 patch('team_code.preprocess_edf',
                       return_value=(np.zeros((6, 100)), ['C3-M2'])), \
                 patch('team_code.get_all_features', return_value=dict(feats)):
                return team_code.run_model(model_dict, record, data_folder, verbose=False)

        _, prob_young = run_at_age(50)
        _, prob_old = run_at_age(90)

    # BAI = actual_age - predicted_age differs between 50 and 90 → prob differs.
    assert prob_young != prob_old, (
        "BAI-adjusted inference must differ across ages when age_feats is non-empty"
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
             patch('team_code.read_caisr_annotations', return_value=None), \
             patch('team_code.load_demographics', side_effect=_fake_demo), \
             patch('team_code.preprocess_edf',
                   return_value=(np.zeros((6, 100)), ['C3-M2'])), \
             patch('team_code.get_all_features', return_value=feats):
            result = team_code.run_model(old_model, record, data_folder, verbose=False)

    pred, prob = result
    assert isinstance(pred, bool)
    assert 0.0 <= prob <= 1.0


# ---------------------------------------------------------------------------
# Section 5: ABD with non-degenerate (mixed site-label) data
# ---------------------------------------------------------------------------

def test_abd_selects_label_correlated_and_excludes_pure_site_feature():
    """ABD on non-degenerate data: 'good_feat' (label-correlated) is selected;
    'site_feat' (perfectly site-encoded, NO CI signal) is excluded.

    PR-7 removed the RandomForest site-predictability ban from team_code. A pure
    site fingerprint like 'site_feat' now reaches the LOSO AUROC filter (filter
    B) as any other candidate — and is excluded there because it cannot beat
    chance (>0.51) on CI in a held-out site. This test therefore passes both
    before and after the removal (it does not distinguish the two); the
    fail-on-master regression for the removal is
    test_ban_removal_keeps_site_confounded_ci_feature below.

    _make_mixed_site_data gives mixed labels within every site so LOSO folds are
    never single-class and the LR fitting path actually executes.
    """
    import team_code

    collected = _make_mixed_site_data(n_total=48, n_sites=3, seed=10)
    with tempfile.TemporaryDirectory() as tmp:
        model_dict, _, _ = _train_on_synthetic(tmp, collected)

    selected = model_dict['features']
    assert 'good_feat' in selected, (
        f"Expected label-correlated 'good_feat' to be ABD-selected; got: {selected}"
    )
    assert 'site_feat' not in selected, (
        f"Expected pure site feature 'site_feat' excluded by LOSO filter B; "
        f"features: {selected}"
    )


def _make_site_confounded_ci_data(n_per_site=6, n_sites=3, seed=10):
    """Data with a feature that is a STRONG site predictor AND carries genuine
    CI signal.

    'confounded_feat' = 3*label + 10*site_index + noise:
      - the 10*site_index offset makes it near-perfectly predict SITE, so the
        removed RandomForest ban would flag and DROP it on master;
      - the 3*label term makes it separate CI *within* each site, so filter B's
        LOSO AUROC (rank-based, invariant to the per-fold offset) keeps it.

    Small sites (n_per_site < 10) all route through the GLOBAL QuantileTransformer,
    which preserves the cross-site offset — this is what lets the old ban actually
    fire on master. (Per-site QT would normalize the offset away and make the ban
    inert.) 'good_feat' is a clean label feature; 'noise_feat' is pure noise.
    """
    rng = np.random.default_rng(seed)
    site_names = [f'S{i}' for i in range(n_sites)]
    X_list, y_list, site_list, age_list = [], [], [], []
    for s_idx in range(n_sites):
        for k in range(n_per_site):
            label = k % 2
            X_list.append({
                'confounded_feat': 3.0 * label + 10.0 * s_idx + rng.normal(0, 0.1),
                'good_feat': float(label) + rng.normal(0, 0.2),
                'noise_feat': rng.normal(0, 1.0),
            })
            y_list.append(label)
            site_list.append(site_names[s_idx])
            age_list.append(65.0 + rng.uniform(-5, 5))
    return X_list, y_list, site_list, age_list


def test_ban_removal_keeps_site_confounded_ci_feature():
    """REGRESSION for the PR-7 site-ban removal (fails on master, passes now).

    'confounded_feat' is BOTH a strong site predictor and a genuine CI biomarker.
    The removed RandomForest ban would exclude it on master purely for being
    site-predictable — a false exclusion of real signal. With the ban gone it is
    subject only to LOSO filter B, which keeps it (LOSO AUROC > 0.51). Verified
    empirically: master -> features == ['good_feat', 'noise_feat'] (dropped);
    new code -> 'confounded_feat' selected.

    Also covers items 3 & 5: training completes via the LOSO filter alone with
    no crash from the removed ban path, and run_model returns a valid
    (bool, float) end-to-end after the removal.
    """
    import team_code
    from helper_code import HEADERS

    collected = _make_site_confounded_ci_data()
    with tempfile.TemporaryDirectory() as tmp:
        model_dict, _, data_folder = _train_on_synthetic(tmp, collected)

        selected = model_dict['features']
        assert 'confounded_feat' in selected, (
            "PR-7 regression: a site-predictive BUT CI-carrying feature must "
            "survive (filter B), not be dropped by the removed ban; "
            f"features: {selected}"
        )

        # Item 5: the removal did not break selection/fallbacks — run_model
        # still returns a valid (bool, float) end to end.
        record = {
            HEADERS['bids_folder']: 'sub-000',
            HEADERS['site_id']: 'S0',
            HEADERS['session_id']: 1,
        }

        def _fake_demo(path, p_id, ses_id):
            return {HEADERS['age']: 65.0}

        feats = {'confounded_feat': 8.0, 'good_feat': 0.9, 'noise_feat': 0.1}
        with patch('team_code.os.path.exists', side_effect=_edf_paths_exist), \
             patch('team_code.read_caisr_annotations', return_value=None), \
             patch('team_code.load_demographics', side_effect=_fake_demo), \
             patch('team_code.preprocess_edf',
                   return_value=(np.zeros((6, 100)), ['C3-M2'])), \
             patch('team_code.get_all_features', return_value=feats):
            pred, prob = team_code.run_model(
                model_dict, record, data_folder, verbose=False)

    assert isinstance(pred, bool)
    assert isinstance(prob, float)
    assert 0.0 <= prob <= 1.0


def test_train_model_bai_zero_when_no_age_feats():
    """When no feature names contain 'rel_power' or 'slowing', age_feats is empty
    and BAI is set to 0.0 for all training samples (lines 290-291)."""
    import team_code

    collected = _make_mixed_site_data(seed=11)  # features: good/site/noise — no BAI inputs
    with tempfile.TemporaryDirectory() as tmp:
        model_dict, _, _ = _train_on_synthetic(tmp, collected)

    assert model_dict['age_feats'] == [], (
        "Expected empty age_feats when no rel_power/slowing features present"
    )


def test_run_model_bai_zero_when_no_age_feats():
    """run_model BAI fallback path (line 403): when age_feats is empty, BAI is 0.0."""
    import team_code
    from helper_code import HEADERS

    # Train a model that has no age_feats (feature names lack rel_power/slowing)
    collected = _make_mixed_site_data(seed=12)
    with tempfile.TemporaryDirectory() as tmp:
        model_dict, _, data_folder = _train_on_synthetic(tmp, collected)
    assert model_dict['age_feats'] == []

    record = {
        HEADERS['bids_folder']: 'sub-000',
        HEADERS['site_id']: 'S0',
        HEADERS['session_id']: 1,
    }

    def _fake_demo(path, p_id, ses_id):
        return {HEADERS['age']: 65.0}

    with patch('team_code.os.path.exists', side_effect=_edf_paths_exist), \
         patch('team_code.read_caisr_annotations', return_value=None), \
         patch('team_code.load_demographics', side_effect=_fake_demo), \
         patch('team_code.preprocess_edf',
               return_value=(np.zeros((6, 100)), ['C3-M2'])), \
         patch('team_code.get_all_features',
               return_value={'good_feat': 0.8, 'noise_feat': 0.1}):
        pred, prob = team_code.run_model(model_dict, record, data_folder, verbose=False)

    assert isinstance(pred, bool)
    assert 0.0 <= prob <= 1.0


def test_run_model_uses_global_qt_for_unknown_site():
    """When inference site is not in site_transformers, global_qt is used (line 394)."""
    import team_code
    from helper_code import HEADERS

    collected = _make_collected_data(seed=8)
    with tempfile.TemporaryDirectory() as tmp:
        model_dict, _, data_folder = _train_on_synthetic(tmp, collected)

        # Use a site that was not in training → not in site_transformers → global_qt
        record = {
            HEADERS['bids_folder']: 'sub-000',
            HEADERS['site_id']: 'UNKNOWN_SITE',
            HEADERS['session_id']: 1,
        }
        rng = np.random.default_rng(9)
        feats = _make_feature_dict(rng, label=0, age=68)

        def _fake_demo(path, p_id, ses_id):
            return {HEADERS['age']: 68.0}

        with patch('team_code.os.path.exists', side_effect=_edf_paths_exist), \
             patch('team_code.read_caisr_annotations', return_value=None), \
             patch('team_code.load_demographics', side_effect=_fake_demo), \
             patch('team_code.preprocess_edf',
                   return_value=(np.zeros((6, 100)), ['C3-M2'])), \
             patch('team_code.get_all_features', return_value=feats):
            pred, prob = team_code.run_model(model_dict, record, data_folder, verbose=False)

    assert isinstance(pred, bool)
    assert 0.0 <= prob <= 1.0


def test_resolve_data_folder_finds_training_set_subdir():
    """resolve_data_folder follows the training_set subdirectory (lines 39-42)."""
    import team_code
    from helper_code import DEMOGRAPHICS_FILE

    with tempfile.TemporaryDirectory() as tmp:
        # Put demographics.csv inside training_set, not at root
        sub = os.path.join(tmp, 'training_set')
        os.makedirs(sub)
        open(os.path.join(sub, DEMOGRAPHICS_FILE), 'w').close()

        resolved = team_code.resolve_data_folder(tmp)
        assert resolved == sub, f"Expected {sub!r}, got {resolved!r}"


def test_sleep_ml_max_workers_env_var():
    """SLEEP_ML_MAX_WORKERS env var overrides the worker count (lines 108-109)."""
    import team_code
    from helper_code import HEADERS
    from unittest.mock import MagicMock

    records = [{
        HEADERS['bids_folder']: 'sub-000',
        HEADERS['site_id']: 'S1',
        HEADERS['session_id']: 1,
    }]
    label_demo_lookup = {('sub-000', 1): (1, {HEADERS['age']: 65.0})}

    captured_workers = {}

    def fake_pool_cls(*args, **kwargs):
        captured_workers['max_workers'] = kwargs.get('max_workers')
        mock = MagicMock()
        mock.__enter__ = MagicMock(return_value=mock)
        mock.__exit__ = MagicMock(return_value=False)
        mock.map = lambda fn, *a: []
        return mock

    old_env = os.environ.pop('SLEEP_ML_MAX_WORKERS', None)
    try:
        os.environ['SLEEP_ML_MAX_WORKERS'] = '3'
        with patch('concurrent.futures.ProcessPoolExecutor', side_effect=fake_pool_cls):
            team_code._collect_patient_data('/data', records, label_demo_lookup, verbose=False)
        assert captured_workers['max_workers'] == 3
    finally:
        if old_env is None:
            os.environ.pop('SLEEP_ML_MAX_WORKERS', None)
        else:
            os.environ['SLEEP_ML_MAX_WORKERS'] = old_env


def test_train_model_parses_nan_and_string_labels():
    """Label parsing (lines 178-183): 'True'→1, 'False'→0, NaN→-1.

    When a CSV column has mixed types (strings + NaN), pandas reads all values
    as object dtype. String 'True'/'False' round-trip correctly. Numeric labels
    (1/0) should be in a homogeneous numeric column; that case is not exercised
    here because mixing a numeric 1 with string 'True' causes CSV to serialize
    the 1 as '1', which the string branch then maps to 0.
    """
    import team_code
    from helper_code import HEADERS, DEMOGRAPHICS_FILE

    captured = {}

    def capture_collect(data_folder, patients, label_demo_lookup, verbose,
                        max_workers=None):
        captured['lookup'] = dict(label_demo_lookup)
        return _make_collected_data(seed=99)

    with tempfile.TemporaryDirectory() as tmp:
        data_folder = os.path.join(tmp, 'data')
        os.makedirs(data_folder)
        rows = [
            {HEADERS['bids_folder']: 'p1', HEADERS['site_id']: 'S1',
             HEADERS['session_id']: 'ses1', HEADERS['age']: 60.0,
             HEADERS['label']: 'True'},       # string → 1
            {HEADERS['bids_folder']: 'p2', HEADERS['site_id']: 'S1',
             HEADERS['session_id']: 'ses1', HEADERS['age']: 70.0,
             HEADERS['label']: 'False'},      # string → 0
            {HEADERS['bids_folder']: 'p3', HEADERS['site_id']: 'S1',
             HEADERS['session_id']: 'ses1', HEADERS['age']: 80.0,
             HEADERS['label']: float('nan')}, # NaN → -1 (dropped)
            {HEADERS['bids_folder']: 'p4', HEADERS['site_id']: 'S1',
             HEADERS['session_id']: 'ses1', HEADERS['age']: 75.0,
             HEADERS['label']: 'true'},       # lowercase string → 1 (casefold)
        ]
        pd.DataFrame(rows).to_csv(
            os.path.join(data_folder, DEMOGRAPHICS_FILE), index=False
        )

        model_folder = os.path.join(tmp, 'model')
        with patch('team_code._collect_patient_data', side_effect=capture_collect):
            team_code.train_model(data_folder, model_folder, verbose=False)

    lookup = captured['lookup']
    assert lookup[('p1', 'ses1')][0] == 1,  "'True' should parse to 1"
    assert lookup[('p2', 'ses1')][0] == 0,  "'False' should parse to 0"
    assert lookup[('p3', 'ses1')][0] == -1, "NaN should parse to -1"
    assert lookup[('p4', 'ses1')][0] == 1,  "'true' (lowercase) should parse to 1"


def test_train_model_verbose_logs_extraction_message():
    """verbose=True path (line 186): logger.info is called before extraction."""
    import team_code, logging

    collected = _make_collected_data(seed=21)
    with tempfile.TemporaryDirectory() as tmp:
        data_folder = os.path.join(tmp, 'data')
        model_folder = os.path.join(tmp, 'model')
        os.makedirs(data_folder)
        _write_min_demographics(data_folder)
        with patch('team_code._collect_patient_data', return_value=collected):
            team_code.train_model(data_folder, model_folder, verbose=True)
    # If we got here without exception, verbose path executed.


def test_load_model_raises_when_file_missing():
    """load_model raises FileNotFoundError with CRITICAL message (line 329)."""
    import team_code

    with tempfile.TemporaryDirectory() as tmp:
        try:
            team_code.load_model(tmp, verbose=False)
            assert False, "Expected FileNotFoundError"
        except FileNotFoundError as exc:
            assert 'CRITICAL' in str(exc)


def test_collect_patient_data_skips_unlabeled_and_unknown_records():
    """_collect_patient_data filters: missing-from-lookup (line 118) and
    label not in [0,1] (line 121) both trigger continue."""
    import team_code
    from helper_code import HEADERS
    from unittest.mock import MagicMock

    records = [
        {HEADERS['bids_folder']: 'p_known', HEADERS['site_id']: 'S1', HEADERS['session_id']: 1},
        {HEADERS['bids_folder']: 'p_missing', HEADERS['site_id']: 'S1', HEADERS['session_id']: 1},
        {HEADERS['bids_folder']: 'p_unlabeled', HEADERS['site_id']: 'S1', HEADERS['session_id']: 1},
    ]
    label_demo_lookup = {
        ('p_known', 1): (1, {HEADERS['age']: 65.0}),
        # p_missing not in lookup → line 118 fires
        ('p_unlabeled', 1): (-1, {HEADERS['age']: 70.0}),  # label=-1 → line 121 fires
    }

    def fake_worker(record, data_folder, label, demo):
        return {'ok': True, 'features': {'f': 1.0}, 'label': label,
                'site': 'S1', 'age': 65.0, 'patient_id': record[HEADERS['bids_folder']]}

    with patch('team_code._extract_patient_features', side_effect=fake_worker), \
         patch('concurrent.futures.ProcessPoolExecutor') as mock_pool:
        mock_exc = MagicMock()
        mock_pool.return_value.__enter__ = MagicMock(return_value=mock_exc)
        mock_pool.return_value.__exit__ = MagicMock(return_value=False)
        mock_exc.map = lambda fn, *args: list(map(fn, *args))

        X_list, y_list, _, _ = team_code._collect_patient_data(
            '/data', records, label_demo_lookup, verbose=False, max_workers=1
        )

    # Only p_known has label in [0,1] and exists in lookup
    assert len(X_list) == 1
    assert y_list == [1]


def test_train_model_raises_when_no_valid_patients():
    """train_model raises when _collect_patient_data returns empty lists (line 193)."""
    import team_code

    with tempfile.TemporaryDirectory() as tmp:
        data_folder = os.path.join(tmp, 'data')
        model_folder = os.path.join(tmp, 'model')
        os.makedirs(data_folder)
        _write_min_demographics(data_folder)

        with patch('team_code._collect_patient_data', return_value=([], [], [], [])):
            try:
                team_code.train_model(data_folder, model_folder, verbose=False)
                assert False, "Expected an exception but none was raised"
            except Exception as exc:
                assert 'No valid patient data' in str(exc)


def test_train_model_tolerates_inf_in_features():
    """train_model must not crash when features contain inf or -inf.

    QuantileTransformer raises ValueError on inf; the fix is
    replace([np.inf, -np.inf], np.nan).fillna(0) before fit_transform.
    """
    import team_code

    rng = np.random.default_rng(42)
    collected = _make_collected_data(seed=5)
    X_list, y_list, site_list, age_list = collected

    # Inject inf and -inf into two different features across patients.
    X_list[0]['C3-M2_alpha_rel_power'] = float('inf')
    X_list[1]['C3-M2_slowing_ratio'] = float('-inf')
    X_list[2]['SPO2_mean'] = float('inf')

    with tempfile.TemporaryDirectory() as tmp:
        data_folder = os.path.join(tmp, 'data')
        model_folder = os.path.join(tmp, 'model')
        os.makedirs(data_folder)
        _write_min_demographics(data_folder)

        # Must not raise ValueError("Input X contains infinity ...")
        with patch('team_code._collect_patient_data',
                   return_value=(X_list, y_list, site_list, age_list)):
            team_code.train_model(data_folder, model_folder, verbose=False)

        model_dict = team_code.load_model(model_folder, verbose=False)
        assert 'model' in model_dict


def test_run_model_tolerates_inf_in_features():
    """run_model must not crash when extracted features contain inf.

    The inference path sanitises with replace([inf, -inf], nan).fillna(0)
    before passing to the QuantileTransformer.
    """
    import team_code
    from helper_code import HEADERS

    collected = _make_collected_data(seed=6)
    with tempfile.TemporaryDirectory() as tmp:
        model_dict, model_folder, data_folder = _train_on_synthetic(tmp, collected)

        record = {
            HEADERS['bids_folder']: 'sub-000',
            HEADERS['site_id']: 'S1',
            HEADERS['session_id']: 1,
        }
        rng = np.random.default_rng(77)
        feats = _make_feature_dict(rng, label=1, age=70)
        # Poison two features with inf.
        feats['C3-M2_alpha_rel_power'] = float('inf')
        feats['SPO2_mean'] = float('-inf')

        with patch('team_code.os.path.exists', side_effect=_edf_paths_exist), \
             patch('team_code.read_caisr_annotations', return_value=None), \
             patch('team_code.load_demographics',
                   return_value={HEADERS['age']: 70.0}), \
             patch('team_code.preprocess_edf',
                   return_value=(np.zeros((1, 100)), ['F3-M2'])), \
             patch('team_code.get_all_features', return_value=feats):
            label, prob = team_code.run_model(
                model_dict, record, data_folder, verbose=False
            )

        assert isinstance(label, (bool, np.bool_))
        assert 0.0 <= prob <= 1.0
