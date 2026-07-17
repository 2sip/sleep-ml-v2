"""
MIT License

Copyright (c) 2026

Tests for PR-2: missingness -> NaN (not 0) through the normalization pipeline.

Background
----------
The bug: genuinely-missing / absent features were filled with 0 before the
QuantileTransformer (training ``fillna(0)``; inference
``reindex(fill_value=0).fillna(0)``). On real right-skewed features 0 sits
below the whole training distribution, so QT maps it to the -5.199 clip bound
(``scipy.stats.norm.ppf(1e-7)``) -- an out-of-distribution value the final
classifier never saw. Every degraded test-site record hit this.

The fix (in ``team_code.py``, commit 7b3e576):
  * training builds ``numeric_df_nan`` with NO ``fillna(0)`` -- QT fits and
    transforms with NaN present and passes it through; the final
    HistGradientBoostingClassifier handles NaN natively.
  * per-column medians of the QT-normalized ``X_norm`` are stored in
    ``model_dict['linear_impute_medians']`` and reused verbatim at inference so
    the three NaN-intolerant intermediate estimators (Ridge/BAI,
    RandomForest/ABD-ban, LogisticRegression/ABD-LOSO) impute identically at
    train and inference time, while the final classifier keeps seeing NaN.
  * inference reindexes with ``fill_value=np.nan`` and drops the trailing
    ``.fillna(0)``.

These tests prove the fix and lock the deepest invariant: for a record present
in training, its inference feature vector is element-wise identical (NaN
positions aligned, finite values equal) to the row the classifier was fit on.

Design
------
All deterministic tests are synthetic: an isolated probe (see the report) shows
a right-skewed positive column reproduces the exact -5.199 bound and NaN
pass-through through the real transformer, and synthetic data lets us guarantee
the CAISR-like column survives ABD (so it lands in ``robust_features``) -- which
a real jittered EDF cannot. One thin real-EDF smoke test featurizes S0001 once
and skips cleanly when the dataset is absent (CI has no dataset).
"""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

# Reuse the shipped harness from the integration suite.
from tests.test_integration_roundtrip import (
    _edf_paths_exist,
    _write_min_demographics,
)

# scipy.stats.norm.ppf(1e-7) -- the QuantileTransformer(output_distribution=
# 'normal') clip bound that master's fillna(0) collapsed missing features onto.
QT_CLIP_BOUND = -5.199337582192816


# ---------------------------------------------------------------------------
# Capturing classifier: records the exact frame passed to clf.fit (== training
# X_norm[final_cols], row order == training order) so the identity test compares
# against the classifier's real input rather than a hand-re-derived X_norm.
# ---------------------------------------------------------------------------
class _CapturingHGB(HistGradientBoostingClassifier):
    """HistGradientBoostingClassifier that records each fit() input frame."""

    fits: list = []

    def fit(self, X, y, **kwargs):  # noqa: D401 - thin spy
        _CapturingHGB.fits.append(X.copy() if hasattr(X, 'copy') else X)
        return super().fit(X, y, **kwargs)


# ---------------------------------------------------------------------------
# Synthetic data with a CAISR-like column: right-skewed, positive,
# label-correlated (survives ABD LOSO AUROC > 0.51) and site-neutral (never
# banned). 'C3-M2_alpha_rel_power' / 'C3-M2_slowing_ratio' feed BAI age_feats.
# ---------------------------------------------------------------------------
_CAISR_COL = 'caisr_arousal_index'


def _caisr_feature_dict(rng, label, age, drop_caisr=False):
    """One synthetic feature dict; the CAISR column is skewed and positive."""
    d = {
        'C3-M2_alpha_rel_power': 0.3 + 0.15 * label + rng.normal(0, 0.05),
        'C3-M2_slowing_ratio': 1.0 + 0.5 * label + rng.normal(0, 0.1),
        'C3-M2_spectral_entropy': 0.2 + rng.normal(0, 0.05),
        # Right-skewed positive, strongly label-correlated, identical across
        # sites -> passes the ABD LOSO filter and is never site-banned. 0 sits
        # below the whole distribution, so on master QT maps missing -> clip.
        _CAISR_COL: float(np.exp(rng.normal(0.5 + 1.2 * label, 0.35))),
    }
    if drop_caisr:
        d.pop(_CAISR_COL)
    return d


def _build_caisr_data(n_per_site=12, sites=('S1', 'S2'), drop_indices=(), seed=0):
    """Return (X_list, y_list, site_list, age_list).

    >=10 records per site so both qualify for a site-specific QT. Labels
    alternate within each site so LOSO folds are never single-class. Records in
    ``drop_indices`` omit the CAISR column entirely (genuinely-missing block).
    """
    rng = np.random.default_rng(seed)
    X_list, y_list, site_list, age_list = [], [], [], []
    idx = 0
    for site in sites:
        for k in range(n_per_site):
            label = k % 2
            age = 65.0 + rng.uniform(-8, 8)
            X_list.append(
                _caisr_feature_dict(rng, label, age, drop_caisr=idx in drop_indices)
            )
            y_list.append(label)
            site_list.append(site)
            age_list.append(float(age))
            idx += 1
    return X_list, y_list, site_list, age_list


def _train_capturing(tmp_dir, collected):
    """train_model with _collect_patient_data injected and clf.fit spied.

    Returns (model_dict, model_folder, data_folder, fit_X) where fit_X is the
    exact frame the final classifier was fit on (training X_norm[final_cols]).
    """
    import team_code

    data_folder = os.path.join(tmp_dir, 'data')
    model_folder = os.path.join(tmp_dir, 'model')
    os.makedirs(data_folder, exist_ok=True)
    _write_min_demographics(data_folder)

    _CapturingHGB.fits.clear()
    with patch('team_code._collect_patient_data', return_value=collected), \
         patch('team_code.HistGradientBoostingClassifier', _CapturingHGB):
        team_code.train_model(data_folder, model_folder, verbose=False)

    model_dict = team_code.load_model(model_folder, verbose=False)
    fit_X = _CapturingHGB.fits[-1]
    return model_dict, model_folder, data_folder, fit_X


def _capture_inference_X(model_dict, record, data_folder, feats, age):
    """Drive run_model on ``feats`` and return the frame handed to
    clf.predict_proba -- i.e. full_df[robust_features] at inference."""
    import team_code
    from helper_code import HEADERS

    clf = model_dict['model']
    captured: dict = {}
    original_predict_proba = clf.predict_proba

    def _spy(X):
        captured['X'] = X.copy()
        return original_predict_proba(X)

    def _fake_demo(path, p_id, ses_id):
        return {HEADERS['age']: float(age)}

    clf.predict_proba = _spy
    try:
        with patch('team_code.os.path.exists', side_effect=_edf_paths_exist), \
             patch('team_code.read_caisr_annotations', return_value=None), \
             patch('team_code.load_demographics', side_effect=_fake_demo), \
             patch('team_code.preprocess_edf',
                   return_value=(np.zeros((6, 100)), ['C3-M2'])), \
             patch('team_code.get_all_features', return_value=dict(feats)):
            pred, prob = team_code.run_model(
                model_dict, record, data_folder, verbose=False
            )
    finally:
        del clf.predict_proba  # restore the inherited method

    assert 'X' in captured, "clf.predict_proba was not reached (run_model fell back)"
    return captured['X'], pred, prob


# ---------------------------------------------------------------------------
# 1. Regression: a genuinely-missing feature reaches the classifier as NaN,
#    NOT 0 and NOT the -5.199 clip bound. Fails on master (fills 0 -> clip).
# ---------------------------------------------------------------------------
def test_missing_feature_is_nan_not_clip_bound():
    """A physio-only inference record (missing the whole CAISR block) yields NaN
    for the CAISR column at full_df[robust_features] -- never 0, never -5.199.

    On master (reindex(fill_value=0).fillna(0)) the missing column would be a
    FINITE clip-bound value, so the isnan assertion below fails on master. This
    is the core regression the PR fixes.
    """
    import team_code
    from helper_code import HEADERS

    collected = _build_caisr_data(seed=1)
    with tempfile.TemporaryDirectory() as tmp:
        model_dict, _, data_folder, _ = _train_capturing(tmp, collected)

        robust = model_dict['features']
        assert _CAISR_COL in robust, (
            f"Test precondition: CAISR column must survive ABD; got {robust}"
        )

        record = {
            HEADERS['bids_folder']: 'sub-000',
            HEADERS['site_id']: 'S1',           # known large site -> site QT
            HEADERS['session_id']: 1,
        }
        rng = np.random.default_rng(2)
        # Physio-only: CAISR column absent from the extracted features.
        physio_only = _caisr_feature_dict(rng, label=1, age=72, drop_caisr=True)
        assert _CAISR_COL not in physio_only

        X_final, pred, prob = _capture_inference_X(
            model_dict, record, data_folder, physio_only, age=72
        )

    value = X_final.iloc[0][_CAISR_COL]
    # Primary, fix-vs-master discriminator: NaN on the fix, finite on master.
    assert np.isnan(value), (
        f"Missing CAISR feature must reach the classifier as NaN; got {value!r}"
    )
    # Secondary (orchestrator-requested): not the clip bound, not 0.
    assert not np.isclose(value, QT_CLIP_BOUND, equal_nan=False)
    assert not np.isclose(value, 0.0, equal_nan=False)
    # Present features stay finite; the record still scores.
    assert np.isfinite(X_final.iloc[0]['C3-M2_alpha_rel_power'])
    assert isinstance(pred, bool) and 0.0 <= prob <= 1.0


# ---------------------------------------------------------------------------
# 2. Train == inference identity: the non-negotiable invariant. For a record
#    present in training, its inference vector equals the fit row exactly
#    (NaN-aligned, finite values within 1e-9). Compared against the captured
#    clf.fit input -- NOT a hand-re-derived X_norm -- so it is non-circular.
# ---------------------------------------------------------------------------
def test_train_equals_inference_identity():
    """full_df[robust_features] at inference == X_norm[final_cols] at fit time.

    The record chosen is one whose CAISR block was dropped during training, so
    the comparison exercises BOTH finite-value identity (QT + stored-median BAI)
    AND NaN-position alignment. Any nonzero finite diff is a real train/inference
    bug -- the tolerance is 1e-9, not to be loosened.
    """
    import team_code
    from helper_code import HEADERS

    # Drop the CAISR block for a couple of training records; identity-check one.
    drop_indices = (3, 15)
    collected = _build_caisr_data(drop_indices=drop_indices, seed=7)
    X_list, y_list, site_list, age_list = collected

    with tempfile.TemporaryDirectory() as tmp:
        model_dict, _, data_folder, fit_X = _train_capturing(tmp, collected)
        robust = model_dict['features']

        i = drop_indices[0]
        record = {
            HEADERS['bids_folder']: 'sub-train',
            HEADERS['site_id']: site_list[i],       # same site -> same QT
            HEADERS['session_id']: 1,
        }
        X_infer, _, _ = _capture_inference_X(
            model_dict, record, data_folder, X_list[i], age=age_list[i]
        )

    train_row = fit_X.iloc[i][robust].to_numpy(dtype=float)
    infer_row = X_infer.iloc[0][robust].to_numpy(dtype=float)

    train_nan = np.isnan(train_row)
    infer_nan = np.isnan(infer_row)
    assert np.array_equal(train_nan, infer_nan), (
        f"NaN positions differ: train={train_nan}, infer={infer_nan}"
    )
    # The dropped CAISR column must actually be NaN in both (real alignment).
    caisr_pos = list(robust).index(_CAISR_COL)
    assert train_nan[caisr_pos] and infer_nan[caisr_pos]

    finite = ~train_nan
    max_abs_diff = float(np.max(np.abs(train_row[finite] - infer_row[finite])))
    assert max_abs_diff < 1e-9, (
        f"Train/inference feature vectors diverge: max abs diff {max_abs_diff:g} "
        f"(> 1e-9). This is a real correctness bug -- do not loosen the tolerance."
    )


# ---------------------------------------------------------------------------
# 2b. Stored-medians mechanism, exercised: a MISSING age_feat at inference is
#     imputed with the stored training median (not nan_to_num=0) before it
#     reaches the BAI Ridge. This is the specific guarantee the identity test
#     above cannot reach (BAI is not in robust_features and its age_feats are
#     present there). Reverting inference line ~555 back to nan_to_num makes
#     this fail -- the parallel to "#1 fails on master".
# ---------------------------------------------------------------------------
def test_missing_age_feat_routed_through_stored_median():
    """When an age_feat is absent at inference, the value fed to age_reg.predict
    comes from the stored linear_impute_medians, not from nan_to_num(0)."""
    import team_code
    from helper_code import HEADERS

    collected = _build_caisr_data(seed=9)
    with tempfile.TemporaryDirectory() as tmp:
        model_dict, _, data_folder, _ = _train_capturing(tmp, collected)

        age_feats = model_dict['age_feats']
        assert age_feats, "need a model with non-empty age_feats"
        target = age_feats[0]

        # Poison the stored median for the target age_feat with a sentinel far
        # from any real QT-space value (and far from nan_to_num's 0).
        medians = model_dict['linear_impute_medians'].copy()
        medians[target] = 42.0
        model_dict['linear_impute_medians'] = medians

        record = {
            HEADERS['bids_folder']: 'sub-000',
            HEADERS['site_id']: 'S1',
            HEADERS['session_id']: 1,
        }
        rng = np.random.default_rng(9)
        feats = _caisr_feature_dict(rng, label=1, age=70)
        feats.pop(target)  # the age_feat is genuinely missing -> NaN at inference

        # Spy on the BAI Ridge input.
        age_reg = model_dict['age_reg']
        original_predict = age_reg.predict
        captured: dict = {}

        def _spy_predict(X):
            captured['X'] = np.asarray(X).copy()
            return original_predict(X)

        age_reg.predict = _spy_predict
        try:
            _capture_inference_X(model_dict, record, data_folder, feats, age=70)
        finally:
            del age_reg.predict

    assert 'X' in captured, "age_reg.predict was not reached"
    pos = age_feats.index(target)
    routed_value = captured['X'][0, pos]
    assert np.isclose(routed_value, 42.0), (
        f"Missing age_feat must be imputed with the stored median (42.0 sentinel), "
        f"got {routed_value!r}. A value of 0.0 means inference reverted to "
        f"nan_to_num and the stored-medians identity is broken."
    )


# ---------------------------------------------------------------------------
# 3. The stored-medians mechanism is persisted and shaped correctly.
# ---------------------------------------------------------------------------
def test_linear_impute_medians_stored_and_shaped():
    """model_dict['linear_impute_medians'] is a per-QT-column Series without BAI."""
    collected = _build_caisr_data(seed=3)
    with tempfile.TemporaryDirectory() as tmp:
        model_dict, _, _, _ = _train_capturing(tmp, collected)

    medians = model_dict['linear_impute_medians']
    assert isinstance(medians, pd.Series)
    # Medians are computed on X_norm BEFORE BAI is appended.
    assert 'BAI' not in medians.index
    # Every stored numeric column is represented.
    for col in model_dict['numeric_cols']:
        assert col in medians.index
    # Values live in QT-normalized space (roughly standard-normal) -> finite,
    # near-zero medians for present columns.
    assert np.isfinite(medians.loc[_CAISR_COL])


# ---------------------------------------------------------------------------
# 4. _impute_for_linear: all branches.
# ---------------------------------------------------------------------------
def test_impute_for_linear_all_branches():
    """Column in medians -> median; column absent or all-NaN median -> 0.0;
    fully-finite frame -> unchanged."""
    import team_code

    medians = pd.Series({'a': 5.0, 'c': np.nan})  # 'c' had an all-NaN train median

    frame = pd.DataFrame({
        'a': [np.nan, 2.0],   # present in medians -> filled with 5.0
        'b': [np.nan, 3.0],   # absent from medians -> 0.0
        'c': [np.nan, 4.0],   # median is NaN -> 0.0
    })
    out = team_code._impute_for_linear(frame, medians)
    assert out['a'].tolist() == [5.0, 2.0]
    assert out['b'].tolist() == [0.0, 3.0]
    assert out['c'].tolist() == [0.0, 4.0]
    assert not out.isna().any().any()

    # Fully-finite frame is returned unchanged (value-equal).
    finite = pd.DataFrame({'a': [1.0, 2.0], 'b': [3.0, 4.0]})
    out2 = team_code._impute_for_linear(finite, medians)
    pd.testing.assert_frame_equal(out2, finite)

    # Empty medians dict (old model) -> fillna({}) no-op then fillna(0.0).
    out3 = team_code._impute_for_linear(frame, {})
    assert not out3.isna().any().any()
    assert out3['a'].tolist() == [0.0, 2.0]


# ---------------------------------------------------------------------------
# 5. Intermediate vs final estimator contract: the final classifier receives
#    NaN; the imputed frame the intermediates saw is NaN-free.
# ---------------------------------------------------------------------------
def test_final_classifier_sees_nan_intermediates_do_not(monkeypatch):
    """After training on data where the CAISR block is entirely absent for some
    records, that column is NaN in the frame fed to the final classifier, while
    _impute_for_linear(<that frame>, medians) is NaN-free.

    That training completes at all proves the imputed frame reached
    Ridge/RandomForest/LogisticRegression (they raise on NaN).

    Augmentation is disabled (factor=0) so the biomarker-NaN count equals exactly
    the fixture-dropped records. PR-6 degradation ALSO nulls the CAISR block in
    randomly-chosen degraded copies, so with augmentation on the NaN count is a
    stochastic function of the RNG rather than the len(drop_indices) this test
    pins. The mask columns' own never-NaN / bypass-QT behaviour is covered
    end-to-end in tests/test_degradation.py; here we isolate the biomarker
    NaN-passthrough-vs-imputed-intermediate invariant this test was written for.
    """
    import team_code

    monkeypatch.setenv('SLEEP_ML_AUGMENT_FACTOR', '0')
    drop_indices = (2, 8, 14, 20)
    collected = _build_caisr_data(drop_indices=drop_indices, seed=5)
    with tempfile.TemporaryDirectory() as tmp:
        model_dict, _, _, fit_X = _train_capturing(tmp, collected)

    assert _CAISR_COL in model_dict['features']
    # Final classifier input carries genuine NaN for the dropped records.
    caisr_at_clf = fit_X[_CAISR_COL].to_numpy(dtype=float)
    assert np.isnan(caisr_at_clf).sum() == len(drop_indices)
    for i in drop_indices:
        assert np.isnan(fit_X.iloc[i][_CAISR_COL])

    # The imputed view (what the intermediate estimators consumed) is NaN-free.
    imputed = team_code._impute_for_linear(
        fit_X, model_dict['linear_impute_medians']
    )
    assert not imputed.isna().any().any(), (
        "Intermediate estimators must never receive NaN"
    )


# ---------------------------------------------------------------------------
# 6. Backward compatibility: an old model dict lacking 'linear_impute_medians'.
# ---------------------------------------------------------------------------
def test_run_model_backward_compat_missing_linear_medians():
    """run_model on a model dict without 'linear_impute_medians' falls back to
    the .get(..., {}) default -> _impute_for_linear(frame, {}) still runs."""
    import team_code
    from helper_code import HEADERS

    collected = _build_caisr_data(seed=6)
    with tempfile.TemporaryDirectory() as tmp:
        model_dict, _, data_folder, _ = _train_capturing(tmp, collected)

        old_model = dict(model_dict)
        old_model.pop('linear_impute_medians', None)
        assert 'linear_impute_medians' not in old_model

        record = {
            HEADERS['bids_folder']: 'sub-000',
            HEADERS['site_id']: 'S1',
            HEADERS['session_id']: 1,
        }
        rng = np.random.default_rng(6)
        feats = _caisr_feature_dict(rng, label=0, age=68)

        def _fake_demo(path, p_id, ses_id):
            return {HEADERS['age']: 68.0}

        with patch('team_code.os.path.exists', side_effect=_edf_paths_exist), \
             patch('team_code.read_caisr_annotations', return_value=None), \
             patch('team_code.load_demographics', side_effect=_fake_demo), \
             patch('team_code.preprocess_edf',
                   return_value=(np.zeros((6, 100)), ['C3-M2'])), \
             patch('team_code.get_all_features', return_value=feats):
            pred, prob = team_code.run_model(
                old_model, record, data_folder, verbose=False
            )

    assert isinstance(pred, bool)
    assert isinstance(prob, float)
    assert 0.0 <= prob <= 1.0


# ---------------------------------------------------------------------------
# 7. A record missing ALL features still returns a valid prediction
#    (PR #30 cascade intact through the NaN path).
# ---------------------------------------------------------------------------
def test_run_model_all_features_missing_returns_valid():
    """get_all_features returns {} -> every column reindexes to NaN -> the
    fallback cascade still yields a valid (bool, float)."""
    import team_code
    from helper_code import HEADERS

    collected = _build_caisr_data(seed=8)
    with tempfile.TemporaryDirectory() as tmp:
        model_dict, _, data_folder, _ = _train_capturing(tmp, collected)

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
             patch('team_code.preprocess_edf',
                   return_value=(np.zeros((6, 100)), ['C3-M2'])), \
             patch('team_code.get_all_features', return_value={}):
            pred, prob = team_code.run_model(
                model_dict, record, data_folder, verbose=False
            )

    assert isinstance(pred, bool)
    assert isinstance(prob, float)
    assert 0.0 <= prob <= 1.0


# ---------------------------------------------------------------------------
# Real-EDF smoke test (guarded). CI has no dataset -> skips cleanly. Locally it
# confirms the fix on authentic column names/scales: featurize S0001 once, jitter
# into a training set, then push a CAISR-less variant through inference and
# assert the dropped CAISR columns are NaN (not the clip bound) at the classifier.
# ---------------------------------------------------------------------------
_SAMPLE_EDF = os.environ.get(
    'SLEEP_ML_SAMPLE_EDF',
    '/Users/tsp/.cache/kagglehub/datasets/physionet/physionetchallenge2026data'
    '/versions/2/training_set/physiological_data/S0001/sub-S0001118139481_ses-1.edf',
)
_S0001_CAISR = os.path.join(
    os.path.dirname(__file__), 'fixtures', 'caisr', 'S0001_11ch_2Hz.edf'
)
_HAS_EDF = os.path.exists(_SAMPLE_EDF) and os.path.exists(_S0001_CAISR)


@pytest.fixture(scope='module')
def real_s0001_features():
    """Featurize the real S0001 physio EDF + CAISR annotations once."""
    if not _HAS_EDF:
        pytest.skip('Real S0001 physio EDF / CAISR fixture absent')
    from src.annotations import read_caisr_annotations
    from src.features import get_all_features
    from src.preprocess import preprocess_edf

    physio, physio_names = preprocess_edf(_SAMPLE_EDF, target_sfreq=100)
    if physio is None:
        pytest.skip('preprocess_edf returned None for S0001')
    algo = read_caisr_annotations(_S0001_CAISR)
    algo_names = list(algo.keys()) if algo else []
    demo = {'age': 70.0}
    feats = get_all_features(physio, physio_names, algo, algo_names, demo)
    caisr_cols = [k for k in feats if 'caisr' in k.lower() or 'event' in k.lower()]
    return feats, caisr_cols


@unittest.skipUnless(_HAS_EDF, 'Real S0001 EDF/CAISR fixture absent')
def test_real_s0001_missing_caisr_block_is_nan(real_s0001_features):
    """On real S0001 features, dropping the CAISR block at inference yields NaN
    (not the -5.199 clip bound) at the final classifier."""
    import team_code
    from helper_code import HEADERS

    feats, caisr_cols = real_s0001_features
    if not caisr_cols:
        pytest.skip('No CAISR-derived columns found in real S0001 features')

    rng = np.random.default_rng(0)

    def _jitter(base):
        d = {}
        for k, v in base.items():
            d[k] = float(v) + rng.normal(0, 1e-3 * (abs(float(v)) + 1.0)) \
                if np.isfinite(v) else v
        return d

    # Jitter into >=12 records x 2 sites; the CAISR block is present throughout.
    X_list, y_list, site_list, age_list = [], [], [], []
    for i in range(24):
        d = _jitter(feats)
        X_list.append(d)
        y_list.append(i % 2)
        site_list.append('S1' if i < 12 else 'S2')
        age_list.append(65.0 + rng.uniform(-8, 8))

    collected = (X_list, y_list, site_list, age_list)
    with tempfile.TemporaryDirectory() as tmp:
        model_dict, _, data_folder, _ = _train_capturing(tmp, collected)

        robust = model_dict['features']
        selected_caisr = [c for c in caisr_cols if c in robust]
        if not selected_caisr:
            pytest.skip('No real CAISR column survived ABD selection')

        record = {
            HEADERS['bids_folder']: 'sub-000',
            HEADERS['site_id']: 'S1',
            HEADERS['session_id']: 1,
        }
        physio_only = {k: v for k, v in feats.items() if k not in caisr_cols}

        X_final, pred, prob = _capture_inference_X(
            model_dict, record, data_folder, physio_only, age=70
        )

    for col in selected_caisr:
        value = X_final.iloc[0][col]
        assert np.isnan(value), f"{col} should be NaN, got {value!r}"
        assert not np.isclose(value, QT_CLIP_BOUND, equal_nan=False)
    assert isinstance(pred, bool) and 0.0 <= prob <= 1.0
