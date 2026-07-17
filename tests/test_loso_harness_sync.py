"""
MIT License

Copyright (c) 2026

Tests that evaluate_loso.py (THE local LOSO measurement instrument) is synced to
the corrected team_code.py pipeline. Two syncs are covered:

  PR-2 parity (NaN handling): missingness reaches the final
    HistGradientBoostingClassifier as NaN (passed through natively). The
    NaN-intolerant intermediate estimators -- the ABD LogisticRegression LOSO
    probe and the BAI Ridge -- are median-filled via _impute_for_linear, with the
    medians drawn from the TRAINING fold only (no leakage). fit_bai now returns a
    3-tuple (age_reg, age_feats, medians); add_bai takes those medians to impute
    the held-out fold identically.

  PR-7 parity (site-ban removal): the RandomForest site-predictability ban was
    removed; a pure site fingerprint is instead excluded by the LOSO AUROC > 0.51
    filter. RandomForestClassifier / cross_val_score imports are gone.

Regression note: the NaN-parity tests below (test_abd_runs_on_nan_frame,
test_fit_bai_returns_3tuple_and_add_bai_finite_on_nan,
test_add_bai_uses_train_median_not_val_median) all exercise code paths that
raised `ValueError: Input X contains NaN` on the PRE-SYNC harness (commit
122fda3^). They are the guard against that crash recurring.

This module imports from `evaluate_loso` (the instrument). Do NOT confuse it with
`research.evaluate_loso_ensemble`, the older separate copy tested by
tests/test_loso_pipeline.py against the old 2-tuple fit_bai / RandomForest ban.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

import evaluate_loso as EL
from evaluate_loso import (
    _impute_for_linear,
    add_bai,
    adversarial_biomarker_discovery,
    evaluate_loso_pipeline,
    fit_bai,
)


# ---------------------------------------------------------------------------
# Frame builders
# ---------------------------------------------------------------------------

def _make_ban_frame(seed: int = 1, n_per_site: int = 40) -> pd.DataFrame:
    """Frame with three signal types for the site-ban-removal tests.

    - pure_site      : EXACTLY constant within each site (a site fingerprint) and
                       carries NO label signal. Within a held-out fold every
                       prediction ties, so its LOSO AUROC is exactly 0.5 and it is
                       excluded by the AUROC > 0.51 filter -- deterministically,
                       independent of seed.
    - clean_signal   : label-carrying, site-blind.
    - confound_signal: BOTH site-confounded (a large per-site offset) AND
                       label-carrying. Because AUROC is ranked within each
                       single-site fold, the constant offset cancels and the
                       within-fold label signal makes it clear the filter -- so it
                       is SELECTED. A RandomForest ban would have dropped it; the
                       filter keeps it. This is the ban-vs-filter distinguisher.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for s_i, site in enumerate(('S1', 'S2', 'S3')):
        for i in range(n_per_site):
            label = i % 2
            rows.append({
                'pure_site': float(s_i) * 10.0,
                'clean_signal': float(label) * 2.0 + rng.normal(0, 0.5),
                'confound_signal': float(label) * 3.0 + s_i * 20.0 + rng.normal(0, 0.3),
                'label': label,
                'SiteID': site,
            })
    return pd.DataFrame(rows)


def _make_nan_abd_frame(seed: int = 1, n_per_site: int = 40) -> pd.DataFrame:
    """ABD frame carrying scattered NaN in a feature, plus a clean signal.

    The NaN are scattered across ALL sites (not confined to one held-out site) so
    every LOSO training fold contains NaN in 'missing_block'. That is what fed a
    NaN into the pre-sync LogisticRegression probe and raised `ValueError: Input X
    contains NaN`; the sync median-fills the probe input so it now completes.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for _s_i, site in enumerate(('S1', 'S2', 'S3')):
        for i in range(n_per_site):
            label = i % 2
            block = float(label) + rng.normal(0, 0.5)
            if i % 6 == 0:
                block = np.nan  # missing in every site -> in every training fold
            rows.append({
                'signal': float(label) * 2.0 + rng.normal(0, 0.5),
                'missing_block': block,
                'label': label,
                'SiteID': site,
            })
    return pd.DataFrame(rows)


def _write_loso_csvs(tmp_dir: str, inject_nan: bool = True,
                     n_per_bin: int = 14, seed: int = 0):
    """Write a (feature_csv, demo_csv) pair for evaluate_loso_pipeline.

    Each (site, age-bin) cell gets >= MIN_BIN_PATIENTS patients of both classes so
    at least one fold yields a defined age-conditioned AUROC. When inject_nan is
    True, an age-feature ('C3-M2_slowing_ratio', which routes through the BAI
    Ridge) and a plain feature carry NaN for a subset of patients.
    """
    rng = np.random.default_rng(seed)
    age_centers = [55, 65, 75, 85]
    rows = []
    pid = 0
    for site in ('S1', 'S2', 'S3'):
        for center in age_centers:
            for k in range(n_per_bin):
                label = k % 2
                slowing = 1.0 + 0.6 * label + rng.normal(0, 0.2)
                spo2 = 4.0 + 2.0 * label + rng.normal(0, 1.0)
                if inject_nan and (pid % 7 == 0):
                    slowing = np.nan  # missing age-feature -> BAI Ridge must impute
                if inject_nan and (pid % 11 == 0):
                    spo2 = np.nan     # missing plain feature -> reaches HGB as NaN
                rows.append({
                    'BidsFolder': f'sub-{pid:04d}',
                    'SiteID': site,
                    'label': label,
                    'C3-M2_slowing_ratio': slowing,
                    'SPO2_T90': spo2,
                    'noise_feat': rng.standard_normal(),
                    'Age': center + rng.uniform(-3, 3),
                })
                pid += 1
    df = pd.DataFrame(rows)
    feat_path = os.path.join(tmp_dir, 'features.csv')
    demo_path = os.path.join(tmp_dir, 'demographics.csv')
    df.drop(columns=['Age']).to_csv(feat_path, index=False)
    df[['BidsFolder', 'Age']].to_csv(demo_path, index=False)
    return feat_path, demo_path


# ---------------------------------------------------------------------------
# PR-2 parity: NaN handling (these would CRASH on the pre-sync harness)
# ---------------------------------------------------------------------------

def test_abd_runs_on_nan_frame():
    """adversarial_biomarker_discovery runs on a frame with NaN (a missing feature
    block) without raising, and returns a sensible selection.

    PRE-SYNC (122fda3^) this raised `ValueError: Input X contains NaN` because the
    LogisticRegression LOSO probe was fed X_norm directly. The sync median-fills
    the probe input via _impute_for_linear, so it now completes.
    """
    df = _make_nan_abd_frame(seed=1)
    cols = ['signal', 'missing_block']
    assert df[cols].isna().any().any(), 'fixture must actually contain NaN'

    selected = adversarial_biomarker_discovery(
        df[cols], df['label'], df['SiteID'], cols, loso_threshold=0.51,
    )

    assert isinstance(selected, list)
    assert len(selected) >= 1
    assert set(selected).issubset(set(cols))
    # The site-blind label-carrying feature must survive the LOSO filter.
    assert 'signal' in selected


def test_fit_bai_returns_3tuple_and_add_bai_finite_on_nan():
    """fit_bai on NaN-containing X_norm[age_feats] returns a 3-tuple
    (age_reg, age_feats, medians) and does not raise; add_bai with those medians
    yields a FINITE BAI column even when the held-out frame has NaN in age_feats.

    PRE-SYNC this raised `ValueError: Input X contains NaN` in the Ridge fit, and
    fit_bai returned a 2-tuple with no medians to thread through.
    """
    rng = np.random.default_rng(3)
    ages_tr = rng.uniform(50, 89, 60)
    feat = 2.0 + 0.05 * (ages_tr - 70) + rng.normal(0, 0.1, 60)
    feat[::9] = np.nan  # missing values in the training age-feature
    X_tr = pd.DataFrame({'C3-M2_rel_power_delta': feat})
    assert X_tr.isna().any().any(), 'training age-feature must contain NaN'

    result = fit_bai(X_tr, ages_tr, ['C3-M2_rel_power_delta'])
    assert isinstance(result, tuple) and len(result) == 3
    age_reg, age_feats, medians = result
    assert age_feats == ['C3-M2_rel_power_delta']
    assert isinstance(medians, pd.Series)
    assert np.isfinite(medians['C3-M2_rel_power_delta'])

    ages_val = np.array([60.0, 72.0, 85.0])
    X_val = pd.DataFrame({'C3-M2_rel_power_delta': [np.nan, 2.1, np.nan]})
    out = add_bai(X_val, ages_val, age_reg, age_feats, medians)
    assert 'BAI' in out.columns
    assert np.all(np.isfinite(out['BAI'].to_numpy()))


def test_add_bai_uses_train_median_not_val_median():
    """No-leakage property: add_bai imputes the held-out fold with the TRAINING
    medians returned by fit_bai -- never medians recomputed from the held-out
    frame.

    Construction: a val frame that is ENTIRELY NaN in the age-feature. With the
    correct (train-median) imputation the column is filled to the training median,
    so BAI == ages - age_reg.predict(train_median_row). A leakage bug that
    recomputed the median from the (all-NaN) val frame would fall back to 0.0, so
    BAI would equal ages - age_reg.predict(0-row) instead. A guard assertion first
    proves these two predictions differ (else the test would pass vacuously).
    """
    rng = np.random.default_rng(5)
    ages_tr = rng.uniform(50, 89, 60)
    # Center the age-feature at ~2.0 (well away from 0) and correlate it with age
    # so the Ridge(alpha=10) coefficient does not shrink to ~0.
    feat = 2.0 + 0.05 * (ages_tr - 70) + rng.normal(0, 0.1, 60)
    X_tr = pd.DataFrame({'C3-M2_rel_power_delta': feat})

    age_reg, age_feats, medians = fit_bai(X_tr, ages_tr, ['C3-M2_rel_power_delta'])
    train_median = float(medians['C3-M2_rel_power_delta'])

    pred_train_median = float(age_reg.predict([[train_median]])[0])
    pred_zero = float(age_reg.predict([[0.0]])[0])
    # Guard: the two imputations must produce DIFFERENT predictions, otherwise the
    # test cannot discriminate train-median from val-recompute (0.0) imputation.
    assert abs(pred_train_median - pred_zero) > 1.0, (
        'guard failed: train-median and 0.0 predictions coincide, so the test '
        'would not detect a val-recompute leakage bug'
    )

    ages_val = np.array([60.0, 75.0, 80.0])
    X_val = pd.DataFrame({'C3-M2_rel_power_delta': [np.nan, np.nan, np.nan]})
    out = add_bai(X_val, ages_val, age_reg, age_feats, medians)

    bai = out['BAI'].to_numpy()
    assert np.all(np.isfinite(bai))
    expected_train = ages_val - pred_train_median
    expected_leak = ages_val - pred_zero
    np.testing.assert_allclose(bai, expected_train, rtol=0, atol=1e-9)
    # And it must NOT match the leakage (0.0-fill) result.
    assert not np.allclose(bai, expected_leak)


def test_impute_for_linear_behaviors():
    """_impute_for_linear: present columns are median-filled; a column absent from
    medians (or whose training median is NaN) falls back to 0.0; a fully-finite
    frame is returned unchanged."""
    frame = pd.DataFrame({
        'present': [np.nan, 1.0, 3.0],       # median 2.0 (over non-NaN) supplied
        'absent': [np.nan, 5.0, np.nan],     # no entry in medians -> 0.0
        'allnan_train': [np.nan, np.nan, 9.0],  # train median is NaN -> 0.0
    })
    medians = pd.Series({'present': 2.0, 'allnan_train': np.nan})

    out = _impute_for_linear(frame, medians)

    # Present column: NaN -> supplied training median; existing values untouched.
    assert out['present'].tolist() == [2.0, 1.0, 3.0]
    # Absent-from-medians column: NaN -> 0.0; existing values untouched.
    assert out['absent'].tolist() == [0.0, 5.0, 0.0]
    # All-NaN training median: NaN -> 0.0; existing values untouched.
    assert out['allnan_train'].tolist() == [0.0, 0.0, 9.0]
    assert not out.isna().any().any()

    # Fully-finite frame is unchanged.
    finite = pd.DataFrame({'a': [1.0, 2.0], 'b': [3.0, 4.0]})
    finite_out = _impute_for_linear(finite, pd.Series({'a': 99.0, 'b': 99.0}))
    pd.testing.assert_frame_equal(finite_out, finite)


# ---------------------------------------------------------------------------
# PR-7 parity: site-ban removal
# ---------------------------------------------------------------------------

def test_random_forest_ban_imports_removed():
    """The site-predictability ban is gone: RandomForestClassifier and
    cross_val_score are no longer imported into the evaluate_loso module (they
    were the machinery of the removed ban)."""
    assert not hasattr(EL, 'RandomForestClassifier')
    assert not hasattr(EL, 'cross_val_score')


@pytest.mark.parametrize('seed', [0, 1, 2, 7, 42])
def test_abd_filter_excludes_pure_site_keeps_signal_and_confound(seed):
    """The AUROC filter -- not a ban -- governs selection.

    - pure_site (a site fingerprint with no label signal) is EXCLUDED (LOSO AUROC
      exactly 0.5, below the 0.51 filter).
    - clean_signal (label-carrying) is SELECTED.
    - confound_signal (BOTH site-confounded AND label-carrying) is SELECTED. This
      is the ban-vs-filter distinguisher: a RandomForest site-predictability ban
      would have dropped it for being site-predictive, but the LOSO AUROC filter
      keeps it because it carries genuine within-fold label signal.
    """
    df = _make_ban_frame(seed=seed)
    cols = ['pure_site', 'clean_signal', 'confound_signal']

    selected = adversarial_biomarker_discovery(
        df[cols], df['label'], df['SiteID'], cols, loso_threshold=0.51,
    )

    assert 'pure_site' not in selected, 'pure site fingerprint must be filtered out'
    assert 'clean_signal' in selected, 'label-carrying feature must survive'
    assert 'confound_signal' in selected, (
        'a site-confounded BUT label-carrying feature must be SELECTED under the '
        'filter (a ban would have wrongly dropped it)'
    )


# ---------------------------------------------------------------------------
# Full-pipeline smoke: can the instrument measure the corrected (NaN) pipeline?
# ---------------------------------------------------------------------------

def test_evaluate_loso_pipeline_runs_on_nan_features(capsys):
    """evaluate_loso_pipeline runs end-to-end on a synthetic feature CSV that
    contains NaN values, completes without crashing, returns the
    (mean_raw, mean_ac, mean_f) tuple, and with dump_pooled writes a pooled .npz.

    This is the real regression: on the pre-sync harness the pipeline crashed with
    `ValueError: Input X contains NaN` inside ABD/BAI on the corrected (NaN-
    carrying) feature set, so the instrument could not measure the post-fix
    pipeline at all.
    """
    with tempfile.TemporaryDirectory() as tmp:
        feat_csv, demo_csv = _write_loso_csvs(tmp, inject_nan=True, seed=11)
        # Sanity: the written feature CSV actually contains NaN.
        assert pd.read_csv(feat_csv).isna().any().any()

        dump_path = os.path.join(tmp, 'pooled.npz')
        result = evaluate_loso_pipeline(
            feature_csv=feat_csv,
            demo_csv=demo_csv,
            threshold=0.5,
            verbose=False,
            include_bai=True,
            dump_pooled=dump_path,
        )

        assert isinstance(result, tuple) and len(result) == 3
        mean_raw, mean_ac, mean_f = result
        assert not np.isnan(mean_raw)
        assert 0.0 <= mean_raw <= 1.0
        assert not np.isnan(mean_ac)
        assert 0.0 <= mean_ac <= 1.0

        # dump_pooled wrote a valid npz with aligned pooled arrays.
        assert os.path.exists(dump_path)
        npz = np.load(dump_path)
        assert set(npz.files) == {'y', 'prob', 'ages'}
        assert len(npz['y']) == len(npz['prob']) == len(npz['ages'])
        assert len(npz['y']) > 0
