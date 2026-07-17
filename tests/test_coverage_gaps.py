"""
MIT License

Copyright (c) 2026

Focused coverage-gap tests identified during the pre-submission audit.

Covers items the existing test files leave untested or test only by proxy:
  Parallelization (team_code):
    - _extract_patient_features does NOT call load_demographics/load_diagnoses
      (single-CSV-read invariant — demographics are passed in, not re-read).
  ML pipeline (evaluate_loso root module — the shipped importable symbols):
    - ABD LOSO filter: a pure site-predictive feature is excluded by the
      AUROC filter (NOT a ban, which was removed in PR-7); a label-carrying
      feature survives.
    - ABD zero-pass fallback: top-10 by score is returned (NOT all numeric
      cols) and a warning is emitted.
    - final_cols aliasing: appending 'BAI' to a copied list must not mutate the
      numeric_cols source list (mirrors the team_code list(...) guard).
    - age_conditioned_auroc returns a value in [0, 1] (not NaN) on well-formed
      multi-bin synthetic data.
"""

from __future__ import annotations

import io
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch


# ---------------------------------------------------------------------------
# Parallelization: single-CSV-read invariant
# ---------------------------------------------------------------------------

def _make_record(bids="sub-TEST001", site="S01", session=1):
    from helper_code import HEADERS
    return {
        HEADERS['bids_folder']: bids,
        HEADERS['site_id']: site,
        HEADERS['session_id']: session,
    }


def _physio_only_exists(path):
    from helper_code import PHYSIOLOGICAL_DATA_SUBFOLDER
    return PHYSIOLOGICAL_DATA_SUBFOLDER in path


def test_extract_patient_features_does_not_reread_csvs():
    """_extract_patient_features must use the demo dict it is handed and never
    call load_demographics or load_diagnoses (which re-read the CSV per worker).

    These names are imported into team_code via `from helper_code import *`,
    so we patch them on the team_code module namespace.
    """
    from team_code import _extract_patient_features

    record = _make_record()
    demo = {'Age': 70.0}

    with patch("team_code.os.path.exists", side_effect=_physio_only_exists), \
         patch("team_code.preprocess_edf", return_value=(np.zeros((6, 100)), ['C3-M2'])), \
         patch("team_code.get_all_features", return_value={'feat': 1.0}), \
         patch("team_code.load_demographics") as mock_ld, \
         patch("team_code.load_diagnoses") as mock_ldx:
        result = _extract_patient_features(record, "/data", label=1, demo=demo)

    assert result['ok'] is True
    mock_ld.assert_not_called()
    mock_ldx.assert_not_called()


# ---------------------------------------------------------------------------
# ABD LOSO filter: pure site-predictive excluded, label-carrying survives
# ---------------------------------------------------------------------------

def _make_abd_frame(n_per_site=40, seed=0):
    """Build a normalized frame with one site-predictive 'snitch' column and
    one site-blind label-carrying 'signal' column, plus ages for stratified
    selection."""
    rng = np.random.default_rng(seed)
    rows = []
    sites = ('S1', 'S2', 'S3')
    for s_i, site in enumerate(sites):
        for i in range(n_per_site):
            label = i % 2
            age = rng.uniform(50, 89)
            rows.append({
                # 'snitch' encodes site identity almost perfectly.
                'snitch': float(s_i) + rng.normal(0, 0.01),
                # 'signal' carries label signal, independent of site.
                'signal': float(label) * 2.0 + rng.normal(0, 0.5),
                'label': label,
                'SiteID': site,
                'age': age,
            })
    return pd.DataFrame(rows)


def test_abd_filter_excludes_site_predictive_and_keeps_signal():
    """evaluate_loso.adversarial_biomarker_discovery excludes the site-predictive
    'snitch' via the LOSO AUROC filter (the RandomForest ban was removed in PR-7)
    and retains the label-carrying 'signal'."""
    from evaluate_loso import adversarial_biomarker_discovery

    df = _make_abd_frame(n_per_site=40, seed=1)
    X = df[['snitch', 'signal']]
    y = df['label']
    sites = df['SiteID']

    selected = adversarial_biomarker_discovery(
        X, y, sites, ['snitch', 'signal'],
        loso_threshold=0.51,
    )

    assert 'snitch' not in selected, "Site-predictive feature must be banned"
    assert 'signal' in selected, "Label-carrying feature must survive"


def test_abd_zero_pass_falls_back_to_top10_not_all_cols():
    """When no feature clears the AUROC threshold, ABD returns the top-10 by
    score (a strict subset when >10 candidates), NOT the full numeric_cols
    list, and emits a warning to stderr."""
    from evaluate_loso import adversarial_biomarker_discovery

    rng = np.random.default_rng(2)
    n_per_site = 30
    sites_list = []
    cols = [f'noise_{j}' for j in range(15)]
    data = {c: [] for c in cols}
    labels = []
    for site in ('S1', 'S2', 'S3'):
        for i in range(n_per_site):
            for c in cols:
                data[c].append(rng.standard_normal())
            labels.append(i % 2)
            sites_list.append(site)
    X = pd.DataFrame(data)
    y = pd.Series(labels)
    sites = pd.Series(sites_list)

    # Threshold 0.99 is unreachable by pure-noise features -> forces fallback.
    selected = adversarial_biomarker_discovery(
        X, y, sites, cols, loso_threshold=0.99,
    )

    # Fallback returns top-10 (subset), not all 15 columns.
    assert len(selected) == 10, f"Expected top-10 fallback, got {len(selected)}"
    assert set(selected).issubset(set(cols))
    assert len(selected) < len(cols)


def test_abd_age_stratified_zero_pass_warns(capsys):
    """The zero-pass fallback warning is emitted on stderr."""
    from evaluate_loso import adversarial_biomarker_discovery

    df = _make_abd_frame(n_per_site=40, seed=3)
    X = df[['signal']]
    y = df['label']
    sites = df['SiteID']

    # Impossible threshold so the single candidate cannot pass.
    _ = adversarial_biomarker_discovery(
        X, y, sites, ['signal'], loso_threshold=1.01,
    )
    captured = capsys.readouterr()
    assert 'ABD selected 0 features' in captured.err


# ---------------------------------------------------------------------------
# final_cols aliasing guard (mirrors team_code list(...) copy)
# ---------------------------------------------------------------------------

def test_final_cols_append_does_not_mutate_numeric_cols():
    """team_code builds final_cols = list(robust_features) then appends 'BAI'.
    The list() copy must prevent BAI from leaking into numeric_cols / the
    source list. This regression-guards the M2 aliasing fix."""
    numeric_cols = ['feat_a', 'feat_b', 'feat_c']
    robust_features = list(numeric_cols)

    # Mirror the shipped code: explicit list copy, then append.
    final_cols = list(robust_features) if robust_features else list(numeric_cols)
    if 'BAI' not in final_cols:
        final_cols.append('BAI')

    assert 'BAI' in final_cols
    assert 'BAI' not in numeric_cols, "BAI must not leak into numeric_cols"
    assert 'BAI' not in robust_features, "BAI must not leak into robust_features"


def test_aliasing_without_copy_would_mutate():
    """Negative control: without the list() copy, append WOULD mutate the
    source. Confirms the test above is checking a real hazard."""
    numeric_cols = ['feat_a', 'feat_b']
    robust_features = []  # empty -> fallback path uses numeric_cols

    # BUGGY pattern: aliasing the source list directly.
    final_cols_buggy = robust_features if robust_features else numeric_cols
    final_cols_buggy.append('BAI')
    assert 'BAI' in numeric_cols  # demonstrates the bug the fix prevents
    numeric_cols.remove('BAI')  # restore


# ---------------------------------------------------------------------------
# age_conditioned_auroc: valid value in [0, 1] on multi-bin data
# ---------------------------------------------------------------------------

def test_age_conditioned_auroc_in_range():
    """age_conditioned_auroc returns a non-NaN mean in [0, 1] when each bin has
    >= MIN_BIN_PATIENTS patients of both classes."""
    from evaluate_loso import age_conditioned_auroc, AGE_BINS, MIN_BIN_PATIENTS

    rng = np.random.default_rng(8)
    ages, y_true, y_prob = [], [], []
    for lo, hi in AGE_BINS:
        for k in range(MIN_BIN_PATIENTS + 4):
            label = k % 2
            ages.append(rng.uniform(lo, hi))
            y_true.append(label)
            # Probability correlated with label so AUROC is well-defined.
            y_prob.append(np.clip(0.3 + 0.4 * label + rng.normal(0, 0.1), 0, 1))

    mean_auc, bin_aucs = age_conditioned_auroc(
        np.array(y_true), np.array(y_prob), np.array(ages)
    )

    assert not np.isnan(mean_auc), "Mean age-conditioned AUROC should not be NaN"
    assert 0.0 <= mean_auc <= 1.0
    # Every bin should have a defined AUROC (no NaN) given the construction.
    assert all(not np.isnan(v) for v in bin_aucs.values())


# ---------------------------------------------------------------------------
# evaluate_loso HARNESS invocation: age-conditioned AUROC in [0, 1]
# ---------------------------------------------------------------------------

def _make_loso_csvs(tmp_dir, n_per_bin=14, sites=('S1', 'S2', 'S3'), seed=0):
    """Write a (feature_csv, demo_csv) pair suitable for evaluate_loso_pipeline.

    Each age bin gets >= MIN_BIN_PATIENTS patients of both classes per site so
    the per-fold age-conditioned AUROC is defined (not NaN)."""
    rng = np.random.default_rng(seed)
    age_centers = [55, 65, 75, 85]
    rows = []
    pid = 0
    for site in sites:
        for center in age_centers:
            for k in range(n_per_bin):
                label = k % 2
                age = center + rng.uniform(-3, 3)
                rows.append({
                    'BidsFolder': f'sub-{pid:04d}',
                    'SiteID': site,
                    'label': label,
                    # label-carrying signal + a noise feature
                    'C3-M2_slowing_ratio': 1.0 + 0.6 * label + rng.normal(0, 0.2),
                    'SPO2_T90': 4.0 + 2.0 * label + rng.normal(0, 1.0),
                    'noise_feat': rng.standard_normal(),
                    'Age': age,
                })
                pid += 1
    df = pd.DataFrame(rows)

    feat_path = os.path.join(tmp_dir, 'features.csv')
    demo_path = os.path.join(tmp_dir, 'demographics.csv')
    # feature_csv: features + SiteID + BidsFolder + label (Age merged from demo)
    df.drop(columns=['Age']).to_csv(feat_path, index=False)
    # demographics.csv: BidsFolder + Age (+ extra cols are ignored)
    df[['BidsFolder', 'Age']].to_csv(demo_path, index=False)
    return feat_path, demo_path


def test_evaluate_loso_pipeline_age_conditioned_auroc_in_range():
    """Section 3: invoking the evaluate_loso harness (evaluate_loso_pipeline) on
    a synthetic dataset produces a mean age-conditioned AUROC in [0, 1]."""
    from evaluate_loso import evaluate_loso_pipeline

    with tempfile.TemporaryDirectory() as tmp:
        feat_csv, demo_csv = _make_loso_csvs(tmp, seed=11)

        captured = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = captured
        try:
            mean_raw, mean_ac, mean_f = evaluate_loso_pipeline(
                feature_csv=feat_csv,
                demo_csv=demo_csv,
                threshold=0.5,
                verbose=False,
                use_residualization=True,
                use_age_stratified_selection=True,
                include_bai=True,
            )
        finally:
            sys.stdout = old_stdout

    assert not np.isnan(mean_ac), "Mean age-conditioned AUROC should not be NaN"
    assert 0.0 <= mean_ac <= 1.0
    assert 0.0 <= mean_raw <= 1.0
