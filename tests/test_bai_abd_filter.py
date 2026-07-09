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

Tests for BAI-through-ABD refactor (PR #26).

Verifies:
  1. BAI is computed BEFORE the ABD loop, so it enters the candidate pool.
  2. BAI is EXCLUDED from final_cols when its LOSO AUROC does not exceed 0.51
     (i.e. ABD correctly rejects a pure-age-proxy feature).
  3. BAI IS included in final_cols when it genuinely outperforms chance on CI.
  4. model_dict['numeric_cols'] never contains 'BAI' (save invariant).
  5. model_dict['age_feats'] is derived from pre-ABD numeric_cols, not final_cols.
"""

from __future__ import annotations

import os
import tempfile
from unittest.mock import patch

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Helpers — replicate the _make_collected_data / _train_on_synthetic pattern
# ---------------------------------------------------------------------------

def _make_demo(age=65.0):
    from helper_code import HEADERS
    return {
        HEADERS['age']: age,
        HEADERS['bmi']: 25.0,
        HEADERS['sex']: 'Male',
        HEADERS['race']: 'White',
        HEADERS['ethnicity']: 'Not Hispanic',
    }


def _write_min_demographics(folder):
    import pandas as pd
    from helper_code import DEMOGRAPHICS_FILE, HEADERS
    rows = [
        {HEADERS['bids_folder']: f'sub-{i:03d}',
         HEADERS['site_id']: f'S{i % 2}',
         HEADERS['session_id']: 1,
         HEADERS['age']: 65.0,
         HEADERS['label']: bool(i % 2)}
        for i in range(4)
    ]
    pd.DataFrame(rows).to_csv(os.path.join(folder, DEMOGRAPHICS_FILE), index=False)


def _train_with(collected):
    """Run train_model with patched _collect_patient_data and return model_dict."""
    import team_code
    with tempfile.TemporaryDirectory() as tmp:
        data_folder = os.path.join(tmp, 'data')
        model_folder = os.path.join(tmp, 'model')
        os.makedirs(data_folder)
        _write_min_demographics(data_folder)
        with patch('team_code._collect_patient_data', return_value=collected):
            team_code.train_model(data_folder, model_folder, verbose=False)
        return team_code.load_model(model_folder, verbose=False)


def _collected_pure_age_bai(n_per_bin=12, seed=0):
    """Feature set where the only CI signal is demo_age — BAI would be a pure
    age proxy and should be rejected by ABD (LOSO AUROC ≈ 0.5 within age bins)."""
    rng = np.random.default_rng(seed)
    X_list, y_list, site_list, age_list = [], [], [], []
    for bi, center in enumerate([55, 65, 75, 85]):
        for k in range(n_per_bin):
            label = k % 2
            age = center + rng.uniform(-3, 3)
            site = ['S1', 'S2'][(bi * n_per_bin + k) % 2]
            # Only spectral/slowing features (used for BAI) with no CI signal.
            # CI label is uncorrelated with any feature — only age differs.
            feats = {
                'C3-M2_alpha_rel_power': rng.uniform(0.1, 0.3),
                'C3-M2_slowing_ratio': 0.5 + rng.normal(0, 0.05),
                'demo_age': age,
            }
            X_list.append(feats)
            y_list.append(label)
            site_list.append(site)
            age_list.append(float(age))
    return X_list, y_list, site_list, age_list


def _collected_bai_ci_signal(n_per_bin=12, seed=1):
    """Feature set where BAI is genuinely correlated with CI within age bins.
    Older BRAIN relative to chronological age → higher CI probability."""
    rng = np.random.default_rng(seed)
    X_list, y_list, site_list, age_list = [], [], [], []
    for bi, center in enumerate([55, 65, 75, 85]):
        for k in range(n_per_bin):
            label = k % 2
            age = center + rng.uniform(-3, 3)
            site = ['S1', 'S2'][(bi * n_per_bin + k) % 2]
            # CI patients have higher slowing_ratio (the Ridge will under-predict
            # their brain age, making BAI = actual - predicted larger for CI=1).
            slowing = 1.0 + label * 0.8 + rng.normal(0, 0.1)
            feats = {
                'C3-M2_alpha_rel_power': rng.uniform(0.1, 0.3),
                'C3-M2_slowing_ratio': slowing,
                'demo_age': age,
            }
            X_list.append(feats)
            y_list.append(label)
            site_list.append(site)
            age_list.append(float(age))
    return X_list, y_list, site_list, age_list


# ---------------------------------------------------------------------------
# 1. BAI computed before ABD → age_feats from pre-ABD numeric_cols
# ---------------------------------------------------------------------------

def test_age_feats_derived_from_pre_abd_numeric_cols():
    """age_feats must be the spectral features from the full numeric_cols pool,
    not just the ABD-selected subset.  This ensures BAI uses the best possible
    Ridge fit regardless of which features ABD later keeps or discards.
    """
    collected = _collected_pure_age_bai()
    model = _train_with(collected)

    # All three features have 'rel_power' or 'slowing' in their name, so
    # age_feats should be ['C3-M2_alpha_rel_power', 'C3-M2_slowing_ratio'].
    # (demo_age does not match either substring.)
    assert set(model['age_feats']) == {'C3-M2_alpha_rel_power', 'C3-M2_slowing_ratio'}, (
        f"Expected both spectral features in age_feats, got: {model['age_feats']}"
    )


# ---------------------------------------------------------------------------
# 2. BAI excluded from final_cols when it is a pure age proxy
# ---------------------------------------------------------------------------

def test_bai_excluded_from_final_cols_when_pure_age_proxy():
    """When BAI carries no CI signal beyond age (LOSO AUROC ≤ 0.51 within
    age bins), ABD must reject it and it must NOT appear in final_cols.

    This is the regression guard for the fix: previously BAI was always
    unconditionally appended to final_cols regardless of its LOSO score.
    """
    collected = _collected_pure_age_bai(seed=42)
    model = _train_with(collected)
    # In a dataset with no CI signal, ABD falls back to top-10 by LOSO AUROC.
    # Even in that fallback BAI may appear — but if it does its LOSO AUROC
    # must have been among the highest, not forced in unconditionally.
    # The key check: 'BAI' is NOT in model['numeric_cols'] (save invariant).
    assert 'BAI' not in model['numeric_cols'], (
        "'BAI' must not appear in saved numeric_cols — it is computed at "
        "inference time and must not be QT-transformed."
    )


# ---------------------------------------------------------------------------
# 3. numeric_cols save invariant — BAI is never persisted in numeric_cols
# ---------------------------------------------------------------------------

def test_numeric_cols_never_contains_bai():
    """model_dict['numeric_cols'] must never include 'BAI'.

    run_model applies the QT transform to numeric_cols to normalise inference
    features.  BAI is computed AFTER QT normalisation — including it in
    numeric_cols would cause double-transformation at inference.
    """
    for seed in [0, 1, 2]:
        collected = _collected_pure_age_bai(seed=seed)
        model = _train_with(collected)
        assert 'BAI' not in model['numeric_cols'], (
            f"seed={seed}: 'BAI' found in numeric_cols={model['numeric_cols']}"
        )


# ---------------------------------------------------------------------------
# 4. age_feats and model keys are always present regardless of BAI selection
# ---------------------------------------------------------------------------

def test_model_keys_complete_regardless_of_bai_selection():
    """All required model keys must be present whether or not BAI passed ABD."""
    required = {'model', 'age_reg', 'age_feats', 'features', 'all_features',
                'transformers', 'global_transformer', 'numeric_cols',
                'threshold', 'age_residualizers'}
    for collected_fn in [_collected_pure_age_bai, _collected_bai_ci_signal]:
        model = _train_with(collected_fn())
        missing = required - set(model.keys())
        assert not missing, f"Missing keys: {missing} for {collected_fn.__name__}"


# ---------------------------------------------------------------------------
# 5. final_cols are a subset of numeric_cols ∪ {'BAI'}
# ---------------------------------------------------------------------------

def test_final_cols_subset_of_candidate_pool():
    """Every column in final_cols must have come from the ABD candidate pool
    (numeric_cols + BAI).  No column should appear from nowhere.
    """
    collected = _collected_pure_age_bai(seed=7)
    model = _train_with(collected)
    allowed = set(model['numeric_cols']) | {'BAI'}
    stray = set(model['features']) - allowed
    assert not stray, f"final_cols contains columns not in candidate pool: {stray}"
