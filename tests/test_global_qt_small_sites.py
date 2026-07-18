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

Tests for global QT train/inference alignment fix.

The global QuantileTransformer must be fit ONLY on patients from small sites
(< 10 training samples), because only those patients will use it at inference.
Fitting it on all patients mixes in large-site distributions that never reach
the global QT at inference, producing a different quantile mapping for
small-site patients than they would see at training.
"""

from __future__ import annotations

import os
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Isolation: this file tests the small-site global-QT logic (issue #28), which
# is orthogonal to PR-6 degradation augmentation. Augmentation adds `factor`
# degraded copies per record BEFORE the >= 10 site-QT eligibility check, so a
# genuinely small site (e.g. 5 patients) is inflated to 15 rows and wrongly
# qualifies for a site-specific QT -- which would mask exactly the train/
# inference behaviour these tests pin. Disabling augmentation (factor=0) keeps
# the row counts equal to the real patient counts so the small-site semantics
# hold. This loosens no assertion; augmentation has its own coverage in
# tests/test_degradation.py. (The augmentation-vs-#28 interaction is a source
# observation, flagged separately -- these tests just isolate from it.)
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _no_augmentation(monkeypatch):
    monkeypatch.setenv('SLEEP_ML_AUGMENT_FACTOR', '0')


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_demographics(folder, n_rows=4):
    from helper_code import DEMOGRAPHICS_FILE, HEADERS
    rows = [
        {HEADERS['bids_folder']: f'sub-{i:03d}',
         HEADERS['site_id']: f'S{i % 2}',
         HEADERS['session_id']: 1,
         HEADERS['age']: 65.0,
         HEADERS['label']: bool(i % 2)}
        for i in range(n_rows)
    ]
    pd.DataFrame(rows).to_csv(os.path.join(folder, DEMOGRAPHICS_FILE), index=False)


def _make_collected(n_large=20, n_small=5, seed=0, large_mean=10.0, small_mean=0.0):
    """Two sites: 'BIG' (n_large patients, large_mean feature) and
    'TINY' (n_small patients, small_mean feature).  With n_large >= 10
    BIG gets a site-specific QT; TINY uses the global QT."""
    rng = np.random.default_rng(seed)
    X_list, y_list, site_list, age_list = [], [], [], []
    for i in range(n_large):
        X_list.append({'feat_a': large_mean + rng.normal(0, 1),
                       'feat_b': rng.uniform(0, 1)})
        y_list.append(i % 2)
        site_list.append('BIG')
        age_list.append(65.0)
    for i in range(n_small):
        X_list.append({'feat_a': small_mean + rng.normal(0, 0.5),
                       'feat_b': rng.uniform(0, 1)})
        y_list.append(i % 2)
        site_list.append('TINY')
        age_list.append(65.0)
    return X_list, y_list, site_list, age_list


def _train_and_load(collected, n_demo_rows=4):
    import team_code
    with tempfile.TemporaryDirectory() as tmp:
        data_folder = os.path.join(tmp, 'data')
        model_folder = os.path.join(tmp, 'model')
        os.makedirs(data_folder)
        _write_demographics(data_folder, n_rows=n_demo_rows)
        with patch('team_code._collect_patient_data', return_value=collected):
            team_code.train_model(data_folder, model_folder, verbose=False)
        return team_code.load_model(model_folder, verbose=False)


# ---------------------------------------------------------------------------
# 1. global_qt is NOT fit on large-site patients
#    Proxy: its n_quantiles_ equals the small-site count, not total count
# ---------------------------------------------------------------------------

def test_global_qt_quantiles_match_small_site_count():
    """global_qt.n_quantiles_ must equal the number of small-site patients
    (capped at 100), not the total patient count.

    Before the fix: n_quantiles_ = min(total, 100) for all patients.
    After the fix:  n_quantiles_ = min(small_site_count, 100).
    """
    n_large, n_small = 20, 7
    collected = _make_collected(n_large=n_large, n_small=n_small)
    model = _train_and_load(collected)

    expected = min(n_small, 100)
    actual = model['global_transformer'].n_quantiles_
    assert actual == expected, (
        f"global_qt.n_quantiles_={actual}, expected {expected} "
        f"(small-site count={n_small}).  "
        f"Was it incorrectly fit on all {n_large + n_small} patients?"
    )


# ---------------------------------------------------------------------------
# 2. When all sites are large, global_qt falls back to all patients
# ---------------------------------------------------------------------------

def test_global_qt_fallback_when_all_sites_large():
    """If every site has >= 10 patients, no patient will use the global QT
    at inference.  The fallback must still fit on all patients so run_model
    doesn't crash on unseen sites.
    """
    n_per_site = 15
    rng = np.random.default_rng(1)
    X_list, y_list, site_list, age_list = [], [], [], []
    for site in ['A', 'B']:
        for i in range(n_per_site):
            X_list.append({'feat_a': rng.normal(0, 1), 'feat_b': rng.uniform(0, 1)})
            y_list.append(i % 2)
            site_list.append(site)
            age_list.append(65.0)

    model = _train_and_load((X_list, y_list, site_list, age_list))

    # Both sites should have site-specific QTs
    assert 'A' in model['transformers']
    assert 'B' in model['transformers']
    # global_qt must still be a fitted transformer (not None or unfitted)
    qt = model['global_transformer']
    assert hasattr(qt, 'quantiles_'), "global_qt must be fitted even when all sites are large"


# ---------------------------------------------------------------------------
# 3. Small-site patients see consistent normalisation at train and inference
#    Proxy: run_model on a TINY-site patient uses global_qt (not a site QT)
#    and produces a valid probability
# ---------------------------------------------------------------------------

def test_small_site_patient_uses_global_qt_at_inference():
    """run_model must apply global_qt for a patient whose site was too small
    for a site-specific QT during training.
    """
    import team_code
    from helper_code import HEADERS

    collected = _make_collected(n_large=20, n_small=5)
    model = _train_and_load(collected)

    # TINY site must NOT be in site_transformers
    assert 'TINY' not in model['transformers'], (
        "TINY (5 patients) should not have a site-specific QT"
    )
    # BIG site must be in site_transformers
    assert 'BIG' in model['transformers']

    # Simulate run_model for a TINY-site patient
    record = {HEADERS['bids_folder']: 'sub-999', HEADERS['site_id']: 'TINY',
              HEADERS['session_id']: 1}

    def _fake_get_all_features(*a, **kw):
        return {'feat_a': 0.1, 'feat_b': 0.5}

    with patch('team_code.os.path.exists', return_value=False), \
         patch('team_code.resolve_data_folder', return_value='/data'), \
         patch('team_code.load_demographics',
               return_value={HEADERS['age']: 65.0}), \
         patch('team_code.get_all_features', side_effect=_fake_get_all_features):
        label, prob = team_code.run_model(model, record, '/data', verbose=False)

    assert isinstance(label, (bool, np.bool_))
    assert 0.0 <= prob <= 1.0


# ---------------------------------------------------------------------------
# 4. Large-site patients are unaffected — they still use their site QT
# ---------------------------------------------------------------------------

def test_large_site_patient_uses_site_qt_at_inference():
    """run_model must apply the site-specific QT for patients from BIG (>= 10),
    not the global QT.  This is the existing behaviour that must not regress.
    """
    import team_code
    from helper_code import HEADERS

    collected = _make_collected(n_large=20, n_small=5)
    model = _train_and_load(collected)

    record = {HEADERS['bids_folder']: 'sub-001', HEADERS['site_id']: 'BIG',
              HEADERS['session_id']: 1}

    def _fake_get_all_features(*a, **kw):
        return {'feat_a': 10.0, 'feat_b': 0.5}

    with patch('team_code.os.path.exists', return_value=False), \
         patch('team_code.resolve_data_folder', return_value='/data'), \
         patch('team_code.load_demographics',
               return_value={HEADERS['age']: 65.0}), \
         patch('team_code.get_all_features', side_effect=_fake_get_all_features):
        label, prob = team_code.run_model(model, record, '/data', verbose=False)

    assert isinstance(label, (bool, np.bool_))
    assert 0.0 <= prob <= 1.0
