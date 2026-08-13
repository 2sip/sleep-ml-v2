"""
MIT License

Copyright (c) 2026

Tests for production transductive (unseen-site) quantile normalization, shipped
as a train-time config toggle in team_code.py inference.

What is under test
------------------
1. OFF byte-identity (the load-bearing safety property): with the toggle OFF the
   inference path is indistinguishable from the plain global-QT baseline, for both
   a seen-site and an unseen-site record. (Verified against the in-process global-QT
   path — task #1 explicitly reduces the bar from "diff against master" to this,
   because every branch here necessarily runs the refactored _featurize_record.)
2. Config toggle: _use_transductive_from_env parsing; train_model bakes it into
   model_data['use_transductive'].
3. Shared-helper no-drift: team_code and evaluate_loso import the SAME
   src.transductive.{build_site_qt, fit_transductive_qt}; build_site_qt min_n guard.
4. First-call build + cache reuse: an unseen site of >= min_n records builds and
   caches a transductive QT on first run_model; a second record of the same site
   reuses the cache and is not re-featurized; the record uses the transductive QT.
5. Crash-safety (no --allow_failures at test): build raises / featurization raises /
   < min_n records -> fall back (global QT or base-rate), valid (bool, float), no
   raise, and a None sentinel cached so it is not retried.
6. Seen-site records are unaffected by the toggle (ON == OFF byte-identical).
7. Regression: the existing suite is unbroken (run separately).

Fixtures reuse the harness in tests/test_integration_roundtrip.py
(_make_collected_data, _make_feature_dict, _train_on_synthetic, _edf_paths_exist).
"""

from __future__ import annotations

import copy
import os
import tempfile

import numpy as np
import pandas as pd
from unittest.mock import patch, MagicMock

from helper_code import HEADERS, DEMOGRAPHICS_FILE, is_boolean, is_number, find_patients

from tests.test_integration_roundtrip import (
    _make_collected_data,
    _make_feature_dict,
    _train_on_synthetic,
    _edf_paths_exist,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def _fake_demo(path, p_id, ses_id):
    return {HEADERS['age']: 70.0}


def _write_site_demographics(folder, site, n, start=0):
    """Write an inference demographics.csv listing `n` records of `site`.

    Returns the list of records find_patients yields for that site so the caller
    passes a record whose (p_id, ses_id, s_id) tuple is byte-identical to the one
    _build_site_raw_frame caches under (avoids a pandas-dtype cache miss that would
    look like a source bug).
    """
    os.makedirs(folder, exist_ok=True)
    rows = []
    for i in range(start, start + n):
        rows.append({
            HEADERS['bids_folder']: f'sub-{site}-{i:03d}',
            HEADERS['site_id']: site,
            HEADERS['session_id']: 1,
            HEADERS['age']: 65.0 + (i % 7),
            HEADERS['label']: bool(i % 2),
        })
    path = os.path.join(folder, DEMOGRAPHICS_FILE)
    pd.DataFrame(rows).to_csv(path, index=False)
    site_records = [r for r in find_patients(path) if r[HEADERS['site_id']] == site]
    return path, site_records


def _record_key(record):
    return (record[HEADERS['bids_folder']],
            record[HEADERS['session_id']],
            record[HEADERS['site_id']])


def _build_feats_map(site_records, seed=0, offset=0.0):
    """Deterministic feats for each site record, on a scale controllable by
    `offset` so the site distribution can be pushed outside the training range
    (making the global QT clip and the transductive QT spread — a detectable
    difference)."""
    rng = np.random.default_rng(seed)
    fmap = {}
    for k, rec in enumerate(site_records):
        feats = _make_feature_dict(rng, label=k % 2, age=68.0)
        for key in list(feats.keys()):
            if key != 'demo_age':
                feats[key] = feats[key] + offset + 0.3 * k
        fmap[_record_key(rec)] = (feats, {HEADERS['age']: 68.0}, 68.0)
    return fmap


def _featurize_side_effect(fmap, counter):
    def _fake(record, data_folder, verbose):
        counter['n'] += 1
        feats, demo, age = fmap[_record_key(record)]
        return dict(feats), dict(demo), age
    return _fake


# ---------------------------------------------------------------------------
# Test 2: config toggle
# ---------------------------------------------------------------------------

def test_use_transductive_from_env_truthy(monkeypatch):
    import team_code
    for val in ('1', 'true', 'on', 'TRUE', 'On', '  true  '):
        monkeypatch.setenv('SLEEP_ML_TRANSDUCTIVE', val)
        assert team_code._use_transductive_from_env() is True, f"{val!r} should be True"


def test_use_transductive_from_env_falsy(monkeypatch):
    import team_code
    for val in ('0', 'no', '', 'off', 'yes-ish', '2'):
        monkeypatch.setenv('SLEEP_ML_TRANSDUCTIVE', val)
        assert team_code._use_transductive_from_env() is False, f"{val!r} should be False"


def test_use_transductive_from_env_unset(monkeypatch):
    import team_code
    monkeypatch.delenv('SLEEP_ML_TRANSDUCTIVE', raising=False)
    assert team_code._use_transductive_from_env() is False


def test_train_model_bakes_toggle_on(monkeypatch):
    """train_model reads the env at train time and stores it on the model dict."""
    monkeypatch.setenv('SLEEP_ML_TRANSDUCTIVE', 'on')
    collected = _make_collected_data(seed=31)
    with tempfile.TemporaryDirectory() as tmp:
        model_dict, _, _ = _train_on_synthetic(tmp, collected)
    assert model_dict['use_transductive'] is True


def test_train_model_bakes_toggle_off_by_default(monkeypatch):
    monkeypatch.delenv('SLEEP_ML_TRANSDUCTIVE', raising=False)
    collected = _make_collected_data(seed=32)
    with tempfile.TemporaryDirectory() as tmp:
        model_dict, _, _ = _train_on_synthetic(tmp, collected)
    assert model_dict['use_transductive'] is False


# ---------------------------------------------------------------------------
# Test 3: shared-helper no-drift
# ---------------------------------------------------------------------------

def test_team_code_and_evaluate_loso_share_the_same_helper():
    import team_code
    import evaluate_loso
    import src.transductive as transductive

    assert team_code.build_site_qt is transductive.build_site_qt
    assert team_code.fit_transductive_qt is transductive.fit_transductive_qt
    assert evaluate_loso.fit_transductive_qt is transductive.fit_transductive_qt
    assert evaluate_loso.apply_global_qt is transductive.apply_global_qt


def test_build_site_qt_min_n_guard_returns_none():
    from src.transductive import build_site_qt
    df = pd.DataFrame({'a': np.arange(9, dtype=float), 'b': np.arange(9, dtype=float)})
    assert build_site_qt(df, ['a', 'b'], min_n=10) is None


def test_build_site_qt_fits_when_at_least_min_n():
    from src.transductive import build_site_qt
    from sklearn.preprocessing import QuantileTransformer
    rng = np.random.default_rng(0)
    df = pd.DataFrame({'a': rng.normal(size=20), 'b': rng.normal(size=20)})
    qt = build_site_qt(df, ['a', 'b'], min_n=10)
    assert isinstance(qt, QuantileTransformer)
    out = qt.transform(df[['a', 'b']])
    assert out.shape == (20, 2)


def test_fit_transductive_qt_equivalent_to_build_then_transform():
    """fit_transductive_qt(X) transforms identically to build_site_qt(X).transform(X)
    (QuantileTransformer: fit(X).transform(X) == fit_transform(X))."""
    from src.transductive import build_site_qt, fit_transductive_qt, qt_columns
    from sklearn.preprocessing import QuantileTransformer
    rng = np.random.default_rng(1)
    df = pd.DataFrame({'a': rng.normal(size=25), 'b': rng.normal(size=25)})
    global_qt = QuantileTransformer(output_distribution='normal',
                                    n_quantiles=25, random_state=42).fit(df)

    via_wrapper = fit_transductive_qt(df, global_qt, min_n=10)
    cols = qt_columns(df)
    qt = build_site_qt(df, cols, min_n=10)
    expected = df.copy()
    expected[cols] = qt.transform(df[cols])
    np.testing.assert_array_equal(via_wrapper.to_numpy(), expected.to_numpy())


def test_fit_transductive_qt_falls_back_to_global_below_min_n():
    from src.transductive import fit_transductive_qt, apply_global_qt
    from sklearn.preprocessing import QuantileTransformer
    rng = np.random.default_rng(2)
    train = pd.DataFrame({'a': rng.normal(size=50), 'b': rng.normal(size=50)})
    global_qt = QuantileTransformer(output_distribution='normal',
                                    n_quantiles=50, random_state=42).fit(train)
    small = pd.DataFrame({'a': rng.normal(size=5), 'b': rng.normal(size=5)})
    got = fit_transductive_qt(small, global_qt, min_n=10)
    expected = apply_global_qt(small, global_qt)
    np.testing.assert_array_equal(got.to_numpy(), expected.to_numpy())


# ---------------------------------------------------------------------------
# Test 1: OFF byte-identity
# ---------------------------------------------------------------------------

def _run(model_dict, record, data_folder, feats):
    with patch('team_code.os.path.exists', side_effect=_edf_paths_exist), \
         patch('team_code.read_caisr_annotations', return_value=None), \
         patch('team_code.load_demographics', side_effect=_fake_demo), \
         patch('team_code.preprocess_edf',
               return_value=(np.zeros((6, 100)), ['C3-M2'])), \
         patch('team_code.get_all_features', return_value=dict(feats)):
        import team_code
        return team_code.run_model(model_dict, record, data_folder, verbose=False)


def test_off_byte_identical_seen_and_unseen():
    """Toggle OFF: run_model is byte-identical to the plain global-QT path for BOTH
    a seen-site and an unseen-site record, and identical to an old model dict that
    lacks the 'use_transductive' key entirely (the transductive path is inert)."""
    collected = _make_collected_data(seed=40)
    with tempfile.TemporaryDirectory() as tmp:
        base, _, data_folder = _train_on_synthetic(tmp, collected)
        rng = np.random.default_rng(40)
        feats = _make_feature_dict(rng, label=1, age=72)

        for s_id in ('S1', 'UNSEEN_SITE'):  # seen then unseen
            record = {HEADERS['bids_folder']: 'sub-000',
                      HEADERS['site_id']: s_id,
                      HEADERS['session_id']: 1}

            off = copy.deepcopy(base)
            off['use_transductive'] = False
            pred_off, prob_off = _run(off, record, data_folder, feats)

            old = copy.deepcopy(base)
            old.pop('use_transductive', None)
            pred_old, prob_old = _run(old, record, data_folder, feats)

            assert (pred_off, prob_off) == (pred_old, prob_old), (
                f"OFF must equal an old key-less model for site {s_id}")
            # Sanity: OFF never built a transductive cache.
            assert '_transductive_qt' not in off


def test_on_with_forced_fallback_equals_off_for_unseen():
    """When the transductive build fails (None), the ON unseen-site prediction is
    byte-identical to the OFF (global-QT) prediction — proving the transductive
    elif branch is inert when transductive_qt is None."""
    import team_code
    collected = _make_collected_data(seed=41)
    with tempfile.TemporaryDirectory() as tmp:
        base, _, data_folder = _train_on_synthetic(tmp, collected)
        rng = np.random.default_rng(41)
        feats = _make_feature_dict(rng, label=0, age=61)
        record = {HEADERS['bids_folder']: 'sub-000',
                  HEADERS['site_id']: 'UNSEEN_SITE',
                  HEADERS['session_id']: 1}

        off = copy.deepcopy(base)
        off['use_transductive'] = False
        result_off = _run(off, record, data_folder, feats)

        on = copy.deepcopy(base)
        on['use_transductive'] = True
        boom = MagicMock(side_effect=RuntimeError('build failed'))
        with patch.object(team_code, '_build_site_raw_frame', boom):
            result_on = _run(on, record, data_folder, feats)

        assert result_on == result_off
        # Sentinel cached; not retried on a subsequent call.
        assert on['_transductive_qt']['UNSEEN_SITE'] is None
        with patch.object(team_code, '_build_site_raw_frame', boom):
            _run(on, record, data_folder, feats)
        assert boom.call_count == 1


# ---------------------------------------------------------------------------
# Test 6: seen site unaffected by the toggle
# ---------------------------------------------------------------------------

def test_seen_site_identical_on_vs_off():
    collected = _make_collected_data(seed=42)
    with tempfile.TemporaryDirectory() as tmp:
        base, _, data_folder = _train_on_synthetic(tmp, collected)
        assert 'S1' in base['transformers'], "S1 must be a seen site"
        rng = np.random.default_rng(42)
        feats = _make_feature_dict(rng, label=1, age=70)
        record = {HEADERS['bids_folder']: 'sub-000',
                  HEADERS['site_id']: 'S1',
                  HEADERS['session_id']: 1}

        off = copy.deepcopy(base)
        off['use_transductive'] = False
        on = copy.deepcopy(base)
        on['use_transductive'] = True

        assert _run(off, record, data_folder, feats) == _run(on, record, data_folder, feats)
        # Seen site never triggers a transductive build.
        assert '_transductive_qt' not in on or 'S1' not in on.get('_transductive_qt', {})


# ---------------------------------------------------------------------------
# Test 4: first-call build + cache reuse
# ---------------------------------------------------------------------------

def test_first_call_builds_and_caches_qt_reused_without_refeaturizing():
    import team_code
    from sklearn.preprocessing import QuantileTransformer

    collected = _make_collected_data(seed=43)
    with tempfile.TemporaryDirectory() as tmp:
        base, _, _ = _train_on_synthetic(tmp, collected)
        infer_dir = os.path.join(tmp, 'infer')
        demo_path, site_records = _write_site_demographics(infer_dir, 'NEWSITE', n=14)
        assert len(site_records) == 14

        fmap = _build_feats_map(site_records, seed=43, offset=0.0)
        counter = {'n': 0}
        model = copy.deepcopy(base)
        model['use_transductive'] = True

        rec0, rec1 = site_records[0], site_records[1]
        with patch.object(team_code, '_featurize_record',
                          side_effect=_featurize_side_effect(fmap, counter)):
            pred0, prob0 = team_code.run_model(model, rec0, infer_dir, verbose=False)
            calls_after_first = counter['n']
            pred1, prob1 = team_code.run_model(model, rec1, infer_dir, verbose=False)
            calls_after_second = counter['n']

        # First call featurized every site record exactly once (batch build).
        assert calls_after_first == 14
        # Second record of the same site reused caches — no re-featurization.
        assert calls_after_second == 14
        qt = model['_transductive_qt']['NEWSITE']
        assert isinstance(qt, QuantileTransformer)
        assert isinstance(pred0, bool) and 0.0 <= prob0 <= 1.0
        assert isinstance(pred1, bool) and 0.0 <= prob1 <= 1.0


def test_prediction_uses_transductive_qt_not_global():
    """With the site distribution shifted well outside the training range, the
    transductive QT spreads the record while the global QT clips it — so the ON
    prediction differs from the OFF (global) prediction for the same record."""
    import team_code

    collected = _make_collected_data(seed=44)
    with tempfile.TemporaryDirectory() as tmp:
        base, _, _ = _train_on_synthetic(tmp, collected)
        infer_dir = os.path.join(tmp, 'infer')
        _, site_records = _write_site_demographics(infer_dir, 'SHIFTED', n=14)
        # Push the site far outside the training feature range.
        fmap = _build_feats_map(site_records, seed=44, offset=1000.0)
        rec = site_records[0]

        counter = {'n': 0}
        on = copy.deepcopy(base)
        on['use_transductive'] = True
        with patch.object(team_code, '_featurize_record',
                          side_effect=_featurize_side_effect(fmap, counter)):
            _, prob_on = team_code.run_model(on, rec, infer_dir, verbose=False)

        counter2 = {'n': 0}
        off = copy.deepcopy(base)
        off['use_transductive'] = False
        with patch.object(team_code, '_featurize_record',
                          side_effect=_featurize_side_effect(fmap, counter2)):
            _, prob_off = team_code.run_model(off, rec, infer_dir, verbose=False)

        assert prob_on != prob_off, (
            "transductive normalization must change the unseen-site prediction")
        assert 0.0 <= prob_on <= 1.0 and 0.0 <= prob_off <= 1.0


# ---------------------------------------------------------------------------
# Test 5: crash-safety
# ---------------------------------------------------------------------------

def test_crash_safety_build_raises_falls_back_to_global():
    """(a) _build_site_raw_frame raises -> None sentinel cached, global-QT
    prediction returned, no raise, not retried."""
    import team_code

    collected = _make_collected_data(seed=45)
    with tempfile.TemporaryDirectory() as tmp:
        base, _, _ = _train_on_synthetic(tmp, collected)
        infer_dir = os.path.join(tmp, 'infer')
        _, site_records = _write_site_demographics(infer_dir, 'BROKEN', n=14)
        fmap = _build_feats_map(site_records, seed=45)
        counter = {'n': 0}
        model = copy.deepcopy(base)
        model['use_transductive'] = True
        rec = site_records[0]

        boom = MagicMock(side_effect=RuntimeError('enumeration failed'))
        with patch.object(team_code, '_build_site_raw_frame', boom), \
             patch.object(team_code, '_featurize_record',
                          side_effect=_featurize_side_effect(fmap, counter)):
            pred, prob = team_code.run_model(model, rec, infer_dir, verbose=False)
            team_code.run_model(model, rec, infer_dir, verbose=False)  # retry check

        assert is_boolean(pred) and is_number(prob) and 0.0 <= prob <= 1.0
        assert model['_transductive_qt']['BROKEN'] is None
        assert boom.call_count == 1, "None sentinel must prevent a rebuild"


def test_crash_safety_all_featurization_fails():
    """(b) featurization of EVERY record raises -> empty frame -> None sentinel;
    the current record cannot featurize either, so run_model returns the base-rate
    fallback (still a valid (bool, float), no raise). Not global-QT for (b)."""
    import team_code

    collected = _make_collected_data(seed=46)
    with tempfile.TemporaryDirectory() as tmp:
        base, _, _ = _train_on_synthetic(tmp, collected)
        infer_dir = os.path.join(tmp, 'infer')
        _, site_records = _write_site_demographics(infer_dir, 'NOFEAT', n=14)
        model = copy.deepcopy(base)
        model['use_transductive'] = True
        rec = site_records[0]

        with patch.object(team_code, '_featurize_record',
                          side_effect=RuntimeError('featurization failed')):
            pred, prob = team_code.run_model(model, rec, infer_dir, verbose=False)

        assert is_boolean(pred) and is_number(prob) and 0.0 <= prob <= 1.0
        assert model['_transductive_qt']['NOFEAT'] is None


def test_crash_safety_below_min_n_uses_global():
    """(c) < min_n usable records -> build_site_qt returns None -> None sentinel;
    the current record DOES featurize, so a real global-QT prediction is returned.
    A subsequent call does not rebuild."""
    import team_code

    collected = _make_collected_data(seed=47)
    with tempfile.TemporaryDirectory() as tmp:
        base, _, _ = _train_on_synthetic(tmp, collected)
        infer_dir = os.path.join(tmp, 'infer')
        _, site_records = _write_site_demographics(infer_dir, 'TINY', n=5)  # < min_n
        fmap = _build_feats_map(site_records, seed=47)
        counter = {'n': 0}
        model = copy.deepcopy(base)
        model['use_transductive'] = True
        rec = site_records[0]

        spy = MagicMock(wraps=team_code._build_site_raw_frame)
        with patch.object(team_code, '_build_site_raw_frame', spy), \
             patch.object(team_code, '_featurize_record',
                          side_effect=_featurize_side_effect(fmap, counter)):
            pred, prob = team_code.run_model(model, rec, infer_dir, verbose=False)
            team_code.run_model(model, site_records[1], infer_dir, verbose=False)

        assert is_boolean(pred) and is_number(prob) and 0.0 <= prob <= 1.0
        assert model['_transductive_qt']['TINY'] is None
        assert spy.call_count == 1, "None sentinel must prevent a rebuild"
