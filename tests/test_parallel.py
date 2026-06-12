"""
MIT License
Copyright (c) 2026
Tests for the parallel patient data loading infrastructure.
"""
from __future__ import annotations
import os
import numpy as np
import pytest
from unittest.mock import patch, MagicMock


# ---------------------------------------------------------------------------
# preprocess_edf failure contract
# ---------------------------------------------------------------------------

def test_preprocess_edf_returns_none_for_missing_file():
    from src.preprocess import preprocess_edf
    data, ch_names = preprocess_edf("/nonexistent/path/patient.edf")
    assert data is None
    assert ch_names == []


def test_preprocess_edf_returns_none_tuple_not_raises():
    """preprocess_edf must return (None, []) not raise on bad input."""
    from src.preprocess import preprocess_edf
    result = preprocess_edf("/does/not/exist.edf")
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert result[0] is None
    assert result[1] == []


# ---------------------------------------------------------------------------
# _extract_patient_features
# ---------------------------------------------------------------------------

def _make_record(bids="sub-TEST001", site="S01", session="1"):
    from helper_code import HEADERS
    return {
        HEADERS['bids_folder']: bids,
        HEADERS['site_id']: site,
        HEADERS['session_id']: session,
    }


def _physio_only_exists(path):
    """Return True only for the physiological_data path, False for CAISR paths."""
    from helper_code import PHYSIOLOGICAL_DATA_SUBFOLDER
    return PHYSIOLOGICAL_DATA_SUBFOLDER in path


def test_extract_patient_features_ok_false_when_preprocess_returns_none():
    """Worker returns ok=False when preprocess_edf returns (None, [])."""
    from team_code import _extract_patient_features
    record = _make_record()
    # CAISR path returns False (skipped), physio path returns True → preprocess_edf called
    with patch("team_code.preprocess_edf", return_value=(None, [])), \
         patch("team_code.os.path.exists", side_effect=_physio_only_exists):
        result = _extract_patient_features(record, "/data", label=1, demo={})

    assert result['ok'] is False
    assert 'preprocess_edf returned None' in result['error']


def test_extract_patient_features_ok_false_on_non_binary_label_not_raises():
    """Worker short-circuits ok=False when physio EDF is absent (label skip is in collector)."""
    from team_code import _extract_patient_features
    record = _make_record()
    with patch("team_code.os.path.exists", return_value=False):
        result = _extract_patient_features(record, "/data", label=1, demo={})
    assert result['ok'] is False
    assert not isinstance(result, Exception)


def test_extract_patient_features_never_raises_on_exception():
    """Worker catches all exceptions and returns ok=False."""
    from team_code import _extract_patient_features
    record = _make_record()
    # CAISR path skipped, physio path exists → preprocess_edf raises → caught as ok=False
    with patch("team_code.os.path.exists", side_effect=_physio_only_exists), \
         patch("team_code.preprocess_edf", side_effect=RuntimeError("boom")):
        result = _extract_patient_features(record, "/data", label=1, demo={})
    assert result['ok'] is False
    assert 'boom' in result['error']


# ---------------------------------------------------------------------------
# _collect_patient_data — deterministic ordering
# ---------------------------------------------------------------------------

def test_collect_patient_data_preserves_input_order():
    """Results must be in the same order as the input patients list."""
    from helper_code import HEADERS

    n = 6
    records = [
        {HEADERS['bids_folder']: f"sub-P{i:03d}",
         HEADERS['site_id']: f"S{i % 2:02d}",
         HEADERS['session_id']: "1"}
        for i in range(n)
    ]
    label_demo_lookup = {
        (f"sub-P{i:03d}", "1"): (i % 2, {'Age': 60 + i})
        for i in range(n)
    }

    # Patch the worker to return a deterministic feature based on patient index
    def fake_worker(record, data_folder, label, demo):
        idx = int(record[HEADERS['bids_folder']].replace("sub-P", ""))
        return {
            'ok': True,
            'features': {'idx_feat': float(idx)},
            'label': label,
            'site': record[HEADERS['site_id']],
            'age': float(demo.get('Age', 0)),
            'patient_id': record[HEADERS['bids_folder']],
        }

    with patch("team_code._extract_patient_features", side_effect=fake_worker), \
         patch("concurrent.futures.ProcessPoolExecutor") as mock_pool:
        # Make the mock executor.map behave like a real map (sequential, ordered)
        mock_executor = MagicMock()
        mock_pool.return_value.__enter__ = MagicMock(return_value=mock_executor)
        mock_pool.return_value.__exit__ = MagicMock(return_value=False)
        mock_executor.map = lambda fn, *args: list(map(fn, *args))

        from team_code import _collect_patient_data
        X_list, y_list, site_list, age_list = _collect_patient_data(
            "/data", records, label_demo_lookup, verbose=False, max_workers=1
        )

    assert len(X_list) == n
    # Verify order: idx_feat should be 0,1,2,3,4,5
    for i, feats in enumerate(X_list):
        assert feats['idx_feat'] == float(i), f"Order broken at position {i}"
