"""
MIT License

Copyright (c) 2026

Tests for transductive normalization in evaluate_loso.py (a LOSO experiment flag).

The held-out LOSO site is an UNSEEN site, so this measures whether normalizing an
unseen site with ITS OWN feature distribution (a fresh QuantileTransformer fit on
the held-out site's features) beats applying the training global QT. Two levels
are covered:

  Unit / property tests for `fit_transductive_qt`:
    - Shift correction (the mechanism): a location+scale-shifted frame is warped to
      ~N(0,1) by the transductive QT, whereas the training global QT (fit on the
      unshifted distribution) leaves the shift's footprint far from 0.
    - The n < min_n guard returns EXACTLY `apply_global_qt` output (bit-identical),
      and at n == min_n it does NOT fall back.
    - NaN pass-through, shape/column/index preservation, determinism.

  Pipeline integration:
    - `evaluate_loso_pipeline(..., use_transductive=True)` runs end-to-end on a
      NaN-carrying synthetic feature CSV (harness adapted from
      tests/test_loso_harness_sync.py) and returns (mean_raw, mean_ac, mean_f).
    - Baseline (global QT) vs transductive produce DIFFERENT pooled predictions when
      a held-out site is distribution-shifted, and the two dumps feed the #40 paired
      bootstrap (`paired_bootstrap_delta` / `_run_compare`) to a finite delta+verdict
      — exactly how the AWS run will consume this flag.
    - The CLI `--transductive` flag parses and threads into `use_transductive`.

This module imports from `evaluate_loso` (the instrument).
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

import evaluate_loso as EL
from evaluate_loso import (
    apply_global_qt,
    evaluate_loso_pipeline,
    fit_transductive_qt,
    get_parser,
    paired_bootstrap_delta,
)

# Reuse the pipeline CSV harness from the sync test module (same tests package).
from tests.test_loso_harness_sync import _write_loso_csvs


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_COLS = ['f0', 'f1', 'f2']


def _fit_global_qt(n: int = 400, seed: int = 0) -> tuple:
    """Fit a training global QT on an UNSHIFTED N(0,1)-ish frame.

    Returns (train_df, global_qt). All test frames must share these columns or
    global_qt.transform raises inside apply_global_qt.
    """
    rng = np.random.default_rng(seed)
    train_df = pd.DataFrame(
        rng.normal(0.0, 1.0, size=(n, len(_COLS))), columns=_COLS
    )
    # fit_normalize returns (X_norm, global_qt); a single site keeps it global-only.
    _, global_qt = EL.fit_normalize(train_df, pd.Series(['S0'] * n))
    return train_df, global_qt


def _shifted_frame(n: int, loc: float, scale: float, seed: int) -> pd.DataFrame:
    """A held-out-site frame with a large location + scale shift vs training."""
    rng = np.random.default_rng(seed)
    data = rng.normal(loc, scale, size=(n, len(_COLS)))
    return pd.DataFrame(data, columns=_COLS)


# ---------------------------------------------------------------------------
# fit_transductive_qt — unit / property tests
# ---------------------------------------------------------------------------

def test_shift_correction_beats_global_qt():
    """The mechanism: transductive QT warps a shifted unseen site to ~N(0,1),
    while the training global QT leaves the shift's footprint far from 0.

    Contrast is the whole point — assert the transductive mean is near zero AND
    that the global-applied mean is much larger in magnitude.
    """
    _, global_qt = _fit_global_qt(n=400, seed=0)
    shifted = _shifted_frame(n=200, loc=5.0, scale=2.0, seed=1)

    trans = fit_transductive_qt(shifted, global_qt, min_n=10)
    glob = apply_global_qt(shifted, global_qt)

    # Signed mean over the whole frame is the honest "warped toward N(0,1)" check.
    trans_signed_mean = float(trans.to_numpy().mean())
    glob_signed_mean = float(glob.to_numpy().mean())

    # Transductive: own-distribution QT -> standard normal target -> mean ~ 0.
    assert abs(trans_signed_mean) < 0.5, (
        f'transductive mean {trans_signed_mean:.4f} should be ~0 (warped to N(0,1))'
    )
    # Global QT fit on the UNSHIFTED train distribution clips the +5/2x site to the
    # upper tail, so its mean sits far from 0.
    assert abs(glob_signed_mean) > abs(trans_signed_mean) + 1.0, (
        f'global-applied mean {glob_signed_mean:.4f} should be far from 0, well '
        f'above transductive {trans_signed_mean:.4f}'
    )
    # Sanity: transductive per-feature spread is ~unit (standard-normal target).
    assert 0.5 < float(trans.to_numpy().std()) < 2.0


@pytest.mark.parametrize('n', [1, 5, 9])
def test_below_min_n_falls_back_to_global_bit_identical(n):
    """For n < min_n=10, fit_transductive_qt returns EXACTLY apply_global_qt output."""
    _, global_qt = _fit_global_qt(n=400, seed=0)
    # Shift the frame so a (hypothetical) own-QT would differ — the fallback must
    # still ignore that and match global exactly.
    frame = _shifted_frame(n=n, loc=5.0, scale=2.0, seed=n + 100)

    out = fit_transductive_qt(frame, global_qt, min_n=10)
    expected = apply_global_qt(frame, global_qt)

    np.testing.assert_allclose(out.to_numpy(), expected.to_numpy(),
                               rtol=0, atol=0, equal_nan=True)
    assert list(out.columns) == list(expected.columns)
    assert out.index.equals(expected.index)


def test_at_min_n_does_not_fall_back():
    """At n == min_n=10 the fit branch runs, so a shifted site's output differs
    from the global-applied output."""
    _, global_qt = _fit_global_qt(n=400, seed=0)
    frame = _shifted_frame(n=10, loc=5.0, scale=2.0, seed=7)

    out = fit_transductive_qt(frame, global_qt, min_n=10)
    glob = apply_global_qt(frame, global_qt)

    assert not np.allclose(out.to_numpy(), glob.to_numpy(), equal_nan=True), (
        'at n==min_n the transductive fit must run (own QT), not fall back to global'
    )
    # And the own-QT output is warped toward the standard-normal target.
    assert abs(float(out.to_numpy().mean())) < abs(float(glob.to_numpy().mean()))


def test_nan_passthrough_preserves_positions():
    """A raw frame with NaN runs through the fit branch without raising and the
    NaN positions are preserved (QuantileTransformer passes NaN through)."""
    _, global_qt = _fit_global_qt(n=400, seed=0)
    frame = _shifted_frame(n=60, loc=3.0, scale=1.5, seed=2)
    # Scatter NaN but keep every column with finite values (no all-NaN column).
    frame.iloc[0, 0] = np.nan
    frame.iloc[5, 1] = np.nan
    frame.iloc[10, 2] = np.nan
    frame.iloc[11, 0] = np.nan
    nan_mask = frame.isna().to_numpy()
    assert nan_mask.any(), 'fixture must contain NaN'

    out = fit_transductive_qt(frame, global_qt, min_n=10)

    # NaN positions preserved exactly; no NaN introduced or removed.
    np.testing.assert_array_equal(out.isna().to_numpy(), nan_mask)


def test_shape_column_index_preserved_with_custom_index():
    """Output has the same shape/columns/index as input — a non-default index makes
    this test discriminating (a stray reset_index would still pass on a RangeIndex)."""
    _, global_qt = _fit_global_qt(n=400, seed=0)
    frame = _shifted_frame(n=25, loc=1.0, scale=1.0, seed=3)
    custom_idx = [f'p{i:03d}' for i in range(len(frame))]
    frame.index = custom_idx

    out = fit_transductive_qt(frame, global_qt, min_n=10)

    assert out.shape == frame.shape
    assert list(out.columns) == list(frame.columns)
    assert list(out.index) == custom_idx


def test_determinism_fixed_random_state():
    """Same input -> identical output (QT uses a fixed random_state)."""
    _, global_qt = _fit_global_qt(n=400, seed=0)
    frame = _shifted_frame(n=120, loc=4.0, scale=2.0, seed=4)

    out1 = fit_transductive_qt(frame.copy(), global_qt, min_n=10)
    out2 = fit_transductive_qt(frame.copy(), global_qt, min_n=10)

    np.testing.assert_array_equal(out1.to_numpy(), out2.to_numpy())


# ---------------------------------------------------------------------------
# Pipeline integration
# ---------------------------------------------------------------------------

def test_pipeline_runs_with_transductive_on_nan_features():
    """evaluate_loso_pipeline(use_transductive=True) runs end-to-end on a
    NaN-carrying synthetic feature CSV and returns (mean_raw, mean_ac, mean_f)."""
    with tempfile.TemporaryDirectory() as tmp:
        feat_csv, demo_csv = _write_loso_csvs(tmp, inject_nan=True, seed=11)
        assert pd.read_csv(feat_csv).isna().any().any()

        result = evaluate_loso_pipeline(
            feature_csv=feat_csv,
            demo_csv=demo_csv,
            threshold=0.5,
            verbose=False,
            include_bai=True,
            use_transductive=True,
        )

        assert isinstance(result, tuple) and len(result) == 3
        mean_raw, mean_ac, mean_f = result
        assert not np.isnan(mean_raw) and 0.0 <= mean_raw <= 1.0
        assert not np.isnan(mean_ac) and 0.0 <= mean_ac <= 1.0


def _write_site_shifted_csvs(tmp_dir: str, n_per_bin: int = 14, seed: int = 0):
    """Feature CSV where ONE site's numeric features carry a large location+scale
    shift, so global-QT vs transductive normalization must diverge on that fold."""
    rng = np.random.default_rng(seed)
    age_centers = [55, 65, 75, 85]
    rows = []
    pid = 0
    for site in ('S1', 'S2', 'S3'):
        shift, scale = (8.0, 3.0) if site == 'S3' else (0.0, 1.0)
        for center in age_centers:
            for k in range(n_per_bin):
                label = k % 2
                slowing = (1.0 + 0.6 * label + rng.normal(0, 0.2)) * scale + shift
                spo2 = (4.0 + 2.0 * label + rng.normal(0, 1.0)) * scale + shift
                rows.append({
                    'BidsFolder': f'sub-{pid:04d}',
                    'SiteID': site,
                    'label': label,
                    'C3-M2_slowing_ratio': slowing,
                    'SPO2_T90': spo2,
                    'noise_feat': rng.standard_normal() * scale + shift,
                    'Age': center + rng.uniform(-3, 3),
                })
                pid += 1
    df = pd.DataFrame(rows)
    feat_path = os.path.join(tmp_dir, 'features.csv')
    demo_path = os.path.join(tmp_dir, 'demographics.csv')
    df.drop(columns=['Age']).to_csv(feat_path, index=False)
    df[['BidsFolder', 'Age']].to_csv(demo_path, index=False)
    return feat_path, demo_path


def test_baseline_vs_transductive_differ_and_feed_paired_bootstrap(capsys):
    """When a held-out site is distribution-shifted, baseline (global QT) and
    transductive pooled predictions are NOT identical, and the two dumps feed the
    #40 paired bootstrap to a finite delta + verdict — the AWS run's consumption."""
    with tempfile.TemporaryDirectory() as tmp:
        feat_csv, demo_csv = _write_site_shifted_csvs(tmp, seed=5)
        base_npz = os.path.join(tmp, 'base.npz')
        trans_npz = os.path.join(tmp, 'trans.npz')

        evaluate_loso_pipeline(
            feature_csv=feat_csv, demo_csv=demo_csv, threshold=0.5,
            verbose=False, include_bai=True,
            use_transductive=False, dump_pooled=base_npz,
        )
        evaluate_loso_pipeline(
            feature_csv=feat_csv, demo_csv=demo_csv, threshold=0.5,
            verbose=False, include_bai=True,
            use_transductive=True, dump_pooled=trans_npz,
        )

        a = np.load(base_npz)
        b = np.load(trans_npz)
        # Same cohort (deterministic LOGO + fixed seed) -> aligned y/ages.
        np.testing.assert_array_equal(a['y'], b['y'])
        np.testing.assert_allclose(a['ages'], b['ages'])
        assert len(a['prob']) == len(b['prob'])
        # Transductive changed something on the shifted fold.
        assert not np.array_equal(a['prob'], b['prob']), (
            'baseline and transductive pooled predictions must differ when a '
            'held-out site is distribution-shifted'
        )

        # Paired bootstrap (#40) consumes the two dumps -> finite delta + CI.
        delta, lo, hi = paired_bootstrap_delta(
            a['y'], a['prob'], b['prob'], a['ages'], n_boot=200, seed=42,
        )
        assert np.isfinite(delta) and np.isfinite(lo) and np.isfinite(hi)
        assert lo <= delta <= hi

        # And the CLI-level compare path prints a verdict without crashing.
        EL._run_compare(base_npz, trans_npz)
        out = capsys.readouterr().out
        assert 'Verdict' in out and 'Delta (A-B)' in out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_transductive_flag_parses():
    """--transductive parses to args.transductive=True; absent it defaults False."""
    parser = get_parser()

    args = parser.parse_args(['--data_folder', 'x', '--transductive'])
    assert args.transductive is True

    args_default = parser.parse_args(['--data_folder', 'x'])
    assert args_default.transductive is False


def test_cli_run_threads_transductive_into_pipeline(monkeypatch):
    """run() forwards args.transductive to evaluate_loso_pipeline as use_transductive."""
    captured = {}

    def _fake_pipeline(**kwargs):
        captured.update(kwargs)
        return (0.5, 0.5, 0.5)

    monkeypatch.setattr(EL, 'evaluate_loso_pipeline', _fake_pipeline)

    with tempfile.TemporaryDirectory() as tmp:
        feat_csv, demo_csv = _write_loso_csvs(tmp, inject_nan=False, seed=1)
        # run() expects demographics.csv inside data_folder (already written there).
        args = get_parser().parse_args([
            '--data_folder', tmp,
            '--feature_file', feat_csv,
            '--transductive',
        ])
        EL.run(args)

    assert captured.get('use_transductive') is True
