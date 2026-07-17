"""
MIT License

Copyright (c) 2026

Tests for the paired pooled-LOSO bootstrap instrument in evaluate_loso.py.

Covers:
  * bootstrap_ac_auroc      — pooled AC-AUROC point + patient-level bootstrap CI
  * paired_bootstrap_delta  — paired bootstrap CI of the AC-AUROC delta (A - B)
  * _run_compare            — CLI comparison (aligned + misaligned dumps)
  * CLI arg handling        — --compare / --data_folder / --dump_pooled

These are known-answer and property tests. Source is treated as read-only: any
observed source defect is reported, never patched, and no test is weakened to
pass.
"""

import io
import os
import sys
import tempfile

import numpy as np
import pytest

from evaluate_loso import (  # noqa: E402
    AGE_BINS,
    MIN_BIN_PATIENTS,
    age_conditioned_auroc,
    bootstrap_ac_auroc,
    paired_bootstrap_delta,
    _run_compare,
    get_parser,
    run,
)

# Small bootstrap count keeps tests fast; seeds are fixed for determinism.
N_BOOT = 400


# ---------------------------------------------------------------------------
# Synthetic-cohort builders
# ---------------------------------------------------------------------------

def _cohort_ages_labels(n_per_bin=30, seed=0):
    """Return (y, ages) spanning all four age bins with both classes per bin.

    Each bin holds ``n_per_bin`` patients (>= MIN_BIN_PATIENTS) split evenly
    across the two classes so age_conditioned_auroc is defined in every bin.
    """
    rng = np.random.default_rng(seed)
    y, ages = [], []
    for lo, hi in AGE_BINS:
        for k in range(n_per_bin):
            y.append(k % 2)
            ages.append(rng.uniform(lo, hi))
    return np.asarray(y, dtype=int), np.asarray(ages, dtype=float)


def _perfect_prob(y):
    """A predictor that separates the classes perfectly within every bin."""
    return y.astype(float)


def _noise_prob(y, seed=1):
    """A predictor independent of y (expected AUROC ~ 0.5)."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 1.0, size=len(y))


def _informative_prob(y, seed=2, spread=0.3):
    """A strongly informative predictor (AUROC well above 0.5)."""
    rng = np.random.default_rng(seed)
    return rng.normal(loc=y.astype(float), scale=spread)


# ---------------------------------------------------------------------------
# bootstrap_ac_auroc — known-answer / property tests
# ---------------------------------------------------------------------------

def test_bootstrap_perfect_separation_point_and_tight_ci():
    """#1 Perfectly-separable set -> point 1.0 and CI tight near 1.0."""
    y, ages = _cohort_ages_labels(n_per_bin=30, seed=0)
    prob = _perfect_prob(y)
    point, lo, hi = bootstrap_ac_auroc(y, prob, ages, n_boot=N_BOOT, seed=42)
    assert point == pytest.approx(1.0)
    # A perfect separator stays perfect under any resample.
    assert lo == pytest.approx(1.0)
    assert hi == pytest.approx(1.0)


def test_bootstrap_determinism_same_seed_identical():
    """#2 Same seed -> identical (point, lo, hi)."""
    y, ages = _cohort_ages_labels(seed=3)
    prob = _informative_prob(y, seed=4)
    r1 = bootstrap_ac_auroc(y, prob, ages, n_boot=N_BOOT, seed=42)
    r2 = bootstrap_ac_auroc(y, prob, ages, n_boot=N_BOOT, seed=42)
    assert r1 == r2


def test_bootstrap_different_seed_same_point_maybe_different_ci():
    """#2 Different seeds -> point identical (not resampled), CI may differ."""
    y, ages = _cohort_ages_labels(seed=5)
    prob = _informative_prob(y, seed=6)
    p1, lo1, hi1 = bootstrap_ac_auroc(y, prob, ages, n_boot=N_BOOT, seed=42)
    p2, lo2, hi2 = bootstrap_ac_auroc(y, prob, ages, n_boot=N_BOOT, seed=7)
    # The point estimate is computed on the full sample, never resampled.
    assert p1 == pytest.approx(p2)
    # CIs come from independent resample streams; they need not be identical.
    assert (lo1, hi1) != (lo2, hi2)


def test_bootstrap_ordering_and_noise_straddles_half():
    """#3 lo <= point <= hi, and a noise predictor's CI straddles 0.5."""
    y, ages = _cohort_ages_labels(n_per_bin=40, seed=8)
    prob = _noise_prob(y, seed=9)
    point, lo, hi = bootstrap_ac_auroc(y, prob, ages, n_boot=N_BOOT, seed=42)
    assert lo <= point <= hi
    assert point == pytest.approx(0.5, abs=0.12)
    assert lo < 0.5 < hi


def test_bootstrap_bin_handling_matches_age_conditioned_auroc():
    """#4 Under-populated / single-class bins are excluded exactly like
    age_conditioned_auroc; the bootstrap point matches its point."""
    y, ages = _cohort_ages_labels(n_per_bin=30, seed=10)
    prob = _informative_prob(y, seed=11)

    # Make the 80-89 bin single-class (all label 1) -> that bin is dropped.
    top_bin = (ages >= 80) & (ages <= 89)
    y = y.copy()
    y[top_bin] = 1

    # Make the 70-79 bin under-populated (< MIN_BIN_PATIENTS) by removing rows.
    mid_bin = (ages >= 70) & (ages <= 79)
    mid_idx = np.where(mid_bin)[0]
    drop = mid_idx[MIN_BIN_PATIENTS - 1:]  # keep only MIN_BIN_PATIENTS-1 rows
    keep = np.ones(len(y), dtype=bool)
    keep[drop] = False
    y, ages, prob = y[keep], ages[keep], prob[keep]

    ref_point, ref_bins = age_conditioned_auroc(y, prob, ages)
    point, lo, hi = bootstrap_ac_auroc(y, prob, ages, n_boot=N_BOOT, seed=42)

    # The excluded bins are NaN in age_conditioned_auroc.
    assert np.isnan(ref_bins['80-89'])
    assert np.isnan(ref_bins['70-79'])
    # bootstrap_ac_auroc reuses the same metric for its point estimate.
    assert point == pytest.approx(ref_point)
    assert lo <= point <= hi


def test_bootstrap_all_bins_invalid_returns_nan_ci():
    """Degenerate single-class cohort -> every bin invalid, every resample NaN,
    so the CI is (nan, nan) rather than a crash (empty-resample branch)."""
    y, ages = _cohort_ages_labels(seed=40)
    y = np.ones_like(y)  # single class everywhere -> no valid bin, ever
    prob = _informative_prob(y, seed=41)
    point, lo, hi = bootstrap_ac_auroc(y, prob, ages, n_boot=50, seed=42)
    assert np.isnan(point)
    assert np.isnan(lo) and np.isnan(hi)


# ---------------------------------------------------------------------------
# paired_bootstrap_delta — known-answer / property tests
# ---------------------------------------------------------------------------

def test_paired_identical_configs_zero_delta_zero_width():
    """#5 A == B -> delta 0.0 AND lo == hi == 0.0 (every resample cancels)."""
    y, ages = _cohort_ages_labels(seed=12)
    prob = _informative_prob(y, seed=13)
    d, lo, hi = paired_bootstrap_delta(
        y, prob, prob.copy(), ages, n_boot=N_BOOT, seed=42
    )
    assert d == 0.0
    assert lo == 0.0
    assert hi == 0.0


def test_paired_dominance_positive_ci_excludes_zero():
    """#6 A informative, B noise -> delta > 0 and lo > 0 (CI excludes 0)."""
    y, ages = _cohort_ages_labels(n_per_bin=40, seed=14)
    prob_a = _informative_prob(y, seed=15, spread=0.3)
    prob_b = _noise_prob(y, seed=16)
    d, lo, hi = paired_bootstrap_delta(
        y, prob_a, prob_b, ages, n_boot=N_BOOT, seed=42
    )
    assert d > 0
    assert lo > 0


def test_paired_all_bins_invalid_returns_nan_ci():
    """Degenerate single-class cohort -> paired delta CI is (nan, nan), no
    crash (empty-resample branch of paired_bootstrap_delta)."""
    y, ages = _cohort_ages_labels(seed=42)
    y = np.ones_like(y)
    prob_a = _informative_prob(y, seed=43)
    prob_b = _noise_prob(y, seed=44)
    d, lo, hi = paired_bootstrap_delta(y, prob_a, prob_b, ages, n_boot=50, seed=42)
    assert np.isnan(d)
    assert np.isnan(lo) and np.isnan(hi)


def test_paired_symmetry_delta_sign_flip():
    """#7 delta(A, B) == -delta(B, A) for the point estimate."""
    y, ages = _cohort_ages_labels(seed=17)
    prob_a = _informative_prob(y, seed=18)
    prob_b = _noise_prob(y, seed=19)
    d_ab, _, _ = paired_bootstrap_delta(y, prob_a, prob_b, ages, n_boot=N_BOOT)
    d_ba, _, _ = paired_bootstrap_delta(y, prob_b, prob_a, ages, n_boot=N_BOOT)
    assert d_ab == pytest.approx(-d_ba)


def test_paired_variance_cancellation_beats_unpaired():
    """#8 With highly-correlated A, B (B = A + small noise), the paired delta CI
    is much narrower than the naive sum of two independent single-config CIs."""
    y, ages = _cohort_ages_labels(n_per_bin=50, seed=20)
    prob_a = _informative_prob(y, seed=21, spread=0.3)
    rng = np.random.default_rng(22)
    prob_b = prob_a + rng.normal(0.0, 0.05, size=len(prob_a))  # highly correlated

    # Paired width.
    _, d_lo, d_hi = paired_bootstrap_delta(
        y, prob_a, prob_b, ages, n_boot=N_BOOT, seed=42
    )
    paired_width = d_hi - d_lo

    # Naive unpaired width: two independent single-config CIs added.
    _, a_lo, a_hi = bootstrap_ac_auroc(y, prob_a, ages, n_boot=N_BOOT, seed=42)
    _, b_lo, b_hi = bootstrap_ac_auroc(y, prob_b, ages, n_boot=N_BOOT, seed=42)
    naive_width = (a_hi - a_lo) + (b_hi - b_lo)

    # The whole point of the paired design: shared variance cancels. The paired
    # width is a small nonzero fraction of the naive (independent-CI) width.
    assert paired_width > 0
    assert paired_width < 0.25 * naive_width
    # Surface the measured widths for the report.
    print(f'\nPAIRED_VS_UNPAIRED paired_width={paired_width:.6f} '
          f'naive_width={naive_width:.6f} ratio={paired_width / naive_width:.4f}')


# ---------------------------------------------------------------------------
# _run_compare — CLI comparison
# ---------------------------------------------------------------------------

def _dump(tmp_dir, name, y, prob, ages):
    path = os.path.join(tmp_dir, name)
    np.savez(path, y=y, prob=prob, ages=ages)
    # np.savez appends .npz if missing.
    return path if path.endswith('.npz') else path + '.npz'


def _capture(fn, *a, **kw):
    """Run fn capturing stdout; return captured text."""
    buf = io.StringIO()
    old = sys.stdout
    sys.stdout = buf
    try:
        fn(*a, **kw)
    finally:
        sys.stdout = old
    return buf.getvalue()


def test_run_compare_ship_verdict_when_a_dominates():
    """#9 Aligned dumps, A >> B -> verdict is SHIP A."""
    y, ages = _cohort_ages_labels(n_per_bin=40, seed=23)
    prob_a = _informative_prob(y, seed=24, spread=0.25)
    prob_b = _noise_prob(y, seed=25)
    with tempfile.TemporaryDirectory() as tmp:
        a = _dump(tmp, 'A.npz', y, prob_a, ages)
        b = _dump(tmp, 'B.npz', y, prob_b, ages)
        out = _capture(_run_compare, a, b)
    assert 'SHIP A' in out
    assert 'Delta (A-B)' in out


def test_run_compare_misaligned_labels_exits():
    """#10 Dumps with different y -> SystemExit (paired precondition guard)."""
    y, ages = _cohort_ages_labels(seed=26)
    prob = _informative_prob(y, seed=27)
    y2 = y.copy()
    y2[0] = 1 - y2[0]  # flip one label -> cohorts differ
    with tempfile.TemporaryDirectory() as tmp:
        a = _dump(tmp, 'A.npz', y, prob, ages)
        b = _dump(tmp, 'B.npz', y2, prob, ages)
        with pytest.raises(SystemExit) as exc:
            _run_compare(a, b)
    assert exc.value.code != 0


def test_run_compare_misaligned_ages_exits():
    """#10 Dumps with different ages -> SystemExit."""
    y, ages = _cohort_ages_labels(seed=28)
    prob = _informative_prob(y, seed=29)
    ages2 = ages.copy()
    ages2[0] += 5.0  # perturb one age -> cohorts differ
    with tempfile.TemporaryDirectory() as tmp:
        a = _dump(tmp, 'A.npz', y, prob, ages)
        b = _dump(tmp, 'B.npz', y, prob, ages2)
        with pytest.raises(SystemExit) as exc:
            _run_compare(a, b)
    assert exc.value.code != 0


# ---------------------------------------------------------------------------
# CLI arg handling
# ---------------------------------------------------------------------------

def test_data_folder_optional_with_compare():
    """#11 --compare parses without --data_folder (data_folder stays None)."""
    args = get_parser().parse_args(['--compare', 'A.npz', 'B.npz'])
    assert args.compare == ['A.npz', 'B.npz']
    assert args.data_folder is None


def test_run_dispatches_to_compare():
    """#11 run(args) with --compare invokes the paired comparison path."""
    y, ages = _cohort_ages_labels(n_per_bin=40, seed=30)
    prob_a = _informative_prob(y, seed=31, spread=0.25)
    prob_b = _noise_prob(y, seed=32)
    with tempfile.TemporaryDirectory() as tmp:
        a = _dump(tmp, 'A.npz', y, prob_a, ages)
        b = _dump(tmp, 'B.npz', y, prob_b, ages)
        args = get_parser().parse_args(['--compare', a, b])
        out = _capture(run, args)
    assert 'SHIP A' in out


def test_run_requires_data_folder_without_compare():
    """#11 run(args) without --data_folder and without --compare -> SystemExit."""
    args = get_parser().parse_args([])
    assert args.data_folder is None and args.compare is None
    with pytest.raises(SystemExit) as exc:
        _capture(run, args)
    assert exc.value.code != 0


def test_dump_format_round_trips_through_run_compare():
    """#12 A dump written as (y, prob, ages) round-trips: comparing a config to
    itself via _run_compare yields the exact-cancellation INCONCLUSIVE verdict."""
    y, ages = _cohort_ages_labels(seed=33)
    prob = _informative_prob(y, seed=34)
    with tempfile.TemporaryDirectory() as tmp:
        a = _dump(tmp, 'A.npz', y, prob, ages)
        # Reload to confirm the on-disk schema is exactly y/prob/ages.
        z = np.load(a)
        assert set(z.files) == {'y', 'prob', 'ages'}
        assert len(z['y']) == len(z['prob']) == len(z['ages'])
        out = _capture(_run_compare, a, a)
    # A vs itself: delta 0, zero-width CI includes 0 -> INCONCLUSIVE.
    assert 'INCONCLUSIVE' in out
    assert 'Delta (A-B) : +0.0000' in out


# ---------------------------------------------------------------------------
# dump_pooled integration (drives the real pipeline)
# ---------------------------------------------------------------------------

def _make_loso_csvs(tmp_dir, n_per_bin=14, sites=('S1', 'S2', 'S3'), seed=0):
    """Write a (feature_csv, demo_csv) pair for evaluate_loso_pipeline."""
    import pandas as pd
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
                    'C3-M2_slowing_ratio': 1.0 + 0.6 * label + rng.normal(0, 0.2),
                    'SPO2_T90': 4.0 + 2.0 * label + rng.normal(0, 1.0),
                    'noise_feat': rng.standard_normal(),
                    'Age': age,
                })
                pid += 1
    df = pd.DataFrame(rows)
    feat_path = os.path.join(tmp_dir, 'features.csv')
    demo_path = os.path.join(tmp_dir, 'demographics.csv')
    df.drop(columns=['Age']).to_csv(feat_path, index=False)
    df[['BidsFolder', 'Age']].to_csv(demo_path, index=False)
    return feat_path, demo_path


def test_dump_pooled_writes_aligned_npz():
    """#12 evaluate_loso_pipeline(dump_pooled=path) writes an .npz whose
    y/prob/ages are equal-length pooled held-out predictions."""
    from evaluate_loso import evaluate_loso_pipeline
    with tempfile.TemporaryDirectory() as tmp:
        feat_csv, demo_csv = _make_loso_csvs(tmp, seed=35)
        dump_path = os.path.join(tmp, 'pooled.npz')
        _capture(
            evaluate_loso_pipeline,
            feature_csv=feat_csv,
            demo_csv=demo_csv,
            threshold=0.5,
            verbose=False,
            dump_pooled=dump_path,
        )
        assert os.path.exists(dump_path)
        z = np.load(dump_path)
        assert set(z.files) == {'y', 'prob', 'ages'}
        n = len(z['y'])
        assert n > 0
        assert len(z['prob']) == n and len(z['ages']) == n
        assert set(np.unique(z['y'])).issubset({0, 1})
