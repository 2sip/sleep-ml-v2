"""
MIT License

Copyright (c) 2026

Tests for the PR-6b degradation harness — the DataFrame wrappers
src.degradation.degrade_frame / augment_frame and the augment_training /
degrade_holdout fold-loop branches of evaluate_loso.evaluate_loso_pipeline.

Plain LOSO holds out a CLEAN training site, so it cannot measure PR-6's
degradation augmentation. The harness degrades the held-out site to the measured
unseen-site dropout pattern (degrade_holdout) and expands the training folds with
degraded copies (augment_training). The load-bearing invariant is paired
alignment: two configs compared with the same per-fold seed must degrade the
IDENTICAL held-out rows and dump predictions aligned to the SAME patients
(identical y / ages), so paired_bootstrap_delta is valid.

Source is treated as read-only: any observed source defect is reported, never
patched, and no test is weakened to pass.
"""

from __future__ import annotations

import io
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

from src.degradation import (
    MASK_PREFIX,
    augment_frame,
    compute_validity_masks,
    degrade_frame,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _clean_feature_frame(n=30, seed=0):
    """A clean feature DataFrame with biomarker columns + their validity masks.

    Columns cover the caisr_events (AHI/Arousal_Index/PLM_Index), spo2
    (SPO2_mean) and eeg (C3-M2_rel_power) blocks so degradation can null a block
    and flip the corresponding mask. compute_validity_masks appends all seven
    valid_* columns (blocks with no present column are 0 even when clean).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        d = {
            'AHI': float(rng.uniform(5, 30)),
            'Arousal_Index': float(rng.uniform(2, 20)),
            'PLM_Index': float(rng.uniform(0, 10)),
            'SPO2_mean': float(rng.uniform(90, 98)),
            'C3-M2_rel_power': float(rng.uniform(0.1, 0.5)),
        }
        d.update(compute_validity_masks(d))
        rows.append(d)
    return pd.DataFrame(rows)


def _labelled_frame(n=24, seed=0):
    """A clean feature frame plus aligned (y, sites, ages) lists."""
    df = _clean_feature_frame(n=n, seed=seed)
    y = [i % 2 for i in range(n)]
    sites = ['S1' if i % 2 == 0 else 'S2' for i in range(n)]
    ages = [60.0 + i for i in range(n)]
    return df, y, sites, ages


def _capture(fn, *a, **kw):
    """Run fn capturing stdout; return (result, captured_text)."""
    buf = io.StringIO()
    old = sys.stdout
    sys.stdout = buf
    try:
        result = fn(*a, **kw)
    finally:
        sys.stdout = old
    return result, buf.getvalue()


def _make_harness_csvs(tmp_dir, n_per_bin=6, sites=('S1', 'S2', 'S3'), seed=0):
    """Write a (feature_csv, demo_csv) pair for evaluate_loso_pipeline.

    The FEATURE csv carries the numeric biomarkers + valid_* masks + SiteID +
    label + BidsFolder and MUST NOT carry Age (the pipeline merges Age from
    demographics.csv on BidsFolder; an Age in the feature csv collides as
    Age_x/Age_y). Age lives only in demographics.csv.
    """
    rng = np.random.default_rng(seed)
    age_centers = [55, 65, 75, 85]
    rows = []
    pid = 0
    for site in sites:
        for center in age_centers:
            for k in range(n_per_bin):
                label = k % 2
                # Weak, noisy signal so the classifier produces GRADED
                # probabilities (not saturated 0/1): nulling one block then
                # actually shifts the held-out predictions (test #8), while
                # folds stay 2-class for the pooled dump.
                feats = {
                    'AHI': float(np.exp(rng.normal(1.0 + 0.15 * label, 0.5))),
                    'Arousal_Index': float(rng.uniform(2, 20)),
                    'PLM_Index': float(rng.uniform(0, 10)),
                    'SPO2_mean': 95.0 - 0.8 * label + rng.normal(0, 2.0),
                    'C3-M2_rel_power': 0.3 + 0.03 * label + rng.normal(0, 0.06),
                }
                masks = compute_validity_masks(feats)
                row = {
                    'BidsFolder': f'sub-{pid:04d}',
                    'SiteID': site,
                    'label': label,
                    'Age': center + rng.uniform(-3, 3),
                    **feats,
                    **masks,
                }
                rows.append(row)
                pid += 1
    df = pd.DataFrame(rows)
    feat_path = os.path.join(tmp_dir, 'features.csv')
    demo_path = os.path.join(tmp_dir, 'demographics.csv')
    df.drop(columns=['Age']).to_csv(feat_path, index=False)
    df[['BidsFolder', 'Age']].to_csv(demo_path, index=False)
    return feat_path, demo_path


# ===========================================================================
# degrade_frame
# ===========================================================================

def test_degrade_frame_preserves_columns_and_row_count():
    """#1/#3 Columns (set and order) and row count are preserved."""
    df = _clean_feature_frame(n=30, seed=0)
    out = degrade_frame(df, seed=0)
    assert list(out.columns) == list(df.columns)
    assert len(out) == len(df)


def test_degrade_frame_deterministic_same_seed():
    """#1 Same seed -> identical output (NaN-aware DataFrame.equals)."""
    df = _clean_feature_frame(n=30, seed=1)
    a = degrade_frame(df, seed=7)
    b = degrade_frame(df, seed=7)
    assert a.equals(b)


def test_degrade_frame_different_seed_generally_differs():
    """#1 Different seeds generally degrade different rows/blocks."""
    df = _clean_feature_frame(n=30, seed=2)
    a = degrade_frame(df, seed=1)
    b = degrade_frame(df, seed=2)
    assert not a.equals(b)


def test_degrade_frame_actually_degrades_and_recomputes_masks():
    """#2 Some rows get a biomarker nulled, and every row's valid_* mask is the
    correct any-finite recomputation of its (possibly nulled) block columns."""
    df = _clean_feature_frame(n=40, seed=3)
    out = degrade_frame(df, seed=5)

    # Degradation happened: at least one caisr_events biomarker was nulled.
    assert out['AHI'].isna().any(), 'no row had its caisr_events block nulled'

    # Masks recomputed correctly per row (any-finite over the block's columns).
    for _, row in out.iterrows():
        ce_finite = any(np.isfinite(row[c])
                        for c in ('AHI', 'Arousal_Index', 'PLM_Index'))
        assert row['valid_caisr_events'] == (1.0 if ce_finite else 0.0)
        assert row['valid_spo2'] == (
            1.0 if np.isfinite(row['SPO2_mean']) else 0.0)
        assert row['valid_eeg'] == (
            1.0 if np.isfinite(row['C3-M2_rel_power']) else 0.0)


def test_degrade_frame_all_caisr_events_nan_flips_mask_zero():
    """#2 A row whose AHI/Arousal_Index/PLM_Index are all NaN has
    valid_caisr_events == 0 (the recompute rule the harness depends on)."""
    df = _clean_feature_frame(n=40, seed=4)
    out = degrade_frame(df, seed=9)
    all_nan = (out['AHI'].isna() & out['Arousal_Index'].isna()
               & out['PLM_Index'].isna())
    assert all_nan.any(), 'no row lost the whole caisr_events block'
    assert (out.loc[all_nan, 'valid_caisr_events'] == 0.0).all()


# ===========================================================================
# augment_frame
# ===========================================================================

def test_augment_frame_factor_two_triples_and_prefix_preserved():
    """#4 factor=2 -> len == n*3; originals are the prefix; columns preserved;
    y/sites/ages lengths match and their first n align to the inputs."""
    df, y, sites, ages = _labelled_frame(n=12, seed=0)
    n = len(df)
    df_aug, y_aug, s_aug, a_aug = augment_frame(
        df, y, sites, ages, factor=2, seed=42)

    assert len(df_aug) == n * 3
    assert list(df_aug.columns) == list(df.columns)
    # Originals are the untouched prefix.
    assert df_aug.iloc[:n].reset_index(drop=True).equals(
        df.reset_index(drop=True))
    # y/sites/ages returned as plain lists, aligned in the prefix.
    assert isinstance(y_aug, list) and isinstance(s_aug, list) \
        and isinstance(a_aug, list)
    assert len(y_aug) == len(s_aug) == len(a_aug) == n * 3
    assert y_aug[:n] == list(y)
    assert s_aug[:n] == list(sites)
    assert a_aug[:n] == list(ages)


def test_augment_frame_factor_zero_is_identity():
    """#5 factor=0 -> frame unchanged, labels/sites/ages unchanged."""
    df, y, sites, ages = _labelled_frame(n=8, seed=1)
    df_aug, y_aug, s_aug, a_aug = augment_frame(
        df, y, sites, ages, factor=0, seed=42)
    assert len(df_aug) == len(df)
    assert df_aug.reset_index(drop=True).equals(df.reset_index(drop=True))
    assert y_aug == list(y)
    assert s_aug == list(sites)
    assert a_aug == list(ages)


def test_augment_frame_copies_are_label_site_age_aligned():
    """#10 Each degraded copy carries its SOURCE row's label/site/age (guards
    prevalence preservation and forbids any mask<->label leakage)."""
    df, y, sites, ages = _labelled_frame(n=20, seed=2)
    n = len(df)
    factor = 3
    _, y_aug, s_aug, a_aug = augment_frame(
        df, y, sites, ages, factor=factor, seed=42)
    for i in range(n):
        for k in range(factor):
            j = n + i * factor + k
            assert y_aug[j] == y[i]
            assert s_aug[j] == sites[i]
            assert a_aug[j] == ages[i]
    # Prevalence preserved across the whole augmented set.
    assert np.mean(y_aug) == pytest.approx(np.mean(y))


# ===========================================================================
# Pipeline integration — evaluate_loso_pipeline fold-loop branches
# ===========================================================================

def test_pipeline_degrade_holdout_only_runs():
    """#6 degrade_holdout=True alone returns a 3-tuple and does not crash."""
    from evaluate_loso import evaluate_loso_pipeline
    with tempfile.TemporaryDirectory() as tmp:
        feat, demo = _make_harness_csvs(tmp, seed=10)
        result, _ = _capture(
            evaluate_loso_pipeline,
            feature_csv=feat, demo_csv=demo, threshold=0.5, verbose=False,
            degrade_holdout=True,
        )
    assert len(result) == 3
    assert all(isinstance(v, float) for v in result)


def test_pipeline_augment_training_only_runs():
    """#6 augment_training=True alone returns a 3-tuple and does not crash."""
    from evaluate_loso import evaluate_loso_pipeline
    with tempfile.TemporaryDirectory() as tmp:
        feat, demo = _make_harness_csvs(tmp, seed=11)
        result, _ = _capture(
            evaluate_loso_pipeline,
            feature_csv=feat, demo_csv=demo, threshold=0.5, verbose=False,
            augment_training=True,
        )
    assert len(result) == 3


def test_pipeline_augment_and_degrade_runs():
    """#6 Both flags together return a 3-tuple and do not crash."""
    from evaluate_loso import evaluate_loso_pipeline
    with tempfile.TemporaryDirectory() as tmp:
        feat, demo = _make_harness_csvs(tmp, seed=12)
        result, _ = _capture(
            evaluate_loso_pipeline,
            feature_csv=feat, demo_csv=demo, threshold=0.5, verbose=False,
            augment_training=True, degrade_holdout=True,
        )
    assert len(result) == 3


def _run_dump(feat, demo, dump_path, **flags):
    """Run the pipeline with dump_pooled and return the loaded npz dict."""
    from evaluate_loso import evaluate_loso_pipeline
    _capture(
        evaluate_loso_pipeline,
        feature_csv=feat, demo_csv=demo, threshold=0.5, verbose=False,
        dump_pooled=dump_path, **flags,
    )
    z = np.load(dump_path)
    return {'y': z['y'], 'prob': z['prob'], 'ages': z['ages']}


def test_pipeline_same_flags_identical_dumps():
    """#7 Two runs with the SAME flags/seed produce byte-identical pooled dumps
    (fully deterministic pipeline)."""
    with tempfile.TemporaryDirectory() as tmp:
        feat, demo = _make_harness_csvs(tmp, seed=13)
        a = _run_dump(feat, demo, os.path.join(tmp, 'a.npz'),
                      degrade_holdout=True)
        b = _run_dump(feat, demo, os.path.join(tmp, 'b.npz'),
                      degrade_holdout=True)
    assert np.array_equal(a['y'], b['y'])
    assert np.array_equal(a['prob'], b['prob'])
    assert np.allclose(a['ages'], b['ages'])


def test_pipeline_paired_alignment_baseline_vs_augmented():
    """#7 The load-bearing invariant (WITHIN A PROCESS). Baseline
    (degrade_holdout) and augmented (degrade_holdout + augment_training) dump
    predictions aligned to the SAME patients: identical y and ages, so
    paired_bootstrap_delta is valid.

    Augmentation only expands the TRAINING fold; the held-out cohort's y and
    ages are untouched by degradation. Within one process the per-fold seed is
    also shared, so the two configs degrade the identical held-out rows.

    NOTE: that last property holds only within a single process — the per-fold
    seed derives from Python's randomized str hash(), so two SEPARATE CLI runs
    (the real AWS paired workflow) degrade DIFFERENT rows. See the xfail
    test_pipeline_cross_process_degradation_is_paired below and the source-bug
    report; this test intentionally exercises the in-process path only."""
    with tempfile.TemporaryDirectory() as tmp:
        feat, demo = _make_harness_csvs(tmp, seed=14)
        baseline = _run_dump(feat, demo, os.path.join(tmp, 'base.npz'),
                             degrade_holdout=True)
        augmented = _run_dump(feat, demo, os.path.join(tmp, 'aug.npz'),
                              degrade_holdout=True, augment_training=True)
    assert np.array_equal(baseline['y'], augmented['y'])
    assert np.allclose(baseline['ages'], augmented['ages'])

    # And the paired delta is computable end-to-end over the aligned dumps.
    from evaluate_loso import paired_bootstrap_delta
    d, lo, hi = paired_bootstrap_delta(
        baseline['y'], augmented['prob'], baseline['prob'], baseline['ages'],
        n_boot=200, seed=42,
    )
    assert lo <= d <= hi or np.isnan(d)


def test_pipeline_degradation_changes_predictions():
    """#8 A degrade_holdout=True run perturbs the held-out features, so its
    pooled predictions differ from a clean (degrade_holdout=False) run, while y
    and ages stay identical (only the features were degraded)."""
    with tempfile.TemporaryDirectory() as tmp:
        feat, demo = _make_harness_csvs(tmp, seed=15)
        clean = _run_dump(feat, demo, os.path.join(tmp, 'clean.npz'),
                          degrade_holdout=False)
        degraded = _run_dump(feat, demo, os.path.join(tmp, 'deg.npz'),
                             degrade_holdout=True)
    # Cohort unchanged...
    assert np.array_equal(clean['y'], degraded['y'])
    assert np.allclose(clean['ages'], degraded['ages'])
    # ...but degradation moved the predictions.
    assert not np.array_equal(clean['prob'], degraded['prob'])


_WORKER = """\
import sys, os, io, contextlib
sys.path.insert(0, {repo!r})
from evaluate_loso import evaluate_loso_pipeline
tmp, dump = sys.argv[1], sys.argv[2]
with contextlib.redirect_stdout(io.StringIO()):
    evaluate_loso_pipeline(
        feature_csv=os.path.join(tmp, 'features.csv'),
        demo_csv=os.path.join(tmp, 'demographics.csv'),
        threshold=0.5, verbose=False, degrade_holdout=True, dump_pooled=dump)
"""


@pytest.mark.xfail(
    reason='SOURCE BUG (evaluate_loso.py:559): fold_seed = 42 + '
           'abs(hash(str(held_out))) % 1000 uses Python\'s per-process '
           'randomized str hash, so two SEPARATE CLI runs degrade DIFFERENT '
           'held-out rows. The paired comparison is then confounded, and '
           '_run_compare cannot detect it (its guard only checks y/ages, which '
           'degradation never touches). xpasses once fold_seed is made '
           'process-independent (e.g. a stable hash or PYTHONHASHSEED pin).',
    strict=False,
)
def test_pipeline_cross_process_degradation_is_paired(tmp_path):
    """#7 (cross-process) The paired-alignment invariant the AWS workflow needs:
    two SEPARATE `evaluate_loso.py --degrade-holdout` invocations must degrade
    the identical held-out rows, so their pooled `prob` arrays match. Currently
    xfails because fold_seed derives from the randomized str hash()."""
    import subprocess

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tmp = str(tmp_path)
    _make_harness_csvs(tmp, seed=99)
    worker = os.path.join(tmp, 'worker.py')
    with open(worker, 'w') as fh:
        fh.write(_WORKER.format(repo=repo))

    env = dict(os.environ)
    env.pop('PYTHONHASHSEED', None)  # the real workflow does not pin it
    a_npz, b_npz = os.path.join(tmp, 'a.npz'), os.path.join(tmp, 'b.npz')
    for out in (a_npz, b_npz):
        subprocess.run([sys.executable, worker, tmp, out], check=True, env=env)

    a, b = np.load(a_npz), np.load(b_npz)
    # y/ages always align (degradation never touches them) — this is why
    # _run_compare's guard fails to catch the drift.
    assert np.array_equal(a['y'], b['y'])
    assert np.allclose(a['ages'], b['ages'])
    # The load-bearing claim: identical held-out rows degraded -> identical
    # predictions across processes. Fails today (randomized hash).
    assert np.array_equal(a['prob'], b['prob'])


# ===========================================================================
# CLI flag wiring
# ===========================================================================

def test_cli_augment_and_degrade_flags_parse():
    """#9 --augment / --degrade-holdout parse to args.augment /
    args.degrade_holdout; both default to False."""
    from evaluate_loso import get_parser
    defaults = get_parser().parse_args(
        ['--data_folder', 'd', '--feature_file', 'f'])
    assert defaults.augment is False
    assert defaults.degrade_holdout is False

    args = get_parser().parse_args(
        ['--data_folder', 'd', '--feature_file', 'f',
         '--augment', '--degrade-holdout'])
    assert args.augment is True
    assert args.degrade_holdout is True


def test_cli_flags_thread_into_pipeline(monkeypatch):
    """#9 run() threads args.augment / args.degrade_holdout into the pipeline."""
    import evaluate_loso
    captured = {}

    def _fake_pipeline(**kwargs):
        captured.update(kwargs)
        return (0.5, 0.5, 0.5)

    with tempfile.TemporaryDirectory() as tmp:
        feat, demo = _make_harness_csvs(tmp, seed=16)
        # run() expects demographics.csv inside --data_folder.
        monkeypatch.setattr(evaluate_loso, 'evaluate_loso_pipeline',
                            _fake_pipeline)
        args = evaluate_loso.get_parser().parse_args(
            ['--data_folder', tmp, '--feature_file', feat,
             '--augment', '--degrade-holdout'])
        _capture(evaluate_loso.run, args)

    assert captured['augment_training'] is True
    assert captured['degrade_holdout'] is True
