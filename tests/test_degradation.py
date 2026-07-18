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

Tests for PR-6: per-block validity masks and degradation augmentation
(src/degradation.py), plus the load-bearing invariant that the 0/1 validity
masks BYPASS the QuantileTransformer end-to-end through team_code and the
evaluate_loso harness.

Why the mask-bypasses-QT invariant matters: a QuantileTransformer with
output_distribution='normal' maps the minimum of a column onto its lower clip
bound scipy.stats.norm.ppf(1e-7) == -5.199. If a mostly-1s mask column (most
records valid, a few invalid) went through the QT, every 0 would collapse onto
-5.199 -- the exact out-of-distribution value PR-2 was built to eliminate, and
the mask's 0/1 semantics would be destroyed. So the masks must be carried
through untransformed. The negative control here fits a real QT on such a column
and asserts transform(0.0) ~= -5.199, then the e2e test asserts the mask instead
reaches the classifier at exactly 0.0.
"""

from __future__ import annotations

import os
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.degradation import (
    MASK_PREFIX,
    _DEGRADATION_MODES,
    apply_degradation,
    augment_factor,
    augment_records,
    compute_validity_masks,
)

# The QuantileTransformer(output_distribution='normal') lower clip bound,
# scipy.stats.norm.ppf(1e-7): the value a 0 in a mostly-1s column would collapse
# onto IF the mask were (wrongly) sent through the QT.
QT_CLIP_BOUND = -5.199337582192816


# ---------------------------------------------------------------------------
# A complete feature dict that exercises all seven validity-mask blocks. F3/F4
# and C3/O1 EEG columns are all present so drop_frontal_eeg (F3/F4 only) is
# distinguishable from a whole-block EEG loss and keeps valid_eeg == 1.
# ---------------------------------------------------------------------------
def _complete_feature_dict() -> dict:
    d = {
        # caisr_events
        'AHI': 10.0, 'Arousal_Index': 5.0, 'PLM_Index': 2.0,
        # caisr_arch
        'Sleep_Efficiency': 0.85, 'TST_hours': 6.5, 'pct_N3': 0.2,
        # caisr_probs
        'mean_caisr_prob': 0.6, 'std_caisr_prob': 0.1,
        # caisr_stage_eeg
        'C3-M2_N3_delta_rel': 0.3, 'C3-M2_N2_sigma_rel': 0.2,
        # spo2
        'SPO2_mean': 95.0, 'SPO2_min': 88.0,
        # eeg (frontal F3/F4 + central/occipital C3/O1)
        'F3-M2_rel_power': 0.40, 'F4-M1_rel_power': 0.41,
        'C3-M2_rel_power': 0.42, 'O1-M2_rel_power': 0.43,
        # resp
        'RESP_THORAX_rate_mean': 15.0, 'RESP_ABDOMEN_rate_std': 1.0,
    }
    d.update(compute_validity_masks(d))
    return d


_ALL_BLOCKS = ('caisr_events', 'caisr_arch', 'caisr_probs',
               'caisr_stage_eeg', 'spo2', 'eeg', 'resp')


# ===========================================================================
# compute_validity_masks
# ===========================================================================
def test_all_masks_one_on_complete_dict():
    masks = compute_validity_masks(_complete_feature_dict())
    for block in _ALL_BLOCKS:
        assert masks[f'{MASK_PREFIX}{block}'] == 1.0, block


def test_mask_flips_to_zero_when_block_absent():
    """Dropping a block's columns entirely -> that block's mask is 0, others 1."""
    base = _complete_feature_dict()
    without_spo2 = {k: v for k, v in base.items()
                    if not k.startswith('SPO2_')}
    masks = compute_validity_masks(without_spo2)
    assert masks['valid_spo2'] == 0.0
    for block in _ALL_BLOCKS:
        if block != 'spo2':
            assert masks[f'{MASK_PREFIX}{block}'] == 1.0, block


def test_mask_flips_to_zero_when_block_all_nan():
    """A present-but-NaN block is invalid (masks are any-FINITE, not any-present)."""
    base = _complete_feature_dict()
    d = dict(base)
    for c in ('SPO2_mean', 'SPO2_min'):
        d[c] = np.nan
    assert compute_validity_masks(d)['valid_spo2'] == 0.0


def test_mask_stays_one_with_some_finite_some_nan():
    """Any-finite rule: a block with one finite + one NaN column is still valid."""
    d = dict(_complete_feature_dict())
    d['SPO2_min'] = np.nan  # SPO2_mean still finite
    assert compute_validity_masks(d)['valid_spo2'] == 1.0


def test_frontal_eeg_only_loss_keeps_valid_eeg_one():
    """Nulling only F3/F4 EEG leaves valid_eeg == 1 because C3/O1 survive.

    This mirrors the measured I0004 frontal-lead loss: partial EEG loss, the EEG
    block is still valid.
    """
    d = dict(_complete_feature_dict())
    d['F3-M2_rel_power'] = np.nan
    d['F4-M1_rel_power'] = np.nan
    assert compute_validity_masks(d)['valid_eeg'] == 1.0


def test_none_or_missing_values_are_invalid():
    """A column present as None (not just NaN) does not count as finite."""
    d = {'AHI': None, 'Arousal_Index': None, 'PLM_Index': None}
    assert compute_validity_masks(d)['valid_caisr_events'] == 0.0


# ===========================================================================
# apply_degradation
# ===========================================================================
def _flipped_blocks(base_masks: dict, out_masks: dict) -> set:
    return {b for b in _ALL_BLOCKS
            if base_masks[f'{MASK_PREFIX}{b}'] == 1.0
            and out_masks[f'{MASK_PREFIX}{b}'] == 0.0}


def _classify_mode(base: dict, out: dict) -> str:
    """Recover which _DEGRADATION_MODES branch produced `out` from `base`."""
    if out == base:
        return 'none'
    base_masks = {k: v for k, v in base.items() if k.startswith(MASK_PREFIX)}
    out_masks = {k: v for k, v in out.items() if k.startswith(MASK_PREFIX)}
    flipped = _flipped_blocks(base_masks, out_masks)
    if flipped == {'spo2'}:
        return 'drop_spo2'
    if flipped == {'caisr_events'}:
        return 'drop_caisr_events'
    if flipped == {'caisr_events', 'caisr_arch', 'caisr_probs',
                   'caisr_stage_eeg'}:
        return 'drop_all_caisr'
    # Frontal EEG: no mask flips (C3/O1 keep valid_eeg==1) but F3/F4 are NaN.
    if not flipped and np.isnan(out['F3-M2_rel_power']) \
            and out['valid_eeg'] == 1.0:
        return 'drop_frontal_eeg'
    return f'unknown:{flipped}'


def test_apply_degradation_returns_copy_original_unmutated():
    base = _complete_feature_dict()
    snapshot = dict(base)
    rng = np.random.default_rng(0)
    out = apply_degradation(base, rng)
    assert base == snapshot, 'input dict must not be mutated'
    assert out is not base


def test_apply_degradation_nulls_one_block_and_recomputes_mask():
    """A degrading draw nulls exactly one block and flips its mask to 0."""
    base = _complete_feature_dict()
    # Seed chosen so this draw is a block-drop (not 'none'); asserted below.
    rng = np.random.default_rng(1)
    out = apply_degradation(base, rng)
    mode = _classify_mode(base, out)
    assert mode != 'none'
    if mode == 'drop_spo2':
        assert out['valid_spo2'] == 0.0
        assert np.isnan(out['SPO2_mean']) and np.isnan(out['SPO2_min'])
    elif mode == 'drop_caisr_events':
        assert out['valid_caisr_events'] == 0.0
        assert np.isnan(out['AHI'])
    elif mode == 'drop_all_caisr':
        for b in ('caisr_events', 'caisr_arch', 'caisr_probs',
                  'caisr_stage_eeg'):
            assert out[f'{MASK_PREFIX}{b}'] == 0.0
    elif mode == 'drop_frontal_eeg':
        assert out['valid_eeg'] == 1.0
        assert np.isnan(out['F3-M2_rel_power'])


def test_apply_degradation_deterministic_under_fixed_rng():
    base = _complete_feature_dict()
    out1 = apply_degradation(base, np.random.default_rng(7))
    out2 = apply_degradation(base, np.random.default_rng(7))
    assert out1.keys() == out2.keys()
    for k in out1:
        v1, v2 = out1[k], out2[k]
        if isinstance(v1, float) and np.isnan(v1):
            assert np.isnan(v2), k
        else:
            assert v1 == v2, k


def test_all_five_modes_appear_over_many_draws():
    base = _complete_feature_dict()
    rng = np.random.default_rng(123)
    seen = {_classify_mode(base, apply_degradation(base, rng)) for _ in range(600)}
    assert set(_DEGRADATION_MODES) <= seen, (
        f'missing modes: {set(_DEGRADATION_MODES) - seen}')


def test_none_mode_leaves_record_identical_including_masks():
    """When mode == 'none', the degraded copy equals the input exactly."""
    base = _complete_feature_dict()
    rng = np.random.default_rng(3)
    found_none = False
    for _ in range(400):
        out = apply_degradation(base, rng)
        if _classify_mode(base, out) == 'none':
            assert out == base
            found_none = True
            break
    assert found_none, "'none' mode never drawn in 400 tries"


# ===========================================================================
# augment_records
# ===========================================================================
def _labelled_records(n=20, seed=0):
    rng = np.random.default_rng(seed)
    X, y, site, age = [], [], [], []
    for i in range(n):
        d = _complete_feature_dict()
        d['AHI'] = 5.0 + rng.normal()  # a little per-record variation
        X.append(d)
        y.append(i % 2)
        site.append('S1' if i % 2 == 0 else 'S2')
        age.append(60.0 + i)
    return X, y, site, age


def test_augment_factor_two_triples_length_and_preserves_prefix():
    X, y, s, a = _labelled_records(n=10)
    Xa, ya, sa, aa = augment_records(X, y, s, a, factor=2, seed=42)
    assert len(Xa) == len(X) * 3
    assert len(ya) == len(Xa) and len(sa) == len(Xa) and len(aa) == len(Xa)
    # Originals are the untouched prefix.
    assert Xa[:len(X)] == X
    assert ya[:len(y)] == y
    assert sa[:len(s)] == s
    assert aa[:len(a)] == a


def test_augment_preserves_prevalence_and_label_alignment():
    X, y, s, a = _labelled_records(n=20)
    Xa, ya, sa, aa = augment_records(X, y, s, a, factor=3, seed=42)
    assert np.mean(ya) == pytest.approx(np.mean(y))
    # Each original's degraded copies carry that original's label/site/age.
    n = len(X)
    factor = 3
    for i in range(n):
        for k in range(factor):
            j = n + i * factor + k
            assert ya[j] == y[i]
            assert sa[j] == s[i]
            assert aa[j] == a[i]


def test_augment_factor_zero_is_identity():
    X, y, s, a = _labelled_records(n=8)
    Xa, ya, sa, aa = augment_records(X, y, s, a, factor=0)
    assert Xa == X and ya == y and sa == s and aa == a
    assert Xa is not X  # returns fresh lists


def test_augmented_copies_are_actually_degraded():
    """A clear majority of degraded copies differ from their origin (a mask
    flipped or a block nulled); only the ~15% 'none' draws are identical."""
    X, y, s, a = _labelled_records(n=40)
    Xa, _, _, _ = augment_records(X, y, s, a, factor=2, seed=42)
    copies = Xa[len(X):]
    origin = X[0]  # all originals are structurally identical here
    degraded = sum(1 for c in copies if _classify_mode(origin, c) != 'none')
    assert degraded >= 0.5 * len(copies), (
        f'only {degraded}/{len(copies)} copies were degraded')


def test_augment_records_default_factor_from_env(monkeypatch):
    X, y, s, a = _labelled_records(n=5)
    monkeypatch.setenv('SLEEP_ML_AUGMENT_FACTOR', '4')
    Xa, _, _, _ = augment_records(X, y, s, a)  # factor=None -> reads env
    assert len(Xa) == len(X) * 5


# ===========================================================================
# augment_factor env parsing
# ===========================================================================
def test_augment_factor_default_when_unset(monkeypatch):
    monkeypatch.delenv('SLEEP_ML_AUGMENT_FACTOR', raising=False)
    assert augment_factor() == 2
    assert augment_factor(default=5) == 5


def test_augment_factor_reads_valid_env(monkeypatch):
    monkeypatch.setenv('SLEEP_ML_AUGMENT_FACTOR', '3')
    assert augment_factor() == 3


def test_augment_factor_falls_back_on_bad_value(monkeypatch):
    monkeypatch.setenv('SLEEP_ML_AUGMENT_FACTOR', 'not-an-int')
    assert augment_factor(default=2) == 2


def test_augment_factor_clamps_negative_to_zero(monkeypatch):
    monkeypatch.setenv('SLEEP_ML_AUGMENT_FACTOR', '-3')
    assert augment_factor() == 0


# ===========================================================================
# Negative control: a mask column WOULD be destroyed if sent through the QT.
# ===========================================================================
def test_qt_of_mask_column_collapses_zero_to_clip_bound():
    """Fitting a QuantileTransformer on a mostly-1s mask column and transforming
    a 0 yields the -5.199 clip bound -- proving the mask MUST bypass the QT.

    This is the negative control for the e2e test below: it shows the failure
    mode that excluding masks from the QT set prevents.
    """
    from sklearn.preprocessing import QuantileTransformer

    col = np.ones(40, dtype=float)
    col[:3] = 0.0  # a few invalid records among mostly-valid
    qt = QuantileTransformer(output_distribution='normal',
                             n_quantiles=min(len(col), 100),
                             random_state=42).fit(col.reshape(-1, 1))
    assert qt.transform([[0.0]])[0, 0] == pytest.approx(QT_CLIP_BOUND, abs=1e-6)


# ===========================================================================
# End-to-end: masks bypass the QT through team_code train + inference.
# ===========================================================================
def _masked_record(rng, label, with_spo2):
    """A synthetic feature dict WITH validity masks, mirroring production
    get_all_features. valid_spo2 is made label-correlated (SpO2 present iff
    label==1) so it survives ABD and lands in the final feature set, letting us
    observe its value at the classifier."""
    d = {
        'C3-M2_alpha_rel_power': 0.30 + 0.20 * label + rng.normal(0, 0.03),
        'C3-M2_slowing_ratio': 1.0 + 0.5 * label + rng.normal(0, 0.05),
        'AHI': float(np.exp(rng.normal(0.5 + 1.0 * label, 0.30))),
    }
    if with_spo2:
        d['SPO2_mean'] = 95.0 + rng.normal(0, 1)
        d['SPO2_min'] = 88.0
    d.update(compute_validity_masks(d))
    return d


def _masked_collected(seed=0):
    rng = np.random.default_rng(seed)
    X, y, site, age = [], [], [], []
    for s in ('S1', 'S2'):
        for k in range(12):
            label = k % 2
            X.append(_masked_record(rng, label, with_spo2=bool(label)))
            y.append(label)
            site.append(s)
            age.append(65.0 + rng.uniform(-8, 8))
    return X, y, site, age


def _write_demo(folder):
    from helper_code import DEMOGRAPHICS_FILE, HEADERS
    rows = [{HEADERS['bids_folder']: f'sub-{i:03d}',
             HEADERS['site_id']: 'S1',
             HEADERS['session_id']: 1,
             HEADERS['age']: 65.0,
             HEADERS['label']: bool(i % 2)} for i in range(4)]
    pd.DataFrame(rows).to_csv(os.path.join(folder, DEMOGRAPHICS_FILE), index=False)


def test_mask_bypasses_qt_end_to_end(monkeypatch):
    """The load-bearing invariant, with augmentation ON (production config):

      1. the validity masks are in the model's numeric_cols (candidate pool),
      2. the global QuantileTransformer was fit on the NON-mask columns only
         (n_features_in_ == number of non-mask numeric columns), and
      3. an inference record with valid_spo2 == 0 reaches the final classifier
         with that mask still EXACTLY 0.0 -- not the -5.199 QT clip bound, not
         any QT-warped value.

    If the source did NOT exclude masks from the QT set, step 3 would see
    QT(0.0) == -5.199 (proved by test_qt_of_mask_column_collapses_zero_to_clip_bound
    above), so this test would fail -- which is exactly its purpose.
    """
    import team_code
    from helper_code import HEADERS
    from tests.test_integration_roundtrip import _edf_paths_exist

    monkeypatch.setenv('SLEEP_ML_AUGMENT_FACTOR', '2')  # augmentation ON
    with tempfile.TemporaryDirectory() as tmp:
        data_folder = os.path.join(tmp, 'data')
        model_folder = os.path.join(tmp, 'model')
        os.makedirs(data_folder)
        _write_demo(data_folder)
        with patch('team_code._collect_patient_data',
                   return_value=_masked_collected(seed=0)):
            team_code.train_model(data_folder, model_folder, verbose=False)
        model = team_code.load_model(model_folder, verbose=False)

    # (1) masks are candidate features.
    numeric_cols = model['numeric_cols']
    mask_cols = [c for c in numeric_cols if c.startswith(MASK_PREFIX)]
    assert 'valid_spo2' in mask_cols

    # (2) the QT was fit on the non-mask columns only.
    non_mask = [c for c in numeric_cols if not c.startswith(MASK_PREFIX)]
    assert model['global_transformer'].n_features_in_ == len(non_mask)
    for qt in model['transformers'].values():
        assert qt.n_features_in_ == len(non_mask)

    # Precondition: valid_spo2 must reach the classifier so we can inspect it.
    assert 'valid_spo2' in model['features'], (
        f"valid_spo2 not selected into final features: {model['features']}")

    # (3) drive inference on a record with valid_spo2 == 0.
    clf = model['model']
    captured: dict = {}
    original_predict_proba = clf.predict_proba

    def _spy(X):
        captured['X'] = X.copy()
        return original_predict_proba(X)

    def _fake_demo(path, p_id, ses_id):
        return {HEADERS['age']: 70.0}

    rng = np.random.default_rng(99)
    feats = _masked_record(rng, label=0, with_spo2=False)  # valid_spo2 == 0
    assert feats['valid_spo2'] == 0.0
    record = {HEADERS['bids_folder']: 'sub-x', HEADERS['site_id']: 'S1',
              HEADERS['session_id']: 1}

    clf.predict_proba = _spy
    try:
        with patch('team_code.os.path.exists', side_effect=_edf_paths_exist), \
             patch('team_code.read_caisr_annotations', return_value=None), \
             patch('team_code.load_demographics', side_effect=_fake_demo), \
             patch('team_code.preprocess_edf',
                   return_value=(np.zeros((6, 100)), ['C3-M2'])), \
             patch('team_code.get_all_features', return_value=dict(feats)):
            pred, prob = team_code.run_model(model, record, '/data', verbose=False)
    finally:
        del clf.predict_proba

    assert 'X' in captured, 'classifier not reached (run_model fell back)'
    X_clf = captured['X']
    assert 'valid_spo2' in X_clf.columns
    val = float(X_clf['valid_spo2'].iloc[0])
    assert val == 0.0, (
        f'valid_spo2 reached the classifier as {val}, not 0.0 -- the mask was '
        'QT-warped (would be ~-5.199 if not excluded from the QT set)')
    assert val != pytest.approx(QT_CLIP_BOUND, abs=1e-6)
    assert 0.0 <= prob <= 1.0


def _sized_masked_collected(n_large, n_small, seed=0):
    """A LARGE site (n_large real patients) and a SMALL site (n_small).

    Feature dicts include validity masks (mirror production). Labels alternate
    within each site so LOSO folds are never single-class.
    """
    rng = np.random.default_rng(seed)
    X, y, site, age = [], [], [], []
    for name, n in (('LARGE', n_large), ('SMALL', n_small)):
        for k in range(n):
            label = k % 2
            X.append(_masked_record(rng, label, with_spo2=bool(label)))
            y.append(label)
            site.append(name)
            age.append(65.0 + rng.uniform(-8, 8))
    return X, y, site, age


def test_site_qt_eligibility_uses_real_counts_not_augmented(monkeypatch):
    """A genuinely small site must NOT get a site-specific QT even though PR-6
    augmentation inflates its row count past the >= 10 threshold.

    Augmentation is ON (default factor=2): the SMALL site has 5 REAL patients ->
    5*(1+2) = 15 augmented rows. The site-QT eligibility check must use the REAL
    pre-augmentation count (5 < 10) so SMALL routes through the global QT at
    inference, per issue #28.

    Regression guard: this FAILS on the pre-fix source, where eligibility was
    `mask.sum() >= 10` on the AUGMENTED frame -> 15 >= 10 -> SMALL wrongly gets a
    site-specific QT. The fix decides eligibility on orig_site_counts (real
    patients) captured before augment_records.
    """
    import team_code

    monkeypatch.delenv('SLEEP_ML_AUGMENT_FACTOR', raising=False)  # default 2, ON
    with tempfile.TemporaryDirectory() as tmp:
        data_folder = os.path.join(tmp, 'data')
        model_folder = os.path.join(tmp, 'model')
        os.makedirs(data_folder)
        _write_demo(data_folder)
        with patch('team_code._collect_patient_data',
                   return_value=_sized_masked_collected(n_large=12, n_small=5)):
            team_code.train_model(data_folder, model_folder, verbose=False)
        model = team_code.load_model(model_folder, verbose=False)

    assert 'LARGE' in model['transformers'], (
        '12-patient site should have a site-specific QT')
    assert 'SMALL' not in model['transformers'], (
        'SMALL (5 real patients) must route through the global QT despite '
        'augmentation inflating it to 15 rows; got a site-specific QT '
        '(eligibility decided on augmented rows, not real patient counts).')


# ===========================================================================
# Harness parity: evaluate_loso QT helpers preserve mask columns untransformed.
# ===========================================================================
def _harness_frame(n=12, seed=0):
    rng = np.random.default_rng(seed)
    mask = np.ones(n, dtype=float)
    mask[:3] = 0.0
    return pd.DataFrame({
        'AHI': rng.normal(10, 3, n),
        'C3-M2_rel_power': rng.uniform(0, 1, n),
        'valid_spo2': mask,
    })


def test_fit_normalize_preserves_mask_and_transforms_reals():
    import evaluate_loso
    raw = _harness_frame()
    sites = pd.Series(['S1'] * len(raw))
    X_norm, global_qt = evaluate_loso.fit_normalize(raw, sites)
    # Mask untouched and in {0, 1}.
    assert list(X_norm['valid_spo2']) == list(raw['valid_spo2'])
    assert set(np.unique(X_norm['valid_spo2'].to_numpy())) <= {0.0, 1.0}
    # Real columns actually transformed.
    assert not np.allclose(X_norm['AHI'].to_numpy(), raw['AHI'].to_numpy())
    # The QT never saw the mask column.
    assert global_qt.n_features_in_ == 2


def test_apply_global_qt_preserves_mask():
    import evaluate_loso
    raw = _harness_frame(seed=1)
    sites = pd.Series(['S1'] * len(raw))
    _, global_qt = evaluate_loso.fit_normalize(raw, sites)
    other = _harness_frame(seed=2)
    out = evaluate_loso.apply_global_qt(other, global_qt)
    assert list(out['valid_spo2']) == list(other['valid_spo2'])
    assert not np.allclose(out['AHI'].to_numpy(), other['AHI'].to_numpy())


def test_fit_transductive_qt_preserves_mask():
    import evaluate_loso
    raw = _harness_frame(seed=3)
    sites = pd.Series(['S1'] * len(raw))
    _, global_qt = evaluate_loso.fit_normalize(raw, sites)
    out = evaluate_loso.fit_transductive_qt(raw, global_qt, min_n=10)
    assert list(out['valid_spo2']) == list(raw['valid_spo2'])
    assert set(np.unique(out['valid_spo2'].to_numpy())) <= {0.0, 1.0}
    assert not np.allclose(out['AHI'].to_numpy(), raw['AHI'].to_numpy())


# ===========================================================================
# Augmentation decorrelates the masks from site: every site has some 0-mask
# records, so no mask can be a pure site fingerprint.
# ===========================================================================
def test_augmentation_decorrelates_masks_from_site():
    rng = np.random.default_rng(0)
    X, y, site, age = [], [], [], []
    for s in ('SITE_A', 'SITE_B', 'SITE_C'):
        for i in range(10):
            X.append(_complete_feature_dict())
            y.append(i % 2)
            site.append(s)
            age.append(60.0)
    Xa, ya, sa, aa = augment_records(X, y, site, age, factor=3, seed=42)
    df = pd.DataFrame(Xa)
    df['__site__'] = sa
    mask_cols = [c for c in df.columns if c.startswith(MASK_PREFIX)]
    # Union across all mask columns: does each site produce ANY invalid block?
    for s in ('SITE_A', 'SITE_B', 'SITE_C'):
        sub = df[df['__site__'] == s][mask_cols]
        assert (sub == 0.0).to_numpy().any(), (
            f'{s} has no 0-mask records -> masks could act as a site fingerprint')
