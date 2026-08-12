"""
MIT License

Copyright (c) 2026

src/degradation.py — validity masks and degradation augmentation (PR-6).

The model only ever sees CLEAN training records (all three training sites ship
complete 11-channel CAISR). At test time an unseen-site record may be missing
CAISR channels, have no CAISR file, lose frontal EEG, or have SpO2 rejected —
measured on the 20 supplementary records (GROUND_TRUTH §10c/§10e/§10f). PR-2 made
those missing features arrive as NaN instead of an out-of-distribution −5.199;
PR-6 teaches the model to predict WELL from the surviving features by injecting
the measured degradation modes into training as feature-level augmentation, and
gives it an explicit missingness signal via per-block validity masks.

Shared by team_code.py (production training + inference) and evaluate_loso.py
(measurement) so the two cannot drift — the #41 harness-drift detour was caused
by exactly that kind of duplicated logic.
"""

import os
import numpy as np

# Validity-mask columns carry a 0/1 flag and MUST bypass the QuantileTransformer
# (QT of a 0/1 or near-constant column is degenerate, and it would break the
# train/inference identity). Callers exclude MASK_PREFIX columns from the QT set
# and append them to the classifier's candidate pool untransformed, exactly as
# BAI is handled.
MASK_PREFIX = 'valid_'

# Each block -> substrings identifying its feature columns. A block is "valid"
# (mask 1.0) iff at least one of its columns is present AND finite in the record.
_BLOCK_MARKERS = {
    'caisr_events': ('AHI', 'Arousal_Index', 'PLM_Index'),
    'caisr_arch': ('Sleep_Efficiency', 'TST_hours', 'pct_'),
    'caisr_probs': ('mean_caisr_prob', 'std_caisr_prob'),
    'caisr_stage_eeg': ('_N3_delta_rel', '_N3_SO_rel', '_N2_sigma_rel',
                        '_Wake_slowing_ratio'),
    'spo2': ('SPO2_',),
    'eeg': ('_rel_power', '_slowing_ratio', '_spectral_entropy', '_SWA_decay'),
    'resp': ('_rate_mean', '_rate_std', '_rate_cv'),
    'transitions': ('transitions_per_hr', 'wake_transitions', 'transition_entropy',
                    'bout_mean', 'bout_cv', 'n_rem_periods', 'n_awakenings',
                    'sol_epochs', 'rem_latency', 'wake_frac', 'tr_'),
    'softprob_micro': ('softprob_entropy', 'softprob_js', 'softprob_ambig'),
    'rswa': ('REM_tonic_ratio', 'REM_phasic_burst_rate', 'REM_tone_spread'),
}


def _block_columns(feat_names, markers):
    return [c for c in feat_names if any(m in c for m in markers)]


def compute_validity_masks(feats: dict) -> dict:
    """Return {valid_<block>: 1.0/0.0} — 1 iff any of the block's features is finite.

    Computed identically at train and inference (parity, like PR-2's imputation),
    so a clean training record and a real degraded test record with the same
    missing block get the same mask values.
    """
    masks = {}
    for block, markers in _BLOCK_MARKERS.items():
        cols = _block_columns(feats.keys(), markers)
        valid = any(
            c in feats and feats[c] is not None
            and np.isfinite(feats[c]) for c in cols
        )
        masks[f'{MASK_PREFIX}{block}'] = 1.0 if valid else 0.0
    return masks


# Degradation modes and their per-augmented-copy selection probabilities, drawn
# to match the MEASURED unseen-site dropout frequencies (I0007: limb missing
# 6/10, resp 5/10, arousal 4/10; I0004: one record with no CAISR file at all;
# I0004: 5/10 lose frontal EEG). Probabilities are relative weights within an
# augmented copy; 'none' leaves the copy clean (so augmentation never fully
# removes clean exposure).
_DEGRADATION_MODES = {
    'drop_caisr_events': (('caisr_events',), 0.35),
    'drop_all_caisr': (('caisr_events', 'caisr_arch', 'caisr_probs',
                        'caisr_stage_eeg', 'transitions', 'softprob_micro'), 0.15),
    'drop_frontal_eeg': (('__frontal_eeg__',), 0.20),
    'drop_spo2': (('spo2',), 0.15),
    'none': ((), 0.15),
}


def _columns_to_null(feat_names, blocks):
    cols = []
    for block in blocks:
        if block == '__frontal_eeg__':
            # Frontal-lead loss: F3/F4 derivations only (O1/O2/C3/C4 survive), as
            # seen at I0004. Match canonical names F3-M2 / F4-M1.
            cols += [c for c in feat_names if c.startswith(('F3-M2', 'F4-M1'))]
        else:
            cols += _block_columns(feat_names, _BLOCK_MARKERS[block])
    return set(cols)


def apply_degradation(feats: dict, rng: np.random.Generator) -> dict:
    """Return a degraded COPY of a feature dict: one random block set to NaN.

    Recomputes the validity masks so the degraded copy's mask for the nulled
    block flips to 0 — this is what turns the (otherwise all-1, inert) masks into
    a learnable missingness signal.
    """
    modes = list(_DEGRADATION_MODES)
    weights = np.array([_DEGRADATION_MODES[m][1] for m in modes], dtype=float)
    weights /= weights.sum()
    mode = rng.choice(modes, p=weights)
    blocks = _DEGRADATION_MODES[mode][0]

    out = dict(feats)
    for c in _columns_to_null(feats.keys(), blocks):
        out[c] = np.nan
    # Recompute masks over the base (non-mask) features of the degraded copy.
    base = {k: v for k, v in out.items() if not k.startswith(MASK_PREFIX)}
    out.update(compute_validity_masks(base))
    return out


def augment_factor(default: int = 2) -> int:
    """Number of degraded copies per clean record. Env-overridable for sweeps."""
    val = os.environ.get('SLEEP_ML_AUGMENT_FACTOR')
    if val is None:
        return default
    try:
        return max(0, int(val))
    except ValueError:
        return default


def degrade_frame(df, seed=0):
    """Degrade every row of a feature DataFrame (LOSO degradation-harness use).

    Simulates a degraded unseen test site: each row gets one random block nulled
    (weighted to the measured I0007/I0004 dropout modes) with its validity masks
    recomputed. Deterministic under `seed`, so two configs compared with the same
    seed degrade the identical rows identically (required for the paired bootstrap).
    Returns a new DataFrame aligned to df.columns.
    """
    import pandas as pd
    rng = np.random.default_rng(seed)
    rows = [apply_degradation(rec, rng) for rec in df.to_dict('records')]
    return pd.DataFrame(rows).reindex(columns=df.columns)


def augment_frame(df, y, sites, ages, factor=None, seed=42):
    """DataFrame wrapper over augment_records for the LOSO harness training fold.

    Returns (df_aug, y_aug, sites_aug, ages_aug) with degraded copies appended,
    the frame realigned to df.columns. y/sites/ages are returned as plain lists.
    """
    import pandas as pd
    Xa, ya, sa, aa = augment_records(
        df.to_dict('records'), list(y), list(sites), list(ages),
        factor=factor, seed=seed,
    )
    return pd.DataFrame(Xa).reindex(columns=df.columns), ya, sa, aa


def augment_records(X_list, y_list, site_list, age_list, factor=None, seed=42):
    """Expand training records with `factor` degraded copies each.

    Both classes are augmented at the same rate, so prevalence is preserved and
    the validity masks stay label-neutral (no spurious mask<->label correlation).
    Returns new (X, y, site, age) lists = originals followed by the augmented copies.
    Inference NEVER augments — it sees whatever the real record has, with masks
    computed by the same compute_validity_masks.
    """
    if factor is None:
        factor = augment_factor()
    if factor <= 0:
        return list(X_list), list(y_list), list(site_list), list(age_list)
    rng = np.random.default_rng(seed)
    X_aug, y_aug, s_aug, a_aug = (list(X_list), list(y_list),
                                  list(site_list), list(age_list))
    for feats, y, site, age in zip(X_list, y_list, site_list, age_list):
        for _ in range(factor):
            X_aug.append(apply_degradation(feats, rng))
            y_aug.append(y)
            s_aug.append(site)
            a_aug.append(age)
    return X_aug, y_aug, s_aug, a_aug
