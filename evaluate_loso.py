"""
MIT License

Copyright (c) 2026

evaluate_loso.py — Local LOSO measurement instrument for PhysioNet 2026.

Runs the full team_code.py::train_model pipeline in Leave-One-Site-Out mode and
reports per-fold and mean:
  - Raw AUROC (overall)
  - Per-bin AUROC: ages 50-59, 60-69, 70-79, 80-89
  - Age-conditioned AUROC: unweighted mean of per-bin AUROCs
  - F-measure at configurable threshold (default 0.5)

The age-conditioned AUROC is the primary PhysioNet 2026 competition metric (computed
server-side). This script is the only local way to estimate it.

Usage:
    uv run python evaluate_loso.py --data_folder predictions_master_final [--threshold 0.5] [-v]

The --data_folder may point to any directory containing a demographics.csv with columns:
  BidsFolder, SiteID, Age, Cognitive_Impairment, Cognitive_Impairment_Probability

If --feature_file is provided (e.g. model_v21_mixer/all_patients_features.csv), the
pipeline is re-run per fold (requires features with SiteID, label, and all numeric cols).
Otherwise the frozen probabilities in demographics.csv are used for the E0 baseline.
"""

import argparse
import sys
import zlib

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import QuantileTransformer

from src.degradation import MASK_PREFIX, augment_frame, degrade_frame

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

AGE_BINS = [(50, 59), (60, 69), (70, 79), (80, 89)]
MIN_BIN_PATIENTS = 10

_META_COLS = frozenset({
    'label', 'Cognitive_Impairment',
    'SiteID', 'BidsFolder', 'BDSPPatientID', 'SessionID',
    'demo_age', 'Age', '_age',
    'Cognitive_Impairment_Probability',
})


# ---------------------------------------------------------------------------
# Pipeline helpers — mirror team_code.py::train_model exactly
# ---------------------------------------------------------------------------

def _qt_columns(raw_df: pd.DataFrame) -> list:
    """Feature columns the QT operates on — everything except the 0/1 validity
    masks (PR-6). QT of a 0/1 column maps it to the +/-5.199 clip bounds and
    destroys its semantics — the exact failure masks exist to avoid — so masks
    bypass the QT and are carried through untransformed, mirroring team_code.py.
    """
    return [c for c in raw_df.columns if not c.startswith(MASK_PREFIX)]


def fit_normalize(raw_df: pd.DataFrame, sites: pd.Series):
    """Global QT first, then site-specific QT overwrites sites with >= 10 patients.

    Validity-mask columns bypass the QT and are preserved untransformed.
    """
    qt_cols = _qt_columns(raw_df)
    global_qt = QuantileTransformer(
        output_distribution='normal',
        n_quantiles=min(len(raw_df), 100),
        random_state=42,
    )
    X_norm = raw_df.copy()
    X_norm[qt_cols] = global_qt.fit_transform(raw_df[qt_cols])
    for s in sites.unique():
        mask = sites == s
        if mask.sum() >= 10:
            qt = QuantileTransformer(
                output_distribution='normal',
                n_quantiles=min(mask.sum(), 100),
                random_state=42,
            )
            X_norm.loc[mask, qt_cols] = qt.fit_transform(raw_df.loc[mask, qt_cols])
    return X_norm, global_qt


def apply_global_qt(raw_df: pd.DataFrame, global_qt: QuantileTransformer) -> pd.DataFrame:
    """Normalize a held-out site using the training global transformer.

    Validity-mask columns bypass the QT and are preserved untransformed.
    """
    qt_cols = _qt_columns(raw_df)
    out = raw_df.copy()
    out[qt_cols] = global_qt.transform(raw_df[qt_cols])
    return out


def fit_transductive_qt(
    raw_df: pd.DataFrame,
    global_qt: QuantileTransformer,
    min_n: int = 10,
) -> pd.DataFrame:
    """Normalize a held-out site with a QT fit on its OWN (unlabeled) features.

    This is the LOSO simulation of transductive normalization: at inference the
    organizers' run_model loop lets us see the whole unseen site before predicting,
    so we can warp that site's own feature distribution to the standard-normal
    target instead of applying the training global QT (which was fit on the
    training-site distributions — precisely the mismatch that hurts unseen sites).

    Falls back to the training `global_qt` when the site has fewer than `min_n`
    records (a QT fit on a handful of patients is unstable), matching the guard
    the production inference must use. QT passes NaN through, so no imputation.
    """
    if len(raw_df) < min_n:
        return apply_global_qt(raw_df, global_qt)
    qt_cols = _qt_columns(raw_df)
    qt = QuantileTransformer(
        output_distribution='normal',
        n_quantiles=min(len(raw_df), 100),
        random_state=42,
    )
    out = raw_df.copy()
    out[qt_cols] = qt.fit_transform(raw_df[qt_cols])
    return out


def _impute_for_linear(frame: pd.DataFrame, medians: pd.Series) -> pd.DataFrame:
    """Median-fill for the NaN-intolerant estimators only (mirrors team_code.py).

    QuantileTransformer and the final HistGradientBoostingClassifier pass NaN
    through natively, so missing features reach the classifier as NaN. Ridge (BAI)
    and LogisticRegression (ABD LOSO probe) raise on NaN, so their inputs are
    median-filled here. `medians` MUST come from the training fold only (no
    leakage); a column absent from medians (or all-NaN) falls back to 0.
    """
    return frame.fillna(medians).fillna(0.0)


def adversarial_biomarker_discovery(
    X_norm: pd.DataFrame,
    y: pd.Series,
    sites: pd.Series,
    numeric_cols: list,
    loso_threshold: float = 0.51,
    age_stratified: bool = False,
    ages: np.ndarray = None,
) -> list:
    """
    Adversarial Biomarker Discovery (ABD).

    Parameters
    ----------
    X_norm        : Normalized training DataFrame.
    y             : Binary label Series.
    sites         : Site label Series.
    numeric_cols  : Candidate feature names.
    loso_threshold: AUROC selection threshold.
    age_stratified: If True, use age-stratified AUROC instead of pooled AUROC.
    ages          : Age array (required when age_stratified=True).

    Returns
    -------
    List of selected feature names.  Falls back to numeric_cols when only one
    site is present, or to top-10 by mean score when nothing clears the threshold.
    """
    if len(sites.unique()) <= 1:
        return list(numeric_cols)

    logo = LeaveOneGroupOut()

    # Site-predictability ban REMOVED to mirror team_code.py (PR-7): it was a
    # measured no-op under per-site QT and structurally blind to unseen-site shift;
    # its intent is subsumed by the LOSO AUROC filter below. Impute for the
    # NaN-intolerant LogisticRegression probe (features carry NaN post-PR-2).
    medians = X_norm.median()
    X_imp = _impute_for_linear(X_norm, medians)
    candidate_cols = list(numeric_cols)
    col_scores: dict[str, float] = {}

    for col in candidate_cols:
        if age_stratified and ages is not None:
            # Compute age-stratified AUROC across LOSO folds
            bin_aucs: list[list[float]] = [[] for _ in AGE_BINS]
            for tr, val in logo.split(X_imp, y, sites):
                if len(np.unique(y.iloc[val])) < 2:
                    continue
                m = LogisticRegression(solver='liblinear').fit(
                    X_imp.iloc[tr][[col]], y.iloc[tr]
                )
                probs_val = m.predict_proba(X_imp.iloc[val][[col]])[:, 1]
                ages_val = ages[val]
                y_val = y.iloc[val].values
                for bi, (lo, hi) in enumerate(AGE_BINS):
                    mask = (ages_val >= lo) & (ages_val <= hi)
                    if mask.sum() < MIN_BIN_PATIENTS or len(np.unique(y_val[mask])) < 2:
                        continue
                    bin_aucs[bi].append(roc_auc_score(y_val[mask], probs_val[mask]))
            # Mean age-stratified AUROC (only bins with data)
            per_bin_means = [np.mean(v) for v in bin_aucs if v]
            col_scores[col] = np.mean(per_bin_means) if per_bin_means else 0.0
        else:
            scores = []
            for tr, val in logo.split(X_imp, y, sites):
                if len(np.unique(y.iloc[val])) < 2:
                    continue
                m = LogisticRegression(solver='liblinear').fit(
                    X_imp.iloc[tr][[col]], y.iloc[tr]
                )
                scores.append(roc_auc_score(
                    y.iloc[val],
                    m.predict_proba(X_imp.iloc[val][[col]])[:, 1],
                ))
            col_scores[col] = np.mean(scores) if scores else 0.0

    robust = [c for c, sc in col_scores.items() if sc > loso_threshold]

    if not robust:
        # Fallback: top-10 by score rather than all columns (avoids including noise)
        ranked = sorted(col_scores.items(), key=lambda kv: kv[1], reverse=True)
        top10 = [c for c, _ in ranked[:10]]
        print(
            f'  WARNING: ABD selected 0 features (threshold={loso_threshold:.2f}); '
            f'falling back to top-10 by AUROC: {top10}',
            file=sys.stderr,
        )
        return top10 if top10 else list(numeric_cols)

    return robust


def fit_bai(X_norm: pd.DataFrame, ages: np.ndarray, final_cols: list):
    """Fit BAI regressor on rel_power / slowing features.

    Ridge raises on NaN -> fit on the median-imputed inputs. The training-fold
    medians are returned so add_bai imputes the held-out fold identically.
    """
    age_feats = [c for c in final_cols if 'rel_power' in c or 'slowing' in c]
    medians = X_norm.median()
    if age_feats:
        X_imp = _impute_for_linear(X_norm[age_feats], medians)
        age_reg = Ridge(alpha=10.0).fit(X_imp.to_numpy(), ages)
    else:
        age_reg = Ridge(alpha=10.0).fit(np.zeros((len(X_norm), 1)), ages)
    return age_reg, age_feats, medians


def add_bai(X: pd.DataFrame, ages: np.ndarray, age_reg, age_feats: list,
            medians: pd.Series) -> pd.DataFrame:
    """Return a new DataFrame with BAI column appended (finite; inputs imputed)."""
    X = X.copy()
    if age_feats:
        X_imp = _impute_for_linear(X[age_feats], medians)
        X['BAI'] = ages - age_reg.predict(X_imp.to_numpy())
    else:
        X['BAI'] = 0.0
    return X


def fit_age_residualizers(
    X_norm: pd.DataFrame, ages: np.ndarray, numeric_cols: list
) -> dict:
    """Fit per-feature Ridge regressors on age for residualization (Task 3)."""
    residualizers = {}
    for col in numeric_cols:
        reg = Ridge(alpha=1.0).fit(ages.reshape(-1, 1), X_norm[col].values)
        residualizers[col] = reg
    return residualizers


def apply_age_residualizers(
    X_norm: pd.DataFrame, ages: np.ndarray, residualizers: dict
) -> pd.DataFrame:
    """Apply frozen age residualizers to a DataFrame."""
    X_norm = X_norm.copy()
    for col, reg in residualizers.items():
        if col in X_norm.columns:
            X_norm[col] = X_norm[col].values - reg.predict(ages.reshape(-1, 1))
    return X_norm


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def age_conditioned_auroc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ages: np.ndarray,
) -> tuple[float, dict]:
    """
    Compute age-conditioned AUROC (unweighted mean over age bins).

    Returns
    -------
    mean_auroc : float — np.nan if no valid bin
    bin_aucs   : dict mapping '50-59' -> float or np.nan
    """
    bin_aucs = {}
    valid_aucs = []
    for lo, hi in AGE_BINS:
        label = f'{lo}-{hi}'
        mask = (ages >= lo) & (ages <= hi)
        if mask.sum() < MIN_BIN_PATIENTS or len(np.unique(y_true[mask])) < 2:
            bin_aucs[label] = np.nan
            continue
        auc = roc_auc_score(y_true[mask], y_prob[mask])
        bin_aucs[label] = auc
        valid_aucs.append(auc)
    mean = float(np.mean(valid_aucs)) if valid_aucs else np.nan
    return mean, bin_aucs


# ---------------------------------------------------------------------------
# Paired pooled-LOSO bootstrap — the ship/no-ship instrument
# ---------------------------------------------------------------------------
# Deciding a pipeline change by comparing two per-fold-mean AC-AUROC point
# estimates is underpowered: per-fold SE is ~0.02-0.055 across only 3 folds, and
# the old "improves in all 3 folds" rule is a sign test with n=3 (floor p-value
# 0.125 — it can NEVER reach significance). Instead we pool every patient's
# held-out prediction (each patient is predicted exactly once, when its site is
# the validation fold) and bootstrap at the PATIENT level. For comparing two
# pipelines we resample the SAME patient indices for both, so shared variance
# cancels and the CI is on the paired delta (SE ~0.008 vs 0.02-0.055 unpaired).

def bootstrap_ac_auroc(
    y: np.ndarray,
    prob: np.ndarray,
    ages: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Pooled AC-AUROC with a patient-level bootstrap CI.

    Returns (point_estimate, ci_low, ci_high). Resamples patients with
    replacement; each replicate recomputes AC-AUROC via age_conditioned_auroc so
    the metric definition matches the fold-level reporting exactly.
    """
    y = np.asarray(y); prob = np.asarray(prob); ages = np.asarray(ages)
    point, _ = age_conditioned_auroc(y, prob, ages)
    rng = np.random.default_rng(seed)
    n = len(y)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        val, _ = age_conditioned_auroc(y[idx], prob[idx], ages[idx])
        if not np.isnan(val):
            boot.append(val)
    if not boot:
        return point, np.nan, np.nan
    lo = float(np.percentile(boot, 100 * alpha / 2))
    hi = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    return point, lo, hi


def paired_bootstrap_delta(
    y: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    ages: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Paired bootstrap CI of the AC-AUROC delta (config A minus config B).

    Both configs' pooled predictions must be aligned to the SAME patients
    (identical y/ages). Each replicate uses ONE resample of patient indices for
    both configs, so the pairing cancels shared variance. Ship a change iff the
    returned CI excludes 0. Returns (delta_point, ci_low, ci_high).
    """
    y = np.asarray(y); ages = np.asarray(ages)
    prob_a = np.asarray(prob_a); prob_b = np.asarray(prob_b)
    a_pt, _ = age_conditioned_auroc(y, prob_a, ages)
    b_pt, _ = age_conditioned_auroc(y, prob_b, ages)
    point = a_pt - b_pt
    rng = np.random.default_rng(seed)
    n = len(y)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        va, _ = age_conditioned_auroc(y[idx], prob_a[idx], ages[idx])
        vb, _ = age_conditioned_auroc(y[idx], prob_b[idx], ages[idx])
        if not (np.isnan(va) or np.isnan(vb)):
            boot.append(va - vb)
    if not boot:
        return point, np.nan, np.nan
    lo = float(np.percentile(boot, 100 * alpha / 2))
    hi = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    return point, lo, hi


# ---------------------------------------------------------------------------
# Frozen-probability baseline (uses demographics.csv directly)
# ---------------------------------------------------------------------------

def evaluate_from_demographics(demo_csv: str, threshold: float, verbose: bool) -> None:
    """
    E0 baseline: compute metrics from frozen Cognitive_Impairment_Probability
    stored in demographics.csv.  This does not re-run the pipeline.
    """
    df = pd.read_csv(demo_csv)
    df = df.dropna(subset=['Cognitive_Impairment', 'Cognitive_Impairment_Probability'])

    def _to_int(v):
        s = str(v).strip().upper()
        if s in ('TRUE', '1', '1.0'): return 1
        if s in ('FALSE', '0', '0.0'): return 0
        return np.nan

    df['label_int'] = df['Cognitive_Impairment'].apply(_to_int)
    df = df[df['label_int'].isin([0, 1])].copy()
    df['Age'] = pd.to_numeric(df['Age'], errors='coerce')

    y = df['label_int'].values.astype(int)
    probs = df['Cognitive_Impairment_Probability'].astype(float).values
    ages = df['Age'].fillna(-1).values
    preds = (probs >= threshold).astype(int)

    raw_auroc = roc_auc_score(y, probs)
    ac_auroc, bin_aucs = age_conditioned_auroc(y, probs, ages)
    fmeasure = f1_score(y, preds)

    print('\n' + '=' * 60)
    print('E0 BASELINE — FROZEN PROBABILITIES (demographics.csv)')
    print('=' * 60)
    print(f'  Patients         : {len(df)}')
    print(f'  Prevalence       : {y.mean():.3f}')
    print(f'  Raw AUROC        : {raw_auroc:.4f}')
    print(f'  Age-cond. AUROC  : {ac_auroc:.4f}')
    for label, auc in bin_aucs.items():
        print(f'    Age {label}      : {auc:.4f}' if not np.isnan(auc) else f'    Age {label}      : N/A')
    print(f'  F-measure @{threshold:.2f}  : {fmeasure:.4f}')
    print('=' * 60)
    return raw_auroc, ac_auroc, fmeasure, bin_aucs


# ---------------------------------------------------------------------------
# Full LOSO re-run (uses extracted feature CSV merged with demographics)
# ---------------------------------------------------------------------------

def evaluate_loso_pipeline(
    feature_csv: str,
    demo_csv: str,
    threshold: float,
    verbose: bool,
    use_nan_fill: bool = False,
    use_residualization: bool = False,
    use_age_stratified_selection: bool = False,
    include_bai: bool = True,
    use_percentile_threshold: bool = False,
    dump_pooled: str = None,
    use_transductive: bool = False,
    augment_training: bool = False,
    degrade_holdout: bool = False,
) -> tuple[float, float, float]:
    """
    Full LOSO evaluation re-running the pipeline per fold.

    Returns (mean_raw_auroc, mean_ac_auroc, mean_fmeasure).
    """
    feat_df = pd.read_csv(feature_csv)

    # --- Merge in age from demographics CSV ---
    demo_df = pd.read_csv(demo_csv)[['BidsFolder', 'Age']].copy()
    demo_df['Age'] = pd.to_numeric(demo_df['Age'], errors='coerce')
    feat_df = feat_df.merge(demo_df, on='BidsFolder', how='left')

    # --- Normalise label column ---
    label_col = 'label' if 'label' in feat_df.columns else 'Cognitive_Impairment'
    feat_df[label_col] = feat_df[label_col].map(
        {'True': 1, 'False': 0, True: 1, False: 0, '1': 1, '0': 0, 1: 1, 0: 0}
    )
    feat_df = feat_df.dropna(subset=[label_col])
    feat_df = feat_df[(feat_df[label_col] == 0) | (feat_df[label_col] == 1)].reset_index(drop=True)

    age_col = 'Age'
    y = feat_df[label_col].astype(int)
    sites = feat_df['SiteID']
    ages_all = feat_df[age_col].fillna(-1).to_numpy(dtype=float)

    # Build numeric feature matrix
    meta = _META_COLS | {label_col, age_col}
    feature_cols = [c for c in feat_df.columns if c not in meta]
    numeric_df = (
        feat_df[feature_cols]
        .select_dtypes(include=[np.number])
        .astype(float)
        .reset_index(drop=True)
    )
    # Task 2: no fillna(0) when use_nan_fill=False, else keep zeros (legacy)
    if not use_nan_fill:
        pass  # leave NaN as NaN — HistGradientBoosting handles them
    else:
        numeric_df = numeric_df.fillna(0)

    numeric_cols = numeric_df.columns.tolist()
    y = y.reset_index(drop=True)
    sites = sites.reset_index(drop=True)

    logo = LeaveOneGroupOut()
    fold_raw_aurocs = []
    fold_ac_aurocs = []
    fold_fmeasures = []
    # Pooled held-out predictions (each patient predicted once, as its own fold's
    # validation set) for the patient-level bootstrap CI.
    pooled_prob, pooled_y, pooled_ages = [], [], []

    print('\n' + '=' * 60)
    print('LOSO EVALUATION — FULL PIPELINE RE-RUN')
    if use_residualization:
        print('  + age residualization')
    if use_transductive:
        print('  + transductive normalization (held-out site QT fit on its own features)')
    if augment_training:
        print('  + degradation augmentation of the training folds')
    if degrade_holdout:
        print('  + held-out site degraded to the measured unseen-site dropout pattern')
    if use_age_stratified_selection:
        print('  + age-stratified feature selection')
    if not include_bai:
        print('  - BAI excluded')
    print('=' * 60)
    print(f'  {"Site":<14} | {"n":>4} {"pos":>4} | {"feats":>5} | {"Raw AUROC":>9} | {"AC AUROC":>8} | {"F-meas":>6}')
    print('-' * 75)

    for train_idx, val_idx in logo.split(numeric_df, y, sites):
        held_out = sites.iloc[val_idx].unique()[0]

        X_tr_raw = numeric_df.iloc[train_idx].reset_index(drop=True)
        X_val_raw = numeric_df.iloc[val_idx].reset_index(drop=True)
        y_tr = y.iloc[train_idx].reset_index(drop=True)
        y_val = y.iloc[val_idx].reset_index(drop=True)
        sites_tr = sites.iloc[train_idx].reset_index(drop=True)
        ages_tr = ages_all[train_idx]
        ages_val = ages_all[val_idx]

        if len(np.unique(y_val)) < 2:
            if verbose:
                print(f'  {held_out:<14}: skipped — single class')
            continue

        # Degradation harness (PR-6b). augment_holdout_training expands the
        # training fold with degraded copies (what team_code.train_model ships);
        # degrade_holdout nulls blocks in the held-out site to the measured I0007
        # dropout pattern, simulating a degraded unseen test site. Comparing a
        # config with vs without augmentation, BOTH with degrade_holdout, measures
        # whether augmentation prevents the collapse. Deterministic per fold so the
        # two configs degrade the identical rows (paired-bootstrap alignment).
        # Use a STABLE hash (crc32), NOT Python's hash(), which randomizes string
        # hashing per process (PYTHONHASHSEED): the paired configs are separate CLI
        # invocations and must seed identically, or they degrade different rows and
        # confound the delta.
        fold_seed = 42 + zlib.crc32(str(held_out).encode()) % 1000
        if augment_training:
            X_tr_raw, y_tr_l, sites_tr_l, ages_tr = augment_frame(
                X_tr_raw, y_tr, sites_tr, ages_tr, seed=fold_seed
            )
            y_tr = pd.Series(y_tr_l)
            sites_tr = pd.Series(sites_tr_l)
            ages_tr = np.asarray(ages_tr, dtype=float)
        if degrade_holdout:
            X_val_raw = degrade_frame(X_val_raw, seed=fold_seed)

        # Step 1: Normalize
        X_tr_norm, global_qt = fit_normalize(X_tr_raw, sites_tr)
        if use_transductive:
            # Transductive: normalize the held-out (unseen) site with a QT fit on
            # its OWN features, instead of the training global QT.
            X_val_norm = fit_transductive_qt(X_val_raw, global_qt)
        else:
            X_val_norm = apply_global_qt(X_val_raw, global_qt)

        # Step 2 (optional): Age residualization
        if use_residualization:
            residualizers = fit_age_residualizers(X_tr_norm, ages_tr, numeric_cols)
            X_tr_norm = apply_age_residualizers(X_tr_norm, ages_tr, residualizers)
            X_val_norm = apply_age_residualizers(X_val_norm, ages_val, residualizers)

        # Step 3: ABD
        final_cols = adversarial_biomarker_discovery(
            X_tr_norm, y_tr, sites_tr, numeric_cols,
            age_stratified=use_age_stratified_selection,
            ages=ages_tr,
        )

        # Step 4: BAI
        if include_bai:
            age_reg, age_feats, bai_medians = fit_bai(X_tr_norm, ages_tr, final_cols)
            if 'BAI' not in final_cols:
                final_cols = final_cols + ['BAI']
            X_tr_final = add_bai(X_tr_norm, ages_tr, age_reg, age_feats, bai_medians)
            X_val_final = add_bai(X_val_norm, ages_val, age_reg, age_feats, bai_medians)
        else:
            X_tr_final = X_tr_norm
            X_val_final = X_val_norm

        # Step 5: Train classifier
        clf = HistGradientBoostingClassifier(random_state=42).fit(
            X_tr_final[final_cols], y_tr
        )

        # Step 6: Compute threshold
        if use_percentile_threshold:
            train_probs_all = clf.predict_proba(X_tr_final[final_cols])[:, 1]
            thr = float(np.percentile(train_probs_all, 93))
        else:
            thr = threshold

        # Evaluate
        val_probs = clf.predict_proba(X_val_final[final_cols])[:, 1]
        val_preds = (val_probs >= thr).astype(int)

        raw_auroc = roc_auc_score(y_val, val_probs)
        ac_auroc, bin_aucs = age_conditioned_auroc(
            y_val.values, val_probs, ages_val
        )
        fmeasure = f1_score(y_val, val_preds, zero_division=0)

        pooled_prob.append(np.asarray(val_probs))
        pooled_y.append(np.asarray(y_val.values))
        pooled_ages.append(np.asarray(ages_val))

        fold_raw_aurocs.append(raw_auroc)
        if not np.isnan(ac_auroc):
            fold_ac_aurocs.append(ac_auroc)
        fold_fmeasures.append(fmeasure)

        bin_str = ' '.join(
            f'{v:.3f}' if not np.isnan(v) else '  N/A'
            for v in bin_aucs.values()
        )
        print(
            f'  {held_out:<14} | {len(val_idx):>4} {int(y_val.sum()):>4} | {len(final_cols):>5}'
            f' | {raw_auroc:>9.4f} | {ac_auroc:>8.4f} | {fmeasure:>6.4f}'
            f'  [{bin_str}]'
        )

    print('-' * 75)
    mean_raw = float(np.mean(fold_raw_aurocs)) if fold_raw_aurocs else np.nan
    mean_ac = float(np.mean(fold_ac_aurocs)) if fold_ac_aurocs else np.nan
    mean_f = float(np.mean(fold_fmeasures)) if fold_fmeasures else np.nan

    print(f'  Mean Raw AUROC   : {mean_raw:.4f}')
    print(f'  Mean AC AUROC    : {mean_ac:.4f}')
    print(f'  Mean F-measure   : {mean_f:.4f}')

    # Pooled AC-AUROC with a patient-level bootstrap 95% CI — the honest instrument.
    # The per-fold means above are individually underpowered (SE ~0.02-0.055).
    if pooled_prob:
        py = np.concatenate(pooled_y)
        pp = np.concatenate(pooled_prob)
        pa = np.concatenate(pooled_ages)
        pooled_pt, ci_lo, ci_hi = bootstrap_ac_auroc(py, pp, pa)
        print(f'  Pooled AC AUROC  : {pooled_pt:.4f}  95% CI [{ci_lo:.4f}, {ci_hi:.4f}]  (n={len(py)})')
        if dump_pooled:
            np.savez(dump_pooled, y=py, prob=pp, ages=pa)
            print(f'  Pooled predictions dumped -> {dump_pooled}')
    print('=' * 60)

    return mean_raw, mean_ac, mean_f


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def get_parser():
    p = argparse.ArgumentParser(
        description=(
            'Local LOSO measurement instrument for PhysioNet 2026 CI screening. '
            'Reports raw AUROC, per-bin AUROC (50-59, 60-69, 70-79, 80-89), '
            'age-conditioned AUROC, and F-measure.'
        )
    )
    p.add_argument(
        '--data_folder', required=False, default=None,
        help=(
            'Folder containing demographics.csv with columns: '
            'BidsFolder, SiteID, Age, Cognitive_Impairment, '
            'Cognitive_Impairment_Probability'
        ),
    )
    p.add_argument(
        '--feature_file', default=None,
        help=(
            'Optional: path to a pre-extracted feature CSV (e.g. '
            'model_v21_mixer/all_patients_features.csv). When provided, the '
            'pipeline is re-run per fold. When omitted, frozen probabilities '
            'from demographics.csv are used (E0 baseline only).'
        ),
    )
    p.add_argument(
        '--threshold', type=float, default=0.5,
        help='Decision threshold for binary predictions (default: 0.5).',
    )
    p.add_argument(
        '--verbose', '-v', action='store_true',
        help='Show extra per-fold detail.',
    )
    # Experiment flags — used internally for the E0-E5 table
    p.add_argument('--use_residualization', action='store_true',
                   help='Enable age residualization (Task 3).')
    p.add_argument('--use_age_stratified', action='store_true',
                   help='Enable age-stratified feature selection (Task 4).')
    p.add_argument('--exclude_bai', action='store_true',
                   help='Run without BAI (Task 5 ablation).')
    p.add_argument('--use_percentile_threshold', action='store_true',
                   help='Use 93rd-percentile threshold on training probs (Task 6).')
    p.add_argument('--dump_pooled', type=str, default=None,
                   help='Save pooled held-out predictions (.npz) for a paired comparison.')
    p.add_argument('--transductive', action='store_true',
                   help='Normalize each held-out (unseen) site with a QT fit on its OWN '
                        'features instead of the training global QT. The LOSO simulation '
                        'of transductive normalization at inference.')
    p.add_argument('--augment', action='store_true',
                   help='Degradation-augment the training folds (what team_code ships). '
                        'Combine with --degrade-holdout to measure whether augmentation '
                        'survives a degraded unseen site.')
    p.add_argument('--degrade-holdout', dest='degrade_holdout', action='store_true',
                   help='Degrade the held-out site to the measured I0007 dropout pattern, '
                        'simulating a degraded unseen test site.')
    p.add_argument('--compare', nargs=2, metavar=('A.npz', 'B.npz'), default=None,
                   help='Compare two pooled-prediction dumps: paired bootstrap CI of '
                        'the AC-AUROC delta (A - B). Ship A over B iff the CI excludes 0.')
    return p


def _run_compare(a_path: str, b_path: str) -> None:
    """Paired pooled-LOSO bootstrap comparison of two dumped configs."""
    a = np.load(a_path); b = np.load(b_path)
    if not (np.array_equal(a['y'], b['y']) and np.allclose(a['ages'], b['ages'])):
        print('ERROR: the two dumps are not aligned to the same patients '
              '(y/ages differ). A paired comparison requires identical cohorts.',
              file=sys.stderr)
        sys.exit(1)
    a_pt, a_lo, a_hi = bootstrap_ac_auroc(a['y'], a['prob'], a['ages'])
    b_pt, b_lo, b_hi = bootstrap_ac_auroc(b['y'], b['prob'], b['ages'])
    d, d_lo, d_hi = paired_bootstrap_delta(a['y'], a['prob'], b['prob'], a['ages'])
    print('=' * 60)
    print(f'  A  AC-AUROC : {a_pt:.4f}  95% CI [{a_lo:.4f}, {a_hi:.4f}]')
    print(f'  B  AC-AUROC : {b_pt:.4f}  95% CI [{b_lo:.4f}, {b_hi:.4f}]')
    print(f'  Delta (A-B) : {d:+.4f}  95% CI [{d_lo:+.4f}, {d_hi:+.4f}]')
    ship = (d_lo > 0)
    hurt = (d_hi < 0)
    verdict = 'SHIP A (CI excludes 0, positive)' if ship else \
              'REJECT A (CI excludes 0, negative)' if hurt else \
              'INCONCLUSIVE (CI includes 0)'
    print(f'  Verdict     : {verdict}')
    print('=' * 60)


def run(args):
    import os
    if args.compare is not None:
        _run_compare(args.compare[0], args.compare[1])
        return
    if args.data_folder is None:
        print('ERROR: --data_folder is required unless --compare is used.', file=sys.stderr)
        sys.exit(1)
    demo_csv = os.path.join(args.data_folder, 'demographics.csv')
    if not os.path.exists(demo_csv):
        print(f'ERROR: demographics.csv not found at {demo_csv}', file=sys.stderr)
        sys.exit(1)

    if args.feature_file is None:
        # E0 baseline from frozen probabilities
        evaluate_from_demographics(demo_csv, args.threshold, args.verbose)
    else:
        if not os.path.exists(args.feature_file):
            print(f'ERROR: feature_file not found: {args.feature_file}', file=sys.stderr)
            sys.exit(1)
        evaluate_loso_pipeline(
            feature_csv=args.feature_file,
            demo_csv=demo_csv,
            threshold=args.threshold,
            verbose=args.verbose,
            use_nan_fill=False,             # Task 2: no fillna(0)
            use_residualization=args.use_residualization,
            use_age_stratified_selection=args.use_age_stratified,
            include_bai=not args.exclude_bai,
            use_percentile_threshold=args.use_percentile_threshold,
            dump_pooled=args.dump_pooled,
            use_transductive=args.transductive,
            augment_training=args.augment,
            degrade_holdout=args.degrade_holdout,
        )


if __name__ == '__main__':
    run(get_parser().parse_args())
