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

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_score
from sklearn.preprocessing import QuantileTransformer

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

def fit_normalize(raw_df: pd.DataFrame, sites: pd.Series):
    """Global QT first, then site-specific QT overwrites sites with >= 10 patients."""
    global_qt = QuantileTransformer(
        output_distribution='normal',
        n_quantiles=min(len(raw_df), 100),
        random_state=42,
    )
    X_norm = pd.DataFrame(
        global_qt.fit_transform(raw_df),
        columns=raw_df.columns,
        index=raw_df.index,
    )
    for s in sites.unique():
        mask = sites == s
        if mask.sum() >= 10:
            qt = QuantileTransformer(
                output_distribution='normal',
                n_quantiles=min(mask.sum(), 100),
                random_state=42,
            )
            X_norm.loc[mask] = qt.fit_transform(raw_df.loc[mask])
    return X_norm, global_qt


def apply_global_qt(raw_df: pd.DataFrame, global_qt: QuantileTransformer) -> pd.DataFrame:
    """Normalize a held-out site using the training global transformer."""
    return pd.DataFrame(
        global_qt.transform(raw_df),
        columns=raw_df.columns,
        index=raw_df.index,
    )


def adversarial_biomarker_discovery(
    X_norm: pd.DataFrame,
    y: pd.Series,
    sites: pd.Series,
    numeric_cols: list,
    ban_threshold: float = 0.45,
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
    ban_threshold : Site-predictability ban threshold.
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

    # --- Ban features that predict site identity ---
    max_class_freq = sites.value_counts(normalize=True).max()
    effective_ban = max_class_freq + 0.05  # chance-relative ban threshold
    ban_threshold_actual = max(ban_threshold, effective_ban)

    banned = set()
    for col in numeric_cols:
        score = np.mean(cross_val_score(
            RandomForestClassifier(n_estimators=10, max_depth=3, random_state=42),
            X_norm[[col]], sites, cv=3,
        ))
        if score > ban_threshold_actual:
            banned.add(col)

    # --- LOSO feature selection ---
    candidate_cols = [c for c in numeric_cols if c not in banned]
    col_scores: dict[str, float] = {}

    for col in candidate_cols:
        if age_stratified and ages is not None:
            # Compute age-stratified AUROC across LOSO folds
            bin_aucs: list[list[float]] = [[] for _ in AGE_BINS]
            for tr, val in logo.split(X_norm, y, sites):
                if len(np.unique(y.iloc[val])) < 2:
                    continue
                m = LogisticRegression(solver='liblinear').fit(
                    X_norm.iloc[tr][[col]], y.iloc[tr]
                )
                probs_val = m.predict_proba(X_norm.iloc[val][[col]])[:, 1]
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
            for tr, val in logo.split(X_norm, y, sites):
                if len(np.unique(y.iloc[val])) < 2:
                    continue
                m = LogisticRegression(solver='liblinear').fit(
                    X_norm.iloc[tr][[col]], y.iloc[tr]
                )
                scores.append(roc_auc_score(
                    y.iloc[val],
                    m.predict_proba(X_norm.iloc[val][[col]])[:, 1],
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
    """Fit BAI regressor on rel_power / slowing features."""
    age_feats = [c for c in final_cols if 'rel_power' in c or 'slowing' in c]
    if age_feats:
        age_reg = Ridge(alpha=10.0).fit(X_norm[age_feats].to_numpy(), ages)
    else:
        age_reg = Ridge(alpha=10.0).fit(np.zeros((len(X_norm), 1)), ages)
    return age_reg, age_feats


def add_bai(X: pd.DataFrame, ages: np.ndarray, age_reg, age_feats: list) -> pd.DataFrame:
    """Return a new DataFrame with BAI column appended."""
    X = X.copy()
    if age_feats:
        X['BAI'] = ages - age_reg.predict(X[age_feats].to_numpy())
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

    print('\n' + '=' * 60)
    print('LOSO EVALUATION — FULL PIPELINE RE-RUN')
    if use_residualization:
        print('  + age residualization')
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

        # Step 1: Normalize
        X_tr_norm, global_qt = fit_normalize(X_tr_raw, sites_tr)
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
            age_reg, age_feats = fit_bai(X_tr_norm, ages_tr, final_cols)
            if 'BAI' not in final_cols:
                final_cols = final_cols + ['BAI']
            X_tr_final = add_bai(X_tr_norm, ages_tr, age_reg, age_feats)
            X_val_final = add_bai(X_val_norm, ages_val, age_reg, age_feats)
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
        '--data_folder', required=True,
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
    return p


def run(args):
    import os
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
        )


if __name__ == '__main__':
    run(get_parser().parse_args())
