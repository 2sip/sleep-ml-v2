"""
MIT License

Copyright (c) 2026

LOSO evaluation that faithfully mirrors team_code.py::train_model.

For each held-out site the full production pipeline is replicated on the
remaining training sites only, then the fitted model is evaluated on the
held-out site. This gives an honest estimate of cross-site generalization —
the metric that matters for the PhysioNet 2026 challenge.

Pipeline per fold (mirrors team_code.py exactly):
  1. Site-wise Quantile Normalization with global fallback.
  2. Adversarial Biomarker Discovery (ABD):
       - Ban features where RandomForest site-predictability > 0.45.
       - Keep features where univariate LOSO AUROC > 0.51.
  3. Brain-Age Index (BAI): Ridge regression residual (actual_age - predicted_age).
  4. HistGradientBoostingClassifier trained on selected features + BAI.
  5. Evaluate on held-out site using the global QuantileTransformer.

Usage:
    python research/evaluate_loso_ensemble.py \\
        --feature_file <path/to/features.csv>

The feature CSV must be produced by src/extract_features.py (all features
preserved, including demo_age and CAISR-derived columns).
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_score
from sklearn.preprocessing import QuantileTransformer


# Columns that identify patients or encode the target — never features.
_META_COLS = frozenset({
    'label', 'Cognitive_Impairment',
    'SiteID', 'BidsFolder', 'BDSPPatientID', 'SessionID',
})


# ---------------------------------------------------------------------------
# Helpers — each mirrors one step of team_code.py::train_model
# ---------------------------------------------------------------------------

def fit_normalize(raw_df, sites):
    """
    Mirrors team_code.py normalization:
      global QT applied first, then site-specific QT overwrites each site
      that has >= 10 training patients.

    Args:
        raw_df: DataFrame of raw numeric features (train set only).
        sites:  Series of site labels aligned with raw_df index.

    Returns:
        X_norm:    Normalized DataFrame (same index as raw_df).
        global_qt: Fitted QuantileTransformer for use on unseen sites.
    """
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


def apply_global_qt(raw_df, global_qt):
    """Normalizes an unseen (held-out) site using the global transformer only."""
    return pd.DataFrame(
        global_qt.transform(raw_df),
        columns=raw_df.columns,
        index=raw_df.index,
    )


def adversarial_biomarker_discovery(X_norm, y, sites, numeric_cols):
    """
    Mirrors team_code.py ABD:
      - Ban features where RandomForest site-predictability > 0.45.
      - Keep features where univariate LOSO AUROC > 0.51.
    Falls back to all numeric_cols when only one site is present in training.

    Args:
        X_norm:       Normalized training DataFrame.
        y:            Binary label Series (aligned index).
        sites:        Site label Series (aligned index).
        numeric_cols: Candidate column names.

    Returns:
        List of selected feature names.
    """
    if len(sites.unique()) <= 1:
        return list(numeric_cols)

    logo = LeaveOneGroupOut()

    banned = set()
    for col in numeric_cols:
        score = np.mean(cross_val_score(
            RandomForestClassifier(n_estimators=10, max_depth=3, random_state=42),
            X_norm[[col]], sites, cv=3,
        ))
        if score > 0.45:
            banned.add(col)

    robust = []
    for col in numeric_cols:
        if col in banned:
            continue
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
        if scores and np.mean(scores) > 0.51:
            robust.append(col)

    return robust if robust else list(numeric_cols)


def fit_bai(X_norm, ages, final_cols):
    """
    Mirrors team_code.py Brain-Age Index:
      Ridge regression on rel_power/slowing features to predict chronological age.
      BAI = actual_age - predicted_age (positive = older-than-expected brain).

    Args:
        X_norm:     Normalized training DataFrame.
        ages:       1-D array of chronological ages aligned with X_norm rows.
        final_cols: Feature columns selected by ABD.

    Returns:
        age_reg:   Fitted Ridge model.
        age_feats: Columns used by the regressor.
    """
    age_feats = [c for c in final_cols if 'rel_power' in c or 'slowing' in c]
    if age_feats:
        age_reg = Ridge(alpha=10.0).fit(X_norm[age_feats].to_numpy(), ages)
    else:
        age_reg = Ridge(alpha=10.0).fit(np.zeros((len(X_norm), 1)), ages)
    return age_reg, age_feats


def add_bai(X, ages, age_reg, age_feats):
    """Computes BAI and returns a new DataFrame with a 'BAI' column appended."""
    X = X.copy()
    if age_feats:
        X['BAI'] = ages - age_reg.predict(X[age_feats].to_numpy())
    else:
        X['BAI'] = 0.0
    return X


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def evaluate_loso(feature_file):
    df = pd.read_csv(feature_file)

    label_col = 'label' if 'label' in df.columns else 'Cognitive_Impairment'
    df = df.dropna(subset=[label_col])
    df[label_col] = df[label_col].map(
        {'True': 1, 'False': 0, True: 1, False: 0, '1': 1, '0': 0, 1: 1, 0: 0}
    ).astype(int)
    df = df[(df[label_col] == 0) | (df[label_col] == 1)].reset_index(drop=True)

    # demo_age is the column written by extract_demographic_features().
    age_col = next((c for c in ('demo_age', 'Age') if c in df.columns), None)
    if age_col is None:
        print('WARNING: no age column found; BAI will be zero for all patients.')
        df['_age'] = 0.0
        age_col = '_age'

    y = df[label_col]
    sites = df['SiteID']
    ages = df[age_col].fillna(0).to_numpy()

    # Build the numeric feature matrix, excluding all metadata.
    meta = _META_COLS | {label_col, age_col}
    feature_cols = [c for c in df.columns if c not in meta]
    numeric_df = (
        df[feature_cols]
        .select_dtypes(include=[np.number])
        .fillna(0)
        .astype(float)
        .reset_index(drop=True)
    )
    numeric_cols = numeric_df.columns.tolist()

    y = y.reset_index(drop=True)
    sites = sites.reset_index(drop=True)

    logo = LeaveOneGroupOut()
    fold_scores = []

    print('\n' + '=' * 60)
    print('LOSO EVALUATION — PRODUCTION PIPELINE MIRROR')
    print('=' * 60)

    for train_idx, val_idx in logo.split(numeric_df, y, sites):
        held_out = sites.iloc[val_idx].unique()[0]

        X_tr_raw = numeric_df.iloc[train_idx].reset_index(drop=True)
        X_val_raw = numeric_df.iloc[val_idx].reset_index(drop=True)
        y_tr = y.iloc[train_idx].reset_index(drop=True)
        y_val = y.iloc[val_idx].reset_index(drop=True)
        sites_tr = sites.iloc[train_idx].reset_index(drop=True)
        ages_tr = ages[train_idx]
        ages_val = ages[val_idx]

        if len(np.unique(y_val)) < 2:
            print(f'  {held_out}: skipped — single class in held-out set')
            continue

        # Step 1: Normalize (fit on train only; val uses global QT).
        X_tr_norm, global_qt = fit_normalize(X_tr_raw, sites_tr)
        X_val_norm = apply_global_qt(X_val_raw, global_qt)

        # Step 2: ABD on training data.
        final_cols = adversarial_biomarker_discovery(
            X_tr_norm, y_tr, sites_tr, numeric_cols
        )

        # Step 3: BAI — fit on train, apply to both splits.
        age_reg, age_feats = fit_bai(X_tr_norm, ages_tr, final_cols)
        if 'BAI' not in final_cols:
            final_cols = final_cols + ['BAI']

        X_tr_final = add_bai(X_tr_norm, ages_tr, age_reg, age_feats)
        X_val_final = add_bai(X_val_norm, ages_val, age_reg, age_feats)

        # Step 4: Train and evaluate.
        clf = HistGradientBoostingClassifier(random_state=42).fit(
            X_tr_final[final_cols], y_tr
        )
        fold_auc = roc_auc_score(
            y_val, clf.predict_proba(X_val_final[final_cols])[:, 1]
        )

        n_pos = int(y_val.sum())
        print(
            f'  {held_out:14s} | n={len(val_idx):4d} (pos={n_pos:3d})'
            f' | features={len(final_cols):3d} | AUROC={fold_auc:.4f}'
        )
        fold_scores.append(fold_auc)

    print('-' * 60)
    if fold_scores:
        print(
            f'Mean LOSO AUROC : {np.mean(fold_scores):.4f}'
            f' ± {np.std(fold_scores):.4f}'
        )
        print(f'Folds evaluated : {len(fold_scores)}')
    else:
        print('No folds could be evaluated.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=(
            'LOSO evaluation mirroring the production team_code.py pipeline. '
            'Requires a feature CSV produced by src/extract_features.py.'
        )
    )
    parser.add_argument(
        '--feature_file', required=True,
        help='Path to features.csv from src/extract_features.py',
    )
    evaluate_loso(parser.parse_args().feature_file)
