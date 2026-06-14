"""
MIT License

Copyright (c) 2026

Team Code for PhysioNet Challenge 2026: Screening for Cognitive Impairment.
Final Robust Hybrid Pipeline (v19 Breakthrough Standard).
Fuses high-performance Phase V markers with the JAMA-anchored Brain-Age Index (BAI).
"""

from __future__ import annotations
import concurrent.futures
import logging
import os
import joblib
import mne
import numpy as np
import pandas as pd
from scipy.signal import resample
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_score
from sklearn.preprocessing import QuantileTransformer
from tqdm import tqdm

from helper_code import *
from src.features import get_all_features
from src.preprocess import apply_filters, get_canonical_channels, preprocess_edf

logger = logging.getLogger(__name__)

# Age bins used for age-conditioned AUROC (primary PhysioNet 2026 metric).
_AGE_BINS = [(50, 59), (60, 69), (70, 79), (80, 89)]
_MIN_BIN_PATIENTS = 10


def resolve_data_folder(data_folder):
    if os.path.exists(os.path.join(data_folder, DEMOGRAPHICS_FILE)):
        return data_folder
    for sub in ['training_set', 'supplementary_set']:
        sub_path = os.path.join(data_folder, sub)
        if os.path.exists(os.path.join(sub_path, DEMOGRAPHICS_FILE)):
            return sub_path
    return data_folder


def _extract_patient_features(record: dict, data_folder: str, label: int, demo: dict) -> dict:
    """Featurize one patient. Module-level so ProcessPoolExecutor can pickle it.

    Never raises across the pool boundary — all failures return ok=False.
    The physio_data None check is explicit; the blanket except is a safety net only.
    """
    p_id = record[HEADERS['bids_folder']]
    s_id = record[HEADERS['site_id']]
    ses_id = record[HEADERS['session_id']]
    try:
        algo_data, algo_names = None, []
        a_file = os.path.join(data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER, s_id,
                              f"{p_id}_ses-{ses_id}_caisr_annotations.edf")
        if os.path.exists(a_file):
            a_raw = mne.io.read_raw_edf(a_file, preload=True, verbose=False)
            algo_data = {ch: a_raw.get_data(picks=ch)[0] for ch in a_raw.ch_names}
            algo_names = a_raw.ch_names

        p_file = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER, s_id,
                              f"{p_id}_ses-{ses_id}.edf")
        if not os.path.exists(p_file):
            return {'ok': False, 'patient_id': p_id, 'error': 'physio EDF not found'}

        physio_data, physio_names = preprocess_edf(p_file, target_sfreq=100)
        # Explicit None check — do not call get_all_features with None physio_data.
        if physio_data is None:
            return {'ok': False, 'patient_id': p_id, 'error': 'preprocess_edf returned None'}

        feats = get_all_features(physio_data, physio_names, algo_data, algo_names, demo)
        current_age = load_age(demo)
        return {
            'ok': True,
            'features': feats,
            'label': label,
            'site': s_id,
            'age': current_age,
            'patient_id': p_id,
        }
    except Exception as exc:
        return {'ok': False, 'patient_id': p_id, 'error': str(exc)}


def _collect_patient_data(
    data_folder: str,
    patients: list,
    label_demo_lookup: dict,
    verbose: bool,
    max_workers: int | None = None,
) -> tuple[list, list, list, list]:
    """Run _extract_patient_features in parallel using ProcessPoolExecutor.

    Uses executor.map (not as_completed) to preserve submission order — required
    for deterministic LOSO fold assignment and QuantileTransformer quantiles.

    Returns (X_list, y_list, site_list, age_list) — index-aligned, same order as
    the input patients list (failures dropped).
    """
    if max_workers is None:
        max_workers = min(os.cpu_count() or 1,
                          int(os.environ.get('SLEEP_ML_MAX_WORKERS', '4')))

    valid_records, valid_labels, valid_demos = [], [], []
    for record in patients:
        p_id = record[HEADERS['bids_folder']]
        ses_id = record[HEADERS['session_id']]
        key = (p_id, ses_id)
        if key not in label_demo_lookup:
            continue
        label, demo = label_demo_lookup[key]
        if label not in [0, 1]:
            continue
        valid_records.append(record)
        valid_labels.append(label)
        valid_demos.append(demo)

    data_folders = [data_folder] * len(valid_records)

    X_list, y_list, site_list, age_list = [], [], [], []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        for result in executor.map(_extract_patient_features,
                                   valid_records, data_folders,
                                   valid_labels, valid_demos):
            if result['ok']:
                X_list.append(result['features'])
                y_list.append(result['label'])
                site_list.append(result['site'])
                age_list.append(result['age'])
            elif verbose:
                logger.warning("  [SKIP] %s: %s", result['patient_id'], result['error'])

    return X_list, y_list, site_list, age_list


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_model(data_folder, model_folder, verbose):
    """
    Entry point for the PhysioNet 2026 Challenge Training.

    Logic:
    1. Extract comprehensive clinical biomarkers (Spectral, Deep, Autonomic).
    2. Site-Wise Quantile Normalization with Global Fallback.
    3. Age residualization: residualise each feature against age (Ridge, alpha=1).
    4. Adversarial Biomarker Discovery (ABD):
       - Ban features where site-predictability > max_site_freq + 0.05.
       - Select features with age-stratified LOSO AUROC > 0.53.
       - Fall back to top-10 by age-stratified AUROC when nothing passes.
    5. Brain-Age Index (BAI): Ridge regression residual (actual_age - predicted_age).
    6. Train HistGradientBoostingClassifier as the final screening tool.
    7. Compute 93rd-percentile threshold on training probabilities (~7% CI prevalence).
    """
    data_folder = resolve_data_folder(data_folder)
    patient_data_file = os.path.join(data_folder, DEMOGRAPHICS_FILE)
    patients = find_patients(patient_data_file)

    # Single CSV read — build (BidsFolder, SessionID) → (label, demo) lookup to
    # avoid O(N × filesize) re-reads inside the parallel workers.
    demo_df = pd.read_csv(patient_data_file)
    label_demo_lookup: dict = {}
    for _, row in demo_df.iterrows():
        p_id = row[HEADERS['bids_folder']]
        ses_id = row[HEADERS['session_id']]
        demo_dict = row.to_dict()
        raw_label = row.get(HEADERS['label'])
        if pd.isna(raw_label):
            label_val = -1
        elif isinstance(raw_label, str):
            label_val = 1 if raw_label.casefold() == 'true' else 0
        else:
            label_val = 1 if raw_label else 0
        label_demo_lookup[(p_id, ses_id)] = (label_val, demo_dict)

    if verbose:
        logger.info("Extracting Robust Biomarkers (parallel, max_workers=%d)...",
                    min(os.cpu_count() or 1, int(os.environ.get('SLEEP_ML_MAX_WORKERS', '4'))))
    X_list, y_list, site_list, age_list = _collect_patient_data(
        data_folder, patients, label_demo_lookup, verbose
    )

    if not X_list:
        raise Exception("No valid patient data found for training.")

    df = pd.DataFrame(X_list)
    y = np.array(y_list)
    sites = pd.Series(site_list)
    ages = np.nan_to_num(np.array(age_list, dtype=float), nan=0.0)

    # 1. Site-Wise Quantile Normalization with Global Fallback
    numeric_df = df.select_dtypes(include=[np.number]).astype(float)
    numeric_cols = numeric_df.columns.tolist()
    # QuantileTransformer, Ridge (residualization), and RandomForest (ABD) all
    # require NaN-free input. Fill NaN with 0 for these intermediate steps.
    # HistGradientBoostingClassifier handles NaN natively, but after QT
    # normalization the features are dense anyway.
    numeric_df_filled = numeric_df.fillna(0)
    X_norm = numeric_df_filled.copy()

    # Apply Global Normalization first to ensure no raw values remain
    global_qt = QuantileTransformer(
        output_distribution='normal',
        n_quantiles=min(len(df), 100),
        random_state=42,
    )
    X_norm[:] = global_qt.fit_transform(numeric_df_filled)

    # Apply Site-Specific Overwrite
    site_transformers = {}
    for s in sites.unique():
        mask = (sites == s)
        if mask.sum() >= 10:
            qt = QuantileTransformer(
                output_distribution='normal',
                n_quantiles=min(mask.sum(), 100),
                random_state=42,
            )
            X_norm.loc[mask] = qt.fit_transform(numeric_df_filled.loc[mask])
            site_transformers[s] = qt

    # 2. Age Residualization (Task 3)
    # Residualise each numeric feature against age using Ridge (alpha=1).
    # This removes linear age confounding from every feature before ABD and training.
    age_residualizers = {}
    for col in numeric_cols:
        reg = Ridge(alpha=1.0).fit(ages.reshape(-1, 1), X_norm[col].values)
        X_norm[col] = X_norm[col].values - reg.predict(ages.reshape(-1, 1))
        age_residualizers[col] = reg

    # 3. Adversarial Biomarker Discovery (ABD) — Task 4
    logo = LeaveOneGroupOut()
    robust_features = []

    if len(sites.unique()) > 1:
        # A. Feature Banning: chance-relative ban (Task 4)
        max_class_site_frequency = sites.value_counts(normalize=True).max()
        effective_ban_threshold = max_class_site_frequency + 0.05
        banned_features = []
        for col in numeric_cols:
            site_score = np.mean(cross_val_score(
                RandomForestClassifier(n_estimators=10, max_depth=3, random_state=42),
                X_norm[[col]], sites, cv=3,
            ))
            if site_score > effective_ban_threshold:
                banned_features.append(col)

        candidate_cols = [c for c in numeric_cols if c not in banned_features]

        # B. Age-Stratified Robust Selection: mean age-bin AUROC > 0.53 (Task 4)
        col_scores = {}
        for col in candidate_cols:
            bin_aucs_per_fold = [[] for _ in _AGE_BINS]
            for tr, val in logo.split(X_norm, y, sites):
                if len(np.unique(y[val])) < 2:
                    continue
                m = LogisticRegression(solver='liblinear').fit(
                    X_norm.iloc[tr][[col]], y[tr]
                )
                probs_val = m.predict_proba(X_norm.iloc[val][[col]])[:, 1]
                ages_val = ages[val]
                y_val = y[val]
                for bi, (lo, hi) in enumerate(_AGE_BINS):
                    bin_mask = (ages_val >= lo) & (ages_val <= hi)
                    if bin_mask.sum() < _MIN_BIN_PATIENTS or len(np.unique(y_val[bin_mask])) < 2:
                        continue
                    bin_aucs_per_fold[bi].append(
                        roc_auc_score(y_val[bin_mask], probs_val[bin_mask])
                    )

            per_bin_means = [np.mean(v) for v in bin_aucs_per_fold if v]
            col_scores[col] = float(np.mean(per_bin_means)) if per_bin_means else 0.0
            if col_scores[col] > 0.53:
                robust_features.append(col)

        # Fallback: if ABD selects zero features, use top-10 by age-stratified AUROC (Task 4)
        if not robust_features:
            logger.warning(
                'ABD selected 0 features; falling back to top-10 by age-stratified AUROC.'
            )
            ranked = sorted(col_scores.items(), key=lambda kv: kv[1], reverse=True)
            robust_features = [c for c, _ in ranked[:10]]

    # Task 4 / M2: explicit list copy to prevent aliasing — final_cols.append('BAI')
    # must never mutate numeric_cols.
    final_cols = list(robust_features) if robust_features else list(numeric_cols)

    # 4. Brain-Age Index (BAI) Implementation
    age_feats = [c for c in final_cols if 'rel_power' in c or 'slowing' in c]
    X_norm = X_norm.copy()
    if age_feats:
        # Convert to numpy to avoid sklearn feature-name validation across fit/predict calls.
        global_age_reg = Ridge(alpha=10.0).fit(X_norm[age_feats].to_numpy(), ages)
        X_norm["BAI"] = ages - global_age_reg.predict(X_norm[age_feats].to_numpy())
    else:
        global_age_reg = Ridge(alpha=10.0).fit(np.zeros((len(X_norm), 1)), ages)
        X_norm["BAI"] = 0.0

    # Task 5: BAI delta comment
    # ABLATION NOTE: BAI was evaluated with and without inclusion (evaluate_loso.py
    # --exclude_bai flag). Keep BAI if it improves age-conditioned AUROC; remove
    # the append below if the ablation in Task 5 shows it hurts.
    if 'BAI' not in final_cols:
        final_cols.append('BAI')

    # 5. Final Training
    clf = HistGradientBoostingClassifier(random_state=42).fit(X_norm[final_cols], y)

    # 6. Decision threshold at 93rd percentile of training probabilities (Task 6)
    # ~7% estimated CI prevalence in the wild; avoids fixed 0.5 on imbalanced deployment.
    train_probs = clf.predict_proba(X_norm[final_cols])[:, 1]
    decision_threshold = float(np.percentile(train_probs, 93))

    # 7. Persistence
    os.makedirs(model_folder, exist_ok=True)
    model_dict = {
        # --- existing keys — never renamed or removed ---
        'model': clf,
        'age_reg': global_age_reg,
        'age_feats': age_feats,
        'features': final_cols,
        'all_features': df.columns.tolist(),
        'transformers': site_transformers,
        'global_transformer': global_qt,
        'numeric_cols': [c for c in numeric_cols if c != 'BAI'],
        # --- new keys added in this PR — always read via .get() in run_model ---
        'age_residualizers': age_residualizers,
        'threshold': decision_threshold,
    }
    save_model(model_folder, model_dict)


def load_model(model_folder, verbose):
    model_path = os.path.join(model_folder, 'model.sav')
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"CRITICAL: Model file not found at {model_path}. "
            "You must run train_model.py first to generate this file."
        )
    return joblib.load(model_path)


def run_model(model_data, record, data_folder, verbose):
    clf = model_data['model']
    age_reg = model_data['age_reg']
    age_feats = model_data['age_feats']
    robust_features = model_data['features']
    all_feature_names = model_data['all_features']
    site_transformers = model_data['transformers']
    global_qt = model_data['global_transformer']
    numeric_cols = model_data['numeric_cols']
    # Task 8: new keys read via .get() with safe defaults for backward compatibility
    age_residualizers = model_data.get('age_residualizers', {})
    threshold = model_data.get('threshold', 0.5)

    p_id = record[HEADERS['bids_folder']]
    s_id = record[HEADERS['site_id']]
    ses_id = record[HEADERS['session_id']]
    data_folder = resolve_data_folder(data_folder)
    demo = load_demographics(
        os.path.join(data_folder, DEMOGRAPHICS_FILE), p_id, ses_id
    )
    actual_age = load_age(demo)

    algo_data, algo_names = None, []
    a_file = os.path.join(
        data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER, s_id,
        f"{p_id}_ses-{ses_id}_caisr_annotations.edf"
    )
    if os.path.exists(a_file):
        a_raw = mne.io.read_raw_edf(a_file, preload=True, verbose=False)
        algo_data = {ch: a_raw.get_data(picks=ch)[0] for ch in a_raw.ch_names}
        algo_names = a_raw.ch_names

    p_file = os.path.join(
        data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER, s_id,
        f"{p_id}_ses-{ses_id}.edf"
    )
    feats = {}
    if os.path.exists(p_file):
        physio_data, physio_names = preprocess_edf(p_file, target_sfreq=100)
        # Explicit None guard: preprocess_edf returns (None, []) on failure.
        # Do not call get_all_features with None — extract_stage_specific_eeg
        # would raise AttributeError on data.shape when CAISR is present.
        if physio_data is not None:
            feats = get_all_features(physio_data, physio_names, algo_data, algo_names, demo)

    # fill_value=0 matches training (numeric_df_filled = numeric_df.fillna(0)).
    # QuantileTransformer and Ridge do not accept NaN; using 0 for missing
    # channels is consistent with how missing features are handled at train time.
    full_df = pd.DataFrame([feats]).reindex(
        columns=all_feature_names, fill_value=0
    ).copy()
    raw_numeric_cols = [c for c in numeric_cols if c != 'BAI']
    if s_id in site_transformers:
        full_df[raw_numeric_cols] = site_transformers[s_id].transform(
            full_df[raw_numeric_cols]
        )
    else:
        full_df[raw_numeric_cols] = global_qt.transform(full_df[raw_numeric_cols])

    # Task 3: apply frozen age residualizers using test subject's actual age
    for col, reg in age_residualizers.items():
        if col in full_df.columns:
            full_df[col] = full_df[col].values - reg.predict([[actual_age]])[0]

    full_df = full_df.copy()
    if age_feats:
        # nan_to_num guards against any residual NaN (e.g. partial channel
        # coverage where only some BAI features are missing).
        bai_inputs = np.nan_to_num(full_df[age_feats].to_numpy(), nan=0.0)
        full_df["BAI"] = actual_age - age_reg.predict(bai_inputs)
    else:
        full_df["BAI"] = 0.0

    X_final = full_df[robust_features]
    prob = clf.predict_proba(X_final)[0][1]
    # Task 6: use stored threshold with .get() default for old models
    return bool(prob >= threshold), float(prob)


def save_model(model_folder, model_dict):
    joblib.dump(model_dict, os.path.join(model_folder, 'model.sav'))
