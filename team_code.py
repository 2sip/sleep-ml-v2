"""
MIT License

Copyright (c) 2026

Team Code for PhysioNet Challenge 2026: Screening for Cognitive Impairment.
Final Robust Hybrid Pipeline (v19 Breakthrough Standard).
Fuses high-performance Phase V markers with the JAMA-anchored Brain-Age Index (BAI).
"""

import os
import joblib
import numpy as np
import pandas as pd
import mne
from scipy.signal import resample
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import LeaveOneGroupOut, cross_val_score
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import QuantileTransformer
from tqdm import tqdm

from helper_code import *
from src.preprocess import get_canonical_channels, apply_filters, preprocess_edf
from src.features import get_all_features

def resolve_data_folder(data_folder):
    if os.path.exists(os.path.join(data_folder, DEMOGRAPHICS_FILE)): return data_folder
    for sub in ['training_set', 'supplementary_set']:
        sub_path = os.path.join(data_folder, sub)
        if os.path.exists(os.path.join(sub_path, DEMOGRAPHICS_FILE)): return sub_path
    return data_folder

# --- Training ---

def train_model(data_folder, model_folder, verbose):
    """
    Entry point for the PhysioNet 2026 Challenge Training.
    
    Logic:
    1. Extract comprehensive clinical biomarkers (Spectral, Deep, Autonomic).
    2. Synchronize Site-Wise Quantile Normalization.
    3. Perform Adversarial Biomarker Discovery (ABD):
       - Ban features that predict Site ID with > 45% accuracy.
       - Select features with LOSO AUROC > 0.51.
    4. Fit Brain-Age Index (BAI) regressor for hardware-invariant screening.
    5. Train HistGradientBoostingClassifier as the final screening tool.
    """
    data_folder = resolve_data_folder(data_folder); patient_data_file = os.path.join(data_folder, DEMOGRAPHICS_FILE)
    patients = find_patients(patient_data_file)
    
    X_list, y_list, site_list, age_list = [], [], [], []
    
    for record in tqdm(patients, desc="Extracting Robust Biomarkers", disable=not verbose):
        p_id, s_id, ses_id = record[HEADERS['bids_folder']], record[HEADERS['site_id']], record[HEADERS['session_id']]
        
        # Load targets and metadata
        label = load_diagnoses(patient_data_file, p_id)
        if label not in [0, 1]: continue
        
        demo = load_demographics(patient_data_file, p_id, ses_id)
        current_age = load_age(demo)
        
        # Load CAISR
        algo_data, algo_names = None, []
        a_file = os.path.join(data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER, s_id, f"{p_id}_ses-{ses_id}_caisr_annotations.edf")
        if os.path.exists(a_file):
            a_raw = mne.io.read_raw_edf(a_file, preload=True, verbose=False)
            algo_data = {ch: a_raw.get_data(picks=ch)[0] for ch in a_raw.ch_names}
            algo_names = a_raw.ch_names
            
        # Load and Preprocess Physiological Signals
        p_file = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER, s_id, f"{p_id}_ses-{ses_id}.edf")
        if os.path.exists(p_file):
            # Using the robust 100Hz + Filtering + 8-hour window from src/preprocess.py
            physio_data, physio_names = preprocess_edf(p_file, target_sfreq=100)
            
            # Extract clinical features using the master orchestrator in src/features.py
            feats = get_all_features(physio_data, physio_names, algo_data, algo_names, demo)
            
            X_list.append(feats)
            y_list.append(label)
            site_list.append(s_id)
            age_list.append(current_age)
            
    if not X_list:
        raise Exception("No valid patient data found for training.")

    df = pd.DataFrame(X_list).fillna(0)
    y = np.array(y_list)
    sites = pd.Series(site_list)
    ages = np.array(age_list)
    
    # 1. Site-Wise Quantile Normalization
    X_norm = df.select_dtypes(include=[np.number]).astype(float).copy()
    site_transformers = {}
    for s in sites.unique():
        mask = (sites == s)
        if mask.sum() >= 10:
            qt = QuantileTransformer(output_distribution='normal', n_quantiles=min(mask.sum(), 100), random_state=42)
            # Normalize ONLY numeric columns, preserve non-numeric if any
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            X_norm.loc[mask, numeric_cols] = qt.fit_transform(df.loc[mask, numeric_cols])
            site_transformers[s] = qt
            
    global_qt = QuantileTransformer(output_distribution='normal', n_quantiles=min(len(df), 100), random_state=42).fit(df.select_dtypes(include=[np.number]))
    
    # 2. Adversarial Biomarker Discovery (ABD)
    logo = LeaveOneGroupOut()
    robust_features = []
    
    numeric_df = X_norm.select_dtypes(include=[np.number])
    
    if len(sites.unique()) > 1:
        # A. Feature Banning: Drop features that predict Site ID with > 45% accuracy
        banned_features = []
        for col in numeric_df.columns:
            # Simple Site-ID Classifier
            site_score = np.mean(cross_val_score(RandomForestClassifier(n_estimators=10, max_depth=3), 
                                                 numeric_df[[col]], sites, cv=3))
            if site_score > 0.45:
                banned_features.append(col)
        
        candidate_cols = [c for c in numeric_df.columns if c not in banned_features]
        
        # B. Robust Selection: LOSO AUROC > 0.51
        for col in candidate_cols:
            scores = []
            for tr, val in logo.split(numeric_df, y, sites):
                if len(np.unique(y[val])) < 2: continue
                m = LogisticRegression(solver='liblinear').fit(numeric_df.iloc[tr][[col]], y[tr])
                scores.append(roc_auc_score(y[val], m.predict_proba(numeric_df.iloc[val][[col]])[:, 1]))
            if scores and np.mean(scores) > 0.51:
                robust_features.append(col)

    final_cols = robust_features if robust_features else numeric_df.columns.tolist()
    
    # 3. Brain-Age Index (BAI) Implementation
    # JAMA Sun et al. - Predict age from spectral slowing features
    age_feats = [c for c in final_cols if 'rel_power' in c or 'slowing' in c]
    global_age_reg = Ridge(alpha=10.0).fit(X_norm[age_feats], ages)
    X_norm = X_norm.copy()
    X_norm["BAI"] = ages - global_age_reg.predict(X_norm[age_feats])
    
    if 'BAI' not in final_cols:
        final_cols.append('BAI')
    
    # 4. Final Training
    clf = HistGradientBoostingClassifier(random_state=42).fit(X_norm[final_cols], y)
    
    # 5. Persistence
    os.makedirs(model_folder, exist_ok=True)
    model_dict = {
        'model': clf,
        'age_reg': global_age_reg,
        'age_feats': age_feats,
        'features': final_cols,
        'all_features': df.columns.tolist(),
        'transformers': site_transformers,
        'global_transformer': global_qt,
        'numeric_cols': numeric_df.columns.tolist()
    }
    save_model(model_folder, model_dict)

def load_model(model_folder, verbose):
    model_path = os.path.join(model_folder, 'model.sav')
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"CRITICAL: Model file not found at {model_path}. You must run train_model.py first to generate this file.")
    return joblib.load(model_path)

def run_model(model_data, record, data_folder, verbose):
    """
    Entry point for the PhysioNet 2026 Challenge Inference.
    
    Logic:
    1. Extract features using the identical src/preprocess and src/features logic.
    2. Apply site-specific Quantile Normalization (Sync Pattern).
    3. Calculate Brain-Age Index (BAI) residual.
    4. Screen using the robust GBDT model.
    """
    clf = model_data['model']
    age_reg = model_data['age_reg']
    age_feats = model_data['age_feats']
    robust_features = model_data['features']
    all_feature_names = model_data['all_features']
    site_transformers = model_data['transformers']
    global_qt = model_data['global_transformer']
    numeric_cols = model_data['numeric_cols']
    
    p_id, s_id, ses_id = record[HEADERS['bids_folder']], record[HEADERS['site_id']], record[HEADERS['session_id']]
    
    # Extract Metadata
    data_folder = resolve_data_folder(data_folder); demo = load_demographics(os.path.join(data_folder, DEMOGRAPHICS_FILE), p_id, ses_id)
    actual_age = load_age(demo)
    
    # Load CAISR
    algo_data, algo_names = None, []
    a_file = os.path.join(data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER, s_id, f"{p_id}_ses-{ses_id}_caisr_annotations.edf")
    if os.path.exists(a_file):
        a_raw = mne.io.read_raw_edf(a_file, preload=True, verbose=False)
        algo_data = {ch: a_raw.get_data(picks=ch)[0] for ch in a_raw.ch_names}
        algo_names = a_raw.ch_names
        
    # Load and Preprocess Signals
    p_file = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER, s_id, f"{p_id}_ses-{ses_id}.edf")
    feats = {}
    if os.path.exists(p_file):
        physio_data, physio_names = preprocess_edf(p_file, target_sfreq=100)
        feats = get_all_features(physio_data, physio_names, algo_data, algo_names, demo)
    
    # Align to Training Distribution
    full_df = pd.DataFrame([feats]).reindex(columns=all_feature_names, fill_value=0).copy()
    
    if s_id in site_transformers:
        full_df[numeric_cols] = site_transformers[s_id].transform(full_df[numeric_cols])
    else:
        full_df[numeric_cols] = global_qt.transform(full_df[numeric_cols])
    
    # Calculate inference BAI
    full_df = full_df.copy()
    full_df["BAI"] = actual_age - age_reg.predict(full_df[age_feats])
    
    # Screen
    X_final = full_df[robust_features]
    prob = clf.predict_proba(X_final)[0][1]
    
    return bool(prob >= 0.5), float(prob)

def save_model(model_folder, model_dict):
    joblib.dump(model_dict, os.path.join(model_folder, 'model.sav'))
