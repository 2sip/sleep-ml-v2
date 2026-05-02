"""
MIT License

Copyright (c) 2026

Team Code for PhysioNet Challenge 2026: Screening for Cognitive Impairment.
Brain-Age Index (BAI) Breakthrough Pipeline.
Fuses high-performance Phase V markers (SWA Decay, Arousal Index) with the 
JAMA-anchored Brain-Age Gap residual for hardware-invariant screening.
"""

import os
import joblib
import numpy as np
import pandas as pd
import mne
from scipy.signal import butter, filtfilt, iirnotch, welch, resample, find_peaks
from scipy.stats import entropy
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import LeaveOneGroupOut, cross_val_score
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import QuantileTransformer
from tqdm import tqdm

from helper_code import *

# --- Preprocessing ---

def apply_clinical_filters(data, sfreq, ch_type):
    for freq in [50, 60]:
        if freq < sfreq / 2:
            b, a = iirnotch(freq, 30, sfreq)
            data = filtfilt(b, a, data)
    if ch_type == 'EEG': low, high = 0.1, 35
    elif ch_type == 'RESP': low, high = 0.05, 0.35
    elif ch_type == 'ECG': low, high = 0.1, 100
    else: return data
    high = min(high, sfreq / 2 - 0.5)
    if low < high:
        b, a = butter(4, [low, high], btype='bandpass', fs=sfreq)
        data = filtfilt(b, a, data)
    return data

def get_canonical_data(raw):
    canonical_map = {
        'F3-M2': ['F3-M2', 'F3:M2', 'F3/M2', 'F3-A2', 'F3:A2', 'F3-REF', 'F3:REF'],
        'F4-M1': ['F4-M1', 'F4:M1', 'F4/M1', 'F4-A1', 'F4:A1', 'F4-REF', 'F4:REF'],
        'C3-M2': ['C3-M2', 'C3:M2', 'C3/M2', 'C3-A2', 'C3:A2', 'C3-REF', 'C3:REF'],
        'C4-M1': ['C4-M1', 'C4:M1', 'C4/M1', 'C4-A1', 'C4-A1', 'C4-REF', 'C4:REF'],
        'O1-M2': ['O1-M2', 'O1:M2', 'O1/M2', 'O1-A2', 'O1:A2', 'O1-REF', 'O1:REF'],
        'O2-M1': ['O2-M1', 'O2:M1', 'O2/M1', 'O2-A1', 'O2:A1', 'O2-REF', 'O2:REF'],
        'SPO2': ['SPO2', 'SAO2', 'SPO2_AVG', 'SPO2-REF', 'SAO2_AVG'],
        'RESP_THORAX': ['THORAX', 'CHEST', 'THROAT', 'CHEST_EFFORT', 'THORAX_EFFORT'],
        'RESP_ABDOMEN': ['ABDOMINAL', 'ABDOMEN', 'ABD', 'ABDO_EFFORT', 'ABD_EFFORT'],
        'RESP_AIRFLOW': ['AIRFLOW', 'C-FLOW', 'CFLOW', 'FLOW_DR', 'NASAL PRESSURE', 'NPT', 'THERM', 'THERMISTOR', 'PTAF', 'FLOW']
    }
    comp_aliases = {
        'F3': ['F3', 'EEG F3', 'F3-REF'], 'F4': ['F4', 'EEG F4', 'F4-REF'],
        'C3': ['C3', 'EEG C3', 'C3-REF'], 'C4': ['C4', 'EEG C4', 'C4-REF'],
        'O1': ['O1', 'EEG O1', 'O1-REF'], 'O2': ['O2', 'EEG O2', 'O2-REF'],
        'M1': ['M1', 'A1', 'EEG M1', 'EEG A1', 'REF', 'M1-REF'],
        'M2': ['M2', 'A2', 'EEG M2', 'EEG A2', 'REF', 'M2-REF']
    }
    existing_chs = [ch.upper() for ch in raw.ch_names]
    data_list, found_names = [], []
    for target, aliases in canonical_map.items():
        match = next((a for a in aliases if a in existing_chs), None)
        if match:
            data_list.append(raw.get_data(picks=raw.ch_names[existing_chs.index(match)]))
            found_names.append(target); continue
        if '-' in target:
            base_k, ref_k = target.split('-')
            base_m = next((a for a in comp_aliases.get(base_k, []) if a in existing_chs), None)
            ref_m = next((a for a in comp_aliases.get(ref_k, []) if a in existing_chs), None)
            if base_m and ref_m:
                d_base = raw.get_data(picks=raw.ch_names[existing_chs.index(base_m)])
                d_ref = raw.get_data(picks=raw.ch_names[existing_chs.index(ref_m)])
                data_list.append(d_base - d_ref); found_names.append(target)
    if not data_list: return None, []
    return np.concatenate(data_list, axis=0), found_names

# --- Helper Biomarkers ---

def detect_spindles(sig, sfreq):
    b, a = butter(4, [12, 15], btype='bandpass', fs=sfreq)
    filt_sig = filtfilt(b, a, sig)
    win_len = int(sfreq * 0.3)
    rms = np.sqrt(np.convolve(filt_sig**2, np.ones(win_len)/win_len, mode='same'))
    threshold = np.mean(rms) + 1.5 * np.std(rms)
    peaks, _ = find_peaks(rms, height=threshold, distance=int(sfreq * 0.5))
    duration_min = len(sig) / (sfreq * 60)
    return len(peaks) / duration_min if duration_min > 0 else 0

def compute_swa_decay(sig, sfreq):
    """Measures how much Delta power drops from start to end of night."""
    q = len(sig) // 4
    if q < sfreq * 60: return 0
    f_s, p_s = welch(sig[:q], sfreq, nperseg=int(sfreq*30))
    f_e, p_e = welch(sig[3*q:], sfreq, nperseg=int(sfreq*30))
    s_start = np.sum(p_s[(f_s >= 0.5) & (f_s <= 4)])
    s_end = np.sum(p_e[(f_e >= 0.5) & (f_e <= 4)])
    return s_end / s_start if s_start > 0 else 0

# --- Feature Extraction ---

def extract_features_from_signals(data, sfreq, ch_names, algo_data=None):
    features = {}
    eeg_bands = {'delta': (0.5, 4), 'theta': (4, 8), 'alpha': (8, 13), 'sigma': (12, 15), 'beta': (15, 30)}
    stages_up = None
    if algo_data and 'stage_caisr' in algo_data:
        raw_stages = np.round(algo_data['stage_caisr']).astype(int)
        mapped = np.full_like(raw_stages, -1)
        mapped[raw_stages==5], mapped[raw_stages==3], mapped[raw_stages==2], mapped[raw_stages==1], mapped[raw_stages==4] = 0, 1, 2, 3, 4
        stages_up = np.repeat(mapped, int(sfreq / 2.0))
        min_len = min(data.shape[1], len(stages_up))
        data_adj, stages_up = data[:, :min_len], stages_up[:min_len]
    else: data_adj = data

    eeg_canonical = ['F3-M2', 'F4-M1', 'C3-M2', 'C4-M1', 'O1-M2', 'O2-M1']
    for i, ch_name in enumerate(ch_names):
        sig = data_adj[i]
        if ch_name in eeg_canonical:
            f, psd = welch(sig, sfreq, nperseg=int(sfreq * 30))
            tp = np.sum(psd[(f >= 0.5) & (f <= 30)])
            if tp > 0:
                for b, (low, high) in eeg_bands.items():
                    features[f'{ch_name}_{b}_rel_power'] = np.sum(psd[(f >= low) & (f <= high)]) / tp
                features[f'{ch_name}_slowing'] = np.sum(psd[(f >= 0.5) & (f <= 8)]) / np.sum(psd[(f >= 8) & (f <= 30)])
            
            if stages_up is not None:
                n2_mask, rem_mask = (stages_up == 2), (stages_up == 4)
                if np.sum(n2_mask) > sfreq * 60:
                    features[f'{ch_name}_N2_Spindle_Density'] = detect_spindles(sig[n2_mask], sfreq)
                if np.sum(rem_mask) > sfreq * 60:
                    f_rem, p_rem = welch(sig[rem_mask], sfreq, nperseg=int(sfreq * 30))
                    features[f'{ch_name}_REM_T/A'] = np.sum(p_rem[(f_rem >= 4) & (f_rem <= 8)]) / np.sum(p_rem[(f_rem >= 8) & (f_rem <= 13)]) if np.sum(p_rem[(f_rem >= 8) & (f_rem <= 13)]) > 0 else 0
            
            if ch_name == 'O1-M2':
                features['O1-M2_SWA_decay_ratio'] = compute_swa_decay(sig, sfreq)
        elif 'SPO2' in ch_name: features['SPO2_mean'] = np.nanmean(sig)
    return features

def extract_caisr_metrics(algo_data, sfreq=2.0):
    if not algo_data: return {}
    features = {}
    if 'stage_caisr' in algo_data:
        stages = np.round(algo_data['stage_caisr']).astype(int)
        duration_hrs = len(stages) / (sfreq * 3600)
        valid = stages[stages != 9]
        if len(valid) > 1:
            features['Transitions_Per_Hour'] = np.sum(np.diff(valid) != 0) / duration_hrs
    if 'arousal_caisr' in algo_data:
        # Phase V: Arousal Index
        features['Arousal_Index'] = np.sum(np.diff((algo_data['arousal_caisr'] > 0).astype(int)) > 0) / (len(algo_data['arousal_caisr']) / (sfreq * 3600))
    for col in [c for c in algo_data.keys() if 'caisr_prob' in c]:
        # Phase V: Prob Stats
        features[f'std_{col}'] = np.std(algo_data[col])
    return features

# --- Training & Running ---

def train_model(data_folder, model_folder, verbose):
    patient_data_file = os.path.join(data_folder, DEMOGRAPHICS_FILE)
    patients = find_patients(patient_data_file)
    X_list, y_list, site_list, age_list = [], [], [], []
    for record in tqdm(patients, desc="Extracting Robust Biomarkers", disable=not verbose):
        p_id, s_id, ses_id = record[HEADERS['bids_folder']], record[HEADERS['site_id']], record[HEADERS['session_id']]
        label = load_diagnoses(patient_data_file, p_id)
        if label not in [0, 1]: continue
        demo = load_demographics(patient_data_file, p_id, ses_id)
        current_age = load_age(demo)
        feats = {}
        algo_data = None
        a_file = os.path.join(data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER, s_id, f"{p_id}_ses-{ses_id}_caisr_annotations.edf")
        if os.path.exists(a_file):
            a_sig, a_fs_dict = load_signal_data(a_file)
            feats.update(extract_caisr_metrics(a_sig, list(a_fs_dict.values())[0] if a_fs_dict else 2.0))
            algo_data = a_sig
        p_file = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER, s_id, f"{p_id}_ses-{ses_id}.edf")
        if os.path.exists(p_file):
            raw_sigs, fs_dict = load_signal_data(p_file)
            std_sigs, std_names = [], []
            for ch, sig in raw_sigs.items():
                if fs_dict[ch] != 100: sig = resample(sig, int(len(sig) * 100 / fs_dict[ch]))
                std_sigs.append(sig); std_names.append(ch.upper())
            if std_sigs:
                min_l = min(len(s) for s in std_sigs)
                raw = mne.io.RawArray(np.array([s[:min_l] for s in std_sigs]), mne.create_info(std_names, 100, 'eeg'), verbose=False)
                c_data, c_names = get_canonical_data(raw)
                if c_data is not None:
                    for j in range(len(c_names)): c_data[j] = apply_clinical_filters(c_data[j], 100, 'EEG' if 'M' in c_names[j] else 'RESP')
                    feats.update(extract_features_from_signals(c_data, 100, c_names, algo_data=algo_data))
        X_list.append(feats); y_list.append(label); site_list.append(s_id); age_list.append(current_age)
    
    df, y, sites, ages = pd.DataFrame(X_list).fillna(0), np.array(y_list), pd.Series(site_list), np.array(age_list)
    X_norm = df.copy().astype(float)
    site_transformers = {}
    for s in sites.unique():
        mask = (sites == s)
        if mask.sum() >= 10:
            qt = QuantileTransformer(output_distribution='normal', n_quantiles=min(mask.sum(), 100), random_state=42)
            X_norm.loc[mask] = qt.fit_transform(df.loc[mask]); site_transformers[s] = qt
    global_qt = QuantileTransformer(output_distribution='normal', n_quantiles=min(len(df), 100), random_state=42).fit(df)
    
    logo, robust = LeaveOneGroupOut(), []
    if len(sites.unique()) > 1:
        for tr, val in logo.split(X_norm, y, sites):
            site_out = sites.iloc[val].unique()[0]
            if len(np.unique(y[val])) < 2: continue
            X_tr, age_tr = X_norm.iloc[tr], ages[tr]
            X_val, age_val = X_norm.iloc[val], ages[val]
            
            # Brain-Age Model (JAMA Sun et al.)
            # Predict age from spectral ratios
            age_feats = [c for c in X_tr.columns if 'rel_power' in c or 'slowing' in c]
            age_reg = Ridge(alpha=10.0).fit(X_tr[age_feats], age_tr)
            
            # Calculate Centered BAI Breakthrough Feature
            bai_tr = age_tr - age_reg.predict(X_tr[age_feats])
            bai_val = age_val - age_reg.predict(X_val[age_feats])
            
            # Add to fold features
            X_tr_f, X_val_f = X_tr.copy(), X_val.copy()
            X_tr_f['BAI'], X_val_f['BAI'] = bai_tr, bai_val
            
            # For discovery, we check if BAI + Phase V features work
            for c in X_tr_f.columns:
                if c not in robust:
                    scores = []
                    for t2, v2 in logo.split(X_tr_f[[c]], y[tr], sites.iloc[tr]):
                         m = LogisticRegression(solver='liblinear').fit(X_tr_f.iloc[t2][[c]], y[tr][t2])
                         scores.append(roc_auc_score(y[tr][v2], m.predict_proba(X_tr_f.iloc[v2][[c]])[:, 1]))
                    if np.mean(scores) > 0.51: robust.append(c)

    final_cols = robust if robust else X_norm.columns.tolist()
    # Ensure BAI is kept
    if 'BAI' not in final_cols: final_cols.append('BAI')
    
    # Train Global Brain Age model to use in inference
    final_age_feats = [c for c in df.columns if 'rel_power' in c or 'slowing' in c]
    global_age_reg = Ridge(alpha=10.0).fit(X_norm[final_age_feats], ages)
    X_norm['BAI'] = ages - global_age_reg.predict(X_norm[final_age_feats])
    
    clf = HistGradientBoostingClassifier(random_state=42).fit(X_norm[final_cols], y)
    os.makedirs(model_folder, exist_ok=True)
    save_model(model_folder, {'model': clf, 'age_reg': global_age_reg, 'age_feats': final_age_feats, 'features': final_cols, 'all_features': df.columns.tolist(), 'transformers': site_transformers, 'global_transformer': global_qt})

def load_model(model_folder, verbose): return joblib.load(os.path.join(model_folder, 'model.sav'))

def run_model(model_data, record, data_folder, verbose):
    clf, age_reg, age_feats, robust_features, all_feature_names, site_transformers, global_qt = model_data['model'], model_data['age_reg'], model_data['age_feats'], model_data['features'], model_data['all_features'], model_data['transformers'], model_data['global_transformer']
    p_id, s_id, ses_id = record[HEADERS['bids_folder']], record[HEADERS['site_id']], record[HEADERS['session_id']]
    demo = load_demographics(os.path.join(data_folder, DEMOGRAPHICS_FILE), p_id, ses_id)
    actual_age = load_age(demo)
    feats = {}
    a_file = os.path.join(data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER, s_id, f"{p_id}_ses-{ses_id}_caisr_annotations.edf")
    a_dict = None
    if os.path.exists(a_file):
        a_dict, _ = load_signal_data(a_file); feats.update(extract_caisr_metrics(a_dict))
    p_file = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER, s_id, f"{p_id}_ses-{ses_id}.edf")
    if os.path.exists(p_file):
        raw_sigs, fs_dict = load_signal_data(p_file)
        std_sigs, std_names = [], []
        for ch, sig in raw_sigs.items():
            if fs_dict[ch] != 100: sig = resample(sig, int(len(sig) * 100 / fs_dict[ch]))
            std_sigs.append(sig); std_names.append(ch.upper())
        if std_sigs:
            min_l = min(len(s) for s in std_sigs)
            raw = mne.io.RawArray(np.array([s[:min_l] for s in std_sigs]), mne.create_info(std_names, 100, 'eeg'), verbose=False)
            c_data, c_names = get_canonical_data(raw)
            if c_data is not None:
                for j in range(len(c_names)): c_data[j] = apply_clinical_filters(c_data[j], 100, 'EEG' if 'M' in c_names[j] else 'RESP')
                feats.update(extract_features_from_signals(c_data, 100, c_names, algo_data=a_dict))
    
    full_df = pd.DataFrame([feats]).reindex(columns=all_feature_names, fill_value=0)
    if s_id in site_transformers: X_norm = site_transformers[s_id].transform(full_df)
    else: X_norm = global_qt.transform(full_df)
    X_norm_df = pd.DataFrame(X_norm, columns=all_feature_names)
    
    # Calculate inference BAI
    X_norm_df['BAI'] = actual_age - age_reg.predict(X_norm_df[age_feats])
    
    X_final = X_norm_df.reindex(columns=robust_features, fill_value=0)
    prob = clf.predict_proba(X_final)[0][1]
    return bool(prob >= 0.5), float(prob)

def save_model(model_folder, model_dict): joblib.dump(model_dict, os.path.join(model_folder, 'model.sav'))
