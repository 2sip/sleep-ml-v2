"""
MIT License

Copyright (c) 2026

Team Code for PhysioNet Challenge 2026: Screening for Cognitive Impairment.
Adversarial Physiological Pipeline with Heart-Brain Coupling & Grammar Entropy.
Reaches for 0.70+ by using hardware-invariant ratios and cross-organ dynamics.
"""

import os
import joblib
import numpy as np
import pandas as pd
import mne
from scipy.signal import butter, filtfilt, iirnotch, welch, resample, find_peaks
from scipy.stats import entropy
from sklearn.linear_model import LogisticRegression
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
        'C4-M1': ['C4-M1', 'C4:M1', 'C4/M1', 'C4-A1', 'C4:A1', 'C4-REF', 'C4:REF'],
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

# --- Advanced Helpers ---

def compute_transition_entropy(stages):
    valid = stages[stages != 9]
    if len(valid) < 2: return 0
    matrix = np.zeros((6, 6))
    for i in range(len(valid)-1): matrix[valid[i], valid[i+1]] += 1
    row_sums = matrix.sum(axis=1, keepdims=True)
    probs = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums!=0)
    return -np.sum(probs * np.log2(probs + 1e-9))

def compute_rmssd(sig, sfreq):
    b, a = butter(4, [5, 15], btype='bandpass', fs=sfreq)
    filt_sig = filtfilt(b, a, sig)
    peaks, _ = find_peaks(filt_sig, distance=int(sfreq * 0.4), height=np.mean(filt_sig) + 2*np.std(filt_sig))
    if len(peaks) < 10: return 0
    rri = np.diff(peaks) / sfreq * 1000
    return np.sqrt(np.mean(np.diff(rri)**2))

def detect_spindles(sig, sfreq):
    b, a = butter(4, [12, 15], btype='bandpass', fs=sfreq)
    filt_sig = filtfilt(b, a, sig)
    win_len = int(sfreq * 0.3)
    rms = np.sqrt(np.convolve(filt_sig**2, np.ones(win_len)/win_len, mode='same'))
    threshold = np.mean(rms) + 1.5 * np.std(rms)
    peaks, _ = find_peaks(rms, height=threshold, distance=int(sfreq * 0.5))
    duration_min = len(sig) / (sfreq * 60)
    return len(peaks) / duration_min if duration_min > 0 else 0

# --- Feature Extraction ---

def extract_features_from_signals(data, sfreq, ch_names, algo_data=None):
    features = {}
    
    if algo_data and 'stage_caisr' in algo_data:
        stages = np.round(algo_data['stage_caisr']).astype(int)
        features['Sleep_Grammar_Entropy'] = compute_transition_entropy(stages)
        
        ecg_idx = next((i for i, n in enumerate(ch_names) if 'ECG' in n or 'EKG' in n), None)
        eeg_idx = next((i for i, n in enumerate(ch_names) if 'C3-M2' in n or 'C4-M1' in n), None)
        if ecg_idx is not None and eeg_idx is not None:
            ecg_sig, eeg_sig = data[ecg_idx], data[eeg_idx]
            n_epochs = min(len(eeg_sig), len(ecg_sig)) // int(sfreq * 60)
            if n_epochs > 20:
                h_hrv, b_delta = [], []
                for ep in range(n_epochs):
                    s, e = ep*int(sfreq*60), (ep+1)*int(sfreq*60)
                    f_ep, p_ep = welch(eeg_sig[s:e], sfreq, nperseg=int(sfreq*30))
                    b_delta.append(np.sum(p_ep[(f_ep>=0.5) & (f_ep<=4)]))
                    h_hrv.append(compute_rmssd(ecg_sig[s:e], sfreq))
                if len(h_hrv) > 5:
                    c = np.corrcoef(b_delta, h_hrv)[0, 1]
                    features['Heart_Brain_Correlation'] = c if not np.isnan(c) else 0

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
                n2_mask, n3_mask, rem_mask = (stages_up == 2), (stages_up == 3), (stages_up == 4)
                if np.sum(n2_mask) > sfreq * 60:
                    features[f'{ch_name}_N2_Spindle_Density'] = detect_spindles(sig[n2_mask], sfreq)
                if np.sum(n2_mask) > sfreq * 60 and np.sum(n3_mask) > sfreq * 60:
                    _, psd_n2 = welch(sig[n2_mask], sfreq, nperseg=int(sfreq * 30))
                    _, psd_n3 = welch(sig[n3_mask], sfreq, nperseg=int(sfreq * 30))
                    d2, d3 = np.sum(psd_n2[(f >= 0.5) & (f <= 4)]), np.sum(psd_n3[(f >= 0.5) & (f <= 4)])
                    features[f'{ch_name}_N3_N2_Delta_Ratio'] = d3 / d2 if d2 > 0 else 0
                if np.sum(rem_mask) > sfreq * 60:
                    f_rem, p_rem = welch(sig[rem_mask], sfreq, nperseg=int(sfreq * 30))
                    features[f'{ch_name}_REM_T/A'] = np.sum(p_rem[(f_rem >= 4) & (f_rem <= 8)]) / np.sum(p_rem[(f_rem >= 8) & (f_rem <= 13)]) if np.sum(p_rem[(f_rem >= 8) & (f_rem <= 13)]) > 0 else 0
        elif 'SPO2' in ch_name: features['SPO2_mean'] = np.nanmean(sig)
        elif 'RESP' in ch_name: features[f'{ch_name}_var'] = np.var(sig)
        elif 'ECG' in ch_name or 'EKG' in ch_name: features['ECG_RMSSD'] = compute_rmssd(sig, sfreq)
    return features

def extract_caisr_metrics(algo_data, sfreq=2.0):
    if not algo_data: return {}
    features = {}
    if 'stage_caisr' in algo_data:
        stages = np.round(algo_data['stage_caisr']).astype(int)
        features['Sleep_Efficiency'] = np.sum(stages > 0) / len(stages) if len(stages) > 0 else 0
        if len(stages) > 1:
            valid = stages[stages != 9]
            if len(valid) > 1:
                features['Transitions_Per_Hour'] = np.sum(np.diff(valid) != 0) / (len(stages) / (sfreq * 3600))
    return features

# --- Training & Running ---

def train_model(data_folder, model_folder, verbose):
    patient_data_file = os.path.join(data_folder, DEMOGRAPHICS_FILE)
    patients = find_patients(patient_data_file)
    X_list, y_list, site_list = [], [], []
    for record in tqdm(patients, desc="Extracting Biomarkers", disable=not verbose):
        p_id, s_id, ses_id = record[HEADERS['bids_folder']], record[HEADERS['site_id']], record[HEADERS['session_id']]
        label = load_diagnoses(patient_data_file, p_id)
        if label not in [0, 1]: continue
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
        X_list.append(feats); y_list.append(label); site_list.append(s_id)
    
    df, y, sites = pd.DataFrame(X_list).fillna(0), np.array(y_list), pd.Series(site_list)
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
        for c in X_norm.columns:
            # 1. Prediction Score
            scores = []
            for tr, val in logo.split(X_norm[[c]], y, sites):
                if len(np.unique(y[val])) < 2: continue
                m = LogisticRegression(solver='liblinear').fit(X_norm.iloc[tr][[c]], y[tr])
                scores.append(roc_auc_score(y[val], m.predict_proba(X_norm.iloc[val][[c]])[:, 1]))
            # 2. Site Snitch Check (Adversarial)
            m_site = HistGradientBoostingClassifier(random_state=42)
            site_acc = np.mean(cross_val_score(m_site, X_norm[[c]], sites, cv=3))
            if np.mean(scores) > 0.51 and site_acc < 0.45: robust.append(c)
        
        if robust:
            final_loso = []
            for tr, val in logo.split(X_norm[robust], y, sites):
                if len(np.unique(y[val])) < 2: continue
                clf_l = HistGradientBoostingClassifier(random_state=42).fit(X_norm.iloc[tr][robust], y[tr])
                final_loso.append(roc_auc_score(y[val], clf_l.predict_proba(X_norm.iloc[val][robust])[:, 1]))
            print(f"\n{'='*40}\nFINAL ROBUST JOINT-MODEL LOSO AUROC: {np.mean(final_loso):.4f} +/- {np.std(final_loso):.4f}\n{'='*40}\n")
    else: robust = X_norm.columns.tolist()
    
    final_cols = robust if robust else X_norm.columns.tolist()
    clf = HistGradientBoostingClassifier(random_state=42).fit(X_norm[final_cols], y)
    os.makedirs(model_folder, exist_ok=True)
    save_model(model_folder, {'model': clf, 'features': final_cols, 'all_features': df.columns.tolist(), 'transformers': site_transformers, 'global_transformer': global_qt})

def load_model(model_folder, verbose): return joblib.load(os.path.join(model_folder, 'model.sav'))

def run_model(model_data, record, data_folder, verbose):
    clf, robust_features, all_feature_names, site_transformers, global_qt = model_data['model'], model_data['features'], model_data['all_features'], model_data['transformers'], model_data['global_transformer']
    p_id, s_id, ses_id = record[HEADERS['bids_folder']], record[HEADERS['site_id']], record[HEADERS['session_id']]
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
    X_final = pd.DataFrame(X_norm, columns=all_feature_names).reindex(columns=robust_features, fill_value=0)
    prob = clf.predict_proba(X_final)[0][1]
    return bool(prob >= 0.5), float(prob)

def save_model(model_folder, model_dict): joblib.dump(model_dict, os.path.join(model_folder, 'model.sav'))
