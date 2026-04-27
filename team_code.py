"""
MIT License

Copyright (c) 2026

Team Code for PhysioNet Challenge 2026: Screening for Cognitive Impairment.
This script implements a generalizable pipeline that handles site-specific 
biases through canonical mapping, quantile normalization, and automated 
biomarker discovery.
"""

import os
import joblib
import numpy as np
import pandas as pd
import mne
from scipy.signal import butter, filtfilt, iirnotch, welch, resample
from scipy.stats import entropy
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, cross_val_score
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.pipeline import Pipeline
from tqdm import tqdm

from helper_code import *

# --- Path & Configuration ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# --- Preprocessing & Canonical Mapping ---

def apply_clinical_filters(data, sfreq, ch_type):
    """Applies Notch (50/60Hz) and Bandpass filters."""
    for freq in [50, 60]:
        if freq < sfreq / 2:
            b, a = iirnotch(freq, 30, sfreq)
            data = filtfilt(b, a, data)
    
    if ch_type == 'EEG': low, high = 0.1, 35
    elif ch_type == 'RESP': low, high = 0.05, 0.35
    elif ch_type == 'ECG': low, high = 0.1, 100
    elif ch_type == 'EMG': low, high = 5, 450
    else: return data

    high = min(high, sfreq / 2 - 0.5)
    if low < high:
        b, a = butter(4, [low, high], btype='bandpass', fs=sfreq)
        data = filtfilt(b, a, data)
    return data

def get_canonical_data(raw):
    """Standardizes diverse site montages into a canonical 6-channel set."""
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
            found_names.append(target)
            continue
        if '-' in target:
            base_key, ref_key = target.split('-')
            base_match = next((a for a in comp_aliases.get(base_key, []) if a in existing_chs), None)
            ref_match = next((a for a in comp_aliases.get(ref_key, []) if a in existing_chs), None)
            if base_match and ref_match:
                d_base = raw.get_data(picks=raw.ch_names[existing_chs.index(base_match)])
                d_ref = raw.get_data(picks=raw.ch_names[existing_chs.index(ref_match)])
                data_list.append(d_base - d_ref)
                found_names.append(target)
                
    if not data_list: return None, []
    return np.concatenate(data_list, axis=0), found_names

# --- Feature Extraction ---

def extract_features_from_signals(data, sfreq, ch_names):
    """Orchestrates extraction of all robust biomarkers."""
    features = {}
    eeg_bands = {'delta': (0.5, 4), 'theta': (4, 8), 'alpha': (8, 13), 'sigma': (12, 15), 'beta': (15, 30)}
    
    for i, ch_name in enumerate(ch_names):
        sig = data[i]
        if 'M' in ch_name: # EEG Canonical
            f, psd = welch(sig, sfreq, nperseg=int(sfreq * 30))
            tp = np.sum(psd[(f >= 0.5) & (f <= 30)])
            if tp > 0:
                for band, (low, high) in eeg_bands.items():
                    features[f'{ch_name}_{band}_rel_power'] = np.sum(psd[(f >= low) & (f <= high)]) / tp
                features[f'{ch_name}_slowing_ratio'] = np.sum(psd[(f >= 0.5) & (f <= 8)]) / np.sum(psd[(f >= 8) & (f <= 30)])
                features[f'{ch_name}_spectral_entropy'] = entropy(psd[(f >= 0.5) & (f <= 30)] / tp) / np.log(len(psd[(f >= 0.5) & (f <= 30)]))
        elif 'SPO2' in ch_name:
            features['SPO2_mean'] = np.nanmean(sig)
            features['SPO2_T90'] = np.sum(sig < 90) / (sfreq * 60)
        elif 'RESP' in ch_name:
            features[f'{ch_name}_variance'] = np.var(sig)

    if 'O1-M2' in ch_names:
        sig = data[ch_names.index('O1-M2')]
        q = len(sig) // 4
        f_s, p_s = welch(sig[:q], sfreq)
        f_e, p_e = welch(sig[3*q:], sfreq)
        s_start = np.sum(p_s[(f_s >= 0.5) & (f_s <= 4)])
        s_end = np.sum(p_e[(f_e >= 0.5) & (f_e <= 4)])
        features['SWA_decay_ratio'] = s_end / s_start if s_start > 0 else 0

    return features

def extract_caisr_metrics(algo_data, sfreq=2.0):
    """Extracts macrostructure and events from algorithmic annotations."""
    if not algo_data: return {}
    features = {}
    if 'stage_caisr' in algo_data:
        stages = algo_data['stage_caisr']
        features['Sleep_Efficiency'] = np.sum(stages > 0) / len(stages) if len(stages) > 0 else 0
        features['TST_hours'] = np.sum(stages > 0) / (sfreq * 3600)
    for col in [c for c in algo_data.keys() if 'caisr_prob' in c]:
        features[f'mean_{col}'] = np.mean(algo_data[col])
        features[f'std_{col}'] = np.std(algo_data[col])
    if 'arousal_caisr' in algo_data:
        duration_hrs = len(next(iter(algo_data.values()))) / (sfreq * 3600)
        features['Arousal_Index'] = np.sum(np.diff((algo_data['arousal_caisr'] > 0).astype(int)) > 0) / duration_hrs
    return features

# --- Challenge Required Functions ---

def train_model(data_folder, model_folder, verbose):
    """PhysioNet 2026 Training Entry Point."""
    if verbose: print('Identifying records...')
    patient_data_file = os.path.join(data_folder, DEMOGRAPHICS_FILE)
    patients = find_patients(patient_data_file)
    
    X_list, y_list, site_list = [], [], []
    target_fs = 100
    
    for record in tqdm(patients, desc="Processing Records", disable=not verbose):
        p_id, s_id, ses_id = record[HEADERS['bids_folder']], record[HEADERS['site_id']], record[HEADERS['session_id']]
        label = load_diagnoses(patient_data_file, p_id)
        if label not in [0, 1]: continue
        
        # Demographics
        demo = load_demographics(patient_data_file, p_id, ses_id)
        feats = {'Age': load_age(demo), 'BMI': load_bmi(demo)}
        
        # Signals
        p_file = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER, s_id, f"{p_id}_ses-{ses_id}.edf")
        if os.path.exists(p_file):
            raw_sig_dict, fs_dict = load_signal_data(p_file)
            std_sigs, std_names = [], []
            for ch_name, sig in raw_sig_dict.items():
                ch_fs = fs_dict[ch_name]
                if ch_fs != target_fs:
                    num_samples = int(len(sig) * target_fs / ch_fs)
                    sig = resample(sig, num_samples)
                std_sigs.append(sig)
                std_names.append(ch_name.upper())
            
            if std_sigs:
                min_len = min(len(s) for s in std_sigs)
                std_sigs = [s[:min_len] for s in std_sigs]
                m_raw = mne.io.RawArray(np.array(std_sigs), mne.create_info(std_names, target_fs, 'eeg'), verbose=False)
                c_data, c_names = get_canonical_data(m_raw)
                if c_data is not None:
                    m_std = mne.io.RawArray(c_data, mne.create_info(c_names, target_fs, 'eeg'), verbose=False)
                    d_filt = m_std.get_data()
                    for j in range(len(c_names)):
                        d_filt[j] = apply_clinical_filters(d_filt[j], target_fs, 'EEG' if 'M' in c_names[j] else 'OTHER')
                    feats.update(extract_features_from_signals(d_filt, target_fs, c_names))

        # Annotations
        a_file = os.path.join(data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER, s_id, f"{p_id}_ses-{ses_id}_caisr_annotations.edf")
        if os.path.exists(a_file):
            a_sig, a_fs_dict = load_signal_data(a_file)
            a_fs = list(a_fs_dict.values())[0] if a_fs_dict else 2.0
            feats.update(extract_caisr_metrics(a_sig, a_fs))

            
        X_list.append(feats)
        y_list.append(label)
        site_list.append(s_id)
        
    df = pd.DataFrame(X_list).fillna(0)
    y, sites = np.array(y_list).astype(int), pd.Series(site_list)
    
    # Domain Generalization: Quantile Normalization
    if verbose: print('Blinding model to hospital signatures...')
    X_norm = df.copy().astype(float)
    for s in sites.unique():
        m = (sites == s)
        if m.sum() >= 10:
            qt = QuantileTransformer(output_distribution='normal', n_quantiles=min(m.sum(), 100), random_state=42)
            X_norm.loc[m] = qt.fit_transform(df.loc[m])
            
    # Adversarial Discovery
    if verbose: print('Discovering robust biomarkers...')
    logo = LeaveOneGroupOut()
    robust = []
    if len(sites.unique()) > 1:
        for c in X_norm.columns:
            scores = []
            for tr, val in logo.split(X_norm[[c]], y, sites):
                if len(np.unique(y[val])) < 2: continue
                model = LogisticRegression(solver='liblinear').fit(X_norm.iloc[tr][[c]], y[tr])
                scores.append(roc_auc_score(y[val], model.predict_proba(X_norm.iloc[val][[c]])[:, 1]))
            if np.mean(scores) > 0.51: robust.append(c)
    else:
        if verbose: print('  ! Only one site found. Skipping LOSO discovery.')
        robust = X_norm.columns.tolist()
    
    final_cols = robust if robust else X_norm.columns.tolist()
    if verbose: print(f'Training final GBDT on {len(final_cols)} robust features...')
    
    clf = HistGradientBoostingClassifier(random_state=42).fit(X_norm[final_cols], y)
    os.makedirs(model_folder, exist_ok=True)
    joblib.dump({'model': clf, 'features': final_cols}, os.path.join(model_folder, 'model.sav'), protocol=0)

def load_model(model_folder, verbose):
    return joblib.load(os.path.join(model_folder, 'model.sav'))

def run_model(model_data, record, data_folder, verbose):
    clf, robust_features = model_data['model'], model_data['features']
    p_id, s_id, ses_id = record[HEADERS['bids_folder']], record[HEADERS['site_id']], record[HEADERS['session_id']]
    target_fs = 100
    
    demo = load_demographics(os.path.join(data_folder, DEMOGRAPHICS_FILE), p_id, ses_id)
    feats = {'Age': load_age(demo), 'BMI': load_bmi(demo)}
    
    p_file = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER, s_id, f"{p_id}_ses-{ses_id}.edf")
    if os.path.exists(p_file):
        p_sig_dict, fs_dict = load_signal_data(p_file)
        std_sigs, std_names = [], []
        for ch_name, sig in p_sig_dict.items():
            ch_fs = fs_dict[ch_name]
            if ch_fs != target_fs:
                num_samples = int(len(sig) * target_fs / ch_fs)
                sig = resample(sig, num_samples)
            std_sigs.append(sig)
            std_names.append(ch_name.upper())
        
        if std_sigs:
            min_len = min(len(s) for s in std_sigs)
            std_sigs = [s[:min_len] for s in std_sigs]
            m_raw = mne.io.RawArray(np.array(std_sigs), mne.create_info(std_names, target_fs, 'eeg'), verbose=False)
            c_data, c_names = get_canonical_data(m_raw)
            if c_data is not None:
                m_std = mne.io.RawArray(c_data, mne.create_info(c_names, target_fs, 'eeg'), verbose=False)
                d_filt = m_std.get_data()
                for j in range(len(c_names)): d_filt[j] = apply_clinical_filters(d_filt[j], target_fs, 'EEG' if 'M' in c_names[j] else 'OTHER')
                feats.update(extract_features_from_signals(d_filt, target_fs, c_names))
            
    a_file = os.path.join(data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER, s_id, f"{p_id}_ses-{session_id}_caisr_annotations.edf")
    if os.path.exists(a_file):
        a_sig, a_fs_dict = load_signal_data(a_file)
        a_fs = list(a_fs_dict.values())[0] if a_fs_dict else 2.0
        feats.update(extract_caisr_metrics(a_sig, a_fs))

        
    X = pd.DataFrame([feats]).reindex(columns=robust_features, fill_value=0)
    prob = clf.predict_proba(X)[0][1]
    return int(prob >= 0.5), float(prob)
