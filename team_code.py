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
from scipy.signal import butter, filtfilt, iirnotch, welch, resample, find_peaks
from scipy.stats import entropy
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, cross_val_score
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from tqdm import tqdm

from helper_code import *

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

# --- Advanced Biomarker Helpers ---

def detect_spindles(sig, sfreq):
    """Detects sleep spindles (12-15 Hz) in an EEG signal."""
    b, a = butter(4, [12, 15], btype='bandpass', fs=sfreq)
    filt_sig = filtfilt(b, a, sig)
    win_len = int(sfreq * 0.3)
    rms = np.sqrt(np.convolve(filt_sig**2, np.ones(win_len)/win_len, mode='same'))
    threshold = np.mean(rms) + 1.5 * np.std(rms)
    peaks, _ = find_peaks(rms, height=threshold, distance=int(sfreq * 0.5))
    duration_min = len(sig) / (sfreq * 60)
    return len(peaks), (len(peaks) / duration_min if duration_min > 0 else 0)

def compute_lzc(sig):
    """Calculates the Lempel-Ziv Complexity (normalized) of a signal."""
    s = (sig > np.median(sig)).astype(int)
    n = len(s)
    c, l, i, k = 1, 1, 0, 1
    while k < n:
        if np.array_equal(s[i:i+l], s[k:k+l]):
            k += 1
        else:
            c += 1
            i, k, l = k, k + 1, 1
    return (c * np.log2(n)) / n if n > 0 else 0

def compute_dfa(sig):
    """Calculates the scaling exponent alpha from Detrended Fluctuation Analysis."""
    N = len(sig)
    L = np.unique(np.logspace(np.log10(10), np.log10(N // 4), 10).astype(int))
    y = np.cumsum(sig - np.mean(sig))
    fn = []
    for l in L:
        num_boxes = N // l
        rms_list = []
        for i in range(num_boxes):
            y_box = y[i*l : (i+1)*l]
            p = np.polyfit(np.arange(l), y_box, 1)
            rms_list.append(np.sqrt(np.mean((y_box - np.polyval(p, np.arange(l)))**2)))
        fn.append(np.mean(rms_list))
    return np.polyfit(np.log(L), np.log(fn), 1)[0]

def compute_spectral_slope(f, psd):
    """Calculates the slope of the log-log PSD (1/f noise)."""
    mask = (f >= 2) & (f <= 20)
    if np.sum(mask) < 2: return 0
    return np.polyfit(np.log(f[mask]), np.log(psd[mask]), 1)[0]

def compute_pac(sig, sfreq):
    """Calculates Phase-Amplitude Coupling between Delta phase and Sigma amplitude."""
    from scipy.signal import hilbert
    b_d, a_d = butter(4, [0.5, 4], btype='bandpass', fs=sfreq)
    b_s, a_s = butter(4, [12, 16], btype='bandpass', fs=sfreq)
    # Filter for delta and sigma
    sig_d = filtfilt(b_d, a_d, sig)
    sig_s = filtfilt(b_s, a_s, sig)
    phase = np.angle(hilbert(sig_d))
    amplitude = np.abs(hilbert(sig_s))
    # Mean Vector Length (PAC)
    return np.abs(np.mean(amplitude * np.exp(1j * phase)))

def extract_hrv_advanced(sig, sfreq):
    """Extracts time and frequency domain HRV features from ECG."""
    b, a = butter(4, [5, 15], btype='bandpass', fs=sfreq)
    filt_sig = filtfilt(b, a, sig)
    peaks, _ = find_peaks(filt_sig, distance=int(sfreq * 0.4), height=np.mean(filt_sig) + 2*np.std(filt_sig))
    if len(peaks) < 10: return {}
    rri = np.diff(peaks) / sfreq * 1000
    from scipy.interpolate import interp1d
    t = np.cumsum(rri) / 1000
    f_interp = interp1d(t, rri, kind='cubic', fill_value='extrapolate')
    t_new = np.arange(t[0], t[-1], 1.0/4)
    rri_resampled = f_interp(t_new)
    freqs, psd = welch(rri_resampled, fs=4, nperseg=len(rri_resampled))
    return {
        'ECG_SDNN': np.std(rri),
        'ECG_RMSSD': np.sqrt(np.mean(np.diff(rri)**2)),
        'ECG_LF_HF_Ratio': np.sum(psd[(freqs >= 0.04) & (freqs < 0.15)]) / np.sum(psd[(freqs >= 0.15) & (freqs <= 0.4)]) if np.sum(psd[(freqs >= 0.15) & (freqs <= 0.4)]) > 0 else 0
    }

# --- Feature Extraction ---

def extract_features_from_signals(data, sfreq, ch_names, algo_data=None):
    """Orchestrates extraction of all robust biomarkers."""
    features = {}
    eeg_bands = {'delta': (0.5, 4), 'theta': (4, 8), 'alpha': (8, 13), 'sigma': (12, 15), 'beta': (15, 30)}
    
    # Synchronize stage masks
    stages_up = None
    if algo_data and 'stage_caisr' in algo_data:
        raw_stages = np.round(algo_data['stage_caisr']).astype(int)
        mapped_stages = np.full_like(raw_stages, -1)
        mapped_stages[raw_stages == 5] = 0 # Wake
        mapped_stages[raw_stages == 3] = 1 # N1
        mapped_stages[raw_stages == 2] = 2 # N2
        mapped_stages[raw_stages == 1] = 3 # N3
        mapped_stages[raw_stages == 4] = 4 # REM
        stages_up = np.repeat(mapped_stages, int(sfreq / 2.0))
        min_len = min(data.shape[1], len(stages_up))
        data = data[:, :min_len]
        stages_up = stages_up[:min_len]
    
    eeg_canonical_names = ['F3-M2', 'F4-M1', 'C3-M2', 'C4-M1', 'O1-M2', 'O2-M1']

    for i, ch_name in enumerate(ch_names):
        sig = data[i]
        if ch_name in eeg_canonical_names: # EEG
            f, psd = welch(sig, sfreq, nperseg=int(sfreq * 30))
            tp = np.sum(psd[(f >= 0.5) & (f <= 30)])
            if tp > 0:
                for band, (low, high) in eeg_bands.items():
                    features[f'{ch_name}_{band}_rel_power'] = np.sum(psd[(f >= low) & (f <= high)]) / tp
                features[f'{ch_name}_slowing_ratio'] = np.sum(psd[(f >= 0.5) & (f <= 8)]) / np.sum(psd[(f >= 8) & (f <= 30)])
                features[f'{ch_name}_spectral_entropy'] = entropy(psd[(f >= 0.5) & (f <= 30)] / tp) / np.log(len(psd[(f >= 0.5) & (f <= 30)]))
                features[f'{ch_name}_spectral_slope'] = compute_spectral_slope(f, psd)
            if stages_up is not None:
                n2_mask = (stages_up == 2)
                if np.sum(n2_mask) > sfreq * 60:
                    _, density = detect_spindles(sig[n2_mask], sfreq)
                    features[f'{ch_name}_N2_Spindle_Density'] = density
                rem_mask = (stages_up == 4)
                if np.sum(rem_mask) > sfreq * 60:
                    f_rem, p_rem = welch(sig[rem_mask], sfreq, nperseg=int(sfreq * 30))
                    t_rem = np.sum(p_rem[(f_rem >= 4) & (f_rem <= 8)])
                    a_rem = np.sum(p_rem[(f_rem >= 8) & (f_rem <= 13)])
                    features[f'{ch_name}_REM_Theta_Alpha_Ratio'] = t_rem / a_rem if a_rem > 0 else 0
            if 'O1' in ch_name or 'C3' in ch_name:
                n3_mask = (stages_up == 3) if stages_up is not None else np.ones(len(sig), dtype=bool)
                if np.sum(n3_mask) > sfreq * 60:
                    b, a = butter(4, [0.5, 2], btype='bandpass', fs=sfreq)
                    diff_sig = np.diff(filtfilt(b, a, sig[n3_mask]))
                    features[f'{ch_name}_SW_Slope'] = np.mean(np.abs(diff_sig[diff_sig < 0]))
            if ch_name in ['C3-M2', 'C4-M1']:
                features[f'{ch_name}_PAC'] = compute_pac(sig, sfreq)
            if ch_name in ['C3-M2', 'O1-M2']:
                features[f'{ch_name}_DFA'] = compute_dfa(sig[::10])
        elif 'SPO2' in ch_name:
            features['SPO2_mean'] = np.nanmean(sig)
            features['SPO2_T90'] = np.sum(sig < 90) / (sfreq * 60)
        elif 'RESP' in ch_name: features[f'{ch_name}_variance'] = np.var(sig)
        elif 'ECG' in ch_name or 'EKG' in ch_name: features.update(extract_hrv_advanced(sig, sfreq))
    if 'O1-M2' in ch_names:
        sig = data[ch_names.index('O1-M2')]
        q = len(sig) // 4
        nps = min(len(sig[:q]), 256)
        f_s, p_s = welch(sig[:q], sfreq, nperseg=nps)
        f_e, p_e = welch(sig[3*q:], sfreq, nperseg=nps)
        s_start = np.sum(p_s[(f_s >= 0.5) & (f_s <= 4)])
        features['SWA_decay_ratio'] = np.sum(p_e[(f_e >= 0.5) & (f_e <= 4)]) / s_start if s_start > 0 else 0
    return features

def extract_caisr_metrics(algo_data, sfreq=2.0):
    if not algo_data: return {}
    features = {}
    if 'stage_caisr' in algo_data:
        stages = np.round(algo_data['stage_caisr']).astype(int)
        duration_hrs = len(stages) / (sfreq * 3600)
        features['Sleep_Efficiency'] = np.sum(stages > 0) / len(stages) if len(stages) > 0 else 0
        features['TST_hours'] = np.sum(stages > 0) / (sfreq * 3600)
        if len(stages) > 1:
            valid_stages = stages[stages != 9]
            if len(valid_stages) > 1:
                features['Transitions_Per_Hour'] = np.sum(np.diff(valid_stages) != 0) / duration_hrs if duration_hrs > 0 else 0
    for col in [c for c in algo_data.keys() if 'caisr_prob' in c]:
        features[f'mean_{col}'] = np.mean(algo_data[col])
        features[f'std_{col}'] = np.std(algo_data[col])
    if 'arousal_caisr' in algo_data:
        features['Arousal_Index'] = np.sum(np.diff((algo_data['arousal_caisr'] > 0).astype(int)) > 0) / (len(algo_data['arousal_caisr']) / (sfreq * 3600))
    return features

# --- Challenge Required Functions ---

def train_model(data_folder, model_folder, verbose):
    if verbose: print('Identifying records...')
    patient_data_file = os.path.join(data_folder, DEMOGRAPHICS_FILE)
    patients = find_patients(patient_data_file)
    X_list, y_list, site_list = [], [], []
    target_fs = 100
    for record in tqdm(patients, desc="Processing Records", disable=not verbose):
        p_id, s_id, ses_id = record[HEADERS['bids_folder']], record[HEADERS['site_id']], record[HEADERS['session_id']]
        label = load_diagnoses(patient_data_file, p_id)
        if label not in [0, 1]: continue
        demo = load_demographics(patient_data_file, p_id, ses_id)
        feats = {'Age': load_age(demo), 'BMI': load_bmi(demo)}
        algo_data = None
        a_file = os.path.join(data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER, s_id, f"{p_id}_ses-{ses_id}_caisr_annotations.edf")
        if os.path.exists(a_file):
            a_sig_dict, a_fs_dict = load_signal_data(a_file)
            feats.update(extract_caisr_metrics(a_sig_dict, list(a_fs_dict.values())[0] if a_fs_dict else 2.0))
            algo_data = a_sig_dict
        p_file = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER, s_id, f"{p_id}_ses-{ses_id}.edf")
        if os.path.exists(p_file):
            raw_sig_dict, fs_dict = load_signal_data(p_file)
            std_sigs, std_names = [], []
            for ch_name, sig in raw_sig_dict.items():
                ch_fs = fs_dict[ch_name]
                if ch_fs != target_fs: sig = resample(sig, int(len(sig) * target_fs / ch_fs))
                std_sigs.append(sig); std_names.append(ch_name.upper())
            if std_sigs:
                min_len = min(len(s) for s in std_sigs)
                m_raw = mne.io.RawArray(np.array([s[:min_len] for s in std_sigs]), mne.create_info(std_names, target_fs, 'eeg'), verbose=False)
                c_data, c_names = get_canonical_data(m_raw)
                if c_data is not None:
                    m_std = mne.io.RawArray(c_data, mne.create_info(c_names, target_fs, 'eeg'), verbose=False)
                    d_filt = m_std.get_data()
                    for j in range(len(c_names)): d_filt[j] = apply_clinical_filters(d_filt[j], target_fs, 'EEG' if 'M' in c_names[j] else 'OTHER')
                    feats.update(extract_features_from_signals(d_filt, target_fs, c_names, algo_data=algo_data))
        X_list.append(feats); y_list.append(label); site_list.append(s_id)
    df = pd.DataFrame(X_list).fillna(0)
    y, sites = np.array(y_list).astype(int), pd.Series(site_list)
    X_norm = df.copy().astype(float)
    site_transformers = {}
    for s in sites.unique():
        mask = (sites == s)
        if mask.sum() >= 10:
            qt = QuantileTransformer(output_distribution='normal', n_quantiles=min(mask.sum(), 100), random_state=42)
            X_norm.loc[mask] = qt.fit_transform(df.loc[mask])
            site_transformers[s] = qt
    global_qt = QuantileTransformer(output_distribution='normal', n_quantiles=min(len(df), 100), random_state=42).fit(df)
    logo, robust = LeaveOneGroupOut(), []
    if len(sites.unique()) > 1:
        for c in X_norm.columns:
            scores = []
            for tr, val in logo.split(X_norm[[c]], y, sites):
                if len(np.unique(y[val])) < 2: continue
                m = LogisticRegression(solver='liblinear').fit(X_norm.iloc[tr][[c]], y[tr])
                scores.append(roc_auc_score(y[val], m.predict_proba(X_norm.iloc[val][[c]])[:, 1]))
            if np.mean(scores) > 0.51: robust.append(c)
        if robust:
            final_loso = []
            for tr, val in logo.split(X_norm[robust], y, sites):
                if len(np.unique(y[val])) < 2: continue
                clf_l = HistGradientBoostingClassifier(random_state=42).fit(X_norm.iloc[tr][robust], y[tr])
                final_loso.append(roc_auc_score(y[val], clf_l.predict_proba(X_norm.iloc[val][robust])[:, 1]))
            if verbose: print(f'Robust Average LOSO AUROC: {np.mean(final_loso):.4f} +/- {np.std(final_loso):.4f}')
    else: robust = X_norm.columns.tolist()
    final_cols = robust if robust else X_norm.columns.tolist()
    for p in ['Age', 'BMI']:
        if p in X_norm.columns and p not in final_cols: final_cols.append(p)
    clf = HistGradientBoostingClassifier(random_state=42).fit(X_norm[final_cols], y)
    os.makedirs(model_folder, exist_ok=True)
    save_model(model_folder, {'model': clf, 'features': final_cols, 'all_features': df.columns.tolist(), 'transformers': site_transformers, 'global_transformer': global_qt})

def load_model(model_folder, verbose): return joblib.load(os.path.join(model_folder, 'model.sav'))

def run_model(model_data, record, data_folder, verbose):
    clf, robust_features, all_feature_names, site_transformers, global_qt = model_data['model'], model_data['features'], model_data['all_features'], model_data['transformers'], model_data['global_transformer']
    p_id, s_id, ses_id = record[HEADERS['bids_folder']], record[HEADERS['site_id']], record[HEADERS['session_id']]
    target_fs = 100
    demo = load_demographics(os.path.join(data_folder, DEMOGRAPHICS_FILE), p_id, ses_id)
    feats = {'Age': load_age(demo), 'BMI': load_bmi(demo)}
    algo_data = None
    a_file = os.path.join(data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER, s_id, f"{p_id}_ses-{ses_id}_caisr_annotations.edf")
    if os.path.exists(a_file):
        a_sig_dict, a_fs_dict = load_signal_data(a_file)
        feats.update(extract_caisr_metrics(a_sig_dict, list(a_fs_dict.values())[0] if a_fs_dict else 2.0))
        algo_data = a_sig_dict
    p_file = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER, s_id, f"{p_id}_ses-{ses_id}.edf")
    if os.path.exists(p_file):
        p_sig_dict, fs_dict = load_signal_data(p_file)
        std_sigs, std_names = [], []
        for ch_name, sig in p_sig_dict.items():
            ch_fs = fs_dict[ch_name]
            if ch_fs != target_fs: sig = resample(sig, int(len(sig) * target_fs / ch_fs))
            std_sigs.append(sig); std_names.append(ch_name.upper())
        if std_sigs:
            min_len = min(len(s) for s in std_sigs)
            m_raw = mne.io.RawArray(np.array([s[:min_len] for s in std_sigs]), mne.create_info(std_names, target_fs, 'eeg'), verbose=False)
            c_data, c_names = get_canonical_data(m_raw)
            if c_data is not None:
                m_std = mne.io.RawArray(c_data, mne.create_info(c_names, target_fs, 'eeg'), verbose=False)
                d_filt = m_std.get_data()
                for j in range(len(c_names)): d_filt[j] = apply_clinical_filters(d_filt[j], target_fs, 'EEG' if 'M' in c_names[j] else 'OTHER')
                feats.update(extract_features_from_signals(d_filt, target_fs, c_names, algo_data=algo_data))
    full_df = pd.DataFrame([feats]).reindex(columns=all_feature_names, fill_value=0)
    if s_id in site_transformers: X_norm = site_transformers[s_id].transform(full_df)
    else: X_norm = global_qt.transform(full_df)
    X_final = pd.DataFrame(X_norm, columns=all_feature_names).reindex(columns=robust_features, fill_value=0)
    prob = clf.predict_proba(X_final)[0][1]
    return bool(prob >= 0.5), float(prob)

def save_model(model_folder, model_dict): joblib.dump(model_dict, os.path.join(model_folder, 'model.sav'))
