"""
MIT License

Copyright (c) 2026

Final Integration: Deep Expert Fusion (Hybrid DNN + GBDT)
Conforms to PhysioNet Challenge 2026 calling requirements.
"""

import os
import joblib
import numpy as np
import pandas as pd
import mne
import torch
from scipy.signal import butter, filtfilt, iirnotch, welch, resample, find_peaks
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import QuantileTransformer
from tqdm import tqdm

from helper_code import *
from src.deep_dataset import SleepDeepDataset
from src.deep_models import HybridFusionClassifier
from src.train_hybrid import train_hybrid_model

# --- Handcrafted Feature Extraction (v19 Baseline) ---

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

def compute_swa_decay(sig, sfreq):
    q = len(sig) // 4
    if q < sfreq * 60: return 0
    f_s, p_s = welch(sig[:q], sfreq, nperseg=int(sfreq*30))
    f_e, p_e = welch(sig[3*q:], sfreq, nperseg=int(sfreq*30))
    s_start = np.sum(p_s[(f_s >= 0.5) & (f_s <= 4)])
    s_end = np.sum(p_e[(f_e >= 0.5) & (f_e <= 4)])
    return s_end / s_start if s_start > 0 else 0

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
                slow_den = np.sum(psd[(f >= 8) & (f <= 30)]); features[f"{ch_name}_slowing"] = np.sum(psd[(f >= 0.5) & (f <= 8)]) / slow_den if slow_den > 0 else 0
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
        features['Arousal_Index'] = np.sum(np.diff((algo_data['arousal_caisr'] > 0).astype(int)) > 0) / (len(algo_data['arousal_caisr']) / (sfreq * 3600))
    for col in [c for c in algo_data.keys() if 'caisr_prob' in c]:
        features[f'std_{col}'] = np.std(algo_data[col])
    return features

# --- Challenge Orchestration ---

def train_model(data_folder, model_folder, verbose):
    """Entry point for the PhysioNet 2026 Challenge Training."""
    patient_data_file = os.path.join(data_folder, DEMOGRAPHICS_FILE)
    patients = find_patients(patient_data_file)
    X_list, y_list, site_list, age_list = [], [], [], []
    
    # 1. Handcrafted Feature Extraction Loop
    for record in tqdm(patients, desc="Extracting Handcrafted Expert Features", disable=not verbose):
        p_id, s_id, ses_id = record[HEADERS['bids_folder']], record[HEADERS['site_id']], record[HEADERS['session_id']]
        label = load_diagnoses(patient_data_file, p_id)
        if label not in [0, 1]: continue
        
        demo = load_demographics(patient_data_file, p_id, ses_id)
        current_age = load_age(demo)
        feats = {'BDSPPatientID': p_id, 'SiteID': s_id, 'SessionID': ses_id, 'label': label}
        
        # Load CAISR
        algo_data = None
        a_file = os.path.join(data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER, s_id, f"{p_id}_ses-{ses_id}_caisr_annotations.edf")
        if os.path.exists(a_file):
            a_sig, a_fs_dict = load_signal_data(a_file)
            feats.update(extract_caisr_metrics(a_sig, list(a_fs_dict.values())[0] if a_fs_dict else 2.0))
            algo_data = a_sig
            
        # Load Physiological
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
                    for j in range(len(c_names)): 
                        c_data[j] = apply_clinical_filters(c_data[j], 100, 'EEG' if 'M' in c_names[j] else 'RESP')
                    feats.update(extract_features_from_signals(c_data, 100, c_names, algo_data=algo_data))
        X_list.append(feats); y_list.append(label); site_list.append(s_id); age_list.append(current_age)
    
    # 2. Save features for DNN and train GBDT Baseline
    df_full = pd.DataFrame(X_list).fillna(0)
    feat_cols = [c for c in df_full.columns if c not in ['BDSPPatientID', 'SiteID', 'SessionID', 'label']]
    
    # GBDT Baseline logic (re-using v19 discovery for simplicity)
    X_baseline = df_full[feat_cols]
    y_baseline = np.array(y_list)
    clf_gbdt = HistGradientBoostingClassifier(random_state=42).fit(X_baseline, y_baseline)
    
    # 3. Hybrid DNN Training
    os.makedirs(model_folder, exist_ok=True); temp_feat_file = os.path.join(model_folder, 'temp_features.csv')
    df_full.to_csv(temp_feat_file, index=False)
    
    train_hybrid_model(
        data_folder=os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER),
        model_folder=model_folder,
        demographics_file=patient_data_file,
        feature_file=temp_feat_file,
        epochs=10, # Reduced for challenge speed
        verbose=verbose
    )
    
    # Clean up temp
    if os.path.exists(temp_feat_file): os.remove(temp_feat_file)
    
    # 4. Save Final State
    # GBDT is saved as a safety fallback
    joblib.dump({
        'gbdt': clf_gbdt,
        'feature_names': feat_cols,
    }, os.path.join(model_folder, 'gbdt_baseline.sav'))

def load_model(model_folder, verbose):
    """Entry point for the PhysioNet 2026 Challenge Model Loading."""
    gbdt_data = joblib.load(os.path.join(model_folder, 'gbdt_baseline.sav'))
    
    hybrid_path = os.path.join(model_folder, 'hybrid_model.pt')
    hybrid_meta = torch.load(hybrid_path, map_location='cpu', weights_only=False)
    
    model = HybridFusionClassifier(
        n_channels=hybrid_meta['n_channels'],
        n_handcrafted=hybrid_meta['n_handcrafted'],
        n_sites=hybrid_meta['n_sites']
    )
    model.load_state_dict(hybrid_meta['model_state_dict'])
    model.eval()
    
    return {
        'hybrid': model,
        'gbdt': gbdt_data['gbdt'],
        'feature_names': gbdt_data['feature_names'],
        'site_map': hybrid_meta['site_map']
    }

def run_model(model_dict, record, data_folder, verbose):
    """Entry point for the PhysioNet 2026 Challenge Inference."""
    hybrid, gbdt, feat_names, site_map = model_dict['hybrid'], model_dict['gbdt'], model_dict['feature_names'], model_dict['site_map']
    p_id, s_id, ses_id = record[HEADERS['bids_folder']], record[HEADERS['site_id']], record[HEADERS['session_id']]
    
    # 1. Extract Handcrafted Expert Features
    feats = {}
    a_file = os.path.join(data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER, s_id, f"{p_id}_ses-{ses_id}_caisr_annotations.edf")
    algo_data = None
    if os.path.exists(a_file):
        a_sig, _ = load_signal_data(a_file)
        feats.update(extract_caisr_metrics(a_sig))
        algo_data = a_sig
        
    p_file = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER, s_id, f"{p_id}_ses-{ses_id}.edf")
    raw_signal_tensor = torch.zeros((13, 3000)) # Placeholder
    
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
                for j in range(len(c_names)): 
                    c_data[j] = apply_clinical_filters(c_data[j], 100, 'EEG' if 'M' in c_names[j] else 'RESP')
                feats.update(extract_features_from_signals(c_data, 100, c_names, algo_data=algo_data))
                
                # Prepare Signal for DNN (first 30s as a probe)
                # In production, we could mean-pool multiple windows
                bus_data = np.zeros((13, 3000))
                # Simplified bus mapping logic for inference
                for i, name in enumerate(c_names):
                    slot = SleepDeepDataset.CANONICAL_SLOTS.get(name.split('-')[0])
                    if slot is not None: bus_data[slot] = c_data[i, :3000] if c_data.shape[1] >= 3000 else np.pad(c_data[i], (0, 3000-c_data.shape[1]))
                # Robust Normalization
                bus_data = np.nan_to_num(bus_data, nan=0.0)
                std_val = np.std(bus_data)
                if std_val > 1e-6: bus_data = (bus_data - np.mean(bus_data)) / std_val
                else: bus_data = bus_data - np.mean(bus_data)
                raw_signal_tensor = torch.tensor(bus_data, dtype=torch.float32)

    # 2. Prepare Feature Expert Vector
    feat_vector = pd.DataFrame([feats]).reindex(columns=feat_names, fill_value=0).fillna(0).values; feat_vector = np.nan_to_num(feat_vector, nan=0.0, posinf=1e6, neginf=-1e6).astype(np.float32)
    feat_tensor = torch.tensor(feat_vector, dtype=torch.float32)
    
    # 3. Hybrid Inference
    with torch.no_grad():
        feat_tensor = torch.clamp(feat_tensor, -1e6, 1e6); ci_logit, _ = hybrid(raw_signal_tensor.unsqueeze(0), feat_tensor)
        prob_hybrid = torch.sigmoid(ci_logit).item()
        
    # 4. GBDT Inference (for fallback/ensemble)
    prob_gbdt = gbdt.predict_proba(feat_vector)[0][1]
    
    # Final Fusion (Ensemble for robustness)
    final_prob = 0.7 * prob_hybrid + 0.3 * prob_gbdt
    
    return bool(final_prob >= 0.5), float(final_prob)
