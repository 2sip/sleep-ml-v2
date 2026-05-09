"""
MIT License
Copyright (c) 2026
Final Integration: Deep Feature Mixer with Extreme Site Blinding.
"""
import os, joblib, numpy as np, pandas as pd, mne, torch, re
from scipy.signal import butter, filtfilt, iirnotch, welch, resample
from sklearn.ensemble import HistGradientBoostingClassifier
from tqdm import tqdm
from helper_code import *
from src.deep_models import DeepFeatureMixer
from src.train_hybrid import train_hybrid_model

# --- Feature Extraction (v19 Standard) ---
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

def get_robust_bus(raw):
    bus_map = {'F3-M2': ['F3-M2', 'F3:M2', 'F3-REF'], 'F4-M1': ['F4-M1', 'F4:M1', 'F4-REF'], 
               'C3-M2': ['C3-M2', 'C3:M2', 'C3-REF'], 'C4-M1': ['C4-M1', 'C4:M1', 'C4-REF'],
               'O1-M2': ['O1-M2', 'O1:M2', 'O1-REF'], 'O2-M1': ['O2-M1', 'O2:M1', 'O2-REF'],
               'SPO2': ['SPO2', 'SAO2', 'SPO2%', 'SAO2%']}
    existing_chs = [ch.upper() for ch in raw.ch_names]
    data_list, found_names = [], []
    for target, aliases in bus_map.items():
        match = next((a for a in aliases if a in existing_chs), None)
        if match:
            data_list.append(raw.get_data(picks=raw.ch_names[existing_chs.index(match)]))
            found_names.append(target)
    if not data_list: return None, []
    return np.concatenate(data_list, axis=0), found_names

def extract_caisr_metrics(algo_data, sfreq=2.0):
    if not algo_data: return {}
    features = {}
    if 'stage_caisr' in algo_data:
        stages = np.round(algo_data['stage_caisr']).astype(int)
        duration_hrs = len(stages) / (sfreq * 3600)
        valid = stages[stages != 9]
        if len(valid) > 1: features['Transitions_Per_Hour'] = np.sum(np.diff(valid) != 0) / duration_hrs
    if 'arousal_caisr' in algo_data:
        features['Arousal_Index'] = np.sum(np.diff((algo_data['arousal_caisr'] > 0).astype(int)) > 0) / (len(algo_data['arousal_caisr']) / (sfreq * 3600))
    return features

def extract_features_from_signals(data, sfreq, ch_names):
    features = {}
    eeg_bands = {'delta': (0.5, 4), 'theta': (4, 8), 'alpha': (8, 13), 'sigma': (12, 15), 'beta': (15, 30)}
    for i, ch_name in enumerate(ch_names):
        sig = data[i]
        if i < 6: # EEG
            f, psd = welch(sig, sfreq, nperseg=int(sfreq * 30))
            tp = np.sum(psd[(f >= 0.5) & (f <= 30)])
            if tp > 0:
                for b, (low, high) in eeg_bands.items(): features[f'{ch_name}_{b}_rel_power'] = np.sum(psd[(f >= low) & (f <= high)]) / tp
                slow_den = np.sum(psd[(f >= 8) & (f <= 30)]); features[f"{ch_name}_slowing"] = np.sum(psd[(f >= 0.5) & (f <= 8)]) / slow_den if slow_den > 0 else 0
        elif 'SPO2' in ch_name: features['SPO2_mean'] = np.nanmean(sig)
    return features

# --- Challenge Pipeline ---
def train_model(data_folder, model_folder, verbose):
    patient_data_file = os.path.join(data_folder, DEMOGRAPHICS_FILE)
    patients = find_patients(patient_data_file)
    X_list, y_list = [], []
    for record in tqdm(patients, desc="Extracting Biomarkers", disable=not verbose):
        p_id, s_id, ses_id = record[HEADERS['bids_folder']], record[HEADERS['site_id']], record[HEADERS['session_id']]
        label = load_diagnoses(patient_data_file, p_id)
        if label not in [0, 1]: continue
        feats = {'BidsFolder': p_id, 'SiteID': s_id, 'label': label}
        a_file = os.path.join(data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER, s_id, f"{p_id}_ses-{ses_id}_caisr_annotations.edf")
        if os.path.exists(a_file):
            a_sig, a_fs = load_signal_data(a_file); feats.update(extract_caisr_metrics(a_sig))
        p_file = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER, s_id, f"{p_id}_ses-{ses_id}.edf")
        if not os.path.exists(p_file): p_file = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER, s_id, f"{p_id}.edf")
        if os.path.exists(p_file):
            raw = mne.io.read_raw_edf(p_file, preload=True, verbose=False); raw.resample(100)
            c_data, c_names = get_robust_bus(raw)
            if c_data is not None:
                for j in range(len(c_names)): c_data[j] = apply_clinical_filters(c_data[j], 100, 'EEG' if 'M' in c_names[j] else 'RESP')
                feats.update(extract_features_from_signals(c_data, 100, c_names))
        X_list.append(feats); y_list.append(label)
    df_full = pd.DataFrame(X_list).fillna(0)
    os.makedirs(model_folder, exist_ok=True)
    feat_file = os.path.join(model_folder, 'temp_features.csv')
    df_full.to_csv(feat_file, index=False)
    df_full.to_csv(os.path.join(model_folder, "all_patients_features.csv"), index=False)
    
    # 1. GBDT Baseline
    feat_cols = [c for c in df_full.columns if c not in ['BidsFolder', 'SiteID', 'label']]
    clf_gbdt = HistGradientBoostingClassifier(random_state=42).fit(df_full[feat_cols], np.array(y_list))
    joblib.dump({'gbdt': clf_gbdt, 'feat_names': feat_cols}, os.path.join(model_folder, 'gbdt.sav'))
    
    # 2. DNN Mixer with Extreme Blinding
    train_hybrid_model(feat_file, model_folder, epochs=100, verbose=verbose)
    if os.path.exists(feat_file): os.remove(feat_file)

def load_model(model_folder, verbose):
    gbdt_data = joblib.load(os.path.join(model_folder, 'gbdt.sav'))
    mixer_path = os.path.join(model_folder, 'mixer_model.pt')
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    meta = torch.load(mixer_path, map_location=device, weights_only=False)
    model = DeepFeatureMixer(meta['n_features'], n_sites=meta['n_sites'])
    model.load_state_dict(meta['model_state_dict']); model.to(device); model.eval()
    return {'mixer': model, 'gbdt': gbdt_data['gbdt'], 'gbdt_feat_names': gbdt_data['feat_names'], 'meta': meta}

def run_model(model_dict, record, data_folder, verbose):
    mixer, gbdt, meta = model_dict['mixer'], model_dict['gbdt'], model_dict['meta']
    p_id, s_id, ses_id = record[HEADERS['bids_folder']], record[HEADERS['site_id']], record[HEADERS['session_id']]
    feats = {}
    a_file = os.path.join(data_folder, ALGORITHMIC_ANNOTATIONS_SUBFOLDER, s_id, f"{p_id}_ses-{ses_id}_caisr_annotations.edf")
    if os.path.exists(a_file):
        a_sig, _ = load_signal_data(a_file); feats.update(extract_caisr_metrics(a_sig))
    p_file = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER, s_id, f"{p_id}_ses-{ses_id}.edf")
    if not os.path.exists(p_file): p_file = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER, s_id, f"{p_id}.edf")
    if os.path.exists(p_file):
        raw = mne.io.read_raw_edf(p_file, preload=True, verbose=False); raw.resample(100)
        c_data, c_names = get_robust_bus(raw)
        if c_data is not None:
            for j in range(len(c_names)): c_data[j] = apply_clinical_filters(c_data[j], 100, 'EEG' if 'M' in c_names[j] else 'RESP')
            feats.update(extract_features_from_signals(c_data, 100, c_names))
            
    # 1. GBDT Path
    X_gbdt = pd.DataFrame([feats]).reindex(columns=model_dict["gbdt_feat_names"], fill_value=0)
    prob_gbdt = gbdt.predict_proba(X_gbdt)[0][1]
    
    # 2. Blinded DNN Path
    X_dnn = pd.DataFrame([feats]);
    patterns = ["rel_power", "slowing", "Arousal_Index", "SWA_decay_ratio", "Transitions_Per_Hour"]
    if os.environ.get("CLEAN_BIOLOGY") == "1": X_dnn = X_dnn[[c for c in X_dnn.columns if any(p in c for p in patterns)]]
    else: X_dnn = X_dnn.drop(columns=meta["banned_features"], errors="ignore")
    X_dnn = X_dnn.reindex(columns=meta['feature_names'], fill_value=0).values.astype(np.float32)
    
    # Apply Site-Specific Quantile Transform
    qt = meta['transformers'].get(s_id)
    if qt is None: # Fallback to first available transformer if new site
        qt = next(iter(meta['transformers'].values()))
    X_blinded = qt.transform(X_dnn)
    
    X_tensor = torch.tensor(X_blinded, dtype=torch.float32).to(next(mixer.parameters()).device)
    with torch.no_grad():
        logit, _ = mixer(X_tensor)
        prob_dnn = torch.sigmoid(logit).item()
        
    final_prob = 0.5 * prob_dnn + 0.5 * prob_gbdt
    return bool(final_prob >= 0.5), float(final_prob)
