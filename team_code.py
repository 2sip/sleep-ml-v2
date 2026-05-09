"""
MIT License
Copyright (c) 2026
Final Integration: Cross-Modal Contrastive Mixer.
Aligns raw PSG waveforms with handcrafted biomarkers for robust screening.
"""
import os, joblib, numpy as np, pandas as pd, mne, torch, re
from scipy.signal import butter, filtfilt, iirnotch, welch, resample
from sklearn.ensemble import HistGradientBoostingClassifier
from tqdm import tqdm
from helper_code import *
from src.deep_models import ContrastiveMixerModel
from src.train_contrastive import train_contrastive_model
from src.deep_dataset import SleepContrastiveDataset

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
    """Populates the 11-slot Physiological Bus with Synthesis Support."""
    bus_data = np.zeros((11, len(raw.times)))
    existing_chs = raw.ch_names
    clean_chs = [re.sub(r'[^A-Z0-9]', '', ch.upper()) for ch in existing_chs]
    comp_aliases = {
        'F3': ['F3', 'EEGF3', 'F3REF'], 'F4': ['F4', 'EEGF4', 'F4REF'],
        'C3': ['C3', 'EEGC3', 'C3REF'], 'C4': ['C4', 'EEGC4', 'C4REF'],
        'O1': ['O1', 'EEGO1', 'O1REF'], 'O2': ['O2', 'EEGO2', 'O2REF'],
        'M1': ['M1', 'A1', 'EEGM1', 'EEGA1', 'REF', 'M1REF'],
        'M2': ['M2', 'A2', 'EEGM2', 'EEGA2', 'REF', 'M2REF']
    }
    for name, slot_idx in SleepContrastiveDataset.CANONICAL_SLOTS.items():
        match = SleepContrastiveDataset.match_channel(name, existing_chs)
        if match:
            sig = raw.get_data(picks=match)[0]
            bus_data[slot_idx] = apply_clinical_filters(sig, raw.info['sfreq'], 'EEG' if slot_idx < 6 else 'NONE')
            continue
        if '-' in name:
            base_k, ref_k = name.split('-')
            base_match = next((existing_chs[clean_chs.index(a)] for a in comp_aliases.get(base_k, []) if a in clean_chs), None)
            ref_match = next((existing_chs[clean_chs.index(a)] for a in comp_aliases.get(ref_k, []) if a in clean_chs), None)
            if base_match and ref_match:
                d_base = raw.get_data(picks=base_match)[0]
                d_ref = raw.get_data(picks=ref_match)[0]
                bus_data[slot_idx] = apply_clinical_filters(d_base - d_ref, raw.info['sfreq'], 'EEG')
    return bus_data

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

def extract_features_from_signals(data, sfreq):
    features = {}
    eeg_bands = {'delta': (0.5, 4), 'theta': (4, 8), 'alpha': (8, 13), 'sigma': (12, 15), 'beta': (15, 30)}
    slots = list(SleepContrastiveDataset.CANONICAL_SLOTS.keys())
    for i in range(len(slots)):
        sig = data[i]
        if i < 6: # EEG
            f, psd = welch(sig, sfreq, nperseg=int(sfreq * 30))
            tp = np.sum(psd[(f >= 0.5) & (f <= 30)])
            if tp > 0:
                for b, (low, high) in eeg_bands.items(): features[f'{slots[i]}_{b}_rel_power'] = np.sum(psd[(f >= low) & (f <= high)]) / tp
                slow_den = np.sum(psd[(f >= 8) & (f <= 30)]); features[f"{slots[i]}_slowing"] = np.sum(psd[(f >= 0.5) & (f <= 8)]) / slow_den if slow_den > 0 else 0
        elif slots[i] == 'SPO2': features['SPO2_mean'] = np.nanmean(sig)
    return features

# --- Challenge Pipeline ---

def train_model(data_folder, model_folder, verbose):
    patient_data_file = os.path.join(data_folder, DEMOGRAPHICS_FILE)
    patients = find_patients(patient_data_file)
    X_list, y_list = [], []
    
    # 1. Setup Signal Cache for Signal Tower
    cache_dir = os.path.join(model_folder, 'signal_cache')
    os.makedirs(cache_dir, exist_ok=True)
    
    for record in tqdm(patients, desc="Extracting Modalities", disable=not verbose):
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
            bus_data = get_robust_bus(raw)
            feats.update(extract_features_from_signals(bus_data, 100))
            
            # Cache Signal for Contrastive Training
            segments = []
            for _ in range(10): # 10 segments per patient for contrastive diversity
                if bus_data.shape[1] > 3000:
                    start = np.random.randint(0, bus_data.shape[1] - 3000); segments.append(bus_data[:, start:start+3000])
                else: segments.append(np.pad(bus_data, ((0, 0), (0, 3000 - bus_data.shape[1])), mode='constant'))
            np.save(os.path.join(cache_dir, f"{p_id}.npy"), np.array(segments).astype(np.float32))
            
        X_list.append(feats); y_list.append(label)
    
    df_full = pd.DataFrame(X_list).fillna(0)
    os.makedirs(model_folder, exist_ok=True)
    feat_file = os.path.join(model_folder, 'all_patients_features.csv')
    df_full.to_csv(feat_file, index=False)
    
    # 2. Train Contrastive Model
    train_contrastive_model(feat_file, model_folder, cache_folder=cache_dir, epochs=50, verbose=verbose)
    
    # 3. Train GBDT Baseline (Safety Fallback)
    feat_cols = [c for c in df_full.columns if c not in ['BidsFolder', 'SiteID', 'label']]
    clf_gbdt = HistGradientBoostingClassifier(random_state=42).fit(df_full[feat_cols], np.array(y_list))
    joblib.dump({'gbdt': clf_gbdt, 'feat_names': feat_cols}, os.path.join(model_folder, 'gbdt.sav'))
    
    # Cleanup
    import shutil
    if os.path.exists(cache_dir): shutil.rmtree(cache_dir)

def load_model(model_folder, verbose):
    gbdt_data = joblib.load(os.path.join(model_folder, 'gbdt.sav'))
    mixer_path = os.path.join(model_folder, 'contrastive_model.pt')
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    meta = torch.load(mixer_path, map_location=device, weights_only=False)
    model = ContrastiveMixerModel(meta['n_features'], meta['n_channels'], n_sites=meta['n_sites'])
    model.load_state_dict(meta['model_state_dict']); model.to(device); model.eval()
    return {'mixer': model, 'gbdt': gbdt_data['gbdt'], 'gbdt_feat_names': gbdt_data['feat_names'], 'meta': meta}

def run_model(model_dict, record, data_folder, verbose):
    mixer, gbdt, meta = model_dict['mixer'], model_dict['gbdt'], model_dict['meta']
    p_id, s_id, ses_id = record[HEADERS['bids_folder']], record[HEADERS['site_id']], record[HEADERS['session_id']]
    
    # Extract Features
    feats = {}
    p_file = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER, s_id, f"{p_id}_ses-{ses_id}.edf")
    if not os.path.exists(p_file): p_file = os.path.join(data_folder, PHYSIOLOGICAL_DATA_SUBFOLDER, s_id, f"{p_id}.edf")
    
    raw_signal_tensor = torch.zeros((11, 3000))
    if os.path.exists(p_file):
        raw = mne.io.read_raw_edf(p_file, preload=True, verbose=False); raw.resample(100)
        bus_data = get_robust_bus(raw)
        feats.update(extract_features_from_signals(bus_data, 100))
        # Use first 30s for inference
        epoch = bus_data[:, :3000] if bus_data.shape[1] >= 3000 else np.pad(bus_data, ((0, 0), (0, 3000 - bus_data.shape[1])))
        epoch = np.nan_to_num(epoch, nan=0.0); std_val = np.std(epoch)
        epoch = (epoch - np.mean(epoch)) / std_val if std_val > 1e-6 else epoch - np.mean(epoch)
        raw_signal_tensor = torch.tensor(epoch, dtype=torch.float32)

    # 1. GBDT Path
    X_gbdt = pd.DataFrame([feats]).reindex(columns=model_dict["gbdt_feat_names"], fill_value=0)
    prob_gbdt = gbdt.predict_proba(X_gbdt)[0][1]
    
    # 2. Contrastive DNN Path
    X_dnn = pd.DataFrame([feats]).reindex(columns=meta['feature_names'], fill_value=0).values.astype(np.float32)
    # Apply stored normalization
    X_norm = []
    for i, name in enumerate(meta['feature_names']):
        val = X_dnn[0, i]
        mean, std = meta['means'].get(name, 0), meta['stds'].get(name, 1)
        X_norm.append((val - mean) / std)
    X_tensor = torch.tensor(X_norm, dtype=torch.float32).unsqueeze(0).to(next(mixer.parameters()).device)
    
    with torch.no_grad():
        ci_logit, _, _, _ = mixer(raw_signal_tensor.unsqueeze(0).to(X_tensor.device), X_tensor)
        prob_dnn = torch.sigmoid(ci_logit).item()
        
    final_prob = 0.6 * prob_dnn + 0.4 * prob_gbdt # Weighted towards contrastive discovery
    return bool(final_prob >= 0.5), float(final_prob)
