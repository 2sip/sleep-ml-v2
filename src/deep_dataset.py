"""
MIT License

Copyright (c) 2026

Custom PyTorch Dataset for Deep Expert Fusion.
Supports high-speed training via a Shuffled Segment Cache.
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import mne
from .preprocess import apply_filters

class SleepDeepDataset(Dataset):
    CANONICAL_SLOTS = {
        'F3': 0, 'F4': 1, 'C3': 2, 'C4': 3, 'O1': 4, 'O2': 5,
        'M1': 6, 'M2': 7,
        'SPO2': 8, 'RESP_THORAX': 9, 'RESP_ABDOMEN': 10, 'RESP_AIRFLOW': 11,
        'ECG': 12
    }
    
    def __init__(self, data_folder, demographics_file, feature_file=None, cache_folder=None, 
                 target_fs=100, epoch_sec=30):
        self.data_folder = data_folder
        self.cache_folder = cache_folder
        self.demographics = pd.read_csv(demographics_file)
        self.demographics = self.demographics[self.demographics['Cognitive_Impairment'].isin([0, 1])].reset_index(drop=True)
        
        self.feature_df = None
        if feature_file and os.path.exists(feature_file):
            self.feature_df = pd.read_csv(feature_file).fillna(0)
            id_col = 'BDSPPatientID' if 'BDSPPatientID' in self.feature_df.columns else 'PatientID'
            self.feature_df = self.feature_df.set_index(id_col)
            self.feature_df = self.feature_df.select_dtypes(include=[np.number]).drop(columns=["label", "Cognitive_Impairment", "SessionID"], errors="ignore")
            self.feature_df = self.feature_df.clip(lower=-1e6, upper=1e6)
            
        self.target_fs = target_fs
        self.epoch_len = int(target_fs * epoch_sec)
        self.site_map = {site: i for i, site in enumerate(self.demographics['SiteID'].unique())}
        self.n_sites = len(self.site_map)

    def __len__(self):
        return len(self.demographics)

    def _map_to_bus(self, raw):
        existing_chs = {ch.upper(): i for i, ch in enumerate(raw.ch_names)}
        bus_data = np.zeros((13, len(raw.times)))
        aliases = {
            'F3': ['F3', 'EEG F3', 'F3-REF', 'F3:M2', 'F3-M2'],
            'F4': ['F4', 'EEG F4', 'F4-REF', 'F4:M1', 'F4-M1'],
            'C3': ['C3', 'EEG C3', 'C3-REF', 'C3:M2', 'C3-M2'],
            'C4': ['C4', 'EEG C4', 'C4-REF', 'C4:M1', 'C4-M1'],
            'O1': ['O1', 'EEG O1', 'O1-REF', 'O1:M2', 'O1-M2'],
            'O2': ['O2', 'EEG O2', 'O2-REF', 'O2:M1', 'O2-M1'],
            'M1': ['M1', 'A1', 'EEG M1', 'EEG A1', 'M1-REF'],
            'M2': ['M2', 'A2', 'EEG M2', 'EEG A2', 'M2-REF'],
            'SPO2': ['SPO2', 'SAO2', 'SPO2_AVG', 'SAO2_AVG'],
            'RESP_THORAX': ['THORAX', 'CHEST', 'THROAT', 'CHEST_EFFORT'],
            'RESP_ABDOMEN': ['ABDOMINAL', 'ABDOMEN', 'ABD', 'ABD_EFFORT'],
            'RESP_AIRFLOW': ['AIRFLOW', 'C-FLOW', 'CFLOW', 'FLOW', 'NASAL PRESSURE'],
            'ECG': ['ECG', 'EKG', 'ECG_AVG']
        }
        for name, slot_idx in self.CANONICAL_SLOTS.items():
            match = next((a for a in aliases.get(name, []) if a in existing_chs), None)
            if match:
                sig = raw.get_data(picks=raw.ch_names[existing_chs[match]])[0]
                ch_type = 'EEG' if slot_idx < 8 else ('RESP' if 9 <= slot_idx <= 11 else ('ECG' if slot_idx == 12 else 'NONE'))
                bus_data[slot_idx] = apply_filters(sig, raw.info['sfreq'], ch_type)
        return bus_data

    def __getitem__(self, idx):
        patient_info = self.demographics.iloc[idx]
        p_id, s_id = patient_info['BDSPPatientID'], patient_info['SiteID']
        
        # 1. Try to load from Cache first (Shuffled Segment Cache)
        if self.cache_folder:
            cache_path = os.path.join(self.cache_folder, f"{p_id}.npy")
            if os.path.exists(cache_path):
                # Load pre-processed segments (N, Channels, Time)
                segments = np.load(cache_path)
                # Pick one random segment
                epoch = segments[np.random.randint(len(segments))]
                return self._package_sample(epoch, patient_info, p_id, s_id)

        # 2. Fallback to Raw EDF (slow)
        try:
            ses_id = patient_info['SessionID']
            edf_path = os.path.join(self.data_folder, s_id, f"{p_id}_ses-{ses_id}.edf")
            if not os.path.exists(edf_path):
                edf_path = os.path.join(self.data_folder, s_id, f"{p_id}.edf")
            raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
            raw.resample(self.target_fs)
            bus_data = self._map_to_bus(raw)
            total_samples = bus_data.shape[1]
            if total_samples > self.epoch_len:
                start = np.random.randint(0, total_samples - self.epoch_len)
                epoch = bus_data[:, start:start+self.epoch_len]
            else:
                epoch = np.pad(bus_data, ((0, 0), (0, self.epoch_len - total_samples)), mode='constant')
            return self._package_sample(epoch, patient_info, p_id, s_id)
        except Exception:
            return self.__getitem__((idx + 1) % len(self))

    def _package_sample(self, epoch, patient_info, p_id, s_id):
        # Robust Normalization
        epoch = np.nan_to_num(epoch, nan=0.0, posinf=1.0, neginf=-1.0)
        std = np.std(epoch)
        if std > 1e-6: epoch = (epoch - np.mean(epoch)) / std
        else: epoch = epoch - np.mean(epoch)
            
        if self.feature_df is not None and p_id in self.feature_df.index:
            handcrafted = self.feature_df.loc[p_id].values
            if len(handcrafted.shape) > 1: handcrafted = handcrafted[0]
            handcrafted = np.nan_to_num(handcrafted, nan=0.0, posinf=1e6, neginf=-1e6).astype(np.float32)
        else:
            handcrafted = np.zeros(1, dtype=np.float32)

        return {
            'signal': torch.tensor(epoch, dtype=torch.float32),
            'handcrafted': torch.tensor(handcrafted, dtype=torch.float32),
            'label': torch.tensor(int(patient_info['Cognitive_Impairment']), dtype=torch.long),
            'site': torch.tensor(self.site_map[s_id], dtype=torch.long)
        }
