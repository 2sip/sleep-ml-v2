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
import re
from .preprocess import apply_filters

class SleepDeepDataset(Dataset):
    CANONICAL_SLOTS = {
        'F3-M2': 0, 'F4-M1': 1, 'C3-M2': 2, 'C4-M1': 3, 'O1-M2': 4, 'O2-M1': 5,
        'SPO2': 6, 'RESP_THORAX': 7, 'RESP_ABDOMEN': 8, 'RESP_AIRFLOW': 9,
        'ECG': 10
    }
    
    def __init__(self, data_folder, demographics_file, feature_file=None, cache_folder=None, 
                 target_fs=100, epoch_sec=30):
        self.data_folder = data_folder
        self.cache_folder = cache_folder
        self.demographics = pd.read_csv(demographics_file)
        
        ci_col = 'Cognitive_Impairment' if 'Cognitive_Impairment' in self.demographics.columns else 'label'
        self.demographics = self.demographics[self.demographics[ci_col].isin([0, 1, True, False, 'True', 'False'])].reset_index(drop=True)
        self.demographics[ci_col] = self.demographics[ci_col].apply(lambda x: 1 if str(x).strip().lower() in ['true', '1', '1.0'] else 0)
        self.ci_col = ci_col
        
        self.feature_df = None
        if feature_file and os.path.exists(feature_file):
            self.feature_df = pd.read_csv(feature_file).fillna(0)
            id_col = 'BidsFolder' if 'BidsFolder' in self.feature_df.columns else ('BDSPPatientID' if 'BDSPPatientID' in self.feature_df.columns else 'PatientID')
            self.feature_df = self.feature_df.set_index(id_col)
            self.feature_df = self.feature_df.select_dtypes(include=[np.number]).drop(columns=["label", "Cognitive_Impairment", "SessionID"], errors="ignore")
            self.feature_df = self.feature_df.clip(lower=-1e6, upper=1e6)
            
        self.target_fs = target_fs
        self.epoch_len = int(target_fs * epoch_sec)
        self.site_map = {site: i for i, site in enumerate(self.demographics['SiteID'].unique())}
        self.n_sites = len(self.site_map)

    def __len__(self):
        return len(self.demographics)

    @staticmethod
    def match_channel(target_name, channel_list):
        """Standardizes signal mapping and performs differential synthesis if needed."""
        clean_list = [re.sub(r'[^A-Z0-9]', '', ch.upper()) for ch in channel_list]
        
        # Mapping rules for components
        comp_aliases = {
            'F3': ['F3', 'EEGF3', 'F3REF'],
            'F4': ['F4', 'EEGF4', 'F4REF'],
            'C3': ['C3', 'EEGC3', 'C3REF'],
            'C4': ['C4', 'EEGC4', 'C4REF'],
            'O1': ['O1', 'EEGO1', 'O1REF'],
            'O2': ['O2', 'EEGO2', 'O2REF'],
            'M1': ['M1', 'A1', 'EEGM1', 'EEGA1', 'REF'],
            'M2': ['M2', 'A2', 'EEGM2', 'EEGA2', 'REF']
        }
        
        # 1. Try to find the exact pre-mixed differential (e.g. F3-M2)
        target_no_hyphen = re.sub(r'[^A-Z0-9]', '', target_name.upper())
        if target_no_hyphen in clean_list:
            return channel_list[clean_list.index(target_no_hyphen)]

        # 2. Try simple alias matching for non-EEG channels (SPO2, RESP, etc.)
        aliases = {
            'SPO2': ['SPO2', 'SAO2', 'SPO2%', 'SAO2%', 'OXYGEN', 'OXIMETER'],
            'RESP_THORAX': ['THORAX', 'CHEST', 'CHESTEFFORT', 'THORAXEFFORT', 'THO'],
            'RESP_ABDOMEN': ['ABDOMEN', 'ABD', 'ABDEFFORT', 'ABDOMINAL', 'ABDO'],
            'RESP_AIRFLOW': ['AIRFLOW', 'FLOW', 'NASAL', 'NPT', 'THERMISTOR', 'THERM', 'CFLOW'],
            'ECG': ['ECG', 'EKG', 'ECGAVG', 'EKGAVG', 'HEART']
        }
        if target_name in aliases:
            for alias in aliases[target_name]:
                if alias in clean_list:
                    return channel_list[clean_list.index(alias)]
                    
        return None

    def _map_to_bus(self, raw):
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

        for name, slot_idx in self.CANONICAL_SLOTS.items():
            # Strategy A: Direct Match (Preferred)
            match = self.match_channel(name, existing_chs)
            if match:
                sig = raw.get_data(picks=match)[0]
                bus_data[slot_idx] = apply_filters(sig, raw.info['sfreq'], 'EEG' if slot_idx < 6 else 'NONE')
                continue
                
            # Strategy B: Algebraic Synthesis (For S0001-style component data)
            if '-' in name:
                base_k, ref_k = name.split('-')
                # Find best component matches
                base_match = next((existing_chs[clean_chs.index(a)] for a in comp_aliases.get(base_k, []) if a in clean_chs), None)
                ref_match = next((existing_chs[clean_chs.index(a)] for a in comp_aliases.get(ref_k, []) if a in clean_chs), None)
                
                if base_match and ref_match:
                    d_base = raw.get_data(picks=base_match)[0]
                    d_ref = raw.get_data(picks=ref_match)[0]
                    bus_data[slot_idx] = apply_filters(d_base - d_ref, raw.info['sfreq'], 'EEG')
                    
        return bus_data

    def __getitem__(self, idx):
        for attempt in range(len(self)):
            current_idx = (idx + attempt) % len(self)
            try:
                patient_info = self.demographics.iloc[current_idx]
                b_folder = patient_info['BidsFolder']
                s_id = patient_info['SiteID']
                
                if self.cache_folder:
                    cache_path = os.path.join(self.cache_folder, f"{b_folder}.npy")
                    if os.path.exists(cache_path):
                        segments = np.load(cache_path)
                        epoch = segments[np.random.randint(len(segments))]
                        return self._package_sample(epoch, patient_info, b_folder, s_id)

                ses_id = patient_info['SessionID']
                edf_path = os.path.join(self.data_folder, s_id, f"{b_folder}_ses-{ses_id}.edf")
                if not os.path.exists(edf_path): edf_path = os.path.join(self.data_folder, s_id, f"{b_folder}.edf")
                
                raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
                raw.resample(self.target_fs)
                bus_data = self._map_to_bus(raw)
                
                total_samples = bus_data.shape[1]
                if total_samples > self.epoch_len:
                    start = np.random.randint(0, total_samples - self.epoch_len)
                    epoch = bus_data[:, start:start+self.epoch_len]
                else:
                    epoch = np.pad(bus_data, ((0, 0), (0, self.epoch_len - total_samples)), mode='constant')
                
                return self._package_sample(epoch, patient_info, b_folder, s_id)
            except Exception: continue
        raise RuntimeError("No valid samples.")

    def _package_sample(self, epoch, patient_info, lookup_id, s_id):
        epoch = np.nan_to_num(epoch, nan=0.0, posinf=1.0, neginf=-1.0)
        std = np.std(epoch)
        if std > 1e-6: epoch = (epoch - np.mean(epoch)) / std
        else: epoch = epoch - np.mean(epoch)
            
        if self.feature_df is not None and lookup_id in self.feature_df.index:
            handcrafted = self.feature_df.loc[lookup_id].values
            if len(handcrafted.shape) > 1: handcrafted = handcrafted[0]
            handcrafted = np.nan_to_num(handcrafted, nan=0.0, posinf=1e6, neginf=-1e6).astype(np.float32)
        else: handcrafted = np.zeros(1, dtype=np.float32)

        return {
            'signal': torch.tensor(epoch, dtype=torch.float32),
            'handcrafted': torch.tensor(handcrafted, dtype=torch.float32),
            'label': torch.tensor(int(patient_info[self.ci_col]), dtype=torch.long),
            'site': torch.tensor(self.site_map[s_id], dtype=torch.long)
        }
