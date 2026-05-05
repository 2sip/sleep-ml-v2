"""
MIT License

Copyright (c) 2026

Custom PyTorch Dataset for Deep Expert Fusion.
Handles lazy-loading of EDF files, canonical signal synthesis, 
and integration with handcrafted features.
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import mne
from .preprocess import get_canonical_channels, apply_filters

class SleepDeepDataset(Dataset):
    def __init__(self, data_folder, demographics_file, feature_file=None, transform=None, target_fs=100, epoch_sec=30):
        """
        Args:
            data_folder (str): Path to the physiological_data directory.
            demographics_file (str): Path to demographics.csv.
            feature_file (str): Optional path to pre-calculated features.csv (v19 features).
            transform (callable): Optional transform to be applied on a sample.
        """
        self.data_folder = data_folder
        self.demographics = pd.read_csv(demographics_file)
        # Filter for patients with valid CI labels
        self.demographics = self.demographics[self.demographics['Cognitive_Impairment'].isin([0, 1])].reset_index(drop=True)
        
        self.feature_df = None
        if feature_file and os.path.exists(feature_file):
            self.feature_df = pd.read_csv(feature_file)
            # Ensure index matches demographics PatientID (BDSPPatientID)
            # Check if BDSPPatientID exists, otherwise use PatientID
            id_col = 'BDSPPatientID' if 'BDSPPatientID' in self.feature_df.columns else 'PatientID'
            self.feature_df = self.feature_df.set_index(id_col)
            # Select only numeric columns for handcrafted features
            self.feature_df = self.feature_df.select_dtypes(include=[np.number])
            
        self.transform = transform
        self.target_fs = target_fs
        self.epoch_len = int(target_fs * epoch_sec)
        
        # Site ID mapping for DANN
        self.site_map = {site: i for i, site in enumerate(self.demographics['SiteID'].unique())}
        self.n_sites = len(self.site_map)

    def __len__(self):
        return len(self.demographics)

    def _load_raw_data(self, patient_info):
        p_id = patient_info['BDSPPatientID']
        s_id = patient_info['SiteID']
        ses_id = patient_info['SessionID']
        
        # Construct BIDS-style path
        edf_path = os.path.join(self.data_folder, s_id, f"{p_id}_ses-{ses_id}.edf")
        
        if not os.path.exists(edf_path):
            # Try alternate path without session in filename
            edf_path = os.path.join(self.data_folder, s_id, f"{p_id}.edf")
            if not os.path.exists(edf_path):
                raise FileNotFoundError(f"EDF not found for patient {p_id}")
            
        raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
        
        # Standardize channels
        data, ch_names = get_canonical_channels(raw)
        
        if data is None:
            # Fallback if no canonicals found (rare in v19 pipeline)
            raw.resample(self.target_fs)
            data = raw.get_data()
            ch_names = [ch.upper() for ch in raw.ch_names]
        else:
            # Build new array with standardized channels and resample
            info = mne.create_info(ch_names=ch_names, sfreq=raw.info['sfreq'], ch_types='eeg')
            raw_std = mne.io.RawArray(data, info, verbose=False)
            raw_std.resample(self.target_fs)
            data = raw_std.get_data()

        # Apply clinical filters
        for i, ch_name in enumerate(ch_names):
            if any(eeg in ch_name for eeg in ['F3', 'F4', 'C3', 'C4', 'O1', 'O2']):
                data[i] = apply_filters(data[i], self.target_fs, 'EEG')
            elif 'RESP' in ch_name:
                data[i] = apply_filters(data[i], self.target_fs, 'RESP')
            elif 'EKG' in ch_name or 'ECG' in ch_name:
                data[i] = apply_filters(data[i], self.target_fs, 'ECG')
            elif 'EMG' in ch_name or 'CHIN' in ch_name:
                data[i] = apply_filters(data[i], self.target_fs, 'EMG')
                
        return data, ch_names

    def __getitem__(self, idx):
        patient_info = self.demographics.iloc[idx]
        p_id = patient_info['BDSPPatientID']
        
        # 1. Load and Preprocess Raw Signal
        try:
            data, ch_names = self._load_raw_data(patient_info)
        except Exception as e:
            # In case of error, try next sample
            return self.__getitem__((idx + 1) % len(self))

        # 2. Extract random 30s epoch for Signal Expert
        total_samples = data.shape[1]
        if total_samples > self.epoch_len:
            start = np.random.randint(0, total_samples - self.epoch_len)
            epoch = data[:, start:start+self.epoch_len]
        else:
            # Pad if too short
            epoch = np.pad(data, ((0, 0), (0, self.epoch_len - total_samples)), mode='constant')
            
        # 3. Get Handcrafted features (Expert Expert)
        if self.feature_df is not None and p_id in self.feature_df.index:
            # If multiple sessions, take the first or specific one? 
            # Simplified for now: just take values
            handcrafted = self.feature_df.loc[p_id].values
            if len(handcrafted.shape) > 1: handcrafted = handcrafted[0]
            handcrafted = handcrafted.astype(np.float32)
        else:
            # Placeholder size (e.g., 47 for v19)
            handcrafted = np.zeros(47, dtype=np.float32)

        # 4. Labels
        label = int(patient_info['Cognitive_Impairment'])
        site_label = self.site_map[patient_info['SiteID']]
        
        sample = {
            'signal': torch.tensor(epoch, dtype=torch.float32),
            'handcrafted': torch.tensor(handcrafted, dtype=torch.float32),
            'label': torch.tensor(label, dtype=torch.long),
            'site': torch.tensor(site_label, dtype=torch.long)
        }
        
        if self.transform:
            sample = self.transform(sample)
            
        return sample
