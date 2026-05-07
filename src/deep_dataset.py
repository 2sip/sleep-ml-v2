"""
MIT License
Copyright (c) 2026
Tabular Dataset for Deep Feature Mixer.
Loads pre-extracted biomarkers and provides them for deep interaction learning.
"""
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset

class SleepTabularDataset(Dataset):
    def __init__(self, feature_file, demographics_file=None):
        """
        Args:
            feature_file (str): Path to the CSV containing all biomarkers (Spectral + CAISR).
            demographics_file (str): Optional path to demographics to filter or augment.
        """
        self.df = pd.read_csv(feature_file).fillna(0)
        
        # Determine Label Column
        self.label_col = 'Cognitive_Impairment' if 'Cognitive_Impairment' in self.df.columns else ('label' if 'label' in self.df.columns else None)
        
        # Standardize Labels
        if self.label_col:
            self.df = self.df[self.df[self.label_col].isin([0, 1, True, False, 'True', 'False', '1', '0'])].copy()
            self.df[self.label_col] = self.df[self.label_col].apply(lambda x: 1 if str(x).strip().lower() in ['true', '1', '1.0'] else 0)
        
        # Site Map for DANN
        self.site_map = {site: i for i, site in enumerate(self.df['SiteID'].unique())}
        self.n_sites = len(self.site_map)
        
        # Feature Selection: Drop non-numeric metadata
        self.meta_cols = ['BDSPPatientID', 'BidsFolder', 'SessionID', 'SiteID', 'CreationTime', 
                         'Time_to_Event', 'Last_Known_Visit_Date', 'Time_to_Last_Visit', self.label_col]
        
        self.X_df = self.df.drop(columns=[c for c in self.meta_cols if c in self.df.columns], errors='ignore')
        self.X_df = self.X_df.select_dtypes(include=[np.number])
        
        # Store feature names for reindexing at inference
        self.feature_names = self.X_df.columns.tolist()
        
        # Normalization: Z-score (Tabular is stable)
        self.means = self.X_df.mean()
        self.stds = self.X_df.std() + 1e-6
        self.X_norm = ((self.X_df - self.means) / self.stds).values.astype(np.float32)
        self.y = self.df[self.label_col].values if self.label_col else None
        self.sites = self.df['SiteID'].map(self.site_map).values

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        sample = {
            'features': torch.tensor(self.X_norm[idx], dtype=torch.float32),
            'site': torch.tensor(self.sites[idx], dtype=torch.long)
        }
        if self.y is not None:
            sample['label'] = torch.tensor(self.y[idx], dtype=torch.long)
        return sample
