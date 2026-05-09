"""
MIT License
Copyright (c) 2026
Tabular Dataset for Deep Feature Mixer with 'Clean Biology' Filtering.
"""
import os, pandas as pd, numpy as np, torch, re
from torch.utils.data import Dataset
from sklearn.preprocessing import QuantileTransformer

class SleepTabularDataset(Dataset):
    def __init__(self, feature_file, transformers=None):
        self.df = pd.read_csv(feature_file).fillna(0)
        self.label_col = 'Cognitive_Impairment' if 'Cognitive_Impairment' in self.df.columns else ('label' if 'label' in self.df.columns else None)
        if self.label_col:
            self.df = self.df[self.df[self.label_col].isin([0, 1, True, False, 'True', 'False', '1', '0'])].copy()
            self.df[self.label_col] = self.df[self.label_col].apply(lambda x: 1 if str(x).strip().lower() in ['true', '1', '1.0'] else 0)
        
        self.site_map = {site: i for i, site in enumerate(self.df['SiteID'].unique())}
        self.n_sites = len(self.site_map)
        
        X_raw = self.df.select_dtypes(include=[np.number])
        
        # [CLEAN BIOLOGY] Filter for robust markers only
        if os.environ.get("CLEAN_BIOLOGY") == "1":
            patterns = ["rel_power", "slowing", "Arousal_Index", "SWA_decay_ratio", "Transitions_Per_Hour"]
            self.feature_names = [c for c in X_raw.columns if any(p in c for p in patterns)]
            print(f"[CLEAN BIOLOGY ACTIVE] Restricting input to {len(self.feature_names)} biological features.")
        else:
            self.banned_features = [c for c in X_raw.columns if 'SPO2_mean' in c or 'RESP_rate' in c or 'BMI' in c or 'Age' in c]
            X_raw = X_raw.drop(columns=self.banned_features, errors='ignore')
            self.feature_names = [c for c in X_raw.columns if c not in ['BDSPPatientID', 'BidsFolder', 'SessionID', 'SiteID', 'CreationTime', 'Time_to_Event', 'Last_Known_Visit_Date', 'Time_to_Last_Visit', 'label', 'Cognitive_Impairment']]

        self.X_pruned = X_raw[self.feature_names]
        
        self.transformers = transformers if transformers else {}
        self.X_blinded = np.zeros_like(self.X_pruned.values, dtype=np.float32)
        for site in self.df['SiteID'].unique():
            mask = (self.df['SiteID'] == site).values
            site_data = self.X_pruned.values[mask]
            if site not in self.transformers:
                qt = QuantileTransformer(output_distribution='normal', n_quantiles=min(len(site_data), 100), random_state=42)
                qt.fit(site_data)
                self.transformers[site] = qt
            self.X_blinded[mask] = self.transformers[site].transform(site_data)

        self.means = self.X_pruned.mean()
        self.stds = self.X_pruned.std() + 1e-6
        self.y = self.df[self.label_col].values if self.label_col else None
        self.sites = self.df['SiteID'].map(self.site_map).values

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        return {
            'features': torch.tensor(self.X_blinded[idx], dtype=torch.float32),
            'site': torch.tensor(self.sites[idx], dtype=torch.long),
            'label': torch.tensor(self.y[idx], dtype=torch.long) if self.y is not None else torch.tensor(-1)
        }
