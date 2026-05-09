"""
MIT License
Copyright (c) 2026
Dual-Modality Contrastive Dataset.
Provides both raw PSG waveforms and handcrafted biomarkers for CLIP-style alignment.
"""
import os, pandas as pd, numpy as np, torch, re
from torch.utils.data import Dataset
from sklearn.preprocessing import QuantileTransformer

class SleepContrastiveDataset(Dataset):
    # Canonical Physiological Bus Slots (11 Channels)
    CANONICAL_SLOTS = {
        'F3-M2': 0, 'F4-M1': 1, 'C3-M2': 2, 'C4-M1': 3, 'O1-M2': 4, 'O2-M1': 5,
        'SPO2': 6, 'RESP_THORAX': 7, 'RESP_ABDOMEN': 8, 'RESP_AIRFLOW': 9,
        'ECG': 10
    }

    @staticmethod
    def match_channel(target_name, channel_list):
        """Standardizes signal mapping and performs differential synthesis if needed."""
        clean_list = [re.sub(r'[^A-Z0-9]', '', ch.upper()) for ch in channel_list]
        aliases = {
            'F3': ['F3', 'EEGF3', 'F3REF'], 'F4': ['F4', 'EEGF4', 'F4REF'],
            'C3': ['C3', 'EEGC3', 'C3REF'], 'C4': ['C4', 'EEGC4', 'C4REF'],
            'O1': ['O1', 'EEGO1', 'O1REF'], 'O2': ['O2', 'EEGO2', 'O2REF'],
            'M1': ['M1', 'A1', 'EEGM1', 'EEGA1', 'REF'], 'M2': ['M2', 'A2', 'EEGM2', 'EEGA2', 'REF'],
            'SPO2': ['SPO2', 'SAO2', 'SPO2%', 'SAO2%', 'OXYGEN', 'OXIMETER'],
            'RESP_THORAX': ['THORAX', 'CHEST', 'CHESTEFFORT', 'THORAXEFFORT', 'THO'],
            'RESP_ABDOMEN': ['ABDOMEN', 'ABD', 'ABDEFFORT', 'ABDOMINAL', 'ABDO'],
            'RESP_AIRFLOW': ['AIRFLOW', 'FLOW', 'NASAL', 'NPT', 'THERMISTOR', 'THERM', 'CFLOW'],
            'ECG': ['ECG', 'EKG', 'ECGAVG', 'EKGAVG', 'HEART']
        }
        target_no_hyphen = re.sub(r'[^A-Z0-9]', '', target_name.upper())
        if target_no_hyphen in clean_list:
            return channel_list[clean_list.index(target_no_hyphen)]
        if target_name in aliases:
            for alias in aliases[target_name]:
                if alias in clean_list: return channel_list[clean_list.index(alias)]
        return None

    def __init__(self, feature_file, cache_folder=None, transformers=None):
        self.df = pd.read_csv(feature_file).fillna(0)
        self.cache_folder = cache_folder
        self.label_col = 'Cognitive_Impairment' if 'Cognitive_Impairment' in self.df.columns else ('label' if 'label' in self.df.columns else None)
        if self.label_col:
            self.df = self.df[self.df[self.label_col].isin([0, 1, True, False, 'True', 'False', '1', '0'])].copy()
            self.df[self.label_col] = self.df[self.label_col].apply(lambda x: 1 if str(x).strip().lower() in ['true', '1', '1.0'] else 0)
        self.id_col = 'BidsFolder' if 'BidsFolder' in self.df.columns else ('BDSPPatientID' if 'BDSPPatientID' in self.df.columns else 'PatientID')
        self.ids = self.df[self.id_col].values
        X_raw = self.df.select_dtypes(include=[np.number])
        patterns = ["rel_power", "slowing", "Arousal_Index", "SWA_decay_ratio", "Transitions_Per_Hour"]
        self.feature_names = [c for c in X_raw.columns if any(p in c for p in patterns)]
        self.X_pruned = X_raw[self.feature_names]
        self.transformers = transformers if transformers else {}
        self.X_norm = np.zeros_like(self.X_pruned.values, dtype=np.float32)
        for site in self.df['SiteID'].unique():
            mask = (self.df['SiteID'] == site).values
            site_data = self.X_pruned.values[mask]
            if site not in self.transformers:
                qt = QuantileTransformer(output_distribution='normal', n_quantiles=min(len(site_data), 100), random_state=42)
                qt.fit(site_data)
                self.transformers[site] = qt
            self.X_norm[mask] = self.transformers[site].transform(site_data)
        self.means = self.X_pruned.mean()
        self.stds = self.X_pruned.std() + 1e-6
        self.y = self.df[self.label_col].values if self.label_col else None
        self.site_map = {site: i for i, site in enumerate(self.df['SiteID'].unique())}
        self.sites = self.df['SiteID'].map(self.site_map).values
        self.n_sites = len(self.site_map)

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        b_folder = self.ids[idx]
        h_feats = torch.tensor(self.X_norm[idx], dtype=torch.float32)
        signal = torch.zeros((11, 3000))
        if self.cache_folder:
            cache_path = os.path.join(self.cache_folder, f"{b_folder}.npy")
            if os.path.exists(cache_path):
                segments = np.load(cache_path)
                epoch = segments[np.random.randint(len(segments))]
                epoch = np.nan_to_num(epoch, nan=0.0)
                std = np.std(epoch)
                if std > 1e-6: epoch = (epoch - np.mean(epoch)) / std
                else: epoch = epoch - np.mean(epoch)
                signal = torch.tensor(epoch, dtype=torch.float32)
        return {
            'signal': signal, 'features': h_feats, 'id': b_folder,
            'label': torch.tensor(self.y[idx], dtype=torch.long) if self.y is not None else torch.tensor(-1),
            'site': torch.tensor(self.sites[idx], dtype=torch.long)
        }
