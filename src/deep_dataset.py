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
    def __init__(self, feature_file, cache_folder=None, transformers=None):
        """
        Args:
            feature_file (str): CSV containing biomarkers.
            cache_folder (str): Directory containing .npy signal segments.
        """
        self.df = pd.read_csv(feature_file).fillna(0)
        self.cache_folder = cache_folder
        
        # 1. Standardize Labels
        self.label_col = 'Cognitive_Impairment' if 'Cognitive_Impairment' in self.df.columns else ('label' if 'label' in self.df.columns else None)
        if self.label_col:
            self.df = self.df[self.df[self.label_col].isin([0, 1, True, False, 'True', 'False', '1', '0'])].copy()
            self.df[self.label_col] = self.df[self.label_col].apply(lambda x: 1 if str(x).strip().lower() in ['true', '1', '1.0'] else 0)
        
        # 2. Setup IDs
        self.id_col = 'BidsFolder' if 'BidsFolder' in self.df.columns else ('BDSPPatientID' if 'BDSPPatientID' in self.df.columns else 'PatientID')
        self.ids = self.df[self.id_col].values
        
        # 3. Tabular Feature Stream (Handcrafted Expert)
        X_raw = self.df.select_dtypes(include=[np.number])
        # Force Clean Biology patterns
        patterns = ["rel_power", "slowing", "Arousal_Index", "SWA_decay_ratio", "Transitions_Per_Hour"]
        self.feature_names = [c for c in X_raw.columns if any(p in c for p in patterns)]
        self.X_pruned = X_raw[self.feature_names]
        
        # Site-Wise Quantile Normalization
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

        # Means/Stds for inference fallback
        self.means = self.X_pruned.mean()
        self.stds = self.X_pruned.std() + 1e-6
        
        self.y = self.df[self.label_col].values if self.label_col else None
        self.site_map = {site: i for i, site in enumerate(self.df['SiteID'].unique())}
        self.sites = self.df["SiteID"].map(self.site_map).values
        self.n_sites = len(self.site_map)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        b_folder = self.ids[idx]
        
        # --- Modality 1: Handcrafted Features ---
        h_feats = torch.tensor(self.X_norm[idx], dtype=torch.float32)
        
        # --- Modality 2: Raw Signal (from Cache) ---
        signal = torch.zeros((11, 3000)) # Default zero-filled
        if self.cache_folder:
            cache_path = os.path.join(self.cache_folder, f"{b_folder}.npy")
            if os.path.exists(cache_path):
                segments = np.load(cache_path)
                # Pick a random segment to ensure temporal diversity
                epoch = segments[np.random.randint(len(segments))]
                # Normalize waveform
                epoch = np.nan_to_num(epoch, nan=0.0)
                std = np.std(epoch)
                if std > 1e-6: epoch = (epoch - np.mean(epoch)) / std
                else: epoch = epoch - np.mean(epoch)
                signal = torch.tensor(epoch, dtype=torch.float32)

        return {
            'signal': signal,
            'features': h_feats,
            'label': torch.tensor(self.y[idx], dtype=torch.long) if self.y is not None else torch.tensor(-1),
            'site': torch.tensor(self.sites[idx], dtype=torch.long),
            'id': b_folder
        }

# Maintain legacy class for compatibility during transition
SleepTabularDataset = SleepContrastiveDataset
