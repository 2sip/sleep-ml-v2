import os
import numpy as np
import pandas as pd
import pytest
import mne

@pytest.fixture
def dummy_data(tmp_path):
    # 1. Create a dummy demographics.csv
    demo_data = {
        'SiteID': ['SITE_A', 'SITE_B', 'SITE_A', 'SITE_B'],
        'BDSPPatientID': ['P001', 'P002', 'P003', 'P004'],
        'SessionID': ['1', '1', '1', '1'],
        'Cognitive_Impairment': [0, 1, 0, 1]
    }
    demo_df = pd.DataFrame(demo_data)
    demo_path = tmp_path / "demographics.csv"
    demo_df.to_csv(demo_path, index=False)
    
    # 2. Create a dummy features.csv
    feat_data = {
        'BDSPPatientID': ['P001', 'P002', 'P003', 'P004'],
        'feat1': [0.5, 0.6, 0.7, 0.8]
    }
    feat_df = pd.DataFrame(feat_data)
    feat_path = tmp_path / "features.csv"
    feat_df.to_csv(feat_path, index=False)
    
    # 3. Create dummy EDF files
    for site in ['SITE_A', 'SITE_B']:
        site_dir = tmp_path / site
        site_dir.mkdir(exist_ok=True)
        
        sfreq = 100
        ch_names = ['F3-M2', 'F4-M1', 'SPO2']
        info = mne.create_info(ch_names, sfreq, ['eeg']*3)
        
        for p_id in [p for p, s in zip(['P001', 'P002', 'P003', 'P004'], ['SITE_A', 'SITE_B', 'SITE_A', 'SITE_B']) if s == site]:
            data = np.random.randn(len(ch_names), sfreq * 60)
            raw = mne.io.RawArray(data, info)
            edf_path = site_dir / f"{p_id}_ses-1.edf"
            mne.export.export_raw(str(edf_path), raw, fmt='edf', overwrite=True)
            
    return str(tmp_path), str(demo_path), str(feat_path)
