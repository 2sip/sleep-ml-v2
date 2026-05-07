import os
import numpy as np
import pandas as pd
import pytest
import mne

@pytest.fixture
def dummy_data(tmp_path):
    demo_data = {
        'SiteID': ['SITE_A', 'SITE_B', 'SITE_A', 'SITE_B'],
        'BDSPPatientID': ['101', '102', '103', '104'],
        'BidsFolder': ['sub-SITE_A101', 'sub-SITE_B102', 'sub-SITE_A103', 'sub-SITE_B104'],
        'SessionID': ['1', '1', '1', '1'],
        'Cognitive_Impairment': [0, 1, 0, 1],
        'Age': [70, 75, 80, 85],
        'Sex': ['M', 'F', 'M', 'F'],
        'Race': ['White', 'White', 'Black', 'Black'],
        'Ethnicity': ['Non-Hispanic', 'Non-Hispanic', 'Non-Hispanic', 'Non-Hispanic'],
        'BMI': [25, 26, 27, 28]
    }
    pd.DataFrame(demo_data).to_csv(tmp_path / "demographics.csv", index=False)
    
    for site in ['SITE_A', 'SITE_B']:
        site_dir = tmp_path / site
        site_dir.mkdir(exist_ok=True)
        sfreq = 100
        ch_names = ['F3-M2', 'F4-M1', 'SPO2']
        info = mne.create_info(ch_names, sfreq, ['eeg', 'eeg', 'misc'])
        for b_folder in [b for b, s in zip(demo_data['BidsFolder'], demo_data['SiteID']) if s == site]:
            t = np.linspace(0, 60, sfreq * 60)
            data = np.array([np.sin(2*np.pi*10*t), np.sin(2*np.pi*20*t), np.ones_like(t)*98])
            raw = mne.io.RawArray(data, info)
            mne.export.export_raw(str(site_dir / f"{b_folder}_ses-1.edf"), raw, fmt='edf', overwrite=True)
            
    return str(tmp_path), str(tmp_path / "demographics.csv"), None
