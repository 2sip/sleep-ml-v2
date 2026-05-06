import os
import numpy as np
import pandas as pd
import pytest
import mne

@pytest.fixture
def dummy_data(tmp_path):
    demo_data = {
        'SiteID': ['SITE_A', 'SITE_B', 'SITE_A', 'SITE_B'],
        'BDSPPatientID': ['P001', 'P002', 'P003', 'P004'],
        'BidsFolder': ['P001', 'P002', 'P003', 'P004'],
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
        for p_id in [p for p, s in zip(['P001', 'P002', 'P003', 'P004'], ['SITE_A', 'SITE_B', 'SITE_A', 'SITE_B']) if s == site]:
            # Use sine waves to ensure non-zero power and stable stats
            t = np.linspace(0, 60, sfreq * 60)
            data = np.array([np.sin(2*np.pi*10*t), np.sin(2*np.pi*20*t), np.ones_like(t)*98])
            raw = mne.io.RawArray(data, info)
            mne.export.export_raw(str(site_dir / f"{p_id}_ses-1.edf"), raw, fmt='edf', overwrite=True)
            
    return str(tmp_path), str(tmp_path / "demographics.csv"), None
