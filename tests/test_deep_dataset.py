import os
import numpy as np
import pandas as pd
import pytest
import mne
import torch
from src.deep_dataset import SleepDeepDataset

@pytest.fixture
def dummy_data(tmp_path):
    # 1. Create a dummy demographics.csv
    demo_data = {
        'SiteID': ['TEST_SITE', 'TEST_SITE'],
        'BDSPPatientID': ['P001', 'P002'],
        'SessionID': ['1', '1'],
        'Cognitive_Impairment': [0, 1]
    }
    demo_df = pd.DataFrame(demo_data)
    demo_path = tmp_path / "demographics.csv"
    demo_df.to_csv(demo_path, index=False)
    
    # 2. Create a dummy features.csv
    feat_data = {
        'BDSPPatientID': ['P001', 'P002'],
        'feat1': [0.5, 0.6],
        'feat2': [1.2, 1.3]
    }
    feat_df = pd.DataFrame(feat_data)
    feat_path = tmp_path / "features.csv"
    feat_df.to_csv(feat_path, index=False)
    
    # 3. Create dummy EDF files
    site_dir = tmp_path / "TEST_SITE"
    site_dir.mkdir()
    
    sfreq = 100
    ch_names = ['F3-M2', 'F4-M1', 'SPO2']
    ch_types = ['eeg', 'eeg', 'misc']
    info = mne.create_info(ch_names, sfreq, ch_types)
    
    for p_id in ['P001', 'P002']:
        data = np.random.randn(len(ch_names), sfreq * 60) # 60 seconds
        raw = mne.io.RawArray(data, info)
        edf_path = site_dir / f"{p_id}_ses-1.edf"
        mne.export.export_raw(str(edf_path), raw, fmt='edf', overwrite=True)
        
    return str(tmp_path), str(demo_path), str(feat_path)

def test_dataset_loading(dummy_data):
    data_dir, demo_path, feat_path = dummy_data
    
    dataset = SleepDeepDataset(
        data_folder=data_dir,
        demographics_file=demo_path,
        feature_file=feat_path,
        target_fs=100,
        epoch_sec=30
    )
    
    assert len(dataset) == 2
    
    sample = dataset[0]
    assert 'signal' in sample
    assert 'handcrafted' in sample
    assert 'label' in sample
    assert 'site' in sample
    
    # Signal should be (Channels, target_fs * epoch_sec)
    # Note: get_canonical_channels might return different channel counts based on its map
    # In our dummy, we have 2 matches for EEG canonicals ('F3-M2', 'F4-M1') and 'SPO2'
    # So it should return (3, 3000)
    assert sample['signal'].shape == (3, 3000)
    assert sample['handcrafted'].shape == (2,) # feat1, feat2
    assert sample['label'] == 0
    assert sample['site'] == 0

def test_dataset_random_epoch(dummy_data):
    data_dir, demo_path, feat_path = dummy_data
    dataset = SleepDeepDataset(data_dir, demo_path, feat_path)
    
    sample1 = dataset[0]
    sample2 = dataset[0]
    
    # Random epoch start should likely be different (though not guaranteed)
    # But since we random in __getitem__, let's just check they are valid
    assert not torch.equal(sample1['signal'], sample2['signal'])
