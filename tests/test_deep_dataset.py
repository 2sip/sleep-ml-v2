import os
import numpy as np
import pandas as pd
import pytest
import mne
import torch
from src.deep_dataset import SleepDeepDataset

def test_dataset_loading(dummy_data):
    data_dir, demo_path, feat_path = dummy_data
    
    dataset = SleepDeepDataset(
        data_folder=data_dir,
        demographics_file=demo_path,
        feature_file=feat_path,
        target_fs=100,
        epoch_sec=30
    )
    
    # 4 patients in new conftest
    assert len(dataset) == 4
    
    sample = dataset[0]
    assert 'signal' in sample
    assert 'handcrafted' in sample
    assert 'label' in sample
    assert 'site' in sample
    
    # Signal should be (Channels, target_fs * epoch_sec)
    # Slots: F3, F4, S0P2, etc. Total 13 in bus.
    assert sample['signal'].shape == (13, 3000)
    assert sample['handcrafted'].shape == (1,) # only feat1 in new conftest
    
def test_dataset_random_epoch(dummy_data):
    data_dir, demo_path, feat_path = dummy_data
    dataset = SleepDeepDataset(data_dir, demo_path, feat_path)
    
    sample1 = dataset[0]
    sample2 = dataset[0]
    assert not torch.equal(sample1['signal'], sample2['signal'])
