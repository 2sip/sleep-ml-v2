import pandas as pd
import numpy as np
import pytest
import torch
from src.deep_dataset import SleepTabularDataset

@pytest.fixture
def dummy_csv(tmp_path):
    df = pd.DataFrame({
        'BidsFolder': ['P1', 'P2', 'P3'],
        'SiteID': ['S1', 'S2', 'S1'],
        'Cognitive_Impairment': [True, False, True],
        'Age': [70, 75, 80],
        'Arousal_Index': [15.2, 5.4, 22.1],
        'Beta_Power': [0.1, 0.2, 0.15]
    })
    path = tmp_path / "features.csv"
    df.to_csv(path, index=False)
    return str(path)

def test_tabular_dataset_loading(dummy_csv):
    dataset = SleepTabularDataset(dummy_csv)
    
    assert len(dataset) == 3
    assert dataset.n_sites == 2
    assert len(dataset.feature_names) == 3 # Age, Arousal_Index, Beta_Power
    
    sample = dataset[0]
    assert sample['features'].shape == (3,)
    assert sample['label'] == 1
    assert sample['site'] == 0
    
    # Check normalization (first sample Age 70 vs mean 75)
    # Mean=75, Std=5.0. 70 -> (70-75)/5 = -1.0
    assert torch.isclose(sample['features'][0], torch.tensor(-1.0), atol=1e-3)
