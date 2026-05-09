import os, numpy as np, pandas as pd, pytest, torch
from src.deep_dataset import SleepContrastiveDataset

@pytest.fixture
def contrastive_data(tmp_path):
    # 1. Create Features CSV
    df = pd.DataFrame({
        'BidsFolder': ['P1', 'P2'],
        'SiteID': ['S1', 'S1'],
        'label': [1, 0],
        'F3-M2_slowing': [1.2, 0.8],
        'Arousal_Index': [15.0, 5.0]
    })
    feat_path = tmp_path / "features.csv"
    df.to_csv(feat_path, index=False)
    
    # 2. Create Signal Cache
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    # (20 segments, 11 channels, 3000 time)
    s1 = np.random.randn(20, 11, 3000).astype(np.float32)
    s2 = np.random.randn(20, 11, 3000).astype(np.float32)
    np.save(cache_dir / "P1.npy", s1)
    np.save(cache_dir / "P2.npy", s2)
    
    return str(feat_path), str(cache_dir)

def test_contrastive_dataset(contrastive_data):
    feat_path, cache_dir = contrastive_data
    dataset = SleepContrastiveDataset(feat_path, cache_folder=cache_dir)
    
    assert len(dataset) == 2
    sample = dataset[0]
    
    assert 'signal' in sample
    assert 'features' in sample
    assert 'label' in sample
    
    assert sample['signal'].shape == (11, 3000)
    assert sample['features'].shape == (2,) # slowing and arousal
    assert sample['id'] == 'P1'

def test_dataset_signal_diversity(contrastive_data):
    """Verifies that random segments are picked from cache."""
    feat_path, cache_dir = contrastive_data
    dataset = SleepContrastiveDataset(feat_path, cache_folder=cache_dir)
    
    sample1 = dataset[0]
    sample2 = dataset[0]
    
    # Probabilistically they should be different segments
    assert not torch.equal(sample1['signal'], sample2['signal'])
