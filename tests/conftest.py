import os, numpy as np, pandas as pd, pytest, mne

@pytest.fixture
def contrastive_data(tmp_path):
    # 1. Create Features CSV
    df = pd.DataFrame({
        'BidsFolder': ['P1', 'P2', 'P3', 'P4'],
        'SiteID': ['S1', 'S2', 'S1', 'S2'],
        'label': [1, 0, 1, 0],
        'F3-M2_slowing': [1.2, 0.8, 1.1, 0.9],
        'Arousal_Index': [15.0, 5.0, 12.0, 6.0],
        'F3-M2_rel_power_delta': [0.1, 0.2, 0.15, 0.25],
        'SWA_decay_ratio': [0.5, 0.6, 0.55, 0.65],
        'Transitions_Per_Hour': [2.0, 3.0, 2.5, 3.5]
    })
    feat_path = tmp_path / "features.csv"
    df.to_csv(feat_path, index=False)
    
    # 2. Create Signal Cache
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    for p_id in ['P1', 'P2', 'P3', 'P4']:
        s = np.random.randn(5, 11, 3000).astype(np.float32)
        np.save(cache_dir / f"{p_id}.npy", s)
    
    return str(feat_path), str(cache_dir)
