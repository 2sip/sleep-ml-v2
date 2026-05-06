import os
import shutil
import pytest
import torch
from team_code import train_model, load_model, run_model

def test_team_code_hybrid_e2e(dummy_data, tmp_path):
    data_dir_raw, demo_path, feat_path = dummy_data
    
    # 1. Setup Challenge-style directory structure
    challenge_data = tmp_path / "challenge_data"
    physio_dir = challenge_data / "physiological_data"
    algo_dir = challenge_data / "algorithmic_annotations"
    
    physio_dir.mkdir(parents=True)
    algo_dir.mkdir(parents=True)
    
    # Move dummy EDFs into the challenge structure
    for site in ['SITE_A', 'SITE_B']:
        shutil.copytree(os.path.join(data_dir_raw, site), physio_dir / site)
        (algo_dir / site).mkdir()
        
    # Copy demographics
    shutil.copy(demo_path, challenge_data / "demographics.csv")
    
    model_dir = tmp_path / "final_model"
    
    # 2. Test Training
    train_model(str(challenge_data), str(model_dir), verbose=False)
    
    assert (model_dir / "hybrid_model.pt").exists()
    assert (model_dir / "gbdt_baseline.sav").exists()
    
    # 3. Test Loading
    model_dict = load_model(str(model_dir), verbose=False)
    assert 'hybrid' in model_dict
    assert 'gbdt' in model_dict
    
    # 4. Test Inference
    # Use keys matching BIDS standard columns
    record = {
        'BidsFolder': 'P001',
        'SiteID': 'SITE_A',
        'SessionID': '1'
    }
    
    binary, prob = run_model(model_dict, record, str(challenge_data), verbose=False)
    assert isinstance(binary, bool)
    assert 0.0 <= prob <= 1.0
