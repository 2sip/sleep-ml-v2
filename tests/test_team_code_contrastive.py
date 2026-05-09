import os, shutil, pytest, torch, numpy as np, pandas as pd, mne
from team_code import train_model, load_model, run_model

def test_team_code_contrastive_e2e(contrastive_data, tmp_path):
    feat_path_raw, cache_dir_raw = contrastive_data
    challenge_data = tmp_path / "challenge_data"
    physio_dir = challenge_data / "physiological_data"
    algo_dir = challenge_data / "algorithmic_annotations"
    physio_dir.mkdir(parents=True)
    algo_dir.mkdir(parents=True)
    
    demo_df = pd.DataFrame({
        'BDSPPatientID': [1, 2, 3, 4],
        'SiteID': ['S1', 'S2', 'S1', 'S2'],
        'BidsFolder': ['P1', 'P2', 'P3', 'P4'],
        'SessionID': ['1', '1', '1', '1'],
        'Cognitive_Impairment': [True, False, True, False]
    })
    demo_df.to_csv(challenge_data / "demographics.csv", index=False)
    
    for site in ['S1', 'S2']:
        (physio_dir / site).mkdir()
        (algo_dir / site).mkdir()
        for p_id in [p for p, s in zip(['P1', 'P2', 'P3', 'P4'], ['S1', 'S2', 'S1', 'S2']) if s == site]:
            info = mne.create_info(['F3-M2'], 100, ['eeg'])
            raw = mne.io.RawArray(np.random.randn(1, 100*30), info)
            mne.export.export_raw(str(physio_dir / site / f"{p_id}_ses-1.edf"), raw, fmt='edf', overwrite=True)

    model_dir = tmp_path / "final_model"
    train_model(str(challenge_data), str(model_dir), verbose=False)
    
    assert (model_dir / "contrastive_model.pt").exists()
    assert (model_dir / "gbdt.sav").exists()
    
    model_dict = load_model(str(model_dir), verbose=False)
    record = {
        'SiteID': 'S1',
        'BidsFolder': 'P1',
        'SessionID': '1'
    }
    
    binary, prob = run_model(model_dict, record, str(challenge_data), verbose=False)
    assert isinstance(binary, (bool, np.bool_))
    assert 0.0 <= prob <= 1.0
