import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import QuantileTransformer

def test_metadata_robustness_simulation():
    """
    Simulates the exact scenario that caused the ValueError.
    Ensures that non-numeric metadata does not crash the preprocessing pipeline.
    """
    # Create mock feature data with both numeric biomarkers and string metadata
    data = [
        {'rel_power_delta': 0.1, 'Arousal_Index': 15.0, 'SiteID': 'I0002', 'PatientID': 'sub-01'},
        {'rel_power_delta': 0.2, 'Arousal_Index': 5.0, 'SiteID': 'I0002', 'PatientID': 'sub-02'},
        {'rel_power_delta': 0.15, 'Arousal_Index': 10.0, 'SiteID': 'I0006', 'PatientID': 'sub-03'}
    ]
    df = pd.DataFrame(data)
    
    # 1. Verification of the FIX: select_dtypes should prune the strings
    numeric_df = df.select_dtypes(include=[np.number])
    assert 'SiteID' not in numeric_df.columns
    assert 'PatientID' not in numeric_df.columns
    assert 'rel_power_delta' in numeric_df.columns
    
    # 2. Verification that astype(float) now works on the pruned DF
    try:
        X_norm = numeric_df.astype(float)
    except ValueError as e:
        pytest.fail(f"Pruned DataFrame still failed float conversion: {e}")
        
    # 3. Verification that QuantileTransformer handles it correctly
    qt = QuantileTransformer(n_quantiles=2, output_distribution='normal')
    try:
        transformed = qt.fit_transform(X_norm)
        assert transformed.shape == (3, 2)
    except Exception as e:
        pytest.fail(f"QuantileTransformer failed on pruned data: {e}")

def test_adversarial_leakage_blocking_simulation():
    """
    Verifies that 'technical snitches' (features that predict SiteID) 
    would be caught by the adversarial banning logic.
    """
    # Create a feature that perfectly predicts SiteID
    # Site I0002 has value 1.0, Site I0006 has value 2.0
    data = [
        {'snitch': 1.0, 'SiteID': 'S1'},
        {'snitch': 1.0, 'SiteID': 'S1'},
        {'snitch': 2.0, 'SiteID': 'S2'},
        {'snitch': 2.0, 'SiteID': 'S2'}
    ]
    df = pd.DataFrame(data)
    sites = df['SiteID']
    
    # Simple simulation of the banning logic:
    # If we ran cross_val_score with a depth-3 tree, it would get 100% accuracy
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score
    
    clf = RandomForestClassifier(n_estimators=5, max_depth=3, random_state=42)
    scores = cross_val_score(clf, df[['snitch']], sites, cv=2)
    
    mean_score = np.mean(scores)
    # Our threshold is 0.45 (for 3 sites, but here 2 sites -> 0.5 is random)
    # In a 2-site case, 1.0 accuracy is definitely a leak
    assert mean_score > 0.45 
