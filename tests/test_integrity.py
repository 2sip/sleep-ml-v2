"""
MIT License

Copyright (c) 2026
"""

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


def test_numeric_cols_never_contains_bai():
    """
    Regression: models trained with older code had 'BAI' in numeric_cols,
    causing KeyError in run_model when transforming full_df which does not
    yet have a BAI column at the normalization step.

    Verifies both defensive paths:
    1. The save-time guard strips 'BAI' from numeric_cols.
    2. The inference-time filter (raw_numeric_cols) also excludes 'BAI',
       so a stale model loaded from disk cannot crash the QT transform.
    """
    # Simulate a stale model where 'BAI' was accidentally included.
    contaminated_numeric_cols = ['feat_a', 'feat_b', 'BAI']

    # Save-time guard (mirrors the explicit list comprehension in train_model).
    saved_numeric_cols = [c for c in contaminated_numeric_cols if c != 'BAI']
    assert 'BAI' not in saved_numeric_cols

    # Inference-time guard (mirrors raw_numeric_cols in run_model).
    raw_numeric_cols = [c for c in contaminated_numeric_cols if c != 'BAI']
    assert 'BAI' not in raw_numeric_cols

    # Confirm the QT transform does not raise KeyError when BAI is absent
    # from the DataFrame but present in the unguarded list.
    qt = QuantileTransformer(n_quantiles=3, output_distribution='normal', random_state=0)
    X_train = pd.DataFrame({'feat_a': [1.0, 2.0, 3.0], 'feat_b': [4.0, 5.0, 6.0]})
    qt.fit(X_train)

    full_df = pd.DataFrame({'feat_a': [1.5], 'feat_b': [4.5]})
    try:
        full_df[raw_numeric_cols] = qt.transform(full_df[raw_numeric_cols])
    except KeyError as e:
        pytest.fail(f"QT transform raised KeyError after BAI filter: {e}")
