"""
MIT License

Copyright (c) 2026
"""

import unittest
import numpy as np
import pandas as pd
import os


# Survival and identity columns that must never reach the model.
FORBIDDEN_COLS = {
    'Time_to_Event', 'Time_to_Last_Visit', 'Cognitive_Impairment',
    'BidsFolder', 'BDSPPatientID', 'SiteID', 'SessionID',
    'CreationTime', 'Last_Known_Visit_Date',
}

# Minimal demographics dict mirroring a real demographics.csv row.
DEMO_WITH_LEAKY_COLS = {
    'SiteID':                'I0002',
    'BDSPPatientID':         'P001',
    'CreationTime':          '2020-01-01',
    'BidsFolder':            'sub-001',
    'SessionID':             1,
    'Age':                   65.0,
    'Sex':                   'Male',
    'Race':                  'White',
    'Ethnicity':             'Not Hispanic',
    'BMI':                   28.0,
    'Time_to_Event':         2.5,        # survival variable — encodes label
    'Time_to_Last_Visit':    7.5,        # second survival variable
    'Cognitive_Impairment':  True,       # the label itself
    'Last_Known_Visit_Date': '2024-01-01',
}


class TestLeakage(unittest.TestCase):

    def test_extract_demographic_features_no_forbidden_keys(self):
        """extract_demographic_features must not return any forbidden column."""
        from src.features import extract_demographic_features

        feats = extract_demographic_features(DEMO_WITH_LEAKY_COLS)

        for col in FORBIDDEN_COLS:
            self.assertNotIn(
                col, feats,
                f"Forbidden column '{col}' found in extract_demographic_features output."
            )

    def test_extract_demographic_features_safe_fields_present(self):
        """extract_demographic_features must include the intended safe predictors.

        demo_age and demo_bmi are intentionally excluded: both are continuous
        variables whose absolute values vary across sites (older/heavier cohorts
        at some sites vs. others), creating Simpson's Paradox when the gradient
        differs between train and validation sites.  Age enters the model only
        via BAI (brain-age index = actual_age - Ridge-predicted_age).  BMI
        signal is captured indirectly via respiratory and SpO2 features
        (AHI, SpO2 dips) which are the physiological consequence of obesity.
        Categorical demographics (sex, race, ethnicity) encode biological
        differences rather than continuous site-varying gradients, so they
        are retained.
        """
        from src.features import extract_demographic_features

        feats = extract_demographic_features(DEMO_WITH_LEAKY_COLS)

        for key in ('demo_sex_male',
                    'demo_race_white', 'demo_race_black', 'demo_race_asian',
                    'demo_ethnicity_hispanic'):
            self.assertIn(key, feats, f"Expected safe key '{key}' missing.")

        for absent in ('demo_age', 'demo_bmi'):
            self.assertNotIn(absent, feats,
                             f"{absent} must not appear in demographic features "
                             f"(continuous site-varying confounder).")
        self.assertEqual(feats['demo_sex_male'], 1.0)
        self.assertEqual(feats['demo_race_white'], 1.0)
        self.assertEqual(feats['demo_race_black'], 0.0)
        self.assertEqual(feats['demo_ethnicity_hispanic'], 0.0)

    def test_get_all_features_no_forbidden_keys(self):
        """End-to-end: get_all_features must not expose any forbidden column."""
        from src.features import get_all_features

        rng = np.random.default_rng(0)
        # Minimal synthetic PSG: 6 EEG-like channels, 3000 samples at 100 Hz (30 s)
        physio_data = rng.standard_normal((6, 3000)).astype(np.float32)
        ch_names = ['F3-M2', 'F4-M1', 'C3-M2', 'C4-M1', 'O1-M2', 'O2-M1']

        feats = get_all_features(physio_data, ch_names, {}, [], DEMO_WITH_LEAKY_COLS)

        for col in FORBIDDEN_COLS:
            self.assertNotIn(
                col, feats,
                f"Forbidden column '{col}' leaked into get_all_features output."
            )

    def test_feature_columns_clean(self):
        """If a pre-computed features.csv exists, verify it contains no forbidden columns."""
        if not os.path.exists("features.csv"):
            self.skipTest("features.csv not present; skipping file-based check.")

        df = pd.read_csv("features.csv")
        for col in ('Time_to_Event', 'Time_to_Last_Visit'):
            self.assertNotIn(col, df.columns, f"Leaky column '{col}' found in features.csv.")


if __name__ == '__main__':
    unittest.main()
