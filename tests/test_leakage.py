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
        """extract_demographic_features must include only the intended safe
        predictor (demo_sex_male) and leak no forbidden or site-varying field.

        demo_age and demo_bmi are excluded: both are continuous variables whose
        absolute values vary across sites, creating Simpson's Paradox when the
        gradient differs between train and validation sites. Age enters the
        model only via BAI (brain-age index = actual_age - Ridge-predicted_age);
        BMI signal is captured indirectly via respiratory and SpO2 features.

        Race and ethnicity were REMOVED in PR-7: the metric is age-conditioned
        AUROC and the hidden test site differs from training on ethnicity (all
        three training sites ~90% "Not Hispanic"; test site I0007 0/10, p~=6e-10).
        Sex is retained (no comparable measured train/test shift).
        """
        from src.features import extract_demographic_features

        feats = extract_demographic_features(DEMO_WITH_LEAKY_COLS)

        # The one retained safe predictor.
        self.assertIn('demo_sex_male', feats, "Expected safe key 'demo_sex_male'.")
        self.assertEqual(feats['demo_sex_male'], 1.0)  # DEMO row is Male

        # Core intent (unchanged): NO forbidden survival/identity key leaks in.
        for col in FORBIDDEN_COLS:
            self.assertNotIn(
                col, feats,
                f"Forbidden column '{col}' leaked into demographic features.")

        # Continuous site-varying confounders stay out.
        for absent in ('demo_age', 'demo_bmi'):
            self.assertNotIn(absent, feats,
                             f"{absent} must not appear in demographic features "
                             f"(continuous site-varying confounder).")

        # PR-7 removal: no race/ethnicity feature is emitted anymore.
        for key in feats:
            self.assertFalse(
                key.startswith('demo_race') or key.startswith('demo_ethnicity'),
                f"Removed demographic feature '{key}' must not be emitted.")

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
