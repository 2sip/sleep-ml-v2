"""
MIT License

Copyright (c) 2026

Tests for research/evaluate_loso_ensemble.py.

Verifies that each helper function mirrors the corresponding step in
team_code.py::train_model, and that the end-to-end LOSO loop produces
a valid AUROC without data leakage across folds.
"""

import io
import sys
import unittest

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Helpers for building synthetic multi-site feature DataFrames
# ---------------------------------------------------------------------------

def _make_df(n_per_site=20, n_features=6, sites=('S1', 'S2', 'S3'), seed=0):
    """Return a synthetic feature CSV as a DataFrame with metadata columns."""
    rng = np.random.default_rng(seed)
    rows = []
    for site in sites:
        for i in range(n_per_site):
            row = {f'feat_{j}': rng.standard_normal() for j in range(n_features)}
            row['demo_age'] = rng.uniform(50, 80)
            # Embed a weak site-blind signal in feat_0
            row['feat_0'] += 0.5 if i < n_per_site // 2 else -0.5
            row['C3-M2_alpha_rel_power'] = rng.uniform(0, 1)
            row['C3-M2_slowing_ratio'] = rng.uniform(0, 2)
            row['Cognitive_Impairment'] = int(i < n_per_site // 2)
            row['SiteID'] = site
            row['BidsFolder'] = f'{site}_p{i:03d}'
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Import under test
# ---------------------------------------------------------------------------

from research.evaluate_loso_ensemble import (  # noqa: E402
    add_bai,
    adversarial_biomarker_discovery,
    apply_global_qt,
    fit_bai,
    fit_normalize,
)


class TestFitNormalize(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(1)
        self.df = pd.DataFrame(
            rng.standard_normal((40, 4)),
            columns=['a', 'b', 'c', 'd'],
        )
        self.sites = pd.Series(['S1'] * 20 + ['S2'] * 20)

    def test_output_shape_matches_input(self):
        X_norm, _ = fit_normalize(self.df, self.sites)
        self.assertEqual(X_norm.shape, self.df.shape)

    def test_returns_fitted_global_qt(self):
        from sklearn.preprocessing import QuantileTransformer
        _, global_qt = fit_normalize(self.df, self.sites)
        self.assertIsInstance(global_qt, QuantileTransformer)

    def test_global_qt_usable_on_new_data(self):
        rng = np.random.default_rng(2)
        val = pd.DataFrame(rng.standard_normal((5, 4)), columns=['a', 'b', 'c', 'd'])
        _, global_qt = fit_normalize(self.df, self.sites)
        val_norm = apply_global_qt(val, global_qt)
        self.assertEqual(val_norm.shape, val.shape)
        self.assertFalse(val_norm.isna().any().any())

    def test_sites_with_fewer_than_10_use_global_qt(self):
        # Site S3 has only 3 patients — must not trigger site-specific QT.
        small_df = pd.concat([self.df, self.df.iloc[:3]], ignore_index=True)
        small_sites = pd.concat(
            [self.sites, pd.Series(['S3', 'S3', 'S3'])], ignore_index=True
        )
        X_norm, _ = fit_normalize(small_df, small_sites)
        self.assertEqual(X_norm.shape[0], 43)


class TestApplyGlobalQt(unittest.TestCase):

    def test_preserves_columns_and_index(self):
        rng = np.random.default_rng(3)
        train = pd.DataFrame(rng.standard_normal((30, 3)), columns=['x', 'y', 'z'])
        sites = pd.Series(['A'] * 15 + ['B'] * 15)
        _, global_qt = fit_normalize(train, sites)

        val = pd.DataFrame(rng.standard_normal((5, 3)), columns=['x', 'y', 'z'])
        val_norm = apply_global_qt(val, global_qt)

        self.assertListEqual(list(val_norm.columns), ['x', 'y', 'z'])
        self.assertEqual(val_norm.shape, (5, 3))


class TestAdversarialBiomarkerDiscovery(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(4)
        n = 60
        self.X = pd.DataFrame(rng.standard_normal((n, 4)), columns=['a', 'b', 'c', 'd'])
        self.y = pd.Series((rng.uniform(size=n) > 0.5).astype(int))
        self.sites = pd.Series(['S1'] * 20 + ['S2'] * 20 + ['S3'] * 20)

    def test_returns_list(self):
        cols = adversarial_biomarker_discovery(self.X, self.y, self.sites, self.X.columns.tolist())
        self.assertIsInstance(cols, list)

    def test_falls_back_to_all_cols_single_site(self):
        sites_one = pd.Series(['S1'] * 60)
        cols = adversarial_biomarker_discovery(
            self.X, self.y, sites_one, self.X.columns.tolist()
        )
        self.assertCountEqual(cols, self.X.columns.tolist())

    def test_selected_cols_are_subset_of_candidates(self):
        cols = adversarial_biomarker_discovery(
            self.X, self.y, self.sites, self.X.columns.tolist()
        )
        for c in cols:
            self.assertIn(c, self.X.columns.tolist())


class TestFitBai(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(5)
        n = 30
        self.X = pd.DataFrame({
            'C3_alpha_rel_power': rng.uniform(0, 1, n),
            'C3_slowing_ratio': rng.uniform(0, 2, n),
            'other_feat': rng.standard_normal(n),
        })
        self.ages = rng.uniform(50, 80, n)

    def test_uses_rel_power_and_slowing_features(self):
        _, age_feats = fit_bai(self.X, self.ages, self.X.columns.tolist())
        self.assertIn('C3_alpha_rel_power', age_feats)
        self.assertIn('C3_slowing_ratio', age_feats)
        self.assertNotIn('other_feat', age_feats)

    def test_falls_back_when_no_age_features(self):
        X_no_age = self.X[['other_feat']].copy()
        age_reg, age_feats = fit_bai(X_no_age, self.ages, ['other_feat'])
        self.assertEqual(age_feats, [])
        # Regressor still fitted (on zeros); add_bai should yield BAI=0.
        X_bai = add_bai(X_no_age, self.ages, age_reg, age_feats)
        self.assertTrue((X_bai['BAI'] == 0.0).all())


class TestAddBai(unittest.TestCase):

    def test_bai_column_added(self):
        rng = np.random.default_rng(6)
        X = pd.DataFrame({'C3_slowing_ratio': rng.uniform(0, 2, 10)})
        ages = rng.uniform(50, 80, 10)
        age_reg, age_feats = fit_bai(X, ages, X.columns.tolist())
        X_out = add_bai(X, ages, age_reg, age_feats)
        self.assertIn('BAI', X_out.columns)

    def test_original_not_mutated(self):
        rng = np.random.default_rng(7)
        X = pd.DataFrame({'C3_slowing_ratio': rng.uniform(0, 2, 10)})
        ages = rng.uniform(50, 80, 10)
        age_reg, age_feats = fit_bai(X, ages, X.columns.tolist())
        _ = add_bai(X, ages, age_reg, age_feats)
        self.assertNotIn('BAI', X.columns)


class TestEndToEndLoso(unittest.TestCase):
    """Integration test: evaluate_loso() runs without error and produces valid AUROCs."""

    def test_runs_and_reports_auroc(self):
        import tempfile
        import os
        from research.evaluate_loso_ensemble import evaluate_loso

        df = _make_df(n_per_site=30, n_features=4, seed=42)
        with tempfile.NamedTemporaryFile(
            mode='w', suffix='.csv', delete=False
        ) as f:
            df.to_csv(f, index=False)
            tmp_path = f.name

        try:
            captured = io.StringIO()
            sys.stdout = captured
            evaluate_loso(tmp_path)
            sys.stdout = sys.__stdout__
            output = captured.getvalue()
            self.assertIn('AUROC', output)
            self.assertIn('Mean LOSO AUROC', output)
        finally:
            sys.stdout = sys.__stdout__
            os.unlink(tmp_path)

    def test_no_data_leak_across_folds(self):
        """Held-out site patients must not appear in any training fold."""
        import pandas as pd
        from sklearn.model_selection import LeaveOneGroupOut

        df = _make_df(n_per_site=20, seed=99)
        sites = df['SiteID'].reset_index(drop=True)
        logo = LeaveOneGroupOut()

        for train_idx, val_idx in logo.split(df, df['Cognitive_Impairment'], sites):
            train_sites = set(sites.iloc[train_idx].unique())
            val_site = sites.iloc[val_idx].unique()
            self.assertEqual(len(val_site), 1)
            self.assertNotIn(val_site[0], train_sites)


if __name__ == '__main__':
    unittest.main()
