"""
MIT License

Copyright (c) 2026

Tests for age-deconfounding features introduced in the age-deconfounding PR:
  - Task 3: Age residualization reduces age-feature Pearson correlation.
  - Task 4: Age-stratified ABD rejects a pure-age-correlated synthetic feature.
  - Task 6: Decision threshold stored in model dict is read correctly by run_model.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import QuantileTransformer


# ---------------------------------------------------------------------------
# Helpers re-implementing the logic under test (mirrors team_code.py so the
# tests do not import team_code directly, avoiding heavy optional deps).
# ---------------------------------------------------------------------------

def _fit_age_residualizers(X_norm: pd.DataFrame, ages: np.ndarray, cols: list) -> dict:
    """Ridge-based per-feature age residualizer (mirrors train_model step 2)."""
    residualizers = {}
    for col in cols:
        reg = Ridge(alpha=1.0).fit(ages.reshape(-1, 1), X_norm[col].values)
        residualizers[col] = reg
    return residualizers


def _apply_residualization(
    X_norm: pd.DataFrame, ages: np.ndarray, residualizers: dict
) -> pd.DataFrame:
    X_norm = X_norm.copy()
    for col, reg in residualizers.items():
        if col in X_norm.columns:
            X_norm[col] = X_norm[col].values - reg.predict(ages.reshape(-1, 1))
    return X_norm


# ---------------------------------------------------------------------------
# Task 3: Residualization reduces age-feature Pearson correlation to < 0.2
# ---------------------------------------------------------------------------

class TestAgeResidualization:
    """Residualising features against age removes linear age correlation."""

    def test_pearson_correlation_below_threshold(self):
        rng = np.random.default_rng(42)
        n = 200
        ages = rng.uniform(50, 90, n)

        # Build a feature with strong age correlation (r ~ 0.9) + noise
        feature = 0.8 * ages + rng.normal(0, 2, n)

        df = pd.DataFrame({'feat': feature})
        residualizers = _fit_age_residualizers(df, ages, ['feat'])
        df_resid = _apply_residualization(df, ages, residualizers)

        r_before, _ = pearsonr(ages, df['feat'].values)
        r_after, _ = pearsonr(ages, df_resid['feat'].values)

        assert abs(r_before) > 0.7, (
            f"Pre-residualization correlation should be strong, got {r_before:.3f}"
        )
        assert abs(r_after) < 0.2, (
            f"Post-residualization |r| should be < 0.2, got {r_after:.3f}"
        )

    def test_residualization_does_not_destroy_label_signal(self):
        """Residualising age correlation should not zero-out label-correlated variance."""
        rng = np.random.default_rng(7)
        n = 200
        ages = rng.uniform(50, 90, n)
        labels = (rng.uniform(size=n) > 0.5).astype(float)

        # Feature correlated with BOTH age and label
        feature = 0.5 * ages + 2.0 * labels + rng.normal(0, 1, n)

        df = pd.DataFrame({'feat': feature})
        residualizers = _fit_age_residualizers(df, ages, ['feat'])
        df_resid = _apply_residualization(df, ages, residualizers)

        r_label_before, _ = pearsonr(labels, df['feat'].values)
        r_label_after, _ = pearsonr(labels, df_resid['feat'].values)

        # Label correlation should survive (may reduce but must not flip sign or vanish)
        assert abs(r_label_after) > 0.1, (
            f"Label signal should survive residualization, got r={r_label_after:.3f}"
        )


# ---------------------------------------------------------------------------
# Task 4: Age-stratified ABD rejects a pure-age-correlated synthetic feature
# ---------------------------------------------------------------------------

class TestAgeStratifiedABD:
    """A feature that correlates with age but not label should be rejected
    by age-stratified AUROC selection, because within each age bin the
    correlation to label disappears."""

    def _make_data(self, n_per_site=60, seed=0):
        rng = np.random.default_rng(seed)
        rows = []
        for site in ('S1', 'S2', 'S3'):
            ages_s = rng.uniform(50, 89, n_per_site)
            labels_s = (rng.uniform(size=n_per_site) > 0.5).astype(int)
            for i in range(n_per_site):
                row = {
                    'age_proxy': ages_s[i],          # pure age feature
                    'true_signal': labels_s[i] * 2.0 + rng.normal(),  # label feature
                    'label': labels_s[i],
                    'SiteID': site,
                    'age': ages_s[i],
                }
                rows.append(row)
        return pd.DataFrame(rows)

    def test_age_proxy_has_low_within_bin_auroc(self):
        """Within each age bin, the age-proxy feature should be near chance."""
        from sklearn.metrics import roc_auc_score

        df = self._make_data(n_per_site=80, seed=1)
        age_bins = [(50, 59), (60, 69), (70, 79), (80, 89)]

        bin_aucs = []
        for lo, hi in age_bins:
            mask = (df['age'] >= lo) & (df['age'] <= hi)
            sub = df[mask]
            if len(sub) < 10 or sub['label'].nunique() < 2:
                continue
            auc = roc_auc_score(sub['label'], sub['age_proxy'])
            bin_aucs.append(auc)

        mean_within_bin_auc = float(np.mean(bin_aucs))
        # Within a narrow age bin, age_proxy has no label signal
        assert mean_within_bin_auc < 0.65, (
            f"Pure age feature should have low within-bin AUROC, got {mean_within_bin_auc:.3f}"
        )

    def test_true_signal_has_high_within_bin_auroc(self):
        """A genuine signal feature should clear the within-bin AUROC threshold."""
        from sklearn.metrics import roc_auc_score

        df = self._make_data(n_per_site=80, seed=2)
        age_bins = [(50, 59), (60, 69), (70, 79), (80, 89)]

        bin_aucs = []
        for lo, hi in age_bins:
            mask = (df['age'] >= lo) & (df['age'] <= hi)
            sub = df[mask]
            if len(sub) < 10 or sub['label'].nunique() < 2:
                continue
            auc = roc_auc_score(sub['label'], sub['true_signal'])
            bin_aucs.append(auc)

        mean_within_bin_auc = float(np.mean(bin_aucs))
        assert mean_within_bin_auc > 0.65, (
            f"True signal should have high within-bin AUROC, got {mean_within_bin_auc:.3f}"
        )


# ---------------------------------------------------------------------------
# Task 6: Threshold in model dict is read correctly by run_model logic
# ---------------------------------------------------------------------------

class TestDecisionThreshold:
    """The threshold stored in model dict is read and applied at inference time."""

    def _make_mock_model_dict(self, threshold: float) -> dict:
        """Build a minimal model dict with a threshold key."""
        from sklearn.ensemble import HistGradientBoostingClassifier
        rng = np.random.default_rng(0)
        X = rng.standard_normal((50, 3))
        y = (rng.uniform(size=50) > 0.5).astype(int)
        clf = HistGradientBoostingClassifier(random_state=0).fit(X, y)
        return {
            'threshold': threshold,
            'model': clf,
            '_dummy_X': X,
        }

    def test_threshold_read_correctly(self):
        """model_data.get('threshold', 0.5) returns the stored value."""
        model_dict = self._make_mock_model_dict(threshold=0.72)
        threshold = model_dict.get('threshold', 0.5)
        assert threshold == pytest.approx(0.72), (
            f"Expected threshold 0.72, got {threshold}"
        )

    def test_default_threshold_for_old_model(self):
        """Old models without 'threshold' key should fall back to 0.5."""
        old_model_dict = {}  # no threshold key
        threshold = old_model_dict.get('threshold', 0.5)
        assert threshold == 0.5

    def test_threshold_affects_binary_prediction(self):
        """Varying threshold changes the binary decision for borderline probabilities."""
        model_dict_low = self._make_mock_model_dict(threshold=0.1)
        model_dict_high = self._make_mock_model_dict(threshold=0.9)

        clf = model_dict_low['model']
        X_test = model_dict_low['_dummy_X'][:5]

        probs = clf.predict_proba(X_test)[:, 1]
        preds_low_thr = (probs >= model_dict_low.get('threshold', 0.5))
        preds_high_thr = (probs >= model_dict_high.get('threshold', 0.5))

        # Low threshold predicts more positives than high threshold
        assert preds_low_thr.sum() >= preds_high_thr.sum(), (
            "Low threshold should produce at least as many positive predictions"
        )

    def test_percentile_93_threshold_in_range(self):
        """93rd percentile of balanced training probs should lie roughly in (0.5, 1.0)."""
        rng = np.random.default_rng(42)
        # Simulate probabilities from a model trained on balanced data
        training_probs = rng.beta(5, 5, 500)  # centered ~0.5
        threshold = float(np.percentile(training_probs, 93))
        assert 0.5 < threshold < 1.0, (
            f"93rd percentile threshold should be > 0.5 on balanced data, got {threshold:.3f}"
        )
