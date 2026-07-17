"""
MIT License

Copyright (c) 2026

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Dimensional admission rule enforcement (PR-9).

The principle (design/REVIEW_v2.md, AGREED-SHIP item 4): every feature that
``get_all_features`` emits must be SCALE-INVARIANT (dimensionless) with respect
to the physio waveform amplitude, so it cannot encode a per-site amplifier /
belt gain and act as a site fingerprint. This is the one gate in the design that
generalizes to a site we cannot see.

Two complementary guards live here:

  1. TestStaticAdmissionAudit -- a static assertion over the emitted
     feature-name set: NO name may match a banned absolute-amplitude pattern
     (``_variance``, ``RMSSD``, absolute band power, absolute ``_SWA``/``_SO``/
     ``Spindle_Power``). This is the tripwire for any FUTURE PR that reintroduces
     an absolute feature -- it fails here, by name, before it can ship.

  2. TestScaleInvariance -- a property test: multiply the ENTIRE physio signal by
     10 and by 0.1 and assert every emitted feature is unchanged, EXCEPT the four
     oximeter features that are in calibrated physical percent (not amplifier
     gain). An absolute amplitude feature that slipped past the name patterns
     would change ~10x here and fail. The two guards back each other up: #1
     catches by name, #2 catches by behaviour.
"""

import unittest

import numpy as np

from src.features import get_all_features

# ---------------------------------------------------------------------------
# Synthetic full record: exercises EVERY extractor so the audit has teeth.
#   - EEG channels (F3/C3/O1)  -> extract_eeg_features, extract_sleep_dynamics,
#                                 extract_stage_specific_eeg (N3/N2/Wake ratios)
#   - RESP_* channels          -> extract_resp_features (rate_*)
#   - SPO2                      -> extract_spo2_features
#   - ECG                      -> extract_hrv_features (currently a no-op)
#   - stage_caisr + prob/event -> architecture / probs / events
# The stage series has >=2 epochs each of N3, N2, REM, W so every stage mask
# exceeds physio_sfreq*60 samples and the stage-specific ratio branches fire.
# ---------------------------------------------------------------------------

_STAGE_SFREQ = 1.0 / 30.0
_PHYSIO_SFREQ = 100
_SAMPLES_PER_EPOCH = 3000  # 100 Hz / (1/30 Hz)
_N3, _N2, _N1, _REM, _W = 1, 2, 3, 4, 5

# Oximeter features are calibrated physical percent (SpO2 %), NOT an amplifier /
# belt gain, so they are the ONLY features allowed to change in the
# scale-invariance property test; everything else must be dimensionless.
# PR-3 detail: extract_spo2_features runs _normalize_spo2_scale, which tries
# x1 / x100 / x1e6 to land the recording MEDIAN in [85, 100] %. A synthetic
# amplitude rescale (x10, x0.1) pushes the median outside every recoverable
# scale, so the normalizer rejects it and emits NaN for all four SpO2 features.
# That finite->NaN transition is a genuine change (a truly dimensionless
# feature stays numerically identical), which is exactly why these four are
# allowlisted here. PR-3 also removed the spurious SPO2_*_rel_power / spectral
# features (SPO2 is no longer substring-typed as EEG), so SpO2 emits ONLY the
# four keys below.
_PHYSICAL_UNIT_FEATURES = frozenset({
    'SPO2_mean', 'SPO2_min', 'SPO2_T90', 'SPO2_ODI_approx',
})


def _banned_pattern(name):
    """Return the banned-pattern reason for ``name``, else None.

    These are the absolute-amplitude patterns the dimensional admission rule
    forbids. Each scales with per-site amplifier / belt gain and is a site
    fingerprint rather than a biomarker. A future PR that re-introduces any of
    them fails TestStaticAdmissionAudit by name. Anchored with ``endswith`` (not
    substring ``in``) so kept ratios that merely CONTAIN a token are not
    false-flagged: ``*_SWA_decay_ratio`` contains 'SWA', ``*_N3_SO_rel`` contains
    'N3_SO', and both are legitimate dimensionless ratios.
    """
    if name.endswith('_variance'):
        # np.var(raw waveform): scales with gain^2. (RESP_*_variance, ECG_variance)
        return 'raw-amplitude variance'
    if 'RMSSD' in name:
        # sqrt(mean(diff(raw)^2)): raw-waveform amplitude statistic, not RR HRV.
        return 'raw-waveform RMSSD amplitude statistic'
    if 'Spindle_Power' in name:
        # absolute sigma power sum during N2 (old {ch}_N2_Spindle_Power).
        return 'absolute N2 spindle power'
    if name.endswith('_Power'):
        # any other absolute capital-P power sum.
        return 'absolute spectral power'
    if name.endswith('_SWA'):
        # absolute slow-wave-activity power sum (old {ch}_N3_SWA).
        return 'absolute slow-wave activity power'
    if name.endswith('_SO'):
        # absolute slow-oscillation power sum (old {ch}_N3_SO).
        return 'absolute slow-oscillation power'
    if name.endswith('_power') and not name.endswith('_rel_power'):
        # any absolute band-power sum that is not a within-signal ratio.
        return 'absolute band power (not a within-signal ratio)'
    return None


def _build_record(seed=0):
    """Deterministic synthetic PSG + CAISR annotations that hit every extractor.

    Returns ``(physio_data, ch_names, caisr_data, demographics)`` ready for
    ``get_all_features``.
    """
    rng = np.random.default_rng(seed)
    # >= 0.5 h of physio and >= 60 scored-sleep epochs so PR-5's short-record
    # guards (SpO2 duration < 0.5 h; TST < 0.5 h) do NOT fire — this record is a
    # realistic full night, not a truncated stub, so every extractor emits finite
    # values under the audit. 24 sleep + 24 sleep + 24 REM = 72 sleep epochs
    # (0.6 h TST) and 96 epochs * 30 s = 0.8 h physio.
    stages = np.concatenate([
        np.full(24, _N3), np.full(24, _N2), np.full(24, _REM), np.full(24, _W)])
    n_epochs = len(stages)
    n = n_epochs * _SAMPLES_PER_EPOCH
    t = np.arange(n) / _PHYSIO_SFREQ

    ch_names = ['F3-M2', 'C3-M2', 'O1-M2',
                'RESP_THORAX', 'RESP_ABDOMEN', 'RESP_AIRFLOW', 'SPO2', 'ECG']
    rows = []
    # EEG: delta (2 Hz) + sigma (13 Hz) + broadband noise so ratio features are
    # well-defined (nonzero total power) in every stage mask.
    for _ in range(3):
        rows.append(np.sin(2 * np.pi * 2.0 * t)
                    + 0.5 * np.sin(2 * np.pi * 13.0 * t)
                    + 0.3 * rng.standard_normal(n))
    # RESP: 0.25 Hz breathing rhythm on a large DC belt offset.
    for _ in range(3):
        rows.append(10.0 + np.sin(2 * np.pi * 0.25 * t)
                    + 0.05 * rng.standard_normal(n))
    # SPO2: ~95% baseline with periodic desaturations to 88%.
    spo2 = np.full(n, 95.0)
    spo2[::5000] = 88.0
    rows.append(spo2)
    # ECG: ~66 bpm sinusoid + noise (extract_hrv_features is a no-op for now).
    rows.append(np.sin(2 * np.pi * 1.1 * t) + 0.1 * rng.standard_normal(n))
    physio_data = np.vstack(rows).astype(float)

    caisr_data = {
        'stage_caisr': (stages.astype(float), _STAGE_SFREQ),
        'caisr_prob_w': (rng.uniform(0, 1, n_epochs), _STAGE_SFREQ),
        'arousal_caisr': ((rng.uniform(0, 1, 7200) > 0.9).astype(float), 2.0),
        'resp_caisr': ((rng.uniform(0, 1, 3600) > 0.9).astype(float), 1.0),
        'limb_caisr': ((rng.uniform(0, 1, 3600) > 0.9).astype(float), 1.0),
    }
    demographics = {'Sex': 'Male', 'Race': 'White', 'Ethnicity': 'Not Hispanic'}
    return physio_data, ch_names, caisr_data, demographics


class TestStaticAdmissionAudit(unittest.TestCase):
    """The dimensional admission rule as an enforceable name-set invariant."""

    def setUp(self):
        data, ch_names, caisr, demo = _build_record()
        self.feats = get_all_features(data, ch_names, caisr, list(caisr.keys()), demo)

    def test_no_emitted_feature_matches_a_banned_pattern(self):
        """No emitted name may be an absolute-amplitude (site-fingerprint) feature.

        This is the guard for all FUTURE PRs. If a later change re-introduces,
        e.g., ``RESP_THORAX_variance``, ``ECG_RMSSD_proxy``, ``C3-M2_N3_SWA`` or
        ``C3-M2_N2_Spindle_Power``, that name lands in ``get_all_features`` output
        and is flagged here with its reason.
        """
        offenders = {name: _banned_pattern(name)
                     for name in self.feats if _banned_pattern(name)}
        self.assertEqual(
            offenders, {},
            'Banned absolute-amplitude feature(s) emitted (dimensional admission '
            f'rule violated): {offenders}')

    def test_record_actually_exercises_the_stage_specific_extractor(self):
        """The audit only has teeth if the record hits the code path that USED to
        emit absolutes. Assert the new within-stage RATIO features are present
        (these replaced the banned _N3_SWA / _N3_SO / _N2_Spindle_Power)."""
        for name in ('C3-M2_N3_delta_rel', 'C3-M2_N3_SO_rel', 'C3-M2_N2_sigma_rel'):
            self.assertIn(name, self.feats,
                          f'{name} missing -> stage-EEG extractor not exercised, '
                          'so the audit would be vacuous.')
        # And the record exercises the resp path (which used to emit _variance).
        self.assertIn('RESP_THORAX_rate_mean', self.feats)

    def test_stage_ratio_features_are_fractions_in_unit_interval(self):
        """Every within-stage ratio is a fraction of that stage's analysed power,
        so it must lie in [0, 1]."""
        rel_names = [n for n in self.feats
                     if n.endswith(('_N3_delta_rel', '_N3_SO_rel', '_N2_sigma_rel'))]
        self.assertGreater(len(rel_names), 0)
        for name in rel_names:
            self.assertGreaterEqual(self.feats[name], 0.0, name)
            self.assertLessEqual(self.feats[name], 1.0, name)

    def test_removed_features_are_absent(self):
        """The specific names PR-9 removed must not reappear anywhere."""
        for removed in ('ECG_RMSSD_proxy', 'ECG_variance',
                        'RESP_THORAX_variance', 'RESP_ABDOMEN_variance',
                        'RESP_AIRFLOW_variance', 'C3-M2_N3_SWA', 'C3-M2_N3_SO',
                        'C3-M2_N2_Spindle_Power'):
            self.assertNotIn(removed, self.feats)

    def test_banned_pattern_helper_would_catch_a_reintroduced_absolute(self):
        """Meta-test: prove the tripwire actually fires. If the helper let these
        through, the audit above would be a no-op."""
        for name in ('RESP_THORAX_variance', 'ECG_variance', 'ECG_RMSSD_proxy',
                     'C3-M2_N3_SWA', 'C3-M2_N3_SO', 'C3-M2_N2_Spindle_Power',
                     'C3-M2_delta_power'):
            self.assertIsNotNone(_banned_pattern(name),
                                 f'{name} should have been flagged as banned')
        # ...and does NOT false-flag the kept dimensionless ratios.
        for name in ('C3-M2_SWA_decay_ratio', 'C3-M2_N3_SO_rel',
                     'C3-M2_N3_delta_rel', 'C3-M2_N2_sigma_rel',
                     'C3-M2_delta_rel_power', 'C3-M2_slowing_ratio'):
            self.assertIsNone(_banned_pattern(name),
                              f'{name} is a kept ratio and must not be flagged')


class TestScaleInvariance(unittest.TestCase):
    """Every emitted feature is dimensionless w.r.t. physio amplitude, except the
    calibrated oximeter percentages. This is WHY the admission rule works: a
    scale-invariant feature cannot encode a per-site amplifier / belt gain."""

    def _assert_invariant(self, scale):
        data, ch_names, caisr, demo = _build_record()
        keys = list(caisr.keys())
        base = get_all_features(data, ch_names, caisr, keys, demo)
        scaled = get_all_features(data * scale, ch_names, caisr, keys, demo)

        self.assertEqual(set(base), set(scaled),
                         'feature-name SET must not depend on amplitude')

        changed = {}
        for name, v1 in base.items():
            if name in _PHYSICAL_UNIT_FEATURES:
                continue
            # PR-6 validity masks (valid_*) are missingness METADATA, not
            # biomarkers: they flag whether a block's features survived, so they
            # legitimately flip when an extreme amplitude rescale makes a block
            # unrecoverable (e.g. valid_spo2 1->0 once the SpO2 normalizer rejects
            # the rescaled trace). Excluding them here does NOT weaken the
            # biomarker scale-invariance check -- every real feature is still
            # asserted invariant. The mask's amplitude-dependence is asserted
            # explicitly in test_validity_mask_depends_on_spo2_recoverability.
            if name.startswith('valid_'):
                continue
            v2 = scaled[name]
            # Mixed abs/rel tolerance so a ~0 baseline cannot blow up the ratio.
            if abs(v2 - v1) > 1e-9 * abs(v1) + 1e-12:
                changed[name] = (v1, v2)
        self.assertEqual(
            changed, {},
            f'Non-invariant feature(s) under x{scale} amplitude scaling -- these '
            f'encode absolute amplitude (site gain): {changed}')

    def test_features_invariant_under_10x_amplitude(self):
        self._assert_invariant(10.0)

    def test_features_invariant_under_0p1x_amplitude(self):
        self._assert_invariant(0.1)

    def test_only_oximeter_percentages_change_with_amplitude(self):
        """Complement to the invariance test: confirm the allowlisted oximeter
        features DO change under scaling (so the allowlist is load-bearing, not
        masking a silently-invariant feature).

        Under PR-3, the baseline record (median ~95 %) is accepted as-is, but the
        x0.1 rescale drives the median to ~9.5 %, which no scale in
        _normalize_spo2_scale (x1/x100/x1e6) can bring back into [85, 100], so
        the normalizer rejects it and all four SpO2 features become NaN. A
        finite baseline value turning into NaN is a real change; a genuinely
        dimensionless feature would instead stay numerically identical.
        """
        data, ch_names, caisr, demo = _build_record()
        keys = list(caisr.keys())
        base = get_all_features(data, ch_names, caisr, keys, demo)
        scaled = get_all_features(data * 0.1, ch_names, caisr, keys, demo)
        # Baseline is finite and physiological; the rescaled trace is rejected.
        for n in _PHYSICAL_UNIT_FEATURES:
            self.assertFalse(np.isnan(base[n]), f'{n} baseline should be finite')
            self.assertTrue(np.isnan(scaled[n]),
                            f'{n} should be NaN once the rescaled median leaves '
                            '[85, 100] and the normalizer rejects every scale')

    def test_validity_mask_depends_on_spo2_recoverability(self):
        """valid_spo2 is missingness metadata, so it legitimately tracks whether
        the SpO2 block survived -- NOT a scale-invariant biomarker.

        This documents WHY valid_* columns are excluded from the invariance loop
        in _assert_invariant: at baseline the SpO2 trace is recoverable so
        valid_spo2 == 1; the x0.1 rescale drives the SpO2 median out of every
        _normalize_spo2_scale window, the four SpO2 features become NaN, and
        valid_spo2 correctly flips to 0. A biomarker that flipped like this would
        be a bug; a validity mask that flipped like this is doing its job.
        """
        data, ch_names, caisr, demo = _build_record()
        keys = list(caisr.keys())
        base = get_all_features(data, ch_names, caisr, keys, demo)
        scaled = get_all_features(data * 0.1, ch_names, caisr, keys, demo)
        self.assertIn('valid_spo2', base)
        self.assertEqual(base['valid_spo2'], 1.0,
                         'baseline SpO2 is recoverable -> valid_spo2 == 1')
        self.assertEqual(scaled['valid_spo2'], 0.0,
                         'rescaled SpO2 is rejected by the normalizer -> '
                         'valid_spo2 == 0 (missingness metadata, not a biomarker)')


if __name__ == '__main__':
    unittest.main()
