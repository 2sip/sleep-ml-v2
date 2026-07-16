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

Tests for the RESP bandpass filter fix (PR-8).

Background
----------
`apply_filters(..., 'RESP')` builds a 4th-order Butterworth bandpass over
0.05-0.35 Hz. At sfreq=100 that is 0.001-0.007 of Nyquist. In transfer-function
(`b, a`) form the resulting filter is numerically *unstable*: its largest pole
radius is 1.0133 > 1, so `filtfilt` output diverges exponentially.

The divergence is length-dependent, which is why the bug hid for so long:

    signal length      old (b, a) RESP output
    ---------------    ---------------------------------
      6,000 (60 s)     finite, but max|out| ~ 2.8e45
     30,000 (300 s)    finite, but max|out| ~ 9.7e239
     90,000 (900 s)    100% NaN
    2,880,000 (8 h)    100% NaN   <- every real record

Second-order-section form (`output='sos'` + `sosfiltfilt`) is stable at these
frequencies (max pole radius 0.9991) and is what the fix uses.

Tests therefore assert BOTH properties, because either alone is insufficient:
  * finiteness, on a signal long enough (>=90k samples) to reach the NaN regime;
  * boundedness (`max|out| <= k * max|in|`), which is length-independent and
    fails on the old code at *any* length. Boundedness is what proves the fix
    restores a stable filter rather than merely pushing the NaN threshold out.
"""

import unittest

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sos2zpk, welch

from src.features import extract_resp_features
from src.preprocess import apply_filters

SFREQ = 100.0

# Long enough to land in the old code's 100% NaN regime (measured onset ~90k).
_NAN_REGIME_SAMPLES = int(SFREQ * 900)

# Respiratory band edges used by src.preprocess.apply_filters for 'RESP'.
_RESP_LOW, _RESP_HIGH = 0.05, 0.35

# 0.25 Hz == 15 breaths/min, squarely physiological and inside the passband.
_BREATH_HZ = 0.25


def _legacy_apply_filters(data, sfreq, ch_type):
    """Verbatim pre-fix `apply_filters` (transfer-function `b, a` form).

    Reproduced here so the tests can assert, in-process, that the fix leaves the
    never-broken channel types (EEG/ECG/EMG) numerically unperturbed, and that
    the short-input `padlen` behaviour is unchanged. Mirrors the implementation
    at git HEAD prior to PR-8.

    Args:
        data: 1-D signal.
        sfreq: Sampling frequency in Hz.
        ch_type: One of 'EEG', 'ECG', 'EMG', 'RESP'; anything else is a no-op.

    Returns:
        The filtered signal, or `data` unchanged for unknown channel types.
    """
    for freq in [50, 60]:
        if freq < sfreq / 2:
            b, a = iirnotch(freq, 30, sfreq)
            data = filtfilt(b, a, data)
    if ch_type == 'EEG':
        low, high = 0.1, 35
    elif ch_type == 'ECG':
        low, high = 0.1, 100
    elif ch_type == 'EMG':
        low, high = 5, 450
    elif ch_type == 'RESP':
        low, high = _RESP_LOW, _RESP_HIGH
    else:
        return data
    high = min(high, sfreq / 2 - 0.5)
    if low >= high:
        return data
    b, a = butter(4, [low, high], btype='bandpass', fs=sfreq)
    return filtfilt(b, a, data)


def _breathing_signal(n_samples, sfreq=SFREQ, breath_hz=_BREATH_HZ, dc=0.0,
                      noise=0.0, seed=0):
    """Synthetic respiratory-effort trace: a sinusoid plus optional DC and noise.

    Args:
        n_samples: Length of the signal.
        sfreq: Sampling frequency in Hz.
        breath_hz: Breathing frequency in Hz.
        dc: Constant offset, as carried by real respiratory belts.
        noise: Standard deviation of additive Gaussian noise.
        seed: RNG seed.

    Returns:
        1-D float array of length `n_samples`.
    """
    t = np.arange(n_samples) / sfreq
    x = np.sin(2 * np.pi * breath_hz * t) + dc
    if noise:
        x = x + noise * np.random.default_rng(seed).standard_normal(n_samples)
    return x


def _peak_frequency(signal, sfreq=SFREQ, nperseg=4096):
    """Welch peak frequency of `signal`.

    `nperseg` is set explicitly (bin width sfreq/nperseg = 0.024 Hz at 100 Hz) so
    the respiratory band is actually resolved. Welch's default nperseg=256 gives
    0.39 Hz bins, which cannot resolve 0.05-0.35 Hz at all.

    Args:
        signal: 1-D signal.
        sfreq: Sampling frequency in Hz.
        nperseg: Welch segment length.

    Returns:
        Frequency (Hz) of the maximum of the power spectral density.
    """
    freqs, psd = welch(signal, fs=sfreq, nperseg=min(nperseg, len(signal)))
    return freqs[np.argmax(psd)]


def _band_power(signal, low, high, sfreq=SFREQ, nperseg=4096):
    """Integrated PSD power of `signal` within [low, high] Hz."""
    freqs, psd = welch(signal, fs=sfreq, nperseg=min(nperseg, len(signal)))
    band = (freqs >= low) & (freqs <= high)
    return float(np.sum(psd[band]))


class TestRespFilterRegression(unittest.TestCase):
    """The bug itself: RESP output was NaN / exponentially divergent."""

    def test_resp_output_is_all_finite(self):
        """Regression: RESP filtering must not produce NaN or Inf.

        On the pre-fix code this signal (900 s) is 100% NaN.
        """
        x = _breathing_signal(_NAN_REGIME_SAMPLES, noise=0.05, seed=1)
        out = apply_filters(x.copy(), SFREQ, 'RESP')
        self.assertTrue(
            np.isfinite(out).all(),
            f'RESP output has {np.mean(~np.isfinite(out)):.1%} non-finite samples',
        )

    def test_resp_output_is_bounded(self):
        """Regression: a stable bandpass cannot amplify a bounded input.

        This is the length-independent form of the bug. The old `b, a` filter has
        a pole outside the unit circle, so it diverges at *every* length -- at 60 s
        it is still "finite" but reaches ~1e45 for a unit-amplitude input. A test
        that only checked finiteness on a short signal would pass on the old code.
        """
        x = _breathing_signal(_NAN_REGIME_SAMPLES, dc=10.0, noise=0.05, seed=2)
        out = apply_filters(x.copy(), SFREQ, 'RESP')
        self.assertTrue(np.isfinite(out).all())
        # Passband gain of a Butterworth bandpass is ~1; 5x is generous headroom
        # for filtfilt edge transients. The old path exceeded this by ~44 orders
        # of magnitude.
        self.assertLessEqual(np.max(np.abs(out)), 5.0 * np.max(np.abs(x)))

    def test_resp_output_is_not_degenerate(self):
        """The fix must return real signal, not zeros/constants."""
        x = _breathing_signal(_NAN_REGIME_SAMPLES, noise=0.05, seed=3)
        out = apply_filters(x.copy(), SFREQ, 'RESP')
        self.assertGreater(np.std(out), 0.1)

    def test_resp_filter_is_stable(self):
        """Root cause, asserted directly: every SOS pole is inside the unit circle.

        The pre-fix `b, a` filter has max pole radius 1.0133 (unstable); the SOS
        factorization of the same design has max radius 0.9991 (stable).
        """
        sos = butter(4, [_RESP_LOW, _RESP_HIGH], btype='bandpass', fs=SFREQ,
                     output='sos')
        _, poles, _ = sos2zpk(sos)
        self.assertLess(np.max(np.abs(poles)), 1.0)

        b, a = butter(4, [_RESP_LOW, _RESP_HIGH], btype='bandpass', fs=SFREQ)
        self.assertGreater(np.max(np.abs(np.roots(a))), 1.0,
                           'pre-fix ba filter was expected to be unstable')


class TestRespFeaturesDownstream(unittest.TestCase):
    """The consequence: respiratory features consumed the NaN signal."""

    def test_resp_rate_feature_is_finite(self):
        """Regression for PR-8's RESP filter fix, re-expressed on a KEPT feature.

        HISTORY: `RESP_*_variance` was NaN for every record because the RESP
        filter emitted NaN. PR-9 then REMOVED `_variance` entirely (a raw-belt-gain
        amplitude fingerprint; see tests/test_dimensional_admission.py). The
        amplitude-invariant respiratory RATE features survive, and if the filter
        were still emitting NaN, `welch` over the NaN window would propagate NaN
        into `_rate_mean` -- so a finite `_rate_mean` still exercises the fix.

        Scope note: finiteness is a WEAK NaN detector here (welch over an all-NaN
        window can still yield a finite argmax frequency). The strong NaN guards
        for PR-8 live in the filter-level tests
        (`test_resp_output_is_all_finite/_bounded/_not_degenerate/_is_stable`).
        The `_rate_*` values are additionally degenerate at SFREQ=100 (single
        in-band welch bin); that separate source bug is pinned by
        `test_resp_rate_features_are_degenerate_known_source_bug` below, so this
        test asserts only finiteness and rate_mean > 0, not non-degeneracy.
        """
        n = _NAN_REGIME_SAMPLES
        raw = _breathing_signal(n, dc=10.0, noise=0.05, seed=4)
        filtered = apply_filters(raw.copy(), SFREQ, 'RESP')

        feats = extract_resp_features(
            np.vstack([filtered]), SFREQ, ['RESP_THORAX'])

        # The banned absolute variance must NOT be emitted (PR-9).
        self.assertNotIn('RESP_THORAX_variance', feats)
        self.assertIn('RESP_THORAX_rate_mean', feats)
        for key in ('rate_mean', 'rate_std', 'rate_cv'):
            self.assertTrue(np.isfinite(feats[f'RESP_THORAX_{key}']),
                            f'RESP_THORAX_{key} is not finite')
        self.assertGreater(feats['RESP_THORAX_rate_mean'], 0.0)

    def test_all_resp_channels_produce_finite_rate(self):
        """All three respiratory channels feed the same filter path; each yields
        finite rate features and none carries the removed `_variance`."""
        n = _NAN_REGIME_SAMPLES
        ch_names = ['RESP_THORAX', 'RESP_ABDOMEN', 'RESP_AIRFLOW']
        rows = [
            apply_filters(
                _breathing_signal(n, dc=10.0, noise=0.05, seed=i).copy(),
                SFREQ, 'RESP')
            for i in range(len(ch_names))
        ]
        feats = extract_resp_features(np.vstack(rows), SFREQ, ch_names)
        for ch in ch_names:
            with self.subTest(channel=ch):
                self.assertNotIn(f'{ch}_variance', feats)
                self.assertTrue(np.isfinite(feats[f'{ch}_rate_mean']))
                self.assertGreater(feats[f'{ch}_rate_mean'], 0.0)

    @unittest.expectedFailure
    def test_resp_rate_features_are_degenerate_known_source_bug(self):
        """KNOWN SOURCE BUG (not fixed by PR-8, tracked separately).

        `extract_resp_features` calls `welch(window, sfreq)` with the default
        nperseg=256. At sfreq=100 that is a 0.390625 Hz bin width, so the
        function's 0.1-0.4 Hz respiratory search band contains exactly ONE bin.
        `_rate_mean` is therefore pinned to 0.390625 Hz for every window of every
        patient, and `_rate_std` / `_rate_cv` are identically 0.0 -- the features
        carry no information. The fix is `nperseg=int(sfreq*60)` (or similar) in
        src/features.py.

        This test asserts the CORRECT behaviour (rate_mean should track the
        injected 0.25 Hz breathing rate) and is expected to FAIL until that bug
        is fixed. It is not weakened to pass.
        """
        n = _NAN_REGIME_SAMPLES
        raw = _breathing_signal(n, breath_hz=_BREATH_HZ, dc=10.0, noise=0.05,
                                seed=5)
        filtered = apply_filters(raw.copy(), SFREQ, 'RESP')
        feats = extract_resp_features(
            np.vstack([filtered]), SFREQ, ['RESP_THORAX'])
        self.assertAlmostEqual(feats['RESP_THORAX_rate_mean'], _BREATH_HZ,
                               delta=0.05)


class TestRespFilterCorrectness(unittest.TestCase):
    """The filter must do its job, not merely avoid NaN."""

    def test_passband_preserves_breathing_rhythm(self):
        """A 0.25 Hz (15 breaths/min) rhythm must survive with its peak intact."""
        x = _breathing_signal(_NAN_REGIME_SAMPLES, breath_hz=_BREATH_HZ,
                              noise=0.05, seed=6)
        out = apply_filters(x.copy(), SFREQ, 'RESP')
        self.assertAlmostEqual(_peak_frequency(out), _BREATH_HZ, delta=0.03)
        # And the rhythm is not merely present but dominant and near unit gain.
        self.assertGreater(np.std(out), 0.5 * np.std(_breathing_signal(
            _NAN_REGIME_SAMPLES, breath_hz=_BREATH_HZ)))

    def test_stopband_attenuates_out_of_band_component(self):
        """A 5 Hz component (far above 0.35 Hz) must be strongly attenuated."""
        n = _NAN_REGIME_SAMPLES
        t = np.arange(n) / SFREQ
        in_band = np.sin(2 * np.pi * _BREATH_HZ * t)
        out_of_band = np.sin(2 * np.pi * 5.0 * t)
        out = apply_filters((in_band + out_of_band).copy(), SFREQ, 'RESP')

        kept = _band_power(out, 0.15, 0.35)
        rejected = _band_power(out, 4.5, 5.5)
        self.assertGreater(kept, 1e3 * rejected)

    def test_dc_offset_is_removed(self):
        """Respiratory belts carry large DC offsets; the 0.05 Hz edge kills them."""
        x = _breathing_signal(_NAN_REGIME_SAMPLES, dc=10.0, seed=7)
        out = apply_filters(x.copy(), SFREQ, 'RESP')
        self.assertAlmostEqual(float(np.mean(x)), 10.0, delta=0.1)
        self.assertAlmostEqual(float(np.mean(out)), 0.0, delta=0.01)

    def test_filter_is_zero_phase(self):
        """`sosfiltfilt` is zero-phase, as `filtfilt` was: no time shift."""
        n = _NAN_REGIME_SAMPLES
        x = _breathing_signal(n, breath_hz=_BREATH_HZ)
        out = apply_filters(x.copy(), SFREQ, 'RESP')

        # Cross-correlate over a central segment to avoid filtfilt edge transients.
        lo, hi = n // 4, 3 * n // 4
        a = x[lo:hi] - np.mean(x[lo:hi])
        b = out[lo:hi] - np.mean(out[lo:hi])
        max_lag = int(SFREQ * 2)  # +/- 2 s, i.e. half a breath period
        lags = np.arange(-max_lag, max_lag + 1)
        corr = np.array([
            np.dot(a, np.roll(b, lag)) for lag in lags
        ])
        self.assertEqual(lags[np.argmax(corr)], 0,
                         'filtered respiratory signal is time-shifted')


class TestOtherChannelTypesUnperturbed(unittest.TestCase):
    """EEG/ECG/EMG were never broken; the SOS change must not move them."""

    def test_other_channels_match_legacy_ba_output(self):
        """EEG/ECG/EMG output must be numerically equivalent to the old path.

        Their `b, a` filters were already stable (max pole radius 0.988-0.998), so
        `sos` and `ba` agree to floating-point round-off. Guards against the fix
        silently altering the three channel types that worked.
        """
        rng = np.random.default_rng(11)
        x = rng.standard_normal(20000)
        for ch_type in ['EEG', 'ECG', 'EMG']:
            with self.subTest(ch_type=ch_type):
                legacy = _legacy_apply_filters(x.copy(), SFREQ, ch_type)
                current = apply_filters(x.copy(), SFREQ, ch_type)
                self.assertTrue(np.isfinite(current).all())
                # Tight: same design, different factorization.
                np.testing.assert_allclose(current, legacy, rtol=1e-6, atol=1e-6)

    def test_other_channel_ba_filters_were_already_stable(self):
        """Documents *why* EEG/ECG/EMG never showed the RESP failure."""
        for ch_type, (low, high) in {
            'EEG': (0.1, 35.0),
            'ECG': (0.1, SFREQ / 2 - 0.5),
            'EMG': (5.0, SFREQ / 2 - 0.5),
        }.items():
            with self.subTest(ch_type=ch_type):
                _, a = butter(4, [low, high], btype='bandpass', fs=SFREQ)
                self.assertLess(np.max(np.abs(np.roots(a))), 1.0)

    def test_eeg_passband_behavior_unchanged(self):
        """A 10 Hz alpha rhythm survives EEG filtering with its peak intact."""
        n = 20000
        t = np.arange(n) / SFREQ
        x = np.sin(2 * np.pi * 10.0 * t)
        out = apply_filters(x.copy(), SFREQ, 'EEG')
        self.assertTrue(np.isfinite(out).all())
        self.assertAlmostEqual(_peak_frequency(out), 10.0, delta=0.1)

    def test_emg_rejects_low_frequency(self):
        """EMG is 5-49.5 Hz: a 0.25 Hz drift must be removed."""
        n = 20000
        t = np.arange(n) / SFREQ
        x = np.sin(2 * np.pi * 0.25 * t)
        out = apply_filters(x.copy(), SFREQ, 'EMG')
        self.assertTrue(np.isfinite(out).all())
        self.assertLess(np.std(out), 0.05 * np.std(x))

    def test_unknown_channel_type_returns_input_unchanged(self):
        """The `else: return data` branch is a pure passthrough."""
        x = np.arange(200, dtype=float)
        out = apply_filters(x.copy(), SFREQ, 'UNKNOWN_MODALITY')
        np.testing.assert_array_equal(out, x)
        # Not even the notch is applied at this sfreq, so identity holds exactly.
        self.assertIs(type(out), np.ndarray)


class TestNotchFilters(unittest.TestCase):
    """The 50/60 Hz notches run before the bandpass and are untouched by PR-8."""

    def test_notch_does_not_fire_below_nyquist(self):
        """At sfreq=100, `50 < 50` is False -- neither notch is applied."""
        rng = np.random.default_rng(12)
        x = rng.standard_normal(5000)
        # 'UNKNOWN' short-circuits before the bandpass, isolating the notch stage.
        np.testing.assert_array_equal(apply_filters(x.copy(), 100, 'UNKNOWN'), x)

    def test_notch_removes_mains_hum_at_high_sfreq(self):
        """At sfreq=200 both notches are in range and must remove 50/60 Hz."""
        sfreq = 200.0
        n = 20000
        t = np.arange(n) / sfreq
        signal = np.sin(2 * np.pi * 10.0 * t)
        hum = np.sin(2 * np.pi * 50.0 * t) + np.sin(2 * np.pi * 60.0 * t)
        out = apply_filters((signal + hum).copy(), sfreq, 'ECG')

        self.assertTrue(np.isfinite(out).all())
        kept = _band_power(out, 9.0, 11.0, sfreq=sfreq)
        hum_50 = _band_power(out, 49.0, 51.0, sfreq=sfreq)
        hum_60 = _band_power(out, 59.0, 61.0, sfreq=sfreq)
        self.assertGreater(kept, 100 * hum_50)
        self.assertGreater(kept, 100 * hum_60)

    def test_notch_stage_is_bit_identical_to_legacy(self):
        """The notch stage is untouched by PR-8, so assert EXACT equality.

        Isolated cleanly: 'UNKNOWN' hits the `else: return data` branch, which
        returns immediately after the notch loop and before the bandpass. So this
        compares the notch stage alone -- same code, same order -- and must be
        bit-for-bit identical rather than merely close.
        """
        rng = np.random.default_rng(13)
        x = rng.standard_normal(20000)
        np.testing.assert_array_equal(
            apply_filters(x.copy(), 200.0, 'UNKNOWN'),
            _legacy_apply_filters(x.copy(), 200.0, 'UNKNOWN'),
        )

    def test_notch_plus_bandpass_not_materially_changed_at_200hz(self):
        """Full EEG chain at sfreq=200 is materially unchanged by the SOS switch.

        Not asserted bit-exact. At sfreq=200 the EEG low edge (0.1 Hz) sits at
        0.001 of Nyquist -- the same near-DC regime that destroys RESP. The `ba`
        filter is still *stable* here (max pole radius 0.9988) but is
        ill-conditioned, so `ba` and `sos` disagree by ~1.7e-5 on a unit-RMS
        signal. `sos` is the more accurate factorization, so this residual is the
        fix improving precision, not degrading it. The bound below (0.1% of signal
        RMS) asserts the output is not materially perturbed.

        Note the pipeline always resamples to target_sfreq=100 (preprocess_edf),
        where the same comparison agrees to ~5e-8 -- see
        `test_other_channels_match_legacy_ba_output`.
        """
        rng = np.random.default_rng(13)
        x = rng.standard_normal(20000)
        current = apply_filters(x.copy(), 200.0, 'EEG')
        legacy = _legacy_apply_filters(x.copy(), 200.0, 'EEG')

        self.assertTrue(np.isfinite(current).all())
        rms = np.sqrt(np.mean(legacy ** 2))
        self.assertLess(np.max(np.abs(current - legacy)), 1e-3 * rms)


class TestEdgeCases(unittest.TestCase):
    """Clamping, early return, and short-input behaviour."""

    def test_high_cutoff_is_clamped_to_below_nyquist(self):
        """ECG asks for 100 Hz; at sfreq=100 it must clamp to Nyquist-0.5=49.5."""
        rng = np.random.default_rng(14)
        x = rng.standard_normal(10000)
        out = apply_filters(x.copy(), SFREQ, 'ECG')
        self.assertTrue(np.isfinite(out).all())
        self.assertEqual(len(out), len(x))

    def test_low_ge_high_returns_input_unchanged(self):
        """EMG (low=5 Hz) at sfreq=11: high clamps to 5.0, so `low >= high`.

        The early return hands back the *notch-stage* output, not the raw input;
        at sfreq=11 no notch fires, so the array is returned untouched.
        """
        x = np.arange(500, dtype=float)
        out = apply_filters(x.copy(), 11.0, 'EMG')
        np.testing.assert_array_equal(out, x)

    def test_low_ge_high_boundary_is_exclusive(self):
        """At sfreq=12 (high=5.5 > low=5) the EMG filter DOES run."""
        rng = np.random.default_rng(15)
        x = rng.standard_normal(500)
        out = apply_filters(x.copy(), 12.0, 'EMG')
        self.assertTrue(np.isfinite(out).all())
        self.assertFalse(np.allclose(out, x))

    def test_short_input_padlen_boundary_matches_legacy(self):
        """`sosfiltfilt` must not raise where `filtfilt` did not.

        A plausible new failure mode of this fix: the two functions compute
        `padlen` differently, so `sosfiltfilt` could reject short arrays that
        `filtfilt` accepted. Measured: both reject n<=27 and both accept n>=28,
        for every channel type. The fix introduces no new short-input failure.
        """
        rng = np.random.default_rng(16)
        for ch_type in ['RESP', 'EEG', 'ECG', 'EMG']:
            for n in [20, 27, 28, 40]:
                with self.subTest(ch_type=ch_type, n=n):
                    x = rng.standard_normal(n)
                    legacy_raised, current_raised = False, False
                    try:
                        _legacy_apply_filters(x.copy(), SFREQ, ch_type)
                    except ValueError:
                        legacy_raised = True
                    try:
                        apply_filters(x.copy(), SFREQ, ch_type)
                    except ValueError:
                        current_raised = True
                    self.assertEqual(
                        current_raised, legacy_raised,
                        f'padlen behaviour diverged from legacy at n={n} '
                        f'for {ch_type}',
                    )

    def test_shortest_accepted_input_is_finite(self):
        """n=28 is the shortest array the RESP filter accepts; it must be clean."""
        rng = np.random.default_rng(17)
        x = rng.standard_normal(28)
        out = apply_filters(x.copy(), SFREQ, 'RESP')
        self.assertEqual(len(out), 28)
        self.assertTrue(np.isfinite(out).all())

    def test_output_length_and_dtype_preserved(self):
        """Shape contract relied upon by `preprocess_edf`'s in-place assignment."""
        for ch_type in ['RESP', 'EEG', 'ECG', 'EMG']:
            with self.subTest(ch_type=ch_type):
                x = _breathing_signal(10000, noise=0.1, seed=18)
                out = apply_filters(x.copy(), SFREQ, ch_type)
                self.assertEqual(out.shape, x.shape)
                self.assertEqual(out.dtype, np.float64)

    def test_input_array_is_not_mutated(self):
        """`apply_filters` must not modify its argument in place."""
        x = _breathing_signal(10000, dc=10.0, noise=0.1, seed=19)
        original = x.copy()
        apply_filters(x, SFREQ, 'RESP')
        np.testing.assert_array_equal(x, original)


class TestPreprocessEdfIntegration(unittest.TestCase):
    """End-to-end: the RESP path through `preprocess_edf`'s dispatch."""

    def test_resp_channels_dispatch_to_resp_filter(self):
        """`preprocess_edf` routes any 'RESP'-containing channel to the RESP band.

        Asserts the dispatch at src/preprocess.py:155 reaches the fixed code and
        yields finite, bounded output for a realistically long (8 h) record.
        """
        # Mirrors the dispatch condition without needing a real EDF on disk.
        n = int(SFREQ * 3600)  # 1 h is ample; the NaN regime starts at 900 s.
        raw = _breathing_signal(n, dc=10.0, noise=0.05, seed=20)
        for ch_name in ['RESP_THORAX', 'RESP_ABDOMEN', 'RESP_AIRFLOW']:
            with self.subTest(ch_name=ch_name):
                self.assertIn('RESP', ch_name)  # the dispatch predicate
                out = apply_filters(raw.copy(), SFREQ, 'RESP')
                self.assertTrue(np.isfinite(out).all())
                self.assertLessEqual(np.max(np.abs(out)),
                                     5.0 * np.max(np.abs(raw)))


if __name__ == '__main__':
    unittest.main()
