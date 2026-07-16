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

Tests for src/annotations.py — the native-rate CAISR annotation reader.

GROUND_TRUTH.md §10e: CAISR annotation EDFs are heterogeneous-sample-rate. A
single file stores arousal/prob-arous at 2 Hz, limb/resp at 1 Hz, and stage +
per-stage probabilities at 0.0333 Hz (one label per 30-s epoch).
``mne.io.read_raw_edf`` reports ONE sfreq (the file max) and sinc-resamples
every slower channel up to it, producing Gibbs-ringing garbage on the slow
stage/probability channels (a 921-epoch hypnogram becomes 55,260 interpolated
floats). ``read_caisr_annotations`` replaces that by reading each channel at its
own native rate via edfio and returning ``{label_lower: (data, sfreq)}``.

These tests encode the verified true facts:
  * native rates: arousal/prob-arous 2 Hz, limb/resp 1 Hz, stage/prob-* 0.0333 Hz
  * channel counts 11/10/7/6 across the four real fixtures
  * labels are lowercased (the reincarnation of the old MNE key-casing invariant)
  * missing/corrupt file -> None; a per-channel bad rate or zero-length channel
    is skipped, never crashed on; all-channels-skipped -> {} (falsy), not None.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from src.annotations import read_caisr_annotations

FIXTURE_DIR = Path(__file__).parent / 'fixtures' / 'caisr'

# (filename, n_channels, {channel: expected_native_sfreq}).  Only channels that
# exist in that fixture are listed; each carries its OWN native rate.
REAL_FIXTURES = [
    ('S0001_11ch_2Hz.edf', 11,
     {'stage_caisr': 1.0 / 30.0, 'resp_caisr': 1.0, 'arousal_caisr': 2.0,
      'limb_caisr': 1.0, 'caisr_prob_arous': 2.0, 'caisr_prob_n3': 1.0 / 30.0}),
    ('I0007_10ch_2Hz.edf', 10,
     {'stage_caisr': 1.0 / 30.0, 'resp_caisr': 1.0, 'arousal_caisr': 2.0,
      'caisr_prob_arous': 2.0, 'caisr_prob_n2': 1.0 / 30.0}),
    ('I0007_7ch_1Hz.edf', 7,
     {'stage_caisr': 1.0 / 30.0, 'limb_caisr': 1.0, 'caisr_prob_r': 1.0 / 30.0}),
    ('I0007_6ch_0.033Hz.edf', 6,
     {'stage_caisr': 1.0 / 30.0, 'caisr_prob_w': 1.0 / 30.0}),
]


# ---------------------------------------------------------------------------
# A minimal stand-in for edfio's read result, so the reader's skip branches
# (bad sfreq / zero-length data) can be exercised without a crafted EDF file.
# ---------------------------------------------------------------------------

class _FakeSignal:
    def __init__(self, label, sampling_frequency, data):
        self.label = label
        self.sampling_frequency = sampling_frequency
        self.data = data


class _FakeEdf:
    def __init__(self, signals):
        self.signals = signals


def _touch(tmp_path):
    """Create a placeholder file so the reader's os.path.exists guard passes
    before edfio.read_edf (patched) is reached."""
    p = tmp_path / 'x.edf'
    p.write_bytes(b'placeholder')
    return str(p)


# ===========================================================================
# 1. The four real fixtures: shape, native per-channel rates, lowercase labels
# ===========================================================================

@pytest.mark.parametrize('filename,n_ch,expected_rates', REAL_FIXTURES)
def test_real_fixture_channel_count_and_native_rates(filename, n_ch, expected_rates):
    """Each real CAISR EDF yields per-channel (array, native_sfreq) tuples.

    This is the core native-rate contract: the slow stage/probability channels
    keep their 0.0333 Hz rate instead of being resampled to the file max, and
    every listed channel reports the rate GROUND_TRUTH.md §10e verified.
    """
    result = read_caisr_annotations(str(FIXTURE_DIR / filename))

    assert result is not None
    assert len(result) == n_ch
    for ch, expected_sfreq in expected_rates.items():
        assert ch in result, f'{filename}: expected channel {ch!r}'
        data, sfreq = result[ch]
        assert isinstance(data, np.ndarray)
        assert data.ndim == 1 and data.size > 0
        assert sfreq == pytest.approx(expected_sfreq, rel=1e-3), (
            f'{filename}:{ch} native sfreq {sfreq} != {expected_sfreq}'
        )


@pytest.mark.parametrize('filename,n_ch,expected_rates', REAL_FIXTURES)
def test_real_fixture_labels_are_lowercased(filename, n_ch, expected_rates):
    """Reincarnated key-casing invariant (was test_caisr_key_casing under MNE).

    Feature functions check lowercase literals ('stage_caisr', ...). The reader
    is now the single place that lowercases labels, so casing STILL matters —
    only the mechanism moved from team_code's MNE loop to edfio here.
    """
    result = read_caisr_annotations(str(FIXTURE_DIR / filename))
    assert result is not None
    for key in result:
        assert key == key.lower(), f'{filename}: label {key!r} not lowercased'
    assert 'stage_caisr' in result


@pytest.mark.parametrize('filename,n_ch,expected_rates', REAL_FIXTURES)
def test_channel_arrays_have_native_lengths_not_resampled(filename, n_ch, expected_rates):
    """A 0.0333 Hz stage channel is ~900 epochs, never the ~55k the file-max
    resample would produce; a 2 Hz channel is far longer than the stage channel.
    """
    result = read_caisr_annotations(str(FIXTURE_DIR / filename))
    stage_len = len(result['stage_caisr'][0])
    assert 700 < stage_len < 1000, (
        f'{filename}: stage_caisr has {stage_len} samples; a native 0.0333 Hz '
        f'hypnogram is ~900 epochs, an MNE-resampled one would be ~55,000'
    )
    # Any 2 Hz channel present must be ~60x longer than the 0.0333 Hz stage one.
    fast = [k for k, (_, sf) in result.items() if sf == pytest.approx(2.0, rel=1e-3)]
    for k in fast:
        assert len(result[k][0]) > 30 * stage_len


# ===========================================================================
# 2. Failure / degradation modes
# ===========================================================================

def test_missing_file_returns_none():
    """A path that does not exist -> None (caller degrades to physio-only)."""
    assert read_caisr_annotations(str(FIXTURE_DIR / 'does_not_exist.edf')) is None


def test_corrupt_file_returns_none(tmp_path):
    """A garbage / truncated EDF makes edfio raise -> None, never propagates."""
    bad = tmp_path / 'corrupt_caisr_annotations.edf'
    bad.write_bytes(b'not an edf header, not even close')
    assert read_caisr_annotations(str(bad)) is None


def test_missing_file_logs_when_verbose(caplog):
    import logging
    with caplog.at_level(logging.WARNING, logger='src.annotations'):
        read_caisr_annotations(str(FIXTURE_DIR / 'nope.edf'), verbose=True)
    assert 'annotation EDF not found' in caplog.text


def test_corrupt_file_logs_when_verbose(tmp_path, caplog):
    import logging
    bad = tmp_path / 'corrupt.edf'
    bad.write_bytes(b'garbage')
    with caplog.at_level(logging.WARNING, logger='src.annotations'):
        read_caisr_annotations(str(bad), verbose=True)
    assert 'unreadable annotation EDF' in caplog.text


def test_zero_length_channel_is_skipped_not_crashed(tmp_path):
    """A channel with empty data is dropped (it would break len/sfreq math),
    while a well-formed sibling channel survives."""
    fake = _FakeEdf([
        _FakeSignal('STAGE_CAISR', 1.0 / 30.0, np.array([1.0, 2.0, 5.0])),
        _FakeSignal('EMPTY_CAISR', 2.0, np.array([])),
    ])
    with patch('src.annotations.edfio.read_edf', return_value=fake):
        result = read_caisr_annotations(_touch(tmp_path))
    assert 'stage_caisr' in result
    assert 'empty_caisr' not in result
    assert result['stage_caisr'][1] == pytest.approx(1.0 / 30.0)


@pytest.mark.parametrize('bad_sfreq', [0, 0.0, -1.0, float('nan'),
                                       float('inf'), float('-inf'), None, 'x'])
def test_bad_sampling_frequency_channel_is_skipped(tmp_path, bad_sfreq):
    """A non-positive / non-finite / non-numeric per-channel rate is skipped so
    downstream ``len(x) / sfreq`` can never divide by zero — this is the
    structural elimination of the §10c ZeroDivisionError."""
    fake = _FakeEdf([
        _FakeSignal('STAGE_CAISR', 1.0 / 30.0, np.array([1.0, 2.0, 5.0])),
        _FakeSignal('BAD_CAISR', bad_sfreq, np.array([1.0, 2.0, 3.0])),
    ])
    with patch('src.annotations.edfio.read_edf', return_value=fake):
        result = read_caisr_annotations(_touch(tmp_path))
    assert 'stage_caisr' in result
    assert 'bad_caisr' not in result


def test_all_channels_skipped_returns_empty_dict_not_none(tmp_path):
    """When every channel is unusable the reader returns {} (falsy), NOT None.
    None is reserved for missing/corrupt files; callers treat both as
    "no CAISR features" because ``if caisr_data:`` is falsy either way."""
    fake = _FakeEdf([
        _FakeSignal('A', 0.0, np.array([1.0])),
        _FakeSignal('B', 2.0, np.array([])),
    ])
    with patch('src.annotations.edfio.read_edf', return_value=fake):
        result = read_caisr_annotations(_touch(tmp_path))
    assert result == {}
    assert result is not None


def test_labels_are_stripped_and_lowercased(tmp_path):
    """Whitespace is stripped and case folded on the label (edfio labels can
    carry trailing spaces from the fixed-width EDF header)."""
    fake = _FakeEdf([_FakeSignal('  Stage_Caisr  ', 1.0 / 30.0, np.array([1.0, 2.0]))])
    with patch('src.annotations.edfio.read_edf', return_value=fake):
        result = read_caisr_annotations(_touch(tmp_path))
    assert list(result.keys()) == ['stage_caisr']


# ===========================================================================
# 3. Regression vs the MNE path: native epochs, not the resampled count
# ===========================================================================

def test_native_stage_count_beats_mne_resampled_count():
    """DOCUMENTS MASTER'S BUG. Reading S0001 natively recovers ~921 stage
    epochs; the master path (mne.io.read_raw_edf) sinc-resamples the 0.0333 Hz
    stage channel up to the 2 Hz file max, yielding ~55,260 interpolated floats
    on which exact-equality stage masks (features.py) collapse to near-empty.

    Both paths are exercised here so the contrast is machine-checked on the
    branch (the new suite cannot run on master — it imports src.annotations,
    which master lacks).
    """
    import mne

    native = read_caisr_annotations(str(FIXTURE_DIR / 'S0001_11ch_2Hz.edf'))
    native_stage, native_sfreq = native['stage_caisr']

    raw = mne.io.read_raw_edf(str(FIXTURE_DIR / 'S0001_11ch_2Hz.edf'),
                              preload=True, verbose=False)
    mne_stage = raw.get_data(picks='stage_caisr')[0]

    assert len(native_stage) == 921
    assert native_sfreq == pytest.approx(1.0 / 30.0, rel=1e-3)
    assert len(mne_stage) == 55260
    # Native hypnogram is a small integer alphabet; MNE's is a ringing continuum.
    assert len(np.unique(np.rint(native_stage))) <= 8
    assert len(np.unique(mne_stage)) > 10000
    # Gibbs overshoot: MNE returns a physically impossible stage code > 9.
    assert mne_stage.max() > 9.0
    assert native_stage.max() <= 9.0
