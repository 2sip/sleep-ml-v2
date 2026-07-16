"""
MIT License

Copyright (c) 2026

Native-rate reader for CAISR algorithmic annotation EDFs.

CAISR annotation EDFs are heterogeneous-sample-rate: different channels are
stored at different sampling frequencies within one file (2 Hz for arousal/
prob-arous, 1 Hz for limb/resp, 0.0333 Hz — one sample per 30-s epoch — for
stage and the per-stage probabilities). Reading such a file with
`mne.io.read_raw_edf` reports a single sfreq (the maximum) and sinc-resamples
every slower channel up to it, producing Gibbs-ringing garbage on the slow
stage/probability channels.

This module reads each channel at its own native rate using `edfio` (already a
dependency, used by helper_code) and returns a plain dict keyed by lowercase
channel label, mapping to a `(data, sampling_frequency)` tuple. There is no
single scalar sfreq for the file — each channel carries its own — which
structurally removes the divide-by-zero class that a truncated file-level sfreq
scalar produced.
"""

import logging
import os

import edfio
import numpy as np

logger = logging.getLogger(__name__)

# Type alias for the reader's return value: label_lower -> (data, sampling_freq).
CaisrAnnotations = dict


def read_caisr_annotations(path: str, verbose: bool = False) -> CaisrAnnotations | None:
  """Read a CAISR annotation EDF, returning each channel at its native rate.

  Args:
    path: Path to the CAISR annotation EDF.
    verbose: If True, log a warning when the file is missing or unreadable.

  Returns:
    A dict mapping the lowercase channel label to a
    ``(data, sampling_frequency)`` tuple, where ``data`` is a 1-D float
    ``np.ndarray`` at that channel's own native rate. Channels are read
    independently, so the arrays have different lengths. Returns ``None`` when
    the file does not exist or cannot be read. May return an empty dict if the
    file has no usable channels (e.g. all channels zero-length or with a
    non-positive sampling frequency); callers treat an empty dict the same as
    "no CAISR features", since ``if caisr_data:`` is falsy.

    Channels with zero-length data or a non-finite/non-positive sampling
    frequency are skipped, so downstream duration arithmetic
    (``len(channel) / sfreq``) can never divide by zero.
  """
  if not os.path.exists(path):
    if verbose:
      logger.warning("  [CAISR] annotation EDF not found: %s", path)
    return None

  try:
    edf = edfio.read_edf(path, lazy_load_data=False)
  except Exception as exc:  # noqa: BLE001 - degrade to physio-only on any read error
    if verbose:
      logger.warning("  [CAISR] unreadable annotation EDF %s (%s)", path, exc)
    return None

  channels: CaisrAnnotations = {}
  for signal in edf.signals:
    label = signal.label.strip().lower()
    try:
      sfreq = float(signal.sampling_frequency)
    except (AttributeError, TypeError, ValueError):
      continue
    if not np.isfinite(sfreq) or sfreq <= 0:
      # A truncated or garbage per-channel rate would poison duration math.
      continue

    data = np.asarray(signal.data, dtype=float)
    if data.size == 0:
      # Zero-length channels carry no information and break duration arithmetic.
      continue

    channels[label] = (data, sfreq)

  return channels
