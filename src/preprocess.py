"""
MIT License
Copyright (c) 2026
Standardization and Preprocessing for clinical EDF files.
"""
from __future__ import annotations
import os, glob, mne, numpy as np, pandas as pd, argparse
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt

# Canonical channel definitions at module level so _find_needed_picks can use
# them without constructing local dicts on every call.
_CANONICAL_MAP = {
    'F3-M2': ['F3-M2', 'F3:M2', 'F3/M2', 'F3-A2', 'F3:A2', 'F3-REF', 'F3:REF'],
    'F4-M1': ['F4-M1', 'F4:M1', 'F4/M1', 'F4-A1', 'F4:A1', 'F4-REF', 'F4:REF'],
    'C3-M2': ['C3-M2', 'C3:M2', 'C3/M2', 'C3-A2', 'C3:A2', 'C3-REF', 'C3:REF'],
    'C4-M1': ['C4-M1', 'C4:M1', 'C4/M1', 'C4-A1', 'C4-A1', 'C4-REF', 'C4:REF'],
    'O1-M2': ['O1-M2', 'O1:M2', 'O1/M2', 'O1-A2', 'O1:A2', 'O1-REF', 'O1:REF'],
    'O2-M1': ['O2-M1', 'O2:M1', 'O2/M1', 'O2-A1', 'O2:A1', 'O2-REF', 'O2:REF'],
    'SPO2': ['SPO2', 'SAO2', 'SPO2_AVG', 'SPO2-REF', 'SAO2_AVG'],
    'RESP_THORAX': ['THORAX', 'CHEST', 'THROAT', 'CHEST_EFFORT', 'THORAX_EFFORT', 'RESPITRACE CHEST', 'THORACIC'],
    'RESP_ABDOMEN': ['ABDOMINAL', 'ABDOMEN', 'ABD', 'ABDO_EFFORT', 'ABD_EFFORT', 'RESPITRACE ABDOM'],
    'RESP_AIRFLOW': ['AIRFLOW', 'C-FLOW', 'CFLOW', 'FLOW_DR', 'NASAL PRESSURE', 'NPT', 'THERM', 'THERMISTOR', 'PTAF', 'FLOW', 'NASAL'],
}

# Canonical EEG channel names, used for EXACT-match channel typing after
# get_canonical_channels() has renamed channels to their canonical form. Exact
# match (not substring) is required: 'O2' is a substring of 'SPO2', so substring
# matching mis-typed the SpO2 channel as EEG and bandpass-filtered / spectrally
# analysed it. See _CANONICAL_MAP keys for the full set.
_EEG_CANONICAL = frozenset({'F3-M2', 'F4-M1', 'C3-M2', 'C4-M1', 'O1-M2', 'O2-M1'})
_COMP_ALIASES = {
    'F3': ['F3', 'EEG F3', 'F3-REF'], 'F4': ['F4', 'EEG F4', 'F4-REF'],
    'C3': ['C3', 'EEG C3', 'C3-REF'], 'C4': ['C4', 'EEG C4', 'C4-REF'],
    'O1': ['O1', 'EEG O1', 'O1-REF'], 'O2': ['O2', 'EEG O2', 'O2-REF'],
    'M1': ['M1', 'A1', 'EEG M1', 'EEG A1', 'REF', 'M1-REF'],
    'M2': ['M2', 'A2', 'EEG M2', 'EEG A2', 'REF', 'M2-REF'],
}


def normalize_channel_name(name): return name.upper().replace(':', '-').strip()


# Chin-EMG resolution for RSWA. Chin EMG carries the REM-atonia signal at 10-100 Hz,
# ABOVE the 100 Hz preprocess cache's Nyquist (50 Hz), so it must be read at NATIVE
# rate directly from the raw EDF, bypassing the resampled NPZ cache.
_CHIN_SINGLE = ['CHIN1-CHIN2', 'CHIN EMG', 'CHIN_EMG', 'EMG CHIN', 'CHIN-EMG',
                'SUBMENTAL', 'EMG.SUBM', 'CHIN']
_CHIN_BIPOLAR = [('CHIN1', 'CHIN2'), ('CHIN1', 'CHIN3'), ('CHINL', 'CHINR'),
                 ('CHIN L', 'CHIN R'), ('EMG1', 'EMG2')]


def load_chin_emg_native(edf_path):
    """Read chin EMG at its native sampling rate from the raw EDF (no resample).

    Returns (emg_1d, sfreq) or (None, None) if no chin EMG channel is resolvable
    or the file cannot be read. Prefers a pre-formed bipolar chin channel, then a
    CHIN1/CHIN2 (or EMG1/EMG2) pair differenced, then a lone chin channel. Leg-EMG
    channels are excluded. Uses preload=False + pick so only the chin channel(s)
    are loaded from disk (bounded RAM), matching preprocess_edf's pattern.
    """
    import mne
    try:
        raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)
    except Exception:
        return None, None
    up = [normalize_channel_name(c) for c in raw.ch_names]

    def _load(norm_names):
        # norm_names are NORMALIZED labels; resolve to original names via `up`.
        idxs = [up.index(n) for n in norm_names]
        raw.pick([raw.ch_names[i] for i in idxs])
        raw.load_data(verbose=False)
        after = [normalize_channel_name(c) for c in raw.ch_names]
        return raw.get_data(), after

    for s in _CHIN_SINGLE:            # pre-formed single/bipolar-labelled chin channel
        if s in up:
            d, _ = _load([s]); return d[0], float(raw.info['sfreq'])
    for a, b in _CHIN_BIPOLAR:        # difference a raw pair
        if a in up and b in up:
            d, after = _load([a, b])
            return d[after.index(a)] - d[after.index(b)], float(raw.info['sfreq'])
    for c in up:                      # lone chin/EMG, never a leg channel
        if ('CHIN' in c or c == 'EMG') and 'LEG' not in c and 'LAT' not in c and 'RAT' not in c:
            d, _ = _load([c]); return d[0], float(raw.info['sfreq'])
    return None, None


def _find_needed_picks(ch_names_raw: list[str]) -> list[int]:
    """Return sorted indices of channels needed for canonical channel extraction.

    Used with preload=False so MNE loads only required channels from disk,
    cutting per-worker RAM from ~30-channel EDF (~800 MB) to ~10 channels (~270 MB).
    Returns [] when no canonical channels are identifiable (caller loads all channels).

    Invariant: if this returns non-empty, get_canonical_channels() on the picked raw
    is guaranteed to return non-None data — so the fallback (raw.get_data() with all
    channels) is only reachable when this returns [], meaning no picking was done.
    Differential components are only added when BOTH halves are present.
    """
    ch_upper = [c.upper() for c in ch_names_raw]
    needed: set[int] = set()
    for target, aliases in _CANONICAL_MAP.items():
        # Iterate aliases in PRIORITY order (not channel order) and pick the
        # first alias present, mirroring get_canonical_channels() exactly. Issue
        # #31: the old `next(i for i,c in enumerate(ch_upper) if c in aliases)`
        # returned the earliest CHANNEL matching any alias, so when an EDF held
        # several airflow candidates (e.g. CFLOW, AIRFLOW, PTAF) selective load
        # picked a different physical channel than full load resolved.
        direct_alias = next((a for a in aliases if a in ch_upper), None)
        if direct_alias is not None:
            needed.add(ch_upper.index(direct_alias))
        elif '-' in target:
            base_k, ref_k = target.split('-')
            base_idx = next(
                (ch_upper.index(a) for a in _COMP_ALIASES.get(base_k, []) if a in ch_upper),
                None,
            )
            ref_idx = next(
                (ch_upper.index(a) for a in _COMP_ALIASES.get(ref_k, []) if a in ch_upper),
                None,
            )
            # Only add both if both halves exist — partial presence can't form the
            # differential, so including just one half would waste the picked slot
            # and risk confusing the fallback path.
            if base_idx is not None and ref_idx is not None:
                needed.add(base_idx)
                needed.add(ref_idx)
    return sorted(needed)


def apply_filters(data, sfreq, ch_type):
    for freq in [50, 60]:
        if freq < sfreq / 2:
            b, a = iirnotch(freq, 30, sfreq)
            data = filtfilt(b, a, data)
    if ch_type == 'EEG': low, high = 0.1, 35
    elif ch_type == 'ECG': low, high = 0.1, 100
    elif ch_type == 'EMG': low, high = 5, 450
    elif ch_type == 'RESP': low, high = 0.05, 0.35
    else: return data
    high = min(high, sfreq / 2 - 0.5)
    if low >= high: return data
    # Second-order sections, not transfer-function (b, a) form. RESP normalizes
    # to 0.001-0.007 of Nyquist at 100 Hz; the ba coefficients lose all precision
    # that close to DC and filtfilt returns all-NaN.
    sos = butter(4, [low, high], btype='bandpass', fs=sfreq, output='sos')
    return sosfiltfilt(sos, data)


def get_canonical_channels(raw):
    existing_chs = [ch.upper() for ch in raw.ch_names]
    data_list, found_names = [], []
    for target, aliases in _CANONICAL_MAP.items():
        match = next((a for a in aliases if a in existing_chs), None)
        if match:
            data_list.append(raw.get_data(picks=raw.ch_names[existing_chs.index(match)]))
            found_names.append(target); continue
        if '-' in target:
            base_k, ref_k = target.split('-')
            base_m = next((a for a in _COMP_ALIASES.get(base_k, []) if a in existing_chs), None)
            ref_m = next((a for a in _COMP_ALIASES.get(ref_k, []) if a in existing_chs), None)
            if base_m and ref_m:
                d_base = raw.get_data(picks=raw.ch_names[existing_chs.index(base_m)])
                d_ref = raw.get_data(picks=raw.ch_names[existing_chs.index(ref_m)])
                data_list.append(d_base - d_ref); found_names.append(target)
    if not data_list: return None, []
    return np.concatenate(data_list, axis=0), found_names


def preprocess_edf(
    edf_path: str,
    target_sfreq: int = 100,
    duration_hrs: int = 8,
) -> tuple[np.ndarray | None, list[str]]:
    """Load, montage-standardize, filter, and crop/pad one physio EDF.

    Returns (data, ch_names) where data is shape (n_channels, n_samples) and
    n_samples == duration_hrs*3600*target_sfreq, or (None, []) if the file
    cannot be read or yields no usable channels. data.shape[0] == len(ch_names)
    always holds when data is not None.

    Memory note: loads with preload=False, picks only needed channels, then
    calls load_data() so MNE reads only ~10 channels from disk instead of all
    ~30. Reduces peak worker RAM from ~800 MB to ~270 MB per EDF.
    """
    try:
        # Header-only load first; pick before loading data to limit RAM.
        raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)
        needed_picks = _find_needed_picks(raw.ch_names)
        if needed_picks:
            raw.pick(needed_picks)
        raw.load_data()
    except Exception:
        return None, []

    try:
        orig_sfreq = raw.info['sfreq']
        data, ch_names = get_canonical_channels(raw)
        if data is None:
            raw.resample(target_sfreq)
            data = raw.get_data()
            ch_names = [normalize_channel_name(ch) for ch in raw.ch_names]
        else:
            info = mne.create_info(ch_names=ch_names, sfreq=orig_sfreq, ch_types='eeg')
            raw_std = mne.io.RawArray(data, info, verbose=False)
            raw_std.resample(target_sfreq)
            data = raw_std.get_data()
            del raw_std
        del raw  # release MNE object; keep only the numpy array

        for i, ch_name in enumerate(ch_names):
            if ch_name in _EEG_CANONICAL: data[i] = apply_filters(data[i], target_sfreq, 'EEG')
            elif 'RESP' in ch_name: data[i] = apply_filters(data[i], target_sfreq, 'RESP')
            elif 'EKG' in ch_name or 'ECG' in ch_name: data[i] = apply_filters(data[i], target_sfreq, 'ECG')
            elif 'EMG' in ch_name or 'CHIN' in ch_name: data[i] = apply_filters(data[i], target_sfreq, 'EMG')
        # Cap at duration_hrs to bound RAM/runtime, but DO NOT zero-pad shorter
        # records. Padding to a fixed 8 h window silently corrupts every
        # duration-normalized feature: padded zeros counted as SpO2 < 90% (T90),
        # dragged the SpO2 normalizer median to ~0 (rejecting short records to
        # all-NaN), diluted per-hour event rates, and filled whole quarters of the
        # SWA-decay window with zeros. Downstream features use the true array
        # length, so keeping the real (shorter) length makes them duration-aware.
        target_samples = int(duration_hrs * 3600 * target_sfreq)
        if data.shape[1] > target_samples:
            data = data[:, :target_samples]
        return data, ch_names
    except Exception:
        return None, []


def process_site(site_path, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    edf_files = sorted(glob.glob(os.path.join(site_path, "*.edf")))
    print(f"  Found {len(edf_files)} files in {site_path}")
    for i, edf_file in enumerate(edf_files):
        file_name = os.path.basename(edf_file)
        cache_path = os.path.join(cache_dir, file_name.replace('.edf', '.npz'))
        if os.path.exists(cache_path): continue
        print(f"    [{i+1}/{len(edf_files)}] Processing {file_name}...")
        try:
            data, ch_names = preprocess_edf(edf_file)
            np.savez_compressed(cache_path, data=data, ch_names=ch_names)
        except Exception as e: print(f"Error processing {edf_file}: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--data_dir", default="./data"); parser.add_argument("--cache_dir", default="./cache"); args = parser.parse_args()

    # Discovery Logic
    found = False
    # Check 1: Direct physiological_data child
    physio_path = os.path.join(args.data_dir, "physiological_data")
    if os.path.exists(physio_path):
        found = True
        for site in sorted(os.listdir(physio_path)):
            if os.path.isdir(os.path.join(physio_path, site)):
                process_site(os.path.join(physio_path, site), os.path.join(args.cache_dir, site))

    # Check 2: training_set/physiological_data child
    if not found:
        for sub in ['training_set', 'supplementary_set']:
            physio_path = os.path.join(args.data_dir, sub, "physiological_data")
            if os.path.exists(physio_path):
                found = True
                for site in sorted(os.listdir(physio_path)):
                    if os.path.isdir(os.path.join(physio_path, site)):
                        process_site(os.path.join(physio_path, site), os.path.join(args.cache_dir, sub, site))

    if not found:
        print(f"CRITICAL ERROR: No 'physiological_data' folder found in {args.data_dir}")
        print("Expected structure: <data_dir>/physiological_data or <data_dir>/training_set/physiological_data")
