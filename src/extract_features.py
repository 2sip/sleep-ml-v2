"""
MIT License

Copyright (c) 2026

Consolidates preprocessed signal cache into a master feature CSV.

All features produced by get_all_features() are preserved — spectral,
CAISR-derived, and demographic. Metadata columns (SiteID,
Cognitive_Impairment, BidsFolder) are appended for use by the LOSO
pipeline. Feature filtering and selection happen downstream in
team_code.py (ABD step), not here.
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

# Allow `from features import ...` and `from helper_code import ...` when
# this script is invoked as `python3 src/extract_features.py` from the
# project root.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from features import get_all_features  # noqa: E402
from annotations import read_caisr_annotations  # noqa: E402

try:
    from helper_code import ALGORITHMIC_ANNOTATIONS_SUBFOLDER
except ImportError:
    ALGORITHMIC_ANNOTATIONS_SUBFOLDER = 'algorithmic_annotations'


def _load_caisr(data_dir, site, base_name):
    """Load CAISR annotation EDF at native per-channel rates.

    Returns (channel_dict, ch_names). channel_dict maps each lowercase channel
    label to a (data, sampling_frequency) tuple (native rate, no MNE resample);
    returns ({}, []) when the file is missing, unreadable, or has no usable
    channels.
    """
    path = os.path.join(
        data_dir, ALGORITHMIC_ANNOTATIONS_SUBFOLDER, site,
        f'{base_name}_caisr_annotations.edf',
    )
    caisr = read_caisr_annotations(path)
    if not caisr:
        return {}, []
    return caisr, list(caisr.keys())


def main():
    parser = argparse.ArgumentParser(
        description='Extract features from preprocessed NPZ cache to a CSV.'
    )
    parser.add_argument('--cache_dir', default='./cache')
    parser.add_argument('--data_dir', default='./data')
    parser.add_argument('--output', default='features.csv')
    args = parser.parse_args()

    demog_files = glob.glob(
        os.path.join(args.data_dir, '**/demographics.csv'), recursive=True
    )
    if not demog_files:
        print('ERROR: no demographics.csv found under', args.data_dir)
        return

    all_demog = pd.concat(
        [pd.read_csv(f) for f in demog_files], ignore_index=True
    )

    npz_files = glob.glob(
        os.path.join(args.cache_dir, '**/*.npz'), recursive=True
    )
    if not npz_files:
        print('ERROR: no .npz files found under', args.cache_dir)
        return

    rows = []
    for npz_file in npz_files:
        try:
            npz = np.load(npz_file)
            physio_data = npz['data']
            physio_ch_names = npz['ch_names'].tolist()

            base_name = os.path.basename(npz_file).replace('.npz', '')
            # NPZ files are named <bids_folder>_ses-<N>
            bids_folder = base_name.split('_ses-')[0]
            site = os.path.basename(os.path.dirname(npz_file))

            patient_row = all_demog[all_demog['BidsFolder'] == bids_folder]
            if patient_row.empty:
                print(f'WARNING: no demographics for {bids_folder}, skipping.')
                continue

            demographics = patient_row.iloc[0].to_dict()

            algo_data, algo_names = _load_caisr(args.data_dir, site, base_name)

            feats = get_all_features(
                physio_data, physio_ch_names,
                algo_data, algo_names,
                demographics,
            )

            # Append metadata required by the LOSO evaluation script.
            feats['SiteID'] = site
            feats['Cognitive_Impairment'] = demographics.get(
                'Cognitive_Impairment', np.nan
            )
            feats['BidsFolder'] = bids_folder

            rows.append(feats)

        except Exception as exc:
            print(f'WARNING: skipping {npz_file}: {exc}')
            continue

    if rows:
        pd.DataFrame(rows).to_csv(args.output, index=False)
        print(f'Saved {len(rows)} patients to {args.output}.')
    else:
        print('No features extracted.')


if __name__ == '__main__':
    main()
