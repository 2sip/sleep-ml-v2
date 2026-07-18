#!/usr/bin/env python
"""
MIT License

Copyright (c) 2026

Stage a small local dataset for the container smoke test (aws/local/smoke.sh),
sourcing from the LOCAL kaggle cache — no bulk download.

  - TRAIN: a labelled subset of the local training_set (a few positives +
    negatives across >= 2 sites) so team_code.train_model runs the real paths.
  - TEST : the local supplementary_set (10 I0004 + 10 I0007 records). The
    supplementary CAISR annotations are NOT in the local cache, so we fetch just
    those (~10 MB) from S3 — they are the degraded 6ch/1Hz/0.033Hz I0007 shapes
    that crashed the old pipeline and are the whole point of this smoke.

Records are HARDLINKED into the staging dir when possible (instant, same disk),
falling back to copy across filesystems. Only the tiny supplementary CAISR files
cross the network.
"""

import argparse
import os
import shutil
import subprocess
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from helper_code import HEADERS  # noqa: E402

PHYSIO = 'physiological_data'
CAISR = 'algorithmic_annotations'
_KAGGLE = os.path.expanduser(
    '~/.cache/kagglehub/datasets/physionet/physionetchallenge2026data/versions/2')


def _place(src, dest):
    """Hardlink src->dest (instant, same fs); fall back to copy. Skip if src absent."""
    if not os.path.exists(src):
        return False
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest):
        return True
    try:
        os.link(src, dest)
    except OSError:
        shutil.copy2(src, dest)
    return True


def _place_record(src_root, site, bids, ses, dest_root, caisr_bucket=None):
    stem = f'{bids}_ses-{ses}'
    _place(os.path.join(src_root, PHYSIO, site, f'{stem}.edf'),
           os.path.join(dest_root, PHYSIO, site, f'{stem}.edf'))
    caisr_rel = f'{CAISR}/{site}/{stem}_caisr_annotations.edf'
    if not _place(os.path.join(src_root, caisr_rel), os.path.join(dest_root, caisr_rel)):
        # Not local (supplementary case) -> fetch the small CAISR file from S3.
        if caisr_bucket:
            os.makedirs(os.path.dirname(os.path.join(dest_root, caisr_rel)), exist_ok=True)
            subprocess.run(['aws', 's3', 'cp', f's3://{caisr_bucket}/{caisr_rel}',
                            os.path.join(dest_root, caisr_rel), '--only-show-errors'],
                           check=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-src', default=os.path.join(_KAGGLE, 'training_set'))
    ap.add_argument('--supp-src', default=os.path.join(_KAGGLE, 'supplementary_set'))
    ap.add_argument('--supp-caisr-bucket', default='sleep-ml-data-supplmentary',
                    help='S3 bucket for the supplementary CAISR annotations (missing locally).')
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-pos', type=int, default=6)
    ap.add_argument('--n-neg', type=int, default=18)
    args = ap.parse_args()

    train_dir = os.path.join(args.out, 'train')
    test_dir = os.path.join(args.out, 'test')

    # --- TRAIN subset from the local labelled training_set ---
    demo = pd.read_csv(os.path.join(args.train_src, 'demographics.csv'))
    lab = demo['Cognitive_Impairment'].astype(str).str.lower().isin(['true', '1'])
    demo = demo.assign(_lab=lab.values)
    top_sites = demo[HEADERS['site_id']].value_counts().index[:2].tolist()
    # Draw pos + neg from EACH of the two largest sites so LOSO/ABD sees >1 site.
    parts = []
    for site in top_sites:
        s = demo[demo[HEADERS['site_id']] == site]
        parts.append(s[s['_lab']].head(args.n_pos // 2))
        parts.append(s[~s['_lab']].head(args.n_neg // 2))
    sub = pd.concat(parts).drop_duplicates().drop(columns='_lab')
    os.makedirs(train_dir, exist_ok=True)
    sub.to_csv(os.path.join(train_dir, 'demographics.csv'), index=False)
    n_pos = int(lab.reindex(sub.index, fill_value=False).sum())
    print(f'TRAIN: {len(sub)} local records ({n_pos} pos, {len(sub) - n_pos} neg) '
          f'across {sorted(sub[HEADERS["site_id"]].unique())}')
    for _, r in sub.iterrows():
        _place_record(args.train_src, r[HEADERS['site_id']], r[HEADERS['bids_folder']],
                      r[HEADERS['session_id']], train_dir)

    # --- TEST = local supplementary physio + S3 supplementary CAISR ---
    os.makedirs(test_dir, exist_ok=True)
    sd = pd.read_csv(os.path.join(args.supp_src, 'demographics.csv'))
    sd.to_csv(os.path.join(test_dir, 'demographics.csv'), index=False)
    print(f'TEST: {len(sd)} supplementary records '
          f'across {sorted(sd[HEADERS["site_id"]].unique())} '
          f'(physio local; CAISR fetched from s3://{args.supp_caisr_bucket})')
    for _, r in sd.iterrows():
        _place_record(args.supp_src, r[HEADERS['site_id']], r[HEADERS['bids_folder']],
                      r[HEADERS['session_id']], test_dir, caisr_bucket=args.supp_caisr_bucket)
    n_caisr = len([f for _, _, fs in os.walk(os.path.join(test_dir, CAISR)) for f in fs])
    print(f'Staging complete. Supplementary CAISR files fetched: {n_caisr}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
