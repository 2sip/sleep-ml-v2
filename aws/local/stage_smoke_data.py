#!/usr/bin/env python
"""
MIT License

Copyright (c) 2026

Stage a small local dataset for the container smoke test (aws/local/smoke.sh):
  - TRAIN: a labelled subset of sleep-ml-data-large (a few positives + negatives
    across >= 2 sites) so team_code.train_model runs the real code paths.
  - TEST : the full supplementary set (sleep-ml-data-supplmentary, 10 I0004 +
    10 I0007 records) — the unseen-site, degraded-CAISR shapes that crashed the
    old pipeline. This is the point of the smoke: prove run_model survives them.

Only a handful of EDFs are downloaded (~a few GB), not the 1.36 TB set.
"""

import argparse
import os
import subprocess
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from helper_code import HEADERS  # noqa: E402

PHYSIO = 'physiological_data'
CAISR = 'algorithmic_annotations'


def _cp(src, dest):
    subprocess.run(['aws', 's3', 'cp', src, dest, '--only-show-errors'], check=False)


def _stage_record(bucket, site, bids, ses, dest_root):
    stem = f'{bids}_ses-{ses}'
    os.makedirs(os.path.join(dest_root, PHYSIO, site), exist_ok=True)
    os.makedirs(os.path.join(dest_root, CAISR, site), exist_ok=True)
    _cp(f's3://{bucket}/{PHYSIO}/{site}/{stem}.edf',
        os.path.join(dest_root, PHYSIO, site, f'{stem}.edf'))
    _cp(f's3://{bucket}/{CAISR}/{site}/{stem}_caisr_annotations.edf',
        os.path.join(dest_root, CAISR, site, f'{stem}_caisr_annotations.edf'))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-bucket', default='sleep-ml-data-large')
    ap.add_argument('--supp-bucket', default='sleep-ml-data-supplmentary')
    ap.add_argument('--out', required=True, help='local staging dir')
    ap.add_argument('--n-pos', type=int, default=6)
    ap.add_argument('--n-neg', type=int, default=24)
    args = ap.parse_args()

    train_dir = os.path.join(args.out, 'train')
    test_dir = os.path.join(args.out, 'test')
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    # --- TRAIN subset from the labelled large-bucket demographics ---
    demo_local = os.path.join(args.out, 'lg_demo.csv')
    _cp(f's3://{args.data_bucket}/demographics.csv', demo_local)
    demo = pd.read_csv(demo_local)
    lab = demo['Cognitive_Impairment'].astype(str).str.lower().isin(['true', '1'])
    # Positives + negatives spanning >= 2 sites (prefer the two largest sites).
    top_sites = demo[HEADERS['site_id']].value_counts().index[:2].tolist()
    pool = demo[demo[HEADERS['site_id']].isin(top_sites)]
    pos = pool[lab.reindex(pool.index, fill_value=False)].head(args.n_pos)
    neg = pool[~lab.reindex(pool.index, fill_value=False)].head(args.n_neg)
    sub = pd.concat([pos, neg]).drop_duplicates()
    sub.to_csv(os.path.join(train_dir, 'demographics.csv'), index=False)
    print(f'TRAIN: {len(sub)} records ({len(pos)} pos, {len(neg)} neg) '
          f'across sites {sorted(sub[HEADERS["site_id"]].unique())}')
    for _, r in sub.iterrows():
        _stage_record(args.data_bucket, r[HEADERS['site_id']],
                      r[HEADERS['bids_folder']], r[HEADERS['session_id']], train_dir)

    # --- TEST = full supplementary set (I0004 + I0007) ---
    supp_demo = os.path.join(test_dir, 'demographics.csv')
    _cp(f's3://{args.supp_bucket}/demographics.csv', supp_demo)
    sd = pd.read_csv(supp_demo)
    print(f'TEST: {len(sd)} supplementary records '
          f'across sites {sorted(sd[HEADERS["site_id"]].unique())}')
    for _, r in sd.iterrows():
        _stage_record(args.supp_bucket, r[HEADERS['site_id']],
                      r[HEADERS['bids_folder']], r[HEADERS['session_id']], test_dir)
    print('Staging complete.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
