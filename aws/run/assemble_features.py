#!/usr/bin/env python
"""
MIT License

Copyright (c) 2026

Assemble per-record feature JSONs (written by extract_features_resumable.py) into
a single labelled all_features.csv for evaluate_loso.py / team_code training.

Downloads every features/*.json from the results bucket, concatenates them, joins
the official label (via create_labels.py over the data bucket's demographics.csv +
ICD_codes_CI.csv) and Age, drops per-record error markers, and uploads the CSV.

Idempotent: re-running just rebuilds the CSV from whatever records are present, so
it is safe to run after each extraction pass (partial or complete).
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from helper_code import HEADERS  # noqa: E402


def _sync(src: str, dest: str) -> None:
    subprocess.run(['aws', 's3', 'sync', src, dest, '--only-show-errors'], check=True)


def _cp(src: str, dest: str) -> None:
    subprocess.run(['aws', 's3', 'cp', src, dest, '--only-show-errors'], check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description='Assemble feature JSONs into all_features.csv.')
    ap.add_argument('--data-bucket', default='sleep-ml-data-large')
    ap.add_argument('--results-bucket', required=True)
    ap.add_argument('--scratch', default=tempfile.gettempdir())
    args = ap.parse_args()

    feat_dir = os.path.join(args.scratch, 'features')
    os.makedirs(feat_dir, exist_ok=True)
    _sync(f's3://{args.results_bucket}/features/', feat_dir)

    rows, errors = [], 0
    for path in glob.glob(os.path.join(feat_dir, '**', '*.json'), recursive=True):
        with open(path) as fh:
            obj = json.load(fh)
        if 'error' in obj:
            errors += 1
            continue
        rows.append(obj)
    if not rows:
        print('FATAL: no feature rows found', file=sys.stderr)
        return 2
    feat_df = pd.DataFrame(rows)
    print(f'{len(feat_df)} feature rows ({errors} error markers skipped)')

    # Official labels + Age via create_labels.py (never reimplemented).
    demo_local = os.path.join(args.scratch, 'demographics.csv')
    icd_local = os.path.join(args.scratch, 'ICD_codes_CI.csv')
    labelled = os.path.join(args.scratch, 'demographics_with_CI.csv')
    _cp(f's3://{args.data_bucket}/demographics.csv', demo_local)
    _cp(f's3://{args.data_bucket}/ICD_codes_CI.csv', icd_local)
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    subprocess.run(['uv', 'run', 'python', os.path.join(repo, 'create_labels.py'),
                    '-i', demo_local, '-c', icd_local, '-o', labelled], check=True)
    lab = pd.read_csv(labelled)

    key = [HEADERS['bids_folder'], HEADERS['session_id']]
    for df in (feat_df, lab):
        for k in key:
            df[k] = df[k].astype(str)
    merged = feat_df.merge(
        lab[key + ['Age', 'Cognitive_Impairment']], on=key, how='left'
    )
    n_missing = int(merged['Cognitive_Impairment'].isna().sum())
    if n_missing:
        print(f'WARNING: {n_missing} feature rows had no label match', file=sys.stderr)
    out = os.path.join(args.scratch, 'all_features.csv')
    merged.to_csv(out, index=False)
    _cp(out, f's3://{args.results_bucket}/features/all_features.csv')
    print(f'all_features.csv: {merged.shape} -> s3://{args.results_bucket}/features/all_features.csv')
    print(f'  prevalence: {merged["Cognitive_Impairment"].mean():.4f}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
