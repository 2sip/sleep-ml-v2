#!/usr/bin/env python
"""
MIT License

Copyright (c) 2026

Resumable, spot-preemption-safe feature extraction for the PhysioNet 2026 AWS run.

The full training set is 6,600 PSG records (~1.36 TB) in S3. Extracting features
is the long pole and must survive spot-instance preemption. The checkpoint unit is
ONE record: for each record we stream its EDF + CAISR annotation from S3 to local
scratch, run the EXISTING feature pipeline (preprocess_edf + read_caisr_annotations
+ get_all_features — never reimplemented here), write the record's feature row to a
results S3 bucket under a per-record key, then delete the local files. Restart is
free: a record whose feature object already exists in the results bucket is skipped.

Spot interruption (a 2-minute notice) is handled by trapping SIGTERM and by polling
IMDSv2 for the interruption action; the in-flight pool is allowed to drain and the
process exits 0. Because every completed record is already durable in S3, a
replacement instance resumes exactly where the preempted one stopped.

Labels are NOT attached here — they are joined in the assemble step from the
official create_labels.py output. This keeps extraction a pure, idempotent map.

Usage:
    uv run python aws/run/extract_features_resumable.py \
        --data-bucket sleep-ml-data-large \
        --results-bucket <results> \
        --workers 14 --scratch /mnt/scratch
"""

import argparse
import concurrent.futures as cf
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import urllib.request

import numpy as np
import pandas as pd

# The feature pipeline is reused as-is (repo root on sys.path at runtime).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from helper_code import HEADERS, find_patients, load_demographics  # noqa: E402
from src.preprocess import preprocess_edf  # noqa: E402
from src.annotations import read_caisr_annotations  # noqa: E402
from src.features import get_all_features  # noqa: E402

PHYSIO_SUBFOLDER = 'physiological_data'
CAISR_SUBFOLDER = 'algorithmic_annotations'

# Set when a spot interruption or SIGTERM is observed; workers stop taking new work.
_STOP = threading.Event()


def _handle_term(signum, frame):
    _STOP.set()


def _spot_interruption_pending() -> bool:
    """True if EC2 has issued a spot interruption notice (IMDSv2)."""
    try:
        token = urllib.request.urlopen(urllib.request.Request(
            'http://169.254.169.254/latest/api/token', method='PUT',
            headers={'X-aws-ec2-metadata-token-ttl-seconds': '60'}), timeout=1).read()
        req = urllib.request.Request(
            'http://169.254.169.254/latest/meta-data/spot/instance-action',
            headers={'X-aws-ec2-metadata-token': token})
        return urllib.request.urlopen(req, timeout=1).status == 200
    except Exception:
        return False  # 404 (no interruption) or not on EC2 -> treat as no interruption


def _s3_key_exists(bucket: str, key: str) -> bool:
    r = subprocess.run(['aws', 's3api', 'head-object', '--bucket', bucket, '--key', key],
                       capture_output=True)
    return r.returncode == 0


def _s3_download(bucket: str, key: str, dest: str) -> bool:
    r = subprocess.run(['aws', 's3', 'cp', f's3://{bucket}/{key}', dest,
                        '--only-show-errors'], capture_output=True)
    return r.returncode == 0


def _s3_upload_bytes(data: bytes, bucket: str, key: str) -> None:
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        subprocess.run(['aws', 's3', 'cp', tmp_path, f's3://{bucket}/{key}',
                        '--only-show-errors'], check=True)
    finally:
        os.unlink(tmp_path)


def _result_key(site: str, bids: str, ses: str) -> str:
    return f'features/{site}/{bids}_ses-{ses}.json'


def _extract_one(record: dict, demo_row: dict, data_bucket: str,
                 results_bucket: str, scratch: str) -> str:
    """Download -> extract -> upload one record. Returns a status string.

    Idempotent: returns 'skip' if the feature object already exists. Per-record
    failures are caught and written as an error marker so a single bad record
    never aborts the run (and is not retried forever on restart).
    """
    site = record[HEADERS['site_id']]
    bids = record[HEADERS['bids_folder']]
    ses = str(record[HEADERS['session_id']])
    key = _result_key(site, bids, ses)
    if _s3_key_exists(results_bucket, key):
        return 'skip'

    stem = f'{bids}_ses-{ses}'
    p_local = os.path.join(scratch, f'{stem}.edf')
    c_local = os.path.join(scratch, f'{stem}_caisr.edf')
    try:
        p_key = f'{PHYSIO_SUBFOLDER}/{site}/{stem}.edf'
        if not _s3_download(data_bucket, p_key, p_local):
            _s3_upload_bytes(json.dumps({'error': 'physio download failed',
                                         'key': p_key}).encode(), results_bucket, key)
            return 'error'
        c_key = f'{CAISR_SUBFOLDER}/{site}/{stem}_caisr_annotations.edf'
        caisr = None
        if _s3_download(data_bucket, c_key, c_local):
            caisr = read_caisr_annotations(c_local)

        physio_data, physio_names = preprocess_edf(p_local, target_sfreq=100)
        if physio_data is None:
            _s3_upload_bytes(json.dumps({'error': 'preprocess_edf returned None'}).encode(),
                             results_bucket, key)
            return 'error'
        feats = get_all_features(
            physio_data, physio_names, caisr,
            list(caisr.keys()) if caisr else [], demo_row,
        )
        row = {HEADERS['site_id']: site, HEADERS['bids_folder']: bids,
               HEADERS['session_id']: ses}
        # JSON-safe: NaN -> null, numpy -> python scalars.
        for k, v in feats.items():
            fv = float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v
            row[k] = None if (isinstance(fv, float) and not np.isfinite(fv)) else fv
        _s3_upload_bytes(json.dumps(row).encode(), results_bucket, key)
        return 'ok'
    except Exception as exc:  # noqa: BLE001 — a bad record must not kill the run
        _s3_upload_bytes(json.dumps({'error': str(exc)}).encode(), results_bucket, key)
        return 'error'
    finally:
        for f in (p_local, c_local):
            if os.path.exists(f):
                os.unlink(f)


def main() -> int:
    ap = argparse.ArgumentParser(description='Resumable S3 feature extraction.')
    ap.add_argument('--data-bucket', default='sleep-ml-data-large')
    ap.add_argument('--results-bucket', required=True)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--scratch', default=tempfile.gettempdir())
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, _handle_term)
    signal.signal(signal.SIGINT, _handle_term)
    os.makedirs(args.scratch, exist_ok=True)

    demo_local = os.path.join(args.scratch, 'demographics.csv')
    if not _s3_download(args.data_bucket, 'demographics.csv', demo_local):
        print('FATAL: could not download demographics.csv', file=sys.stderr)
        return 2
    records = find_patients(demo_local)
    demo_df = pd.read_csv(demo_local)
    # Per-record demographics dict keyed by (BidsFolder, SessionID).
    demo_by_key = {
        (str(r[HEADERS['bids_folder']]), str(r[HEADERS['session_id']])): r.to_dict()
        for _, r in demo_df.iterrows()
    }
    print(f'{len(records)} records; {args.workers} workers; '
          f'results -> s3://{args.results_bucket}/features/', flush=True)

    counts = {'ok': 0, 'skip': 0, 'error': 0}
    with cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for rec in records:
            if _STOP.is_set() or _spot_interruption_pending():
                print('interruption detected — not submitting more work', flush=True)
                break
            demo_row = demo_by_key.get(
                (str(rec[HEADERS['bids_folder']]), str(rec[HEADERS['session_id']])), {})
            futures[pool.submit(_extract_one, rec, demo_row, args.data_bucket,
                                args.results_bucket, args.scratch)] = rec
        for fut in cf.as_completed(futures):
            counts[fut.result()] = counts.get(fut.result(), 0) + 1
            done = sum(counts.values())
            if done % 50 == 0:
                print(f'  {done}/{len(futures)}  {counts}', flush=True)

    print(f'DONE this pass: {counts}', flush=True)
    # Exit 0 even on interruption: completed records are durable in S3 and a
    # replacement instance resumes via skip-if-exists. Non-zero only on fatal setup.
    return 0


if __name__ == '__main__':
    sys.exit(main())
