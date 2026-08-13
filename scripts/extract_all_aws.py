#!/usr/bin/env python
"""AWS extraction: for every record, stream the raw EDF + CAISR from S3, compute
the FULL feature set (get_all_features + RSWA), write a master feature table.
Runs co-located with S3 (no 320GB local download). Robust: per-record try/except
-> NaN row; parallel via a process pool; bounded disk (download to /tmp, delete).

Usage (on the instance):
  python extract_all_aws.py --bucket sleep-ml-data-large --out /tmp/features_master.parquet \
      --workers 16 [--limit N]
Then upload the parquet to s3.
"""
import argparse, os, re, sys, tempfile, warnings, subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd

BUCKET = None

def _init(bucket):
    global BUCKET
    BUCKET = bucket

def _s3_cp(key, dest):
    subprocess.run(['aws', 's3', 'cp', f's3://{BUCKET}/{key}', dest, '--quiet'],
                   check=True, timeout=600)

def _process(rec):
    from src.preprocess import preprocess_edf, load_chin_emg_native
    from src.annotations import read_caisr_annotations
    from src.features import get_all_features, _resp_event_epoch_mask
    bids, site, sess, y, age, sex = rec
    row = {'BidsFolder': bids, 'SiteID': site, 'y': y, 'age': age}
    base = f'{bids}_ses-{sess}'
    tmp = tempfile.mkdtemp()
    edf = os.path.join(tmp, 'p.edf'); caf = os.path.join(tmp, 'c.edf')
    try:
        _s3_cp(f'physiological_data/{site}/{base}.edf', edf)
        try:
            _s3_cp(f'algorithmic_annotations/{site}/{base}_caisr_annotations.edf', caf)
            caisr = read_caisr_annotations(caf)
        except Exception:
            caisr = None
        pdata, pch = preprocess_edf(edf)
        emg, sf = load_chin_emg_native(edf)
        rmask = None
        if caisr and 'stage_caisr' in caisr and pdata is not None and 'RESP_AIRFLOW' in pch:
            rmask = _resp_event_epoch_mask(pdata[pch.index('RESP_AIRFLOW')], 100,
                                           len(caisr['stage_caisr'][0]))
        feats = get_all_features(pdata if pdata is not None else np.zeros((0, 0)),
                                 pch if pdata is not None else [],
                                 caisr, list(caisr.keys()) if caisr else [],
                                 {'Sex': sex},
                                 emg_native=(emg, sf) if emg is not None else None,
                                 resp_event_mask=rmask)
        row.update(feats)
    except Exception as e:
        row['_error'] = str(e)[:200]
    finally:
        for f in (edf, caf):
            try: os.remove(f)
            except OSError: pass
        try: os.rmdir(tmp)
        except OSError: pass
    return row

def main():
    global BUCKET
    ap = argparse.ArgumentParser()
    ap.add_argument('--bucket', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args(); BUCKET = a.bucket

    demo = pd.read_csv(f's3://{a.bucket}/demographics.csv') if False else None
    _s3_cp('demographics.csv', '/tmp/demo.csv'); demo = pd.read_csv('/tmp/demo.csv')
    demo = demo[demo.Cognitive_Impairment.isin([True, False])]
    recs = [(r.BidsFolder, str(r.SiteID),
             str(int(r.SessionID)) if pd.notna(r.SessionID) else '1',
             int(r.Cognitive_Impairment == True), float(r.Age), str(r.Sex))
            for r in demo.itertuples()]
    if a.limit: recs = recs[:a.limit]
    print(f'[extract] {len(recs)} records, {a.workers} workers', flush=True)

    rows = []; done = 0
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init,
                             initargs=(a.bucket,)) as ex:
        futs = {ex.submit(_process, r): r for r in recs}
        for fut in as_completed(futs):
            rows.append(fut.result()); done += 1
            if done % 200 == 0:
                print(f'[extract] {done}/{len(recs)}', flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(a.out)
    print(f'[extract] wrote {a.out}: {len(df)} rows, {df.shape[1]} cols, '
          f'errors={df["_error"].notna().sum() if "_error" in df else 0}', flush=True)

if __name__ == '__main__':
    main()
