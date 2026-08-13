#!/usr/bin/env python
"""Full-table LOSO ablation with bootstrap CIs and PAIRED deltas.

Reuses the exact validated harness from the CAISR-only pass (HistGradientBoosting
on raw columns with native-NaN handling; vectorized +/-2yr AC-AUROC identical to
evaluate_model.compute_auroc_age(gap=2)). Configs are built from src.degradation
block markers so the feature grouping cannot drift.

The pre-registered RSWA gate: paired delta (core+rswa) - core with 95% CI
excluding 0, AND not confined to one site (per-site breakdown) or positive on the
synucleinopathy subset. Also runs the 'lean beats kitchen-sink' test on the full
table (does dropping EEG-spectral help transfer?).

Usage:
  python scripts/loso_ablation.py --table features_master.parquet [--icd ICD_codes_CI.csv]
"""
import argparse, sys, os, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from src.degradation import _BLOCK_MARKERS, _block_columns

META = {'BidsFolder', 'SiteID', 'y', 'age', '_error', 'Sex', 'sex'}


def ac_vec(yb, pb, ab, gap=2):
    ip = np.where(yb == 1)[0]; ino = np.where(yb == 0)[0]
    if len(ip) == 0 or len(ino) == 0:
        return np.nan
    ap = ab[ip][:, None]; an = ab[ino][None, :]; mask = np.abs(ap - an) <= gap
    pp = pb[ip][:, None]; pn = pb[ino][None, :]
    win = (pp > pn).astype(float) + 0.5 * (pp == pn)
    den = mask.sum()
    return float((win * mask).sum() / den) if den > 0 else np.nan


def loso_oof(df, y, site, cols):
    oof = np.full(len(df), np.nan)
    for s in sorted(set(site)):
        tr = site != s; va = site == s
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                             l2_regularization=1.0, random_state=42)
        clf.fit(df.loc[tr, cols].to_numpy(float), y[tr])
        oof[va] = clf.predict_proba(df.loc[va, cols].to_numpy(float))[:, 1]
    return oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--table', required=True)
    ap.add_argument('--icd', default=None)
    ap.add_argument('--demo', default=None)
    ap.add_argument('--boot', type=int, default=2000)
    a = ap.parse_args()

    df = pd.read_parquet(a.table)
    if '_error' in df:
        bad = df['_error'].notna()
        print(f'[ablation] dropping {int(bad.sum())} error rows of {len(df)}')
        df = df[~bad].reset_index(drop=True)
    df = df.dropna(subset=['y', 'age', 'SiteID']).reset_index(drop=True)
    y = df.y.to_numpy().astype(int); age = df.age.to_numpy(float)
    site = df.SiteID.to_numpy().astype(str)
    print(f'[ablation] n={len(df)} pos={int(y.sum())} sites={dict(pd.Series(site).value_counts())}')

    feat_cols = [c for c in df.columns if c not in META]
    # numeric only
    feat_cols = [c for c in feat_cols if pd.api.types.is_numeric_dtype(df[c])]

    def blk(name):
        return _block_columns(feat_cols, _BLOCK_MARKERS[name])

    core = blk('transitions') + blk('softprob_micro')
    rswa = blk('rswa') + [c for c in feat_cols if c == 'valid_rswa']
    caisr = (blk('caisr_events') + blk('caisr_arch') + blk('caisr_probs')
             + blk('caisr_stage_eeg') + core)
    eeg = blk('eeg')
    allf = feat_cols
    all_minus_rswa = [c for c in allf if c not in set(rswa)]
    all_minus_eeg = [c for c in allf if c not in set(eeg)]

    configs = {
        'core (0.649 lean)': core,
        'core+rswa': list(dict.fromkeys(core + rswa)),
        'all_caisr': list(dict.fromkeys(caisr)),
        'all_caisr+rswa': list(dict.fromkeys(caisr + rswa)),
        'all': allf,
        'all-rswa': all_minus_rswa,
        'all-eeg': all_minus_eeg,
    }
    print(f'[ablation] block sizes: core={len(core)} rswa={len(rswa)} '
          f'caisr={len(caisr)} eeg={len(eeg)} all={len(allf)}')

    oofs = {k: loso_oof(df, y, site, v) for k, v in configs.items()}
    rng = np.random.default_rng(0); N = a.boot; n = len(df)
    # shared bootstrap indices for paired deltas
    boot_idx = [rng.integers(0, n, n) for _ in range(N)]

    print(f'\n{"config":22s} {"AC":>7s}  {"95% CI":>16s}   per-site(S0001/I0006/I0002)')
    for k, oof in oofs.items():
        point = ac_vec(y, oof, age)
        bs = np.array([ac_vec(y[ix], oof[ix], age[ix]) for ix in boot_idx])
        ps = {s: ac_vec(y[site == s], oof[site == s], age[site == s]) for s in ['S0001', 'I0006', 'I0002']}
        print(f'{k:22s} {point:7.4f}  [{np.nanpercentile(bs,2.5):.3f},{np.nanpercentile(bs,97.5):.3f}]   '
              f'{ps.get("S0001",float("nan")):.3f}/{ps.get("I0006",float("nan")):.3f}/{ps.get("I0002",float("nan")):.3f}')

    def paired(kA, kB):  # delta = A - B
        d = np.array([ac_vec(y[ix], oofs[kA][ix], age[ix]) - ac_vec(y[ix], oofs[kB][ix], age[ix]) for ix in boot_idx])
        lo, hi = np.nanpercentile(d, 2.5), np.nanpercentile(d, 97.5)
        print(f'  {kA} - {kB}: delta={np.nanmean(d):+.4f} CI=[{lo:+.3f},{hi:+.3f}] {"SHIP" if lo>0 else "ns"}')

    print('\n=== PRE-REGISTERED RSWA GATE (paired, ship iff CI excludes 0) ===')
    paired('core+rswa', 'core (0.649 lean)')
    paired('all_caisr+rswa', 'all_caisr')
    paired('all', 'all-rswa')
    print('\n=== lean-beats-kitchen-sink on full table ===')
    paired('all-eeg', 'all')
    paired('core (0.649 lean)', 'all')

    # Synucleinopathy-subset check for RSWA: RSWA is synuclein-specific (PD/DLB/MSA/
    # RBD), NOT AD. If the full-cohort gate is null, RSWA may still help rank the
    # mechanistically-relevant subset. Join feature BidsFolder -> demo BDSPPatientID
    # -> ICD codes. Small n (~34 pos) => underpowered, secondary tiebreaker only.
    if a.icd and a.demo and os.path.exists(a.icd) and os.path.exists(a.demo) and 'BidsFolder' in df:
        try:
            demo = pd.read_csv(a.demo)[['BidsFolder', 'BDSPPatientID']].astype({'BDSPPatientID': str})
            icd = pd.read_csv(a.icd)
            syn10 = ('G20', 'G21', 'G23', 'G3183', 'G4785', 'G903')  # PD, parkinsonism, MSA, DLB, RBD, MSA-autonomic
            syn9 = ('3320', '33182', '32742', '3330')
            i10 = icd['ICD10'].astype(str).str.upper().str.replace('.', '', regex=False)
            i9 = icd['ICD9'].astype(str).str.replace('.', '', regex=False)
            syn_pat = set(icd.loc[i10.str.startswith(syn10) | i9.str.startswith(syn9), 'BDSPPatientID'].astype(str))
            b2p = dict(zip(demo['BidsFolder'].astype(str), demo['BDSPPatientID']))
            is_syn = df['BidsFolder'].astype(str).map(lambda b: b2p.get(b) in syn_pat).fillna(False).to_numpy()
            sub = (y == 0) | is_syn
            print(f'\n=== synucleinopathy subset (syn-pos={int((is_syn & (y == 1)).sum())} + {int((y == 0).sum())} neg) — secondary, small-n ===')
            ys, ags = y[sub], age[sub]
            sub_oofs = {k: oofs[k][sub] for k in oofs}
            ns_ = int(sub.sum())
            for k in ['core (0.649 lean)', 'core+rswa', 'all-rswa', 'all']:
                print(f'  {k:22s} AC_subset={ac_vec(ys, sub_oofs[k], ags):.4f}')
            # Pre-registered secondary clause: paired-bootstrap RSWA delta ON the subset.
            sub_bidx = [np.random.default_rng(1000 + i).integers(0, ns_, ns_) for i in range(a.boot)]
            for kA, kB in [('core+rswa', 'core (0.649 lean)'), ('all', 'all-rswa')]:
                d = np.array([ac_vec(ys[ix], sub_oofs[kA][ix], ags[ix]) - ac_vec(ys[ix], sub_oofs[kB][ix], ags[ix]) for ix in sub_bidx])
                lo, hi = np.nanpercentile(d, 2.5), np.nanpercentile(d, 97.5)
                print(f'  subset paired {kA} - {kB}: delta={np.nanmean(d):+.4f} CI=[{lo:+.3f},{hi:+.3f}] {"SHIP" if lo > 0 else "ns"}')
        except Exception as e:
            print(f'[ablation] ICD subset skipped: {e}')


if __name__ == '__main__':
    main()
