#!/usr/bin/env python
"""Validation-instrument diagnostics (#1) + AC-AUROC metric-variance (#3).

#1 makes the internal cross-site metric trustworthy:
  (a) eligible +/-2yr pair COUNT reported alongside every AC, plus a two-sample
      (pair-aware) bootstrap CI — resample positives and negatives independently,
      the correct bootstrap for a rank/U-statistic like AC-AUROC, so the CI
      reflects pair sparsity rather than record count;
  (b) site-weight equalization: macro-average AC over held-out sites (equal
      weight) vs the S0001-dominated pooled OOF;
  (c) recording-YEAR holdout (CreationTime) as an alternative split — recording
      year is a known within-site confound, so a big AC drop under year-holdout
      means the site-LOSO number rides year-confounded signal.

#3 quantifies the estimator's resolution at TEST scale: subsample the pooled OOF
to test-like prevalence (5/10/15%) and size, and report the eligible-pair count,
the AC-AUROC sampling SD, and 95% CI width — i.e. how much of a 0.8-vs-0.68 gap
could be noise.

Usage:
  python scripts/validation_diagnostics.py --table features_master.parquet \
      --demo demographics.csv [--boot 2000]
"""
import argparse, os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from src.degradation import _BLOCK_MARKERS, _block_columns

META = {'BidsFolder', 'SiteID', 'y', 'age', '_error', 'Sex', 'sex', 'year'}


def ac_vec(yb, pb, ab, gap=2):
    ip = np.where(yb == 1)[0]; ino = np.where(yb == 0)[0]
    if len(ip) == 0 or len(ino) == 0:
        return np.nan, 0
    ap = ab[ip][:, None]; an = ab[ino][None, :]; mask = np.abs(ap - an) <= gap
    pp = pb[ip][:, None]; pn = pb[ino][None, :]
    win = (pp > pn).astype(float) + 0.5 * (pp == pn)
    den = int(mask.sum())
    return (float((win * mask).sum() / den) if den > 0 else np.nan), den


def loso_oof(df, y, groups, cols, n_splits):
    oof = np.full(len(df), np.nan)
    gkf = GroupKFold(n_splits)
    for tr, va in gkf.split(df, y, groups):
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                             l2_regularization=1.0, random_state=42)
        clf.fit(df.iloc[tr][cols].to_numpy(float), y[tr])
        oof[va] = clf.predict_proba(df.iloc[va][cols].to_numpy(float))[:, 1]
    return oof


def pair_bootstrap_ci(y, p, a, boot, rng):
    """Two-sample (pair-aware) bootstrap: resample pos and neg indices independently."""
    ip = np.where(y == 1)[0]; ino = np.where(y == 0)[0]
    vals = []
    for _ in range(boot):
        bi = np.concatenate([rng.choice(ip, len(ip)), rng.choice(ino, len(ino))])
        v, _ = ac_vec(y[bi], p[bi], a[bi])
        vals.append(v)
    vals = np.array(vals)
    return np.nanpercentile(vals, 2.5), np.nanpercentile(vals, 97.5), np.nanstd(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--table', required=True)
    ap.add_argument('--demo', required=True)
    ap.add_argument('--boot', type=int, default=2000)
    a = ap.parse_args()

    df = pd.read_parquet(a.table)
    if '_error' in df:
        df = df[df['_error'].isna()].reset_index(drop=True)
    df = df.dropna(subset=['y', 'age', 'SiteID']).reset_index(drop=True)
    demo = pd.read_csv(a.demo)[['BidsFolder', 'CreationTime']]
    demo['year'] = pd.to_datetime(demo['CreationTime'], errors='coerce').dt.year
    df = df.merge(demo[['BidsFolder', 'year']], on='BidsFolder', how='left')

    y = df.y.to_numpy().astype(int); age = df.age.to_numpy(float)
    site = df.SiteID.to_numpy().astype(str)
    feat = [c for c in df.columns if c not in META and pd.api.types.is_numeric_dtype(df[c])]

    def blk(n):
        return _block_columns(feat, _BLOCK_MARKERS[n])
    core = list(dict.fromkeys(blk('transitions') + blk('softprob_micro')))
    configs = {'core': core, 'all': feat}
    rng = np.random.default_rng(0)

    print(f'n={len(df)} pos={int(y.sum())} neg={int((y==0).sum())} '
          f'sites={dict(pd.Series(site).value_counts())}')
    print(f'years={sorted(df.year.dropna().unique().astype(int))}\n')

    oofs = {k: loso_oof(df, y, site, v, 3) for k, v in configs.items()}

    # -------- #1a pooled AC + eligible pairs + pair-aware CI --------
    print('=== #1a  pooled AC-AUROC, eligible +/-2yr pair count, pair-aware CI ===')
    for k, oof in oofs.items():
        pt, den = ac_vec(y, oof, age)
        lo, hi, sd = pair_bootstrap_ci(y, oof, age, a.boot, rng)
        print(f'  {k:5s} AC={pt:.4f}  eligible_pairs={den:,}  '
              f'pair-CI=[{lo:.3f},{hi:.3f}] (sd={sd:.3f})')

    # -------- #1b site-weight equalization --------
    print('\n=== #1b  site-weight equalization (per-site AC -> macro vs pooled) ===')
    for k, oof in oofs.items():
        per = {}
        for s in ['S0001', 'I0006', 'I0002']:
            m = site == s
            per[s], _ = ac_vec(y[m], oof[m], age[m])
        macro = np.nanmean(list(per.values()))
        pooled, _ = ac_vec(y, oof, age)
        print(f'  {k:5s} per-site {per["S0001"]:.3f}/{per["I0006"]:.3f}/{per["I0002"]:.3f}'
              f'  MACRO(equal)={macro:.3f}  POOLED={pooled:.3f}  spread={max(per.values())-min(per.values()):.3f}')

    # -------- #1c recording-year holdout --------
    print('\n=== #1c  recording-YEAR holdout (vs site holdout); year is a known confound ===')
    yr = df.year.fillna(-1).to_numpy()
    valid_year = yr > 0
    n_year_groups = len(set(yr[valid_year]))
    for k, cols in configs.items():
        if n_year_groups >= 2:
            splits = min(5, n_year_groups)
            oof_y = np.full(len(df), np.nan)
            sub = np.where(valid_year)[0]
            gkf = GroupKFold(splits)
            dsub = df.iloc[sub]
            for tr, va in gkf.split(dsub, y[sub], yr[sub]):
                clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                     l2_regularization=1.0, random_state=42)
                clf.fit(dsub.iloc[tr][cols].to_numpy(float), y[sub][tr])
                oof_y[sub[va]] = clf.predict_proba(dsub.iloc[va][cols].to_numpy(float))[:, 1]
            ac_year, den_y = ac_vec(y[sub], oof_y[sub], age[sub])
            ac_site, _ = ac_vec(y, oofs[k], age)
            print(f'  {k:5s} year-holdout AC={ac_year:.4f} ({splits} folds, pairs={den_y:,})  '
                  f'vs site-holdout AC={ac_site:.4f}  delta={ac_year-ac_site:+.4f}')

    # -------- #3 metric-variance at test scale --------
    print('\n=== #3  AC-AUROC resolution at TEST scale (subsample pooled OOF) ===')
    print('  (how wide is the metric? -> is a 0.8 vs ~0.68 gap noise or real)')
    oof = oofs['all']
    ip_all = np.where(y == 1)[0]; ino_all = np.where(y == 0)[0]
    print(f'  {"N":>6s} {"prev":>5s} {"med_pos":>8s} {"med_pairs":>10s} {"mean_AC":>8s} {"AC_sd":>7s} {"95%CI_width":>12s}')
    for N in (500, 1000, 2000):
        for prev in (0.05, 0.10, 0.15):
            npos = max(2, int(round(N * prev))); nneg = N - npos
            acs, poss, pairs = [], [], []
            for _ in range(500):
                si = np.concatenate([rng.choice(ip_all, npos), rng.choice(ino_all, nneg)])
                v, den = ac_vec(y[si], oof[si], age[si])
                acs.append(v); poss.append(npos); pairs.append(den)
            acs = np.array(acs)
            lo, hi = np.nanpercentile(acs, 2.5), np.nanpercentile(acs, 97.5)
            print(f'  {N:>6d} {prev:>5.0%} {npos:>8d} {int(np.median(pairs)):>10,d} '
                  f'{np.nanmean(acs):>8.3f} {np.nanstd(acs):>7.3f} {hi-lo:>12.3f}')


if __name__ == '__main__':
    main()
