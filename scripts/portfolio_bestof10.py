#!/usr/bin/env python
"""Best-of-10 portfolio sizing (Idea 3): quantify E[max over entries] at TEST scale.

The challenge scores the MAX over up to 10 submitted entries on one fixed test set.
E[max] ~= mu_bar + c(k)*sigma*sqrt(1-rho): decorrelation is worth as much as a
modeling gain, but only if entries differ by objective/features (seed jitter ->
rho~0.97 -> ~0). We build several grader-safe, decorrelated candidate entries,
measure their LOSO AC, their inter-entry AC correlation, and simulate E[max of
slate] at test-like (N, prevalence) to size the realistic uplift over the single
best entry.

Caveat: bootstrap over our training subjects captures SAMPLING variance (the
best-of-10 lever), not the site domain-shift to I0007 -> treat the uplift as the
variance-capture component, added on top of whatever each entry's true test mean is.

Usage: python scripts/portfolio_bestof10.py --table features_master.parquet
"""
import argparse, os, sys, warnings, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from src.degradation import _BLOCK_MARKERS, _block_columns

META = {'BidsFolder', 'SiteID', 'y', 'age', '_error', 'Sex', 'sex', 'year'}
SITES = ['S0001', 'I0006', 'I0002']


def ac_vec(yb, pb, ab, gap=2):
    ip = np.where(yb == 1)[0]; ino = np.where(yb == 0)[0]
    if len(ip) == 0 or len(ino) == 0:
        return np.nan
    ap = ab[ip][:, None]; an = ab[ino][None, :]; mask = np.abs(ap - an) <= gap
    pp = pb[ip][:, None]; pn = pb[ino][None, :]
    win = (pp > pn).astype(float) + 0.5 * (pp == pn)
    den = mask.sum()
    return float((win * mask).sum() / den) if den > 0 else np.nan


def _hgb():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                          l2_regularization=1.0, random_state=42)


def hgb_oof(df, y, site, cols, weights=False):
    oof = np.full(len(df), np.nan)
    for s in SITES:
        tr = site != s; va = site == s
        sw = None
        if weights:
            vc = pd.Series(site[tr]).value_counts()
            sw = np.array([len(site[tr]) / (len(vc) * vc[x]) for x in site[tr]])
        clf = _hgb().fit(df.loc[tr, cols].to_numpy(float), y[tr], sample_weight=sw)
        oof[va] = clf.predict_proba(df.loc[va, cols].to_numpy(float))[:, 1]
    return oof


def pairwise_oof(df, y, site, age, cols, cap=200000):
    oof = np.full(len(df), np.nan)
    for s in SITES:
        tr = site != s; va = site == s
        trs = df.loc[tr]; med = trs[cols].median()
        Xtr = trs[cols].fillna(med).to_numpy(float); Xva = df.loc[va, cols].fillna(med).to_numpy(float)
        sc = StandardScaler().fit(Xtr); Xtr = sc.transform(Xtr); Xva = sc.transform(Xva)
        rng = np.random.default_rng(0)
        ip = np.where(y[tr] == 1)[0]; ino = np.where(y[tr] == 0)[0]; agetr = age[tr]
        rows = []; per = max(1, cap // max(len(ip), 1))
        for i in ip:
            cand = ino[np.abs(agetr[ino] - agetr[i]) <= 2]
            if len(cand) == 0:
                continue
            if len(cand) > per:
                cand = rng.choice(cand, per, replace=False)
            rows.append(Xtr[i] - Xtr[cand])
        D = np.vstack(rows)
        Xp = np.vstack([D, -D]); yp = np.concatenate([np.ones(len(D)), np.zeros(len(D))])
        lr = LogisticRegression(fit_intercept=False, max_iter=2000).fit(Xp, yp)
        oof[va] = Xva @ lr.coef_.ravel()
    return oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--table', required=True)
    ap.add_argument('--draws', type=int, default=2000)
    a = ap.parse_args()
    df = pd.read_parquet(a.table)
    if '_error' in df:
        df = df[df['_error'].isna()].reset_index(drop=True)
    df = df.dropna(subset=['y', 'age', 'SiteID']).reset_index(drop=True)
    y = df.y.to_numpy().astype(int); age = df.age.to_numpy(float)
    site = df.SiteID.to_numpy().astype(str)
    feat = [c for c in df.columns if c not in META and pd.api.types.is_numeric_dtype(df[c])]
    core = list(dict.fromkeys(_block_columns(feat, _BLOCK_MARKERS['transitions'])
                              + _block_columns(feat, _BLOCK_MARKERS['softprob_micro'])))
    caisr = list(dict.fromkeys(_block_columns(feat, _BLOCK_MARKERS['caisr_events'])
                 + _block_columns(feat, _BLOCK_MARKERS['caisr_arch'])
                 + _block_columns(feat, _BLOCK_MARKERS['caisr_probs'])
                 + _block_columns(feat, _BLOCK_MARKERS['caisr_stage_eeg']) + core))

    # Grader-safe, decorrelated candidate entries (all train-only / CPU inference).
    entries = {
        'core':            hgb_oof(df, y, site, core),
        'all148':          hgb_oof(df, y, site, feat),
        'all_caisr':       hgb_oof(df, y, site, caisr),
        'core+siteweight': hgb_oof(df, y, site, core, weights=True),
        'pairwise':        pairwise_oof(df, y, site, age, core),
    }
    names = list(entries)
    print(f'{"entry":16s} {"pooled AC":>9s} {"macro":>7s}')
    for k, oof in entries.items():
        ps = [ac_vec(y[site == s], oof[site == s], age[site == s]) for s in SITES]
        print(f'{k:16s} {ac_vec(y, oof, age):9.4f} {np.nanmean(ps):7.4f}')

    # rank correlation of OOF scores (decorrelation potential)
    from scipy.stats import rankdata
    R = np.vstack([rankdata(entries[k]) for k in names])
    C = np.corrcoef(R)
    print('\nrank-correlation of entry scores:')
    print('        ' + ' '.join(f'{n[:7]:>7s}' for n in names))
    for i, n in enumerate(names):
        print(f'{n[:7]:>7s} ' + ' '.join(f'{C[i, j]:7.2f}' for j in range(len(names))))

    # E[max of slate] at test scale (paired resample: same subjects for all entries)
    ip = np.where(y == 1)[0]; ino = np.where(y == 0)[0]
    rng = np.random.default_rng(0)
    print('\nE[max of best-of-k] at test scale (paired bootstrap over subjects):')
    for N, prev in [(1000, 0.10), (2000, 0.10), (500, 0.10)]:
        npos = int(N * prev); nneg = N - npos
        per_entry = {k: [] for k in names}; maxes = []
        for _ in range(a.draws):
            si = np.concatenate([rng.choice(ip, npos), rng.choice(ino, nneg)])
            acs = {k: ac_vec(y[si], entries[k][si], age[si]) for k in names}
            for k in names:
                per_entry[k].append(acs[k])
            maxes.append(max(acs.values()))
        best_single = max(np.nanmean(per_entry[k]) for k in names)
        emax = np.nanmean(maxes)
        print(f'  N={N:>4d} prev={prev:.0%}: E[best single]={best_single:.4f}  '
              f'E[max of {len(names)}]={emax:.4f}  uplift=+{emax-best_single:.4f}')


if __name__ == '__main__':
    main()
