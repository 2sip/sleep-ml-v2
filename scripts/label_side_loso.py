#!/usr/bin/env python
"""Label-side decomposition (Idea 2): the CI label is a mixture (prodromal biology
x comorbidity trajectory x healthcare contact) trained as one Bernoulli. Two
train-only decompositions (nothing new needed at inference):

2a. Outcome-proximity weighting: Time_to_Event (days to CI dx) is legal as a
    TARGET (banned only as a feature). Distant converters (5-6yr) are near-noise;
    weight positives toward fast converters, or train a fast-converter model, then
    evaluate on the FULL label.
2b. Subtype specialist heads: ~synuclein-spectrum vs other CI have different PSG
    signatures; a single head learns the diluted average. Train syn-vs-neg and
    other-vs-neg heads on the core features, combine, and report per-subtype AUROC
    (does the core separate synuclein positives at all?).

Gate (unchanged): beat core macro AND positive on all 3 folds; I0002 discounted.

Usage: python scripts/label_side_loso.py --table features_master.parquet \
    --demo demographics.csv --icd ICD_codes_CI.csv
"""
import argparse, os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from src.degradation import _BLOCK_MARKERS, _block_columns

META = {'BidsFolder', 'SiteID', 'y', 'age', '_error', 'Sex', 'sex', 'year', 'tte', 'syn'}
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


def per_site(y, oof, site, age):
    return {s: ac_vec(y[site == s], oof[site == s], age[site == s]) for s in SITES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--table', required=True)
    ap.add_argument('--demo', required=True)
    ap.add_argument('--icd', required=True)
    ap.add_argument('--boot', type=int, default=2000)
    a = ap.parse_args()
    df = pd.read_parquet(a.table)
    if '_error' in df:
        df = df[df['_error'].isna()].reset_index(drop=True)
    df = df.dropna(subset=['y', 'age', 'SiteID']).reset_index(drop=True)

    demo = pd.read_csv(a.demo)[['BidsFolder', 'BDSPPatientID', 'Time_to_Event']].astype({'BDSPPatientID': str})
    df = df.merge(demo, on='BidsFolder', how='left')
    df['tte'] = pd.to_numeric(df['Time_to_Event'], errors='coerce') / 365.25  # years
    icd = pd.read_csv(a.icd)
    syn10 = ('G20', 'G21', 'G23', 'G3183', 'G4785', 'G903'); syn9 = ('3320', '33182', '32742', '3330')
    i10 = icd['ICD10'].astype(str).str.upper().str.replace('.', '', regex=False)
    i9 = icd['ICD9'].astype(str).str.replace('.', '', regex=False)
    syn_pat = set(icd.loc[i10.str.startswith(syn10) | i9.str.startswith(syn9), 'BDSPPatientID'].astype(str))
    df['syn'] = df['BDSPPatientID'].astype(str).isin(syn_pat)

    y = df.y.to_numpy().astype(int); age = df.age.to_numpy(float)
    site = df.SiteID.to_numpy().astype(str)
    feat = [c for c in df.columns if c not in META and pd.api.types.is_numeric_dtype(df[c])]
    core = list(dict.fromkeys(_block_columns(feat, _BLOCK_MARKERS['transitions'])
                              + _block_columns(feat, _BLOCK_MARKERS['softprob_micro'])))
    tte = df['tte'].to_numpy(float); syn = df['syn'].to_numpy(bool)
    npos = int(y.sum())
    print(f'n={len(df)} pos={npos}  tte finite among pos={int(np.isfinite(tte[y==1]).sum())} '
          f'(median {np.nanmedian(tte[y==1]):.1f}y)  syn-pos={int((syn & (y==1)).sum())}')

    def base_oof(cols):
        oof = np.full(len(df), np.nan)
        for s in SITES:
            tr = site != s; va = site == s
            clf = _hgb().fit(df.loc[tr, cols].to_numpy(float), y[tr])
            oof[va] = clf.predict_proba(df.loc[va, cols].to_numpy(float))[:, 1]
        return oof

    base = base_oof(core)
    base_ps = per_site(y, base, site, age); base_macro = np.nanmean(list(base_ps.values()))
    print(f'\ncore HGB baseline: pooled={ac_vec(y,base,age):.4f} macro={base_macro:.4f} '
          f'{base_ps["S0001"]:.3f}/{base_ps["I0006"]:.3f}/{base_ps["I0002"]:.3f}')

    oofs = {}
    # 2a-i proximity weighting: positives weighted by 1/tte (fast converters up)
    def prox_oof():
        oof = np.full(len(df), np.nan)
        for s in SITES:
            tr = site != s; va = site == s
            w = np.ones(int(tr.sum()))
            ytr = y[tr]; ttetr = tte[tr]
            pos = ytr == 1
            wv = np.where(np.isfinite(ttetr) & (ttetr > 0), 1.0 / np.clip(ttetr, 0.5, None), 1.0)
            w[pos] = wv[pos] / np.nanmean(wv[pos]) if pos.any() else 1.0
            clf = _hgb().fit(df.loc[tr, core].to_numpy(float), ytr, sample_weight=w)
            oof[va] = clf.predict_proba(df.loc[va, core].to_numpy(float))[:, 1]
        return oof
    oofs['2a proximity-weighted'] = prox_oof()

    # 2a-ii fast-converter model: train label = pos with tte<=3y vs all negatives
    def fast_oof(thr=3.0):
        oof = np.full(len(df), np.nan)
        for s in SITES:
            tr = site != s; va = site == s
            ytr = y[tr].copy(); ttetr = tte[tr]
            keep = ~((ytr == 1) & ~(np.isfinite(ttetr) & (ttetr <= thr)))  # drop slow converters
            yfast = ytr[keep]
            clf = _hgb().fit(df.loc[tr, core].to_numpy(float)[keep], yfast)
            oof[va] = clf.predict_proba(df.loc[va, core].to_numpy(float))[:, 1]
        return oof
    oofs['2a fast-converter(<=3y)'] = fast_oof()

    # 2b subtype heads: syn-vs-neg and other-vs-neg, combine by mean; per-subtype AUROC
    def subtype_oof():
        oof_syn = np.full(len(df), np.nan); oof_oth = np.full(len(df), np.nan)
        for s in SITES:
            tr = site != s; va = site == s
            ytr = y[tr]; syntr = syn[tr]
            # syn head: syn-pos=1, neg=0, drop other-pos
            keep_s = ~((ytr == 1) & ~syntr)
            clf_s = _hgb().fit(df.loc[tr, core].to_numpy(float)[keep_s], (ytr[keep_s] == 1).astype(int))
            oof_syn[va] = clf_s.predict_proba(df.loc[va, core].to_numpy(float))[:, 1]
            keep_o = ~((ytr == 1) & syntr)
            clf_o = _hgb().fit(df.loc[tr, core].to_numpy(float)[keep_o], (ytr[keep_o] == 1).astype(int))
            oof_oth[va] = clf_o.predict_proba(df.loc[va, core].to_numpy(float))[:, 1]
        return oof_syn, oof_oth
    osyn, ooth = subtype_oof()
    oofs['2b subtype (mean)'] = np.nanmean([osyn, ooth], axis=0)
    # per-subtype discrimination sanity (in the SAME OOF, restricted eval sets)
    neg = y == 0
    au_syn = ac_vec(y[neg | syn], osyn[neg | syn], age[neg | syn])   # syn head on syn-pos+neg
    au_oth = ac_vec(y[neg | (~syn & (y == 1))], ooth[neg | (~syn & (y == 1))], age[neg | (~syn & (y == 1))])
    print(f'[2b] syn-head AC on (syn-pos {int((syn&(y==1)).sum())}+neg)={au_syn:.3f}  '
          f'other-head AC on (other-pos+neg)={au_oth:.3f}')

    rng = np.random.default_rng(0); n = len(df); bidx = [rng.integers(0, n, n) for _ in range(a.boot)]
    print(f'\n{"run":26s} {"pooled":>7s} {"macro":>7s}   folds vs core (S0001/I0006/I0002)   gate')
    for k, oof in oofs.items():
        ps = per_site(y, oof, site, age); macro = np.nanmean(list(ps.values())); pooled = ac_vec(y, oof, age)
        fd = {s: ps[s] - base_ps[s] for s in SITES}
        all_pos = all(fd[s] > 0 for s in SITES); macro_up = macro > base_macro
        d = np.array([ac_vec(y[ix], oof[ix], age[ix]) - ac_vec(y[ix], base[ix], age[ix]) for ix in bidx])
        lo, hi = np.nanpercentile(d, 2.5), np.nanpercentile(d, 97.5)
        v = 'ADOPT' if (all_pos and macro_up) else 'no'
        print(f'{k:26s} {pooled:7.4f} {macro:7.4f}   '
              f'{fd["S0001"]:+.3f}/{fd["I0006"]:+.3f}/{fd["I0002"]:+.3f}  CI=[{lo:+.3f},{hi:+.3f}]  -> {v}')


if __name__ == '__main__':
    main()
