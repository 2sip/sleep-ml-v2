#!/usr/bin/env python
"""Age-matched pairwise-ranking objective (Idea 1) + predicted-age orthogonalization
pre-probe (Idea 5), evaluated in the same LOSO / all-3-fold-consistency harness.

Motivation: every prior number (core LOSO 0.644, in-dist ceiling 0.684) was trained
on BCE but evaluated on age-conditioned ranking. An HGB minimizing log-loss spends
capacity on the age-collinear path (fragmentation->age->CI) that AC-AUROC gives zero
credit for -> the "ceiling" is on (features x BCE x HGB), not the task. AC-AUROC is a
win-rate over +/-2yr pos/neg pairs; its classical estimator is conditional logistic
regression on pair-difference vectors (x_pos - x_neg). We fit exactly that.

Idea 5 (free pre-probe): if the HGB score barely correlates with predicted age, the
age-collinearity headroom is small and Idea 1's expected gain shrinks.

Gate (unchanged): beat core HGB macro AND positive on ALL THREE held-out folds;
I0002 (n=319) discounted; record-level paired bootstrap for the CI.

Usage: python scripts/pairwise_ranking_loso.py --table features_master.parquet
"""
import argparse, os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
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


def build_pairs(X, y, ages, gap=2, cap=200000, seed=0):
    """+/-2yr pos/neg pair-difference matrix D = x_pos - x_neg (label +1)."""
    rng = np.random.default_rng(seed)
    ip = np.where(y == 1)[0]; ino = np.where(y == 0)[0]
    rows = []
    per_pos = max(1, cap // max(len(ip), 1))
    for i in ip:
        cand = ino[np.abs(ages[ino] - ages[i]) <= gap]
        if len(cand) == 0:
            continue
        if len(cand) > per_pos:
            cand = rng.choice(cand, per_pos, replace=False)
        rows.append(X[i] - X[cand])
    if not rows:
        return np.zeros((0, X.shape[1]))
    return np.vstack(rows)


def loso_hgb_oof(df, y, site, cols):
    oof = np.full(len(df), np.nan)
    for s in SITES:
        tr = site != s; va = site == s
        clf = _hgb().fit(df.loc[tr, cols].to_numpy(float), y[tr])
        oof[va] = clf.predict_proba(df.loc[va, cols].to_numpy(float))[:, 1]
    return oof


def per_site(y, oof, site, age):
    return {s: ac_vec(y[site == s], oof[site == s], age[site == s]) for s in SITES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--table', required=True)
    ap.add_argument('--boot', type=int, default=2000)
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

    # ---- baseline HGB (BCE) ----
    hgb_oof = loso_hgb_oof(df, y, site, core)
    base_ps = per_site(y, hgb_oof, site, age)
    base_macro = np.nanmean([base_ps[s] for s in SITES])
    base_pooled = ac_vec(y, hgb_oof, age)
    print(f'core HGB (BCE)     pooled={base_pooled:.4f} macro={base_macro:.4f}  '
          f'{base_ps["S0001"]:.3f}/{base_ps["I0006"]:.3f}/{base_ps["I0002"]:.3f}')

    # ---- Idea 5 pre-probe: predicted-age OOF + correlation with HGB score ----
    age_hat = np.full(len(df), np.nan)
    for s in SITES:
        tr = site != s; va = site == s
        med = df.loc[tr, core].median()
        Xtr = df.loc[tr, core].fillna(med).to_numpy(float)
        Xva = df.loc[va, core].fillna(med).to_numpy(float)
        r = Ridge(alpha=10.0).fit(Xtr, age[tr])
        age_hat[va] = r.predict(Xva)
    r_fa = np.corrcoef(hgb_oof, age_hat)[0, 1]
    r_fage = np.corrcoef(hgb_oof, age)[0, 1]
    print(f'\n[Idea5 pre-probe] corr(HGB score, predicted-age)={r_fa:+.3f}  '
          f'corr(HGB score, true age)={r_fage:+.3f}')
    # orthogonalized score s = f - beta*age_hat (beta by global OLS), AC vs f
    beta = np.polyfit(age_hat, hgb_oof, 1)[0]
    s_orth = hgb_oof - beta * age_hat
    print(f'[Idea5] orthogonalized-score pooled AC={ac_vec(y, s_orth, age):.4f} '
          f'(vs {base_pooled:.4f})  -> {"headroom" if abs(r_fa)>0.15 else "little age-collinearity"}')

    # ---- Idea 1: age-matched pairwise conditional logistic ----
    def pairwise_oof(add_hgb_score=False):
        oof = np.full(len(df), np.nan)
        for s in SITES:
            tr = site != s; va = site == s
            trs = df.loc[tr]; ytr = y[tr]; agetr = age[tr]; sitetr = site[tr]
            med = trs[core].median()
            Xtr = trs[core].fillna(med).to_numpy(float)
            Xva = df.loc[va, core].fillna(med).to_numpy(float)
            if add_hgb_score:
                # leakage-safe nested OOF HGB score for the 2 training sites
                nested = np.full(tr.sum(), np.nan)
                tsites = [x for x in SITES if x != s]
                for ts in tsites:
                    m_in = sitetr != ts; m_out = sitetr == ts
                    if m_out.sum() == 0:
                        continue
                    h = _hgb().fit(trs.loc[m_in, core].to_numpy(float), ytr[m_in])
                    nested[m_out] = h.predict_proba(trs.loc[m_out, core].to_numpy(float))[:, 1]
                nested = np.nan_to_num(nested, nan=np.nanmean(nested))
                h_full = _hgb().fit(trs[core].to_numpy(float), ytr)
                hva = h_full.predict_proba(df.loc[va, core].to_numpy(float))[:, 1]
                Xtr = np.column_stack([Xtr, nested]); Xva = np.column_stack([Xva, hva])
            sc = StandardScaler().fit(Xtr)
            Xtr = sc.transform(Xtr); Xva = sc.transform(Xva)
            D = build_pairs(Xtr, ytr, agetr)
            if len(D) == 0:
                continue
            Xp = np.vstack([D, -D]); yp = np.concatenate([np.ones(len(D)), np.zeros(len(D))])
            lr = LogisticRegression(fit_intercept=False, C=1.0, max_iter=2000).fit(Xp, yp)
            oof[va] = Xva @ lr.coef_.ravel()
        return oof

    print()
    runs = {'pairwise-linear (core)': pairwise_oof(False),
            'pairwise + HGB re-rank': pairwise_oof(True)}
    rng = np.random.default_rng(0); n = len(df)
    bidx = [rng.integers(0, n, n) for _ in range(a.boot)]
    print(f'{"run":26s} {"pooled":>7s} {"macro":>7s}   folds vs core (S0001/I0006/I0002)   gate')
    for k, oof in runs.items():
        ps = per_site(y, oof, site, age)
        macro = np.nanmean([ps[s] for s in SITES]); pooled = ac_vec(y, oof, age)
        fold_d = {s: ps[s] - base_ps[s] for s in SITES}
        all_pos = all(fold_d[s] > 0 for s in SITES)
        macro_up = macro > base_macro
        d = np.array([ac_vec(y[ix], oof[ix], age[ix]) - ac_vec(y[ix], hgb_oof[ix], age[ix]) for ix in bidx])
        lo, hi = np.nanpercentile(d, 2.5), np.nanpercentile(d, 97.5)
        verdict = 'ADOPT' if (all_pos and macro_up) else 'no'
        print(f'{k:26s} {pooled:7.4f} {macro:7.4f}   '
              f'{fold_d["S0001"]:+.3f}/{fold_d["I0006"]:+.3f}/{fold_d["I0002"]:+.3f}  '
              f'CI=[{lo:+.3f},{hi:+.3f}]  -> {verdict}')


if __name__ == '__main__':
    main()
