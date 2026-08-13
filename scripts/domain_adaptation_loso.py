#!/usr/bin/env python
"""Train-only domain-adaptation LOSO experiment (grader-safe, zero inference risk).

Diagnosis (VALIDATION_DIAGNOSTICS.md #1c): the cross-site gap is SITE marginal-
shift (`all` transfers across years 0.676 but not sites 0.630). HGB is internally
quantile-binned, so global monotonic transforms are no-ops; only distribution-
changing (sample-weights, feature-selection) or feature-rotating methods move it.
We test the TRAIN-ONLY methods first because their inference path is byte-identical
to the shipped CAISR-only entry (no whole-test-site featurization) -> a winner is
directly shippable as a second robust best-of-10 entry.

Honest bar: the CORE (pooled 0.644 / macro 0.665), NOT `all`. Ship-gate (set
before looking): a method is adopted only if it (a) beats core MACRO and (b) is
POSITIVE on ALL THREE held-out folds (directional consistency — the record-level
paired bootstrap cannot see 'helps on a 4th site'); I0002 (n=319) is discounted as
the noisiest fold. Leakage guard: feature-selection is fit INSIDE each fold on the
2 training sites only.

Usage: python scripts/domain_adaptation_loso.py --table features_master.parquet
"""
import argparse, os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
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


def site_equal_weights(sites_tr):
    """Inverse-site-frequency weights so each training site contributes equally."""
    vc = pd.Series(sites_tr).value_counts()
    n_sites = len(vc)
    return np.array([len(sites_tr) / (n_sites * vc[s]) for s in sites_tr], dtype=float)


def invariant_features(Xtr, sites_tr, cols, cutoff=0.65):
    """Keep features whose single-feature site-discriminability AUC (between the 2
    training sites) is <= cutoff — i.e. NOT site fingerprints. Fit on train only."""
    uniq = list(dict.fromkeys(sites_tr))
    if len(uniq) < 2:
        return cols
    site_bin = (np.asarray(sites_tr) == uniq[0]).astype(int)
    keep = []
    for c in cols:
        v = Xtr[c].to_numpy(float)
        m = np.isfinite(v)
        if m.sum() < 20 or len(np.unique(site_bin[m])) < 2:
            keep.append(c); continue
        try:
            au = roc_auc_score(site_bin[m], v[m])
        except ValueError:
            keep.append(c); continue
        if max(au, 1 - au) <= cutoff:
            keep.append(c)
    return keep or cols


def _persite_qt_fit_transform(X, sites, cols):
    """Fit a QuantileTransformer per site on `cols`, return the row-aligned
    normalized array. Site-conditional -> NOT absorbed by HGB's global binning."""
    from sklearn.preprocessing import QuantileTransformer
    out = np.full((len(X), len(cols)), np.nan)
    idx = np.arange(len(X))
    for s in pd.unique(sites):
        m = sites == s
        qt = QuantileTransformer(output_distribution='normal',
                                 n_quantiles=min(int(m.sum()), 200), random_state=42)
        out[idx[m]] = qt.transform(X.loc[m, cols]) if False else qt.fit_transform(X.loc[m, cols])
    return out


def _coral_recolor(Xs, Xt, eps=1e-3):
    """CORAL: recolor source features to the TARGET covariance (unlabeled target).
    Xs, Xt are median-imputed finite arrays. Returns transformed source."""
    def cov(z):
        z = z - z.mean(0, keepdims=True)
        return (z.T @ z) / max(len(z) - 1, 1) + eps * np.eye(z.shape[1])
    def msqrt(C, power):
        w, V = np.linalg.eigh(C)
        w = np.clip(w, eps, None)
        return (V * (w ** power)) @ V.T
    Cs, Ct = cov(Xs), cov(Xt)
    A = msqrt(Cs, -0.5) @ msqrt(Ct, 0.5)
    return (Xs - Xs.mean(0, keepdims=True)) @ A + Xt.mean(0, keepdims=True)


def loso_oof(df, y, site, cols, method='base'):
    oof = np.full(len(df), np.nan)
    for s in SITES:
        tr = site != s; va = site == s
        Xtr = df.loc[tr]; ytr = y[tr]; str_ = site[tr]
        use_cols = cols
        if method in ('invarfs', 'both'):
            use_cols = invariant_features(Xtr, str_, cols)

        if method == 'transqt':
            # Site-conditional marginal alignment: per-site QT at train, target-site
            # QT at inference (needs the held-out site's features -> transductive).
            Xtr_n = _persite_qt_fit_transform(Xtr, str_, use_cols)
            clf = _hgb().fit(Xtr_n, ytr)
            from sklearn.preprocessing import QuantileTransformer
            qt_t = QuantileTransformer(output_distribution='normal',
                                       n_quantiles=min(int(va.sum()), 200), random_state=42)
            Xva_n = qt_t.fit_transform(df.loc[va, use_cols])
            oof[va] = clf.predict_proba(Xva_n)[:, 1]
        elif method == 'coral':
            med = Xtr[use_cols].median()
            Xs = Xtr[use_cols].fillna(med).to_numpy(float)
            Xt = df.loc[va, use_cols].fillna(med).to_numpy(float)
            Xs2 = _coral_recolor(Xs, Xt)
            clf = _hgb().fit(Xs2, ytr)
            oof[va] = clf.predict_proba(Xt)[:, 1]
        else:
            clf = _hgb()
            sw = site_equal_weights(str_) if method in ('siteweight', 'both') else None
            clf.fit(Xtr[use_cols].to_numpy(float), ytr, sample_weight=sw)
            oof[va] = clf.predict_proba(df.loc[va, use_cols].to_numpy(float))[:, 1]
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

    runs = {
        'core (baseline)':      ('base',       core),
        'all (baseline)':       ('base',       feat),
        'core + siteweight':    ('siteweight', core),
        'all + siteweight':     ('siteweight', feat),
        'all + invarFS':        ('invarfs',    feat),
        'all + both':           ('both',       feat),
        # Transductive (reintroduce whole-test-site featurization at inference):
        'all + transQT':        ('transqt',    feat),
        'core + transQT':       ('transqt',    core),
        'all + CORAL':          ('coral',      feat),
    }
    oofs = {k: loso_oof(df, y, site, cols, m) for k, (m, cols) in runs.items()}

    print(f'{"run":22s} {"pooled":>7s} {"macro":>7s}   per-site S0001/I0006/I0002')
    stats = {}
    for k, oof in oofs.items():
        ps = per_site(y, oof, site, age)
        pooled = ac_vec(y, oof, age)
        macro = np.nanmean([ps[s] for s in SITES])
        stats[k] = (pooled, macro, ps)
        print(f'{k:22s} {pooled:7.4f} {macro:7.4f}   '
              f'{ps["S0001"]:.3f}/{ps["I0006"]:.3f}/{ps["I0002"]:.3f}')

    # Ship-gate vs CORE baseline: all-3-fold positive + macro beats core.
    base = oofs['core (baseline)']
    base_ps = per_site(y, base, site, age)
    base_macro = np.nanmean([base_ps[s] for s in SITES])
    rng = np.random.default_rng(0); n = len(df)
    bidx = [rng.integers(0, n, n) for _ in range(a.boot)]
    print(f'\n=== ship-gate vs core (macro {base_macro:.4f}): all-3-fold positive AND macro-up ===')
    for k in ['core + siteweight', 'all + siteweight', 'all + invarFS', 'all + both',
              'all + transQT', 'core + transQT', 'all + CORAL']:
        ps = stats[k][2]
        fold_deltas = {s: ps[s] - base_ps[s] for s in SITES}
        all_pos = all(fold_deltas[s] > 0 for s in SITES)
        macro_up = stats[k][1] > base_macro
        d = np.array([ac_vec(y[ix], oofs[k][ix], age[ix]) - ac_vec(y[ix], base[ix], age[ix]) for ix in bidx])
        lo, hi = np.nanpercentile(d, 2.5), np.nanpercentile(d, 97.5)
        verdict = 'ADOPT' if (all_pos and macro_up) else 'no'
        print(f'  {k:20s} macroΔ={stats[k][1]-base_macro:+.4f}  '
              f'folds S0001/I0006/I0002={fold_deltas["S0001"]:+.3f}/{fold_deltas["I0006"]:+.3f}/{fold_deltas["I0002"]:+.3f}  '
              f'pooledΔ CI=[{lo:+.3f},{hi:+.3f}]  all3pos={all_pos}  -> {verdict}')


if __name__ == '__main__':
    main()
