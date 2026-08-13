"""
MIT License

Copyright (c) 2026

src/transductive.py — transductive (unseen-site) quantile normalization.

An unseen site currently normalizes with the TRAINING global QuantileTransformer,
which was fit on the training-site distributions — the exact train/test mismatch
that hurts unseen sites. Transductive normalization fits a fresh QuantileTransformer
on the UNSEEN site's OWN (unlabeled) feature distribution and warps it to the
standard-normal target the model trained on. The organizers' run_model loop loads
the model once and passes `data_folder` (whose demographics.csv enumerates the whole
site), so at inference we can see the whole unseen site before predicting.

Shared by evaluate_loso.py (the LOSO measurement instrument) and team_code.py
(production training + inference) so the QT-construction logic cannot drift — the
#41 harness-drift detour was caused by exactly that kind of duplicated logic. The
QT hyperparameters and the `min_n` fallback guard live in exactly one place here
(`build_site_qt`); `fit_transductive_qt` is a thin frame-returning wrapper around it.

Validity-mask columns (MASK_PREFIX) are 0/1 and must BYPASS the QT — a QT of a 0/1
column is degenerate — so they are carried through untransformed, mirroring
team_code.py's `raw_numeric_cols` exclusion.
"""

from __future__ import annotations

import pandas as pd
from sklearn.preprocessing import QuantileTransformer

from src.degradation import MASK_PREFIX


def qt_columns(raw_df: pd.DataFrame) -> list:
    """Feature columns the QT operates on — everything except the 0/1 validity
    masks (PR-6). QT of a 0/1 column maps it to the +/-5.199 clip bounds and
    destroys its semantics, so masks bypass the QT and are carried through
    untransformed, mirroring team_code.py.
    """
    return [c for c in raw_df.columns if not c.startswith(MASK_PREFIX)]


def build_site_qt(
    raw_df: pd.DataFrame,
    columns: list,
    min_n: int = 10,
) -> QuantileTransformer | None:
    """Fit a transductive QuantileTransformer on `columns` of a site's own frame.

    Single source of truth for the transductive QT: hyperparameters
    (output_distribution='normal', n_quantiles=min(n, 100), random_state=42) and
    the `min_n` fallback guard live here. Returns the fitted transformer, or
    ``None`` when the site has fewer than `min_n` records (a QT fit on a handful
    of patients is unstable) so the caller falls back to the training global QT.

    QuantileTransformer fits with NaN present (it ignores NaN per column and
    passes it through on transform), so no imputation is required.
    """
    if len(raw_df) < min_n:
        return None
    qt = QuantileTransformer(
        output_distribution='normal',
        n_quantiles=min(len(raw_df), 100),
        random_state=42,
    )
    qt.fit(raw_df[columns])
    return qt


def apply_global_qt(raw_df: pd.DataFrame, global_qt: QuantileTransformer) -> pd.DataFrame:
    """Normalize a held-out site using the training global transformer.

    Validity-mask columns bypass the QT and are preserved untransformed.
    """
    qt_cols = qt_columns(raw_df)
    out = raw_df.copy()
    out[qt_cols] = global_qt.transform(raw_df[qt_cols])
    return out


def fit_transductive_qt(
    raw_df: pd.DataFrame,
    global_qt: QuantileTransformer,
    min_n: int = 10,
) -> pd.DataFrame:
    """Normalize a held-out site with a QT fit on its OWN (unlabeled) features.

    This is the LOSO simulation of transductive normalization: at inference the
    organizers' run_model loop lets us see the whole unseen site before predicting,
    so we can warp that site's own feature distribution to the standard-normal
    target instead of applying the training global QT (which was fit on the
    training-site distributions — precisely the mismatch that hurts unseen sites).

    Falls back to the training `global_qt` when the site has fewer than `min_n`
    records, matching the guard the production inference must use. Thin wrapper
    over `build_site_qt` so the QT construction has a single source of truth;
    ``fit(X).transform(X) == fit_transform(X)`` for QuantileTransformer, so this
    is byte-identical to a direct fit_transform.
    """
    qt_cols = qt_columns(raw_df)
    qt = build_site_qt(raw_df, qt_cols, min_n=min_n)
    if qt is None:
        return apply_global_qt(raw_df, global_qt)
    out = raw_df.copy()
    out[qt_cols] = qt.transform(raw_df[qt_cols])
    return out
