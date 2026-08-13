# Production transductive normalization — scope

## Decision (2026-07-24)
Build production transductive normalization in `team_code.py` inference. Ship as a
config toggle so the next submission batch sends TWO entries one flag apart:
corrected baseline (transductive OFF) and transductive ON. Free failures + best-of
means the real I0004 validation score decides — the 3-fold local LOSO can't.

**Local LOSO evidence (measured):** transductive pooled AC-AUROC 0.5607 → 0.5881
(+0.0274, 95% CI [−0.019,+0.073], INCONCLUSIVE). Per-fold heterogeneous: I0002
+0.085, S0001 +0.020, **I0006 −0.061 (regressed)**. Ship PLAIN transductive
(exactly what was measured); the shift-magnitude guard is a fast-follow gated on
the real I0004 result, NOT added now (adding unmeasured complexity is the trap).

## The idea
An unseen site currently normalizes with the TRAINING global QT (fit on training-
site distributions) — the exact train/test mismatch that hurts. Transductive fits a
fresh QuantileTransformer on the UNSEEN site's OWN (unlabeled) feature distribution
and warps it to the standard-normal target the model trained on. The organizers'
`run_model.py` loads the model once and loops per-record IN ONE PROCESS, passing
`data_folder` (whose `demographics.csv` enumerates the whole site) — so on the first
call we can enumerate + featurize the whole site, fit the QT, and cache it.

## Where it plugs in
`team_code.py::_run_model_impl` currently:
```
if s_id in site_transformers: full_df[raw_numeric_cols] = site_transformers[s_id].transform(...)
else:                         full_df[raw_numeric_cols] = global_qt.transform(...)   # <-- unseen site
```
Transductive replaces the `else` (unseen-site) branch: use a per-site transductive
QT (built + cached on first call) instead of the training global QT.

## Implementation (one PR, safety-critical — inference runs with NO --allow_failures)

1. **Config toggle (baked at train time).** `train_model` reads
   `SLEEP_ML_TRANSDUCTIVE` (∈ {1,true,on}) and stores `model_data['use_transductive']`.
   Inference reads `model_data.get('use_transductive', False)`. The two submission
   entries differ ONLY by this env var set in their Dockerfile. (Env at train time,
   because train_model and run_model are separate invocations; baking into the model
   dict is the clean carry.)

2. **Shared QT-fit helper in `src/`** (anti-drift, the #41 lesson). Lift the
   `fit_transductive_qt(raw_df, global_qt, min_n=10)` logic from `evaluate_loso.py`
   into `src/` (e.g. `src/transductive.py`) and have BOTH evaluate_loso and team_code
   import it. Semantics unchanged: fit QT (output_distribution='normal', n_quantiles
   =min(n,100), random_state=42) on the site's own raw feature columns; **fall back
   to `apply_global_qt` when n < min_n**; masks/BAI columns are NOT in raw_numeric_cols
   so they already bypass QT (keep that).

3. **First-call site featurization + cache.** On the first inference call for an
   unseen `s_id` (not in `site_transformers`, and `use_transductive`):
   - Enumerate the site's records from `data_folder/demographics.csv`
     (`helper_code.find_patients`, filter to this `s_id`).
   - Featurize EVERY record of the site using the SAME per-record path the loop uses
     (refactor the current inline featurization in `_run_model_impl` into a shared
     helper so the batch and single-record paths are byte-identical — anti-drift).
   - Assemble the site's raw feature frame (same `reindex(all_feature_names,
     fill_value=nan).replace(inf→nan)` as the single-record path — masks/BAI excluded
     from the QT set exactly as today), fit the transductive QT on `raw_numeric_cols`,
     cache it on `model_data` (a dict that persists across the loop, e.g.
     `model_data.setdefault('_transductive_qt', {})[s_id] = qt`).
   - **Cache the per-record features too** (`model_data['_feat_cache'][key]`) so the
     loop does not re-featurize each record a second time.
   - Every record of the site (including the current one) then transforms with the
     cached transductive QT.

4. **Crash-safety (mandatory — no --allow_failures at test).** Every failure point
   falls back to the training global QT, never crashes:
   - If enumerating/featurizing the site fails → log, cache a sentinel, use global QT.
   - If < min_n usable records → global QT (the flag's existing guard).
   - Wrap the whole first-call build in try/except → global QT on any exception.
   - Preserve PR-1's three-level cascade and PR-2's NaN handling untouched.

5. **Memory.** Caching features for one site (~hundreds–thousands × ~118 floats) is
   trivial (<100 MB). The EDF featurization is the cost and is paid once per site.
   Respect the memory-aware worker cap (#45) if the batch featurization parallelizes;
   simplest is to reuse the existing serial per-record path in a loop (no new pool).

## Gates
- **LOSO `--compare`** (already have the number): plain transductive vs baseline.
  After the refactor, re-confirm evaluate_loso still reproduces baseline exactly and
  the transductive number is unchanged (shared helper didn't drift).
- **Supplementary crash/shape gate**: run inference (transductive ON) on the 20
  I0004/I0007 supplementary records — must complete crash-free, valid probs. This is
  the ONLY place we can check transductive on the real unseen sites (no labels → no
  AC-AUROC, but the batch-featurize-first path must survive their shapes).
- **Container smoke** (aws/local/smoke.sh) with `SLEEP_ML_TRANSDUCTIVE=1` — build,
  train, run_model on I0004/I0007, memory OK.

## Tests (test agent)
- Config toggle: env → model_data['use_transductive']; default off.
- Shared helper parity: team_code and evaluate_loso import the SAME fit_transductive_qt;
  n<min_n → global-QT fallback (bit-identical).
- First-call build: on an unseen site with ≥min_n records, a transductive QT is built
  and cached; subsequent records reuse the cache (featurization not repeated).
- **Crash-safety: featurization failure / <min_n / any exception → falls back to
  global QT, run_model still returns a valid (bool, float).**
- Regression: with use_transductive=False, inference is byte-identical to current master.
- Two-entry parity: the ONLY behavioral difference between the two configs is the
  unseen-site normalization.

## Non-goals (explicit)
- No shift-magnitude guard (fast-follow, gated on real I0004 result).
- No change to seen-site (site_transformers) behavior.
- No new features, no model change — normalization only.
