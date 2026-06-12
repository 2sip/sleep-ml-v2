# Test Coverage Report — Pre-Submission Audit

Branch: `test/coverage-and-completeness` (off `master`)
Scope: verify the test suite covers the two merged feature branches —
parallelization (`feat/parallel-preprocessing`) and the ML-pipeline fixes
(`feat/age-deconfounding`) — fill gaps, run the full suite.

Final result: **54 passed, 1 skipped** (`uv run pytest tests/ -v`).
Baseline before this work: 40 passed, 1 skipped. Net new tests: **14**.

---

## 1. Key finding: proxy coverage vs. production-code coverage

Two of the merged test files do not exercise the shipped production code:

- `tests/test_age_deconfounding.py` **re-implements** the residualization,
  age-stratified-AUROC and threshold logic locally (`_fit_age_residualizers`,
  `_apply_residualization`, `_make_mock_model_dict`) and asserts on the mirror.
  It never imports `team_code`. Its own docstring states this. So the
  Agent-2 items (residualization reduces correlation, age-stratified ABD
  rejects an age-proxy, threshold read via `.get`) were covered only
  *behaviorally*, not against the code that ships.
- `tests/test_loso_pipeline.py` tests `research/evaluate_loso_ensemble.py` — a
  third module, **not** the root `evaluate_loso.py` named in the task.

The new tests added here close those gaps by exercising the real symbols:
the inline `train_model` / `run_model` logic in `team_code.py` (via an
end-to-end roundtrip) and the importable functions in root `evaluate_loso.py`.

Note on docs: the task referenced `DESIGN.md` and `DESIGN_REVIEW.md` at the
repo root. `DESIGN.md` exists only under `docs/DESIGN.md`; `DESIGN_REVIEW.md`
is not present in the repo. They were treated as context, not deliverables.

---

## 2. Gaps found

### Parallelization (Agent 1)
- `_collect_patient_data` dropping `ok=False` results **without aborting** was
  untested — the existing order test (`test_collect_patient_data_preserves_input_order`)
  forces all results `ok=True`, so the mixed ok/not-ok path was uncovered.
- `run_model` inference None-guard (preprocess returns `(None, [])` →
  `get_all_features` not called) was untested.
- Single-CSV-read invariant (`load_demographics` / `load_diagnoses` NOT called
  inside `_extract_patient_features`) was untested.

### ML pipeline (Agent 2)
- ABD ban "non-site-predictive feature **survives**" was untested. The
  existing `test_adversarial_leakage_blocking_simulation` only checks that a
  site-predictive feature *would* be caught; it does not check the survival
  half, and does not call the real ABD function.
- Zero-pass → top-10 fallback (NOT all numeric cols) + warning was untested
  against the shipped function.
- `final_cols` aliasing fix (append `'BAI'` must not mutate `numeric_cols`)
  was untested at the list-semantics level.
- `age_residualizers` applied with the test subject's actual age, `threshold`
  read via `.get`, and `fill_value=np.nan` — all only proxy-covered.

### Integration / harness
- No `train_model → load_model → run_model` roundtrip against production code.
- No model-dict-has-all-required-keys regression test.
- No backward-compat test (model dict missing `threshold` / `age_residualizers`).
- The "evaluate_loso invoked on a synthetic dataset → AC-AUROC in [0,1]" item
  was only covered at the function level (`age_conditioned_auroc`), not by
  invoking the harness (`evaluate_loso_pipeline`).

---

## 3. Tests added

### `tests/test_integration_roundtrip.py` (6 tests)
Exercises the **shipped inline** `train_model` / `run_model` logic, which is
not importable as standalone functions. `_collect_patient_data` is patched to
inject a synthetic `(X_list, y_list, site_list, age_list)` tuple so the ML +
persistence path runs with no EDFs and no `ProcessPoolExecutor` (parent-process
patches do not propagate into pool children). `run_model` runs in-process, so
its dependencies (`preprocess_edf`, `get_all_features`, `load_demographics`)
are patched directly.

| Test | Covers |
|---|---|
| `test_train_load_roundtrip_produces_all_model_keys` | Section 4: model dict has all required keys (`model`, `age_reg`, `age_feats`, `features`, `all_features`, `transformers`, `global_transformer`, `numeric_cols`, `threshold`, `age_residualizers`); `numeric_cols` excludes `BAI`. |
| `test_train_run_roundtrip_returns_valid_tuple` | Section 3: full train→save→load→run returns a valid `(bool, float)` with prob in [0,1]. Exercises the real `threshold` `.get` read. |
| `test_run_model_inference_none_guard_skips_get_all_features` | Section 1: on `(None, [])`, `get_all_features` is never called. Also pins the documented main-code bug below (`pytest.raises(ValueError)`). |
| `test_run_model_uses_actual_age_for_residualizers` | Section 2: residualizers applied with the test subject's actual age — two ages yield different probabilities for the same raw features. |
| `test_train_completes_when_some_patients_fail_preprocessing` | Section 1/3: `_collect_patient_data` drops `ok=False` results, preserves input order, and training continues on the remainder. |
| `test_run_model_backward_compat_missing_new_keys` | Section 4: `run_model` works on an old model dict lacking `threshold` and `age_residualizers` (`.get` defaults 0.5 / `{}`). |

### `tests/test_coverage_gaps.py` (8 tests)
Focused unit gaps against real importable symbols.

| Test | Covers |
|---|---|
| `test_extract_patient_features_does_not_reread_csvs` | Section 1: `load_demographics` / `load_diagnoses` not called inside the worker (single-CSV-read invariant). |
| `test_abd_bans_site_predictive_and_keeps_signal` | Section 2: `evaluate_loso.adversarial_biomarker_discovery` bans a site-predictive feature and retains a label-carrying one. |
| `test_abd_zero_pass_falls_back_to_top10_not_all_cols` | Section 2: zero-pass fallback returns top-10 (strict subset), not all numeric cols. |
| `test_abd_age_stratified_zero_pass_warns` | Section 2: the zero-pass fallback emits a warning. |
| `test_final_cols_append_does_not_mutate_numeric_cols` | Section 2: `list(...)` copy prevents `BAI` leaking into `numeric_cols`. |
| `test_aliasing_without_copy_would_mutate` | Negative control proving the aliasing hazard is real. |
| `test_age_conditioned_auroc_in_range` | Section 3: `age_conditioned_auroc` returns a non-NaN value in [0,1] on well-formed multi-bin data. |
| `test_evaluate_loso_pipeline_age_conditioned_auroc_in_range` | Section 3: invoking the harness `evaluate_loso_pipeline` on a synthetic CSV pair yields mean AC-AUROC in [0,1]. |

---

## 4. Existing tests verified as adequate (production-code-level)

- `tests/test_parallel.py` — adequately covers: `preprocess_edf` returns
  `(None, [])` and does not raise; `_extract_patient_features` returns
  `ok=False` on None physio / missing EDF / any exception; deterministic input
  ordering. (The drop-without-abort path is the gap, now filled above.)
- `tests/test_leakage.py` — adequately covers the regression item "no key from
  `_LEAKY_DEMO_COLS` in `get_all_features` output" (real `get_all_features`).
- `tests/test_integrity.py::test_numeric_cols_never_contains_bai` — covers the
  BAI-in-numeric_cols guard at both save and inference time.
- `tests/test_preprocess.py`, `tests/test_features.py`, `tests/test_biomarkers.py`
  — feature-extraction unit coverage, unchanged and passing.

## 4b. Items covered only by proxy / indirectly (honest accounting)

- Agent-2 residualization (`< 0.2` Pearson), age-stratified selection
  retain/reject, and the 93rd-percentile threshold distribution are covered by
  `test_age_deconfounding.py` against **re-implemented** logic, not `team_code`.
  The new roundtrip now covers the *real* threshold `.get` read and the
  residualizer-applied-with-actual-age path end to end.
- `team_code.train_model`'s ABD ban / selection / top-10 fallback are covered
  **indirectly** by the roundtrip (the "ABD selected 0 features … top-10"
  warning fires on the small synthetic set). The direct ABD unit tests run
  against `evaluate_loso.adversarial_biomarker_discovery`, whose ban threshold
  is `max(0.45, freq+0.05)` while `team_code`'s is `freq+0.05` (no 0.45 floor).
  They are equivalent in intent but not identical; the roundtrip is the
  authoritative check for the shipped `train_model`.

---

## 5. Main-code bug found during testing

**`run_model` inference None-guard is incomplete (does not silently degrade;
it raises).**

Path: when `preprocess_edf` returns `(None, [])` at inference (corrupt EDF /
no usable channels — exactly the case the guard exists for), `feats` stays `{}`
and `get_all_features` is correctly skipped (the guard works). But the
subsequent `reindex(..., fill_value=np.nan)` makes every feature NaN, and a
normal model has a **non-empty** `age_feats` (any `rel_power` / `slowing`
column). The BAI step then calls:

```python
full_df["BAI"] = actual_age - age_reg.predict(full_df[age_feats].to_numpy())
```

`age_reg` is a `Ridge`, which does **not** accept NaN, so it raises
`ValueError: Input X contains NaN`. `run_model` has no surrounding try/except,
so the prediction for that patient crashes instead of degrading gracefully.

- Severity: a single corrupt/unreadable test EDF aborts that patient's
  inference. Whether the challenge harness treats one raised `run_model` call
  as a total failure or skips the patient determines submission impact.
- Per the task's "document, don't silently patch" rule and the repo's
  one-PR-per-issue convention, **no fix was applied on this branch.** A
  separate issue/PR should make the BAI step NaN-safe (e.g. guard
  `age_feats` for NaN, or fall back to `BAI = 0.0` / the trained age mean when
  the residualized inputs are all NaN).
- The behavior is pinned by
  `test_run_model_inference_none_guard_skips_get_all_features`
  (`pytest.raises(ValueError, match='NaN')`), which also asserts the guard half
  (`get_all_features` not called). If the bug is fixed, that test must be
  updated to assert a valid `(bool, float)` instead.

No other main-code bugs were found; all other behaviors matched their contracts.

---

## 6. Final test count and pass rate

```
uv run pytest tests/ -v
54 passed, 1 skipped, 3 warnings
```

- 1 skip: `test_leakage.py::test_feature_columns_clean` (skips when
  `features.csv` is absent — expected).
- 3 warnings: scipy `nperseg > input length` in feature unit tests (pre-existing,
  benign — short synthetic signals).
- Pass rate on collected, non-skipped tests: **54/54 = 100%**.
