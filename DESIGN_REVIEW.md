# DESIGN REVIEW — Parallelization Architecture and API Proposal

Reviewer: independent senior ML engineer / software architect (fresh eyes).
Document under review: `DESIGN.md` @ `design/parallelization-and-architecture` (commit d38cbe5).
Scope of evidence: `DESIGN.md`, `team_code.py`, `src/preprocess.py`, `src/features.py`,
`evaluate_model.py`, `run_model.py`, `train_model.py`, `helper_code.py`.

---

## Overall verdict: APPROVED WITH REQUIRED CHANGES

The design is largely accurate, the data-flow diagram matches the code, and the
parallelization strategy is sound (ProcessPoolExecutor, `executor.map` for ordering,
small-feature-dict IPC, configurable low worker cap). The known-problems catalog is
correct and well-pinned to line numbers. However there are **two critical gaps** that
will bite the implementation agents if not fixed first:

1. The proposed `preprocess_edf -> (None, [])` failure contract is **not safe** as
   stated, because `get_all_features` will dereference `None` inside
   `extract_stage_specific_eeg` whenever physio is unreadable but CAISR stage data is
   present. The design treats `(None, [])` as a clean, testable contract, but it
   introduces a *new* `None`-deref failure mode that is currently impossible, and it
   leaves the **inference** None-path (in `run_model`, where the grader runs with
   `allow_failures=False`) unassigned to either agent. This sits exactly on the
   Agent 1 / Agent 2 boundary.
2. `evaluate_model.py` computes **plain macro AUROC**, not the age-conditioned AUROC
   that the competition scores and that Section 5.4 tells Agent 2 to optimize. The
   design calls it "the scoring harness" without noting this. Agent 2's central
   objective is therefore **locally unverifiable** unless it builds its own
   age-conditioned evaluator.

Fix these two (plus the minor items) and the design is ready to govern both agents.

---

## Critical issues (must fix before spawning implementation agents)

### C1. The `(None, [])` contract crashes `get_all_features`; inference None-path is unowned

**Problem.** Section 4.1 proposes changing `preprocess_edf` to return `(None, [])` on
read failure instead of raising, and asserts the worker error-handling "becomes
uniform" and the contract is "clean and testable." But passing `physio_data=None` into
`get_all_features` is **not** uniformly safe.

**Evidence.**
- Most extractors gate on `ch_names`/index lists before touching `data`
  (`extract_eeg_features` features.py:35-38, `extract_spo2_features` :102-103,
  `extract_resp_features` :128-129, `extract_hrv_features` :156-157,
  `extract_sleep_dynamics` :76-77). With `ch_names=[]` these return `{}` and never
  index `data`. So far so good.
- **`extract_stage_specific_eeg` (features.py:164-208) is the exception.** It gates
  only on `'stage_caisr' not in caisr_data` (line 174). At line 179 it executes
  `min_len = min(len(stages_up), data.shape[1])`. When `data is None` this raises
  `AttributeError: 'NoneType' object has no attribute 'shape'`. It is reached from
  `get_all_features` line 326, which is inside `if caisr_data:` with **no check on
  `physio_data`**.
- This is a **new** failure mode the change introduces. Today `preprocess_edf` never
  returns `None`: when `get_canonical_channels` returns `(None, [])`, lines 67-69 fall
  back to `raw.resample(...)/raw.get_data()` and always return a real array. An
  unreadable EDF currently raises out of `mne.io.read_raw_edf` *before*
  `get_all_features` is ever called.

**Consequences the design misses.**
- **Training path:** Agent 1's worker `try/except` (Section 3.1) would catch this and
  return `ok=False`, so the pool survives. But then 4.1's claim that the contract is
  "clean and testable" is false — it silently relies on a blanket `except` catching a
  null-deref, not on a designed control path. The worker must explicitly check
  `if data is None: return {'ok': False, ...}` and **never call `get_all_features`
  with `None`**.
- **Inference path (worse):** `run_model` (team_code.py:197-199) also does
  `preprocess_edf(...)` then `get_all_features(...)` with **no `None` guard**, and the
  uneditable harness defaults to `allow_failures=False` (run_model.py:76-82), so any
  exception **propagates and aborts the entire run** → zero predictions written for
  every patient. Section 4.1/3.1/6 discuss only the *training* worker. Inference
  None-handling is **unspecified and unassigned**: `preprocess_edf` is Agent 1's
  surface, but `run_model`'s ML body is Agent 2's. Neither agent is told to add the
  inference None-guard.

**Required fix.**
1. Amend Section 3.1/4.1 so the contract is: *the caller (worker) checks
   `if data is None` and short-circuits to `ok=False`; `get_all_features` is never
   invoked with `physio_data=None`.* Do not rely on the blanket `except`.
2. Explicitly assign the **inference** None-guard in `run_model`: when
   `preprocess_edf` returns `None`, build the feature row from `{}` (the existing
   `feats = {}` default at team_code.py:196 already supports this) and skip
   `get_all_features`. Assign this to **one** agent (recommend Agent 1, since the
   `(None,[])` contract is its change, and the guard is `feats = {}` plumbing, not ML
   semantics). State it in Section 6 so it is not dropped between the two.
3. Alternatively (and more robust): add a `if physio_data is None or len(physio_ch_names)==0`
   guard at the top of `get_all_features` that skips all physio extractors — but this
   touches features.py, which is Agent 2's surface, so it must be assigned, not left
   implicit.

### C2. `evaluate_model.py` does not compute the competition metric — Agent 2's objective is locally unverifiable

**Problem.** Section 1.1 names `evaluate_model.py` "scoring harness" and Section 5.4
directs Agent 2 to reward within-age-bin AUROC and tune a threshold against the
age-conditioned objective. But the local harness cannot measure that objective.

**Evidence.** `compute_auc` (evaluate_model.py:42-46) is
`roc_auc_score(labels, predictions, average='macro', ...)` — a single pooled AUROC
with **no age binning**. `compute_f_measure` (:55-58) is plain binary F1. There is no
age-conditioned computation anywhere in the file. The age-conditioned AUROC and the
"reward" cited in the brief are produced by the **PhysioNet server**, not this script.

**Required fix.** Add a sentence to Section 1.1 stating that `evaluate_model.py`
computes *raw* macro AUROC/F1, not the age-conditioned metric, and that the
age-conditioned score is computed server-side. Add an explicit deliverable to Agent 2
in Section 6: *build a local age-conditioned AUROC evaluator* (bin ages 50–59/60–69/
70–79/80–89, compute per-bin AUROC, aggregate as the competition does), otherwise every
recommendation in 5.4 (within-bin selection, BAI re-evaluation "against the
age-conditioned metric," threshold tuning) is optimized blind. This is the single
biggest specificity gap for Agent 2.

---

## Minor issues (should fix, do not block)

### M1. Parent-side demographics lookup key is underspecified (Section 3.5)
The design proposes a parent-side `{patient_id: (label, demo_dict)}` lookup. But
`find_patients` dedups on `(BidsFolder, SiteID, SessionID)` (helper_code.py:299-300),
`load_demographics` masks on `(BidsFolder, SessionID)` (helper_code.py:368), while
`load_diagnoses` masks on **`BidsFolder` alone** (helper_code.py:481). A
`{BidsFolder: ...}` key collides across multiple sessions of one patient. **Fix:** key
the lookup on `(BidsFolder, SessionID)` to match `load_demographics` and the patient
record granularity; resolve the label per-session too.

### M2. `final_cols` / `numeric_cols` aliasing is latent (team_code.py:135 → 149)
When ABD falls back, `final_cols = robust_features if robust_features else numeric_cols`
makes `final_cols` the **same list object** as `numeric_cols` (both from `.tolist()`).
Line 149 `final_cols.append('BAI')` then mutates `numeric_cols` in place. It is
currently *defused* by line 164's `[c for c in numeric_cols if c != 'BAI']` filter, so
it is not a live bug — but it is fragile, and Agent 2 edits exactly this region (5.4
BAI, 2.6 fallback). The design should flag it as a latent aliasing hazard so Agent 2
uses `list(...)` when assigning `final_cols`.

### M3. Memory estimate is directionally right but unvalidated
The 0.5–1.5 GB/worker figure and default `max_workers=4` are reasonable and the
"raw load dominates, not the output array" argument is correct (`preload=True` loads all
native-rate channels; `filtfilt` copies per channel). The number is an estimate, not
measured. Acceptable given the conservative default + env override, but state it as an
estimate and recommend Agent 1 log actual peak RSS once so the cap can be tuned.

### M4. Model-dict "add-keys-only" contract is stated, not enforced (Section 4.3)
`run_model` reads every key with hard indexing (`model_data['model']`, etc.,
team_code.py:175-182). The "tolerate older dicts via `.get` with defaults" guidance in
4.3 is **not reflected in current code**. For the same-image grader this is fine, but if
Agent 2 adds a threshold key, `run_model` should `.get('threshold', 0.5)`. Make this an
explicit Agent 2 task, not just a contract note.

### M5. `SPO2_T90` padding-distortion note is correct but under-actioned
2.6 correctly identifies that 8-hour zero-padding distorts SpO2/event-rate features
(`SPO2_T90` divides by `sfreq*60`, features.py:109; padding pulls `SPO2_min`→0 and
inflates `<90%` counts). This is a real correctness issue affecting the age-conditioned
metric (short records cluster by site/age). The design lists it but assigns no owner.
Recommend assigning to Agent 2 (it is feature semantics) or explicitly deferring it.

### M6. `final_sleep_ci_model.joblib` dead-weight confirmed
Confirmed present at repo root (306 KB), not loaded by `team_code.load_model` (which
reads `model.sav`). 5.5's recommendation to remove it is correct. Low priority.

---

## Confirmations (explicitly verified correct)

- **Uneditable harness claim (Section 1.1).** `train_model.py`, `run_model.py`,
  `evaluate_model.py` each carry the "do *not* edit" banner and only delegate into
  `team_code`. All implementation must land in `team_code.py` / `src/`. Correct.
- **Data-flow diagram (1.5) matches code.** Sequential loop team_code.py:55-82;
  `fillna(0)` union at :87; global-then-per-site QT at :98-108; ABD multi-site-only at
  :114-133; BAI residual at :138-149; HistGBC at :152; `save_model` dict at :156-165.
  All accurate.
- **`load_diagnoses`/`load_demographics` re-read whole CSV per patient.**
  `pd.read_csv` at helper_code.py:366 and :480, called once per patient inside the
  loop. O(N × filesize). Moving to a single parent-side read fixes it. Correct (key
  caveat in M1).
- **`executor.map` preserves submission order.** Correct; `as_completed` would not.
  The ordering concern (QuantileTransformer quantiles + LOSO folds depend on row order)
  is real and the mitigation is right.
- **ProcessPoolExecutor over threads.** Correct for this workload: MNE EDF
  parsing/resampling and SciPy `welch`/`filtfilt`/`iirnotch` are GIL-bound at the
  Python glue level; threads would serialize. Returning the small feature dict (not the
  ~230 MB array) to bound IPC is the right call.
- **HistGBC native NaN handling for 5.3 option (c).** Correct on scikit-learn 1.6.0
  (pinned in requirements.txt): `HistGradientBoostingClassifier` natively handles NaN,
  and `QuantileTransformer` passes NaN through unchanged, so fill-with-NaN works
  end-to-end and removes the OOD-zero artifact. Smallest safe change. Verified viable.
- **ABD 0.45 threshold is not chance-relative (5.2).** Correct: team_code.py:120 uses
  an absolute 0.45; `src/train.py` uses chance-relative. With `k` balanced sites chance
  ≈ `1/k`, so 0.45 bans nothing for many sites and over-bans for 2 sites (chance 0.5).
  The chance-relative recommendation (max-class site frequency + margin) is sound
  regardless of the specific dataset balance (which is not present locally to measure;
  compute it at runtime).
- **F-measure=0 mechanism (2.5).** Correct: `run_model` returns `bool(prob >= 0.5)`
  (team_code.py:216); on imbalanced data probabilities sit below 0.5 → all-negative →
  `f1_score(pos_label=1)` = 0 (evaluate_model.py:57). Note `run_model.py:74` permits a
  NaN binary output, so a tuned/persisted threshold is the right fix.
- **Age-confounding analysis (2.2–2.4) and within-bin selection direction (2.3, 5.4).**
  Technically sound and correctly prioritized for the age-conditioned objective. BAI's
  `age - Ridge(age_feats).predict(age_feats)` (team_code.py:142-143) does carry `age`
  through the left term and can re-inject chronological age; re-evaluating it against
  the age-conditioned metric (not raw AUROC) is the correct instruction.
- **`get_all_features` value invariant (4.2.2) is achievable.** Scanning features.py,
  numeric branches return floats or guarded ratios (`... if denom>0 else 0`); demo
  features are 0.0/1.0 or `load_age/load_bmi` (float or `nan`). No strings/None/inf are
  emitted into the feature dict. The `np.nan`-or-finite-float invariant is reachable
  with minor hardening, supporting 5.3(c).
- **Agent boundary carve by function (Section 6).** The split — Agent 1 owns
  `_extract_patient_features` + collector + pool + `preprocess_edf` failure contract;
  Agent 2 owns everything from `df = pd.DataFrame(...)` (line 87) onward + `run_model`
  ML body + `src/features.py` semantics — is clean and avoids line-range conflicts on
  `team_code.py`, **provided C1's inference None-guard is explicitly assigned** (it
  straddles the seam). The four-list interface `(X_list, y_list, site_list, age_list)`,
  index-aligned and deterministically ordered, is a sufficient and well-defined
  integration seam — once M1 fixes how `label`/`age` are looked up to fill it.
- **Python 3.10 / PEP 604 caveat (5.5).** Correct: Dockerfile is
  `python:3.10-slim-bullseye`; the `X | None` annotations in Section 4 require
  `from __future__ import annotations` to be safe at runtime on 3.10. Good catch.
