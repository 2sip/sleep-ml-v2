# DESIGN: Parallelization Architecture and API Proposal

PhysioNet Challenge 2026 — Screening for Cognitive Impairment (CI) from PSG.

This document describes the pipeline **as it currently exists**, catalogs its
known design problems, and specifies a parallelization architecture and an API
contract that two downstream implementation agents will build against. It is the
binding contract for those agents. Sections 3, 4, and 6 are normative.

Primary competition metric: **age-conditioned AUROC** — AUROC computed within
age bins (50–59, 60–69, 70–79, 80–89), not raw AUROC.

---

## Section 1 — System Overview

### 1.1 Uneditable harness scripts

Three files carry an explicit "do *not* edit this script" banner and are
discarded/overwritten by the challenge graders:

- `train_model.py` — calls `team_code.train_model(data_folder, model_folder, verbose)`.
- `run_model.py` — calls `team_code.load_model(...)` once, then loops over records
  calling `team_code.run_model(model, record, data_folder, verbose)` per patient.
- `evaluate_model.py` — scoring harness. **It computes raw macro AUROC
  (`roc_auc_score(..., average='macro')`, evaluate_model.py:42–46) and plain binary
  F1 (evaluate_model.py:55–58) only — there is no age binning anywhere in this
  script.** The competition's primary metric, age-conditioned AUROC (per-bin AUROC
  over 50–59/60–69/70–79/80–89, aggregated), is computed **server-side by the
  PhysioNet grader** and is **not reproducible locally** via this script. Any agent
  optimizing for the age-conditioned objective must build its own local evaluator
  (assigned to Agent 2 in Section 6).

**Consequence:** every implementation change from both agents must land in
`team_code.py` or under `src/`. Neither agent may add code to the harness scripts.

### 1.2 End-to-end pipeline (training)

The training entry point is `team_code.train_model` (`team_code.py:37`). It does:

1. **Resolve data folder** (`resolve_data_folder`): handles `data/`,
   `data/training_set/`, `data/supplementary_set/` layouts by probing for
   `demographics.csv`.
2. **Enumerate patients** (`find_patients`): reads `demographics.csv`, returns one
   dict per unique `(BidsFolder, SiteID, SessionID)`.
3. **Per-patient sequential loop** (`team_code.py:55–82`) — the bottleneck:
   - `load_diagnoses` — re-reads the entire `demographics.csv` to fetch one label.
   - `load_demographics` — re-reads the entire `demographics.csv` to fetch one row.
   - Load CAISR annotation EDF (if present) into a `{channel: array}` dict via MNE.
   - `preprocess_edf(p_file, target_sfreq=100)` — load + standardize + filter + crop/pad.
   - `get_all_features(...)` — compute the feature dict for the patient.
   - Append the feature dict, label, site id, and age to four parallel Python lists.
4. **Assemble** `df = pd.DataFrame(X_list).fillna(0)` (union of all per-patient keys,
   missing keys filled with 0), plus aligned `y`, `sites`, `ages` arrays.
5. **Site-wise quantile normalization with global fallback** (`team_code.py:92–108`):
   fit a global `QuantileTransformer(output_distribution='normal')` over all rows,
   then **overwrite** rows of each site with that site's own transformer if the site
   has ≥10 patients. Both global and per-site transformers are persisted.
6. **Adversarial Biomarker Discovery (ABD)** (`team_code.py:110–135`), only runs when
   `len(sites.unique()) > 1`:
   - **Ban**: drop any feature whose single-feature `RandomForestClassifier`
     3-fold CV accuracy at predicting `SiteID` exceeds **0.45**.
   - **Select**: keep a feature only if its single-feature LOSO
     (`LeaveOneGroupOut` over sites) mean AUROC at predicting the label exceeds **0.51**.
   - Fallback: `final_cols = robust_features if robust_features else numeric_cols`.
7. **Brain-Age Index (BAI)** (`team_code.py:137–149`): fit `Ridge(alpha=10.0)` to
   predict chronological `age` from the age-related EEG features
   (columns containing `rel_power` or `slowing`); define
   `BAI = age − predicted_age` as a residual feature, appended to `final_cols`.
8. **Classifier**: `HistGradientBoostingClassifier(random_state=42)` fit on
   `X_norm[final_cols]`.
9. **Persist** (`save_model`): a single `model.sav` joblib dict containing the
   classifier, BAI regressor, age-feature list, selected feature list, full feature
   name list, per-site transformers, global transformer, and raw numeric column list.

### 1.3 Inference (`team_code.run_model`, `team_code.py:174`)

Per record: load demographics + CAISR + physio, run `preprocess_edf` and
`get_all_features`, `reindex` the feature row onto the persisted `all_features`
column order (`fill_value=0`), apply the site transformer if the site was seen at
training time else the global transformer, recompute BAI from the persisted Ridge
regressor, select `robust_features`, and return
`(bool(prob >= 0.5), float(prob))`. The `run_model.py` harness drives this one
record at a time; **inference is not parallelizable by us** because the loop lives
in the uneditable harness.

### 1.4 Research-only path

`src/preprocess.py` (`process_site`/`__main__`), `src/extract_features.py`, and
`src/train.py` implement an offline three-phase cache → CSV → LOSO pipeline
(documented in HOWTO.md). This path is **not** used by the official
train/run entry points; it duplicates the normalization/ABD logic and can drift
out of sync with `team_code.py`.

### 1.5 Data flow diagram (training, current/sequential)

```
demographics.csv
      |
      v
find_patients ── list[ {BidsFolder, SiteID, SessionID} ]
      |
      v   (SEQUENTIAL for-loop, one patient at a time)
  +----------------------------------------------------------+
  |  load_diagnoses(csv)      <- re-reads whole CSV per pt   |
  |  load_demographics(csv)   <- re-reads whole CSV per pt   |
  |  CAISR EDF  -> mne.read_raw_edf -> {ch: array}           |
  |  physio EDF -> preprocess_edf(100Hz) -> (data, names)    |
  |  get_all_features(...) -> feats dict                     |
  +----------------------------------------------------------+
      |  append -> X_list, y_list, site_list, age_list
      v
  pd.DataFrame(X_list).fillna(0)          (union of keys)
      |
      v
  global QuantileTransformer  --overwrite-->  per-site QT (>=10 pts)
      |
      v
  ABD (multi-site only):  ban site-predictive feats (>0.45 acc)
                          keep label-predictive feats (LOSO AUROC>0.51)
      |
      v
  BAI = age - Ridge(age_feats).predict   (residual feature)
      |
      v
  HistGradientBoostingClassifier.fit(X_norm[final_cols], y)
      |
      v
  save_model -> model.sav (clf + transformers + regressor + col lists)
```

---

## Section 2 — Known Design Problems

### 2.1 Sequential per-patient loading is the bottleneck (given)

The loop at `team_code.py:55–82` loads and processes one EDF at a time on a single
core. Per patient the dominant cost is `mne.io.read_raw_edf(preload=True)` plus the
`filtfilt` passes in `apply_filters`. With thousands of multi-hour recordings this
is the wall-clock bottleneck. CPU cores sit idle. Addressed in Section 3.

### 2.2 Age confounding inflates raw AUROC over age-conditioned AUROC (given)

Many features (EEG slowing, relative power, sleep architecture) are strongly
age-dependent, and CI prevalence rises with age. A classifier can score well on
**raw** AUROC (reported ~0.738) by effectively ranking on age, while the
**age-conditioned** metric (~0.585) — which the competition actually scores —
strips that signal out. The gap is the symptom: the model is partly an age
detector. Nothing in the current pipeline conditions feature selection, training,
or the threshold on age bins.

### 2.3 Feature selection criterion evaluates across age groups, not within (given)

ABD selection (`team_code.py:126–133`) keeps a feature if its **pooled** LOSO mean
AUROC > 0.51. Pooled AUROC rewards features that separate young-vs-old as a proxy
for healthy-vs-CI. A feature that is purely an age marker can clear the 0.51 bar
while contributing **nothing** to within-age-bin discrimination. The selection
criterion is misaligned with the scored metric (Section 2.2).

### 2.4 BAI may amplify age confounding rather than correct it (given)

BAI is defined as `age − Ridge(age_features).predict(age_features)`
(`team_code.py:142–143`). Because the predictor is fit on the same EEG age-features
and the target is `age`, the residual still carries `age` directly through the
left-hand term. Rather than a hardware-invariant "brain age gap," BAI can re-inject
chronological age (and any site-specific scaling that survived normalization) into
the feature set, working against the age-conditioned metric. Whether BAI helps or
hurts must be measured against the **age-conditioned** metric, not raw AUROC.

### 2.5 Hardcoded 0.5 threshold yields F-measure = 0 on imbalanced data (given)

`run_model` returns `bool(prob >= 0.5)` (`team_code.py:216`). On class-imbalanced
validation data the calibrated probabilities can sit below 0.5 for nearly all
patients, so the binary output is all-negative and `f1_score(pos_label=1)`
(`evaluate_model.py:57`) is 0. The threshold is never tuned and is not persisted in
the model dict, so it cannot be adjusted without changing code.

### 2.6 Additional problems observed

- **Silent fallback to all numeric columns** (`team_code.py:135`):
  `final_cols = robust_features if robust_features else numeric_cols`. If ABD bans
  or rejects everything, the pipeline silently trains on **all** numeric features —
  including ones ABD just flagged as site-predictive. A safety net that defeats the
  safety check.
- **ABD entirely skipped for single-site data** (`team_code.py:114`): when only one
  site is present (e.g. a small grader fold), no banning and no selection occur; all
  features pass through. The behavior of the pipeline changes qualitatively with the
  number of sites seen.
- **`fillna(0)` / `reindex(fill_value=0)` is out-of-distribution.** Missing features
  are filled with raw `0` **before** quantile-normal transformation. After
  `QuantileTransformer(output_distribution='normal')`, a raw 0 does **not** mean
  "absent/neutral" — it maps to wherever 0 falls in that feature's empirical
  distribution (often near the median, sometimes an extreme tail). A missing channel
  therefore reads as a confident real measurement, not a missing one. This silently
  corrupts patients with absent channels/CAISR.
- **Repeated full-CSV reads per patient.** `load_diagnoses` and `load_demographics`
  each `pd.read_csv` the entire `demographics.csv` once **per patient**
  (`helper_code.py:361,476`). This is O(N × filesize) I/O and compounds the
  Section 2.1 bottleneck. It also re-parses the file inside what will become worker
  processes.
- **Train/inference normalization asymmetry.** Training overwrites a site's rows
  with the per-site transformer only when the site has ≥10 patients; sites with <10
  keep the **global** transform. Inference applies the per-site transformer whenever
  one exists in the dict — but only ≥10-patient sites ever get one persisted, so the
  paths line up by construction. This coupling is implicit and fragile; see 5.1.
- **`SPO2_T90` / event-rate units assume an 8-hour record.** Features such as
  `SPO2_T90` (`src/features.py:109`) divide raw sample counts by `sfreq*60`; because
  `preprocess_edf` pads short records to exactly 8 hours with constant zeros,
  padding can distort SpO2/respiration statistics (e.g. zero-padding pulls
  `SPO2_min` to 0 and inflates `<90%` counts). Padding is signal-shaped but treated
  as real data downstream. **Owner: Agent 2** (feature semantics, not
  parallelization) — fix or explicitly defer (Section 6).
- **Duplicate, divergent logic in `src/train.py`.** The research LOSO script uses a
  different ABD threshold (LOSO AUROC > 0.52, site accuracy ≤ chance+0.02) than
  `team_code.py` (0.51 / 0.45 absolute). Two sources of truth for the same step.
- **`final_cols` / `numeric_cols` list-aliasing hazard** (`team_code.py:135 → 149`).
  In the ABD fallback, `final_cols = robust_features if robust_features else
  numeric_cols` makes `final_cols` the **same list object** as `numeric_cols` when
  `robust_features` is empty. `final_cols.append('BAI')` at line 149 then mutates
  `numeric_cols` **in place**. This is currently *defused* by line 164's
  `[c for c in numeric_cols if c != 'BAI']` filter (so it is not a live bug today),
  but it is fragile, and Agent 2 edits exactly this region (5.4 BAI, 5.2/2.6 ABD
  fallback). Agent 2 must assign `final_cols = list(robust_features) if
  robust_features else list(numeric_cols)` to break the alias (see Section 6).

---

## Section 3 — Parallelization Design

Scope: the **training** patient loop only (`team_code.py:55–82`). Inference is
driven by the uneditable `run_model.py` harness and is out of scope.

### 3.1 Worker function to extract

Extract the loop body into a module-level, picklable worker. **It must be
module-level** (not a closure/lambda) so `ProcessPoolExecutor` can pickle it.

```python
# in team_code.py (module scope)

def _extract_patient_features(record: dict, data_folder: str) -> dict:
    """Load and featurize ONE patient. Runs inside a worker process.

    Returns a result dict (never raises across the pool boundary):
      {
        'ok': True,
        'features': dict[str, float],   # output of get_all_features
        'label': int,                   # 0 or 1
        'site': str,
        'age': float,                   # may be nan
        'patient_id': str,
      }
    or, on any failure or non-binary label:
      {'ok': False, 'patient_id': str, 'error': str}
    """
```

- **Inputs:** a single `record` dict (`{BidsFolder, SiteID, SessionID}`) and the
  resolved `data_folder` string. Both are small and trivially picklable.
- **Outputs:** a small result dict. **The worker computes `get_all_features` inside
  the process and returns only the feature dict plus `(label, site, age)` — never
  the raw signal array.** The 100 Hz × 8 h × N-channel array (hundreds of MB) is
  created, consumed, and freed inside the worker; only ~hundreds of floats cross the
  IPC boundary. This bounds both IPC cost and parent-process memory.
- **Exception contract:** the worker catches **all** exceptions internally and
  returns `{'ok': False, ...}`. It must never raise across the pool boundary. A
  non-binary label (the current `if label not in [0,1]: continue`) is encoded as
  `ok=False` as well. One unreadable EDF must not abort the pool.
- **Explicit `None` short-circuit (required, not optional).** Immediately after
  calling `preprocess_edf` (which now returns `(None, [])` on read failure — see
  Section 4.1), the worker must check `if data is None: return {'ok': False, ...}`
  and **must never call `get_all_features` with `physio_data=None`.** The blanket
  `try/except` above is **not** a substitute for this explicit check: relying on the
  `except` to catch a downstream `None`-deref would mask a designed control path
  behind an incidental crash. The reason this matters is that
  `extract_stage_specific_eeg` (features.py:179) dereferences `data.shape[1]` with no
  `physio_data is None` guard and is reached from `get_all_features` whenever CAISR
  stage data is present — so passing `None` is a `None`-deref, not a clean skip
  (see Section 4.1).

### 3.2 Worker pool strategy — `ProcessPoolExecutor`, not threads

Use `concurrent.futures.ProcessPoolExecutor`. The per-patient work is
**CPU-bound** in native libraries that do not reliably release the GIL for the
whole call: MNE EDF parsing/resampling and SciPy `welch`/`filtfilt`/`iirnotch`.
`ThreadPoolExecutor` would serialize on the GIL during the Python-level glue and
give little speedup. Process-level parallelism gives each patient its own
interpreter and memory space, which is also why returning the small feature dict
(not the array) matters — large returns would dominate pickle/IPC cost.

### 3.3 Result collection and deterministic ordering

LOSO reproducibility requires the assembled `X_list`/`y_list`/`site_list`/`age_list`
to be in a **fixed, run-independent order**. Therefore:

- Use `executor.map(worker, records)` (preserves input/submission order) **or**
  submit with an explicit index and sort results by that index before assembly.
- **Do not use `as_completed`** for ordering — it yields in completion order, which
  is nondeterministic and would reorder rows run-to-run, perturbing
  `QuantileTransformer` quantiles and LOSO folds.
- After collection, drop `ok=False` results (logging each), then build the four
  parallel lists from the surviving results **in the preserved order**. Downstream
  code (`df = pd.DataFrame(X_list).fillna(0)` onward) is unchanged.

### 3.4 Memory implications and `max_workers` cap

The canonical preprocessed output is `100 Hz × 3600 s × 8 h × 10 ch × 8 B ≈ 230 MB`
per patient. **That figure is a lower bound and must not be used to size the pool.**
The real peak is the *raw* load: `mne.io.read_raw_edf(preload=True)` loads every
channel (often 20–40) at the **native** sample rate (commonly 200–512 Hz) before
resampling, and `filtfilt` allocates full-length copies per channel. Realistic
per-worker peak RSS is **~0.5–1.5 GB**, dominated by the raw EDF load, not the
output array.

Recommendation:

```python
max_workers = min(os.cpu_count() or 1,
                  max(1, int(RAM_BUDGET_GB / 1.0)))   # ~1 GB/worker
```

with a **conservative default of 4** and an env-var/argument override
(e.g. `SLEEP_ML_MAX_WORKERS`). The grader's container memory is unknown; over-
subscribing workers risks OOM-kills that abort training. Agent 1 must make the cap
configurable and default low.

### 3.5 Exception handling and logging

- Per-patient failures are returned as `ok=False` (Section 3.1) and skipped; the
  parent logs `patient_id` + `error` (gated on `verbose`).
- The existing post-loop guard `if not X_list: raise Exception(...)` must remain so a
  total failure (all patients failed) still surfaces loudly.
- The per-patient I/O of `load_diagnoses`/`load_demographics` should be moved **out**
  of the worker: read `demographics.csv` **once** in the parent, build a lookup, and
  pass the needed scalars into the worker (or have the worker take demographics from
  the record). This both fixes Section 2.6's repeated-read problem and avoids N
  re-parses across N workers. This is the boundary where Section 3 and Section 5
  touch — see Section 6.
- **Lookup key must be `(BidsFolder, SessionID)`, not `BidsFolder` alone.** A patient
  can have multiple sessions, and the patient record granularity is `(BidsFolder,
  SiteID, SessionID)` (`find_patients` dedups on this, helper_code.py:299–300).
  `load_demographics` already masks on `(BidsFolder, SessionID)`
  (helper_code.py:368), but `load_diagnoses` masks on **`BidsFolder` alone**
  (helper_code.py:481). Keying the parent-side lookup on `BidsFolder` alone therefore
  **collides across sessions** of one patient. Build the lookup as
  `{(BidsFolder, SessionID): (label, demo_dict)}` and resolve the label per session,
  matching `load_demographics`' granularity.

---

## Section 4 — Proposed Public API

The dominant invariant problem (the reason `fillna(0)`/`reindex` exist) is that
**`get_all_features` does not produce a fixed key set**: keys are added
conditionally on which channels and CAISR streams are present. Any proposed
signature must make the key-consistency contract explicit rather than assume
uniform keys.

### 4.1 `src/preprocess.py`

**`preprocess_edf`** — current signature:

```python
def preprocess_edf(edf_path, target_sfreq=100, duration_hrs=8) -> tuple[np.ndarray, list[str]]
```

**Proposed (changed):**

```python
def preprocess_edf(
    edf_path: str,
    target_sfreq: int = 100,
    duration_hrs: int = 8,
) -> tuple[np.ndarray | None, list[str]]:
    """Load, montage-standardize, filter, and crop/pad one physio EDF.

    Returns (data, ch_names) where data is shape (n_channels, n_samples),
    n_samples == duration_hrs*3600*target_sfreq, OR (None, []) if the file
    cannot be read or yields no usable channels.
    """
```

- **Change:** make the failure mode explicit — return `(None, [])` instead of
  raising, so the worker's error handling is uniform. (Today an unreadable EDF
  raises out of `mne.io.read_raw_edf`.) The caller invariant becomes: *either a
  fully-shaped array of exactly `duration_hrs*3600*target_sfreq` samples, or
  `(None, [])`.* `data.shape[0] == len(ch_names)` always holds.
- **Why:** Section 3's worker contract is "never raise"; pushing the read-failure
  return into `preprocess_edf` keeps that contract clean and testable.
- **Caller obligation — `get_all_features` must never receive `physio_data=None`.**
  `extract_stage_specific_eeg` (features.py:179) executes
  `min_len = min(len(stages_up), data.shape[1])` with **no `physio_data is None`
  guard**, and it is reached from `get_all_features` whenever CAISR stage data is
  present (the call is gated on `if caisr_data:`, not on physio availability). So
  `(None, [])` is a **new** failure mode this change introduces: today
  `preprocess_edf` never returns `None`, and an unreadable EDF raises before
  `get_all_features` is ever called. Both callers must therefore short-circuit on
  `None` and skip `get_all_features` entirely:
  - **Training worker** (Section 3.1): `if data is None: return {'ok': False, ...}`.
  - **Inference `run_model`** (Section 6, Agent 1): when `preprocess_edf` returns
    `(None, [])`, leave `feats = {}` (the default already at team_code.py:196) and
    skip the `get_all_features` call.

**`get_canonical_channels`, `apply_filters`, `normalize_channel_name`** — **no
change.** They are pure helpers with stable signatures already imported by
`team_code.py`. Changing them would ripple into the uneditable montage logic for no
benefit. Stated explicitly: leave as-is.

**`process_site` and `__main__`** — research-only (Section 1.4); out of scope for
the official pipeline. No change required by either agent; if Agent 1 adds a
parallel `process_site` it must not alter `preprocess_edf`'s contract.

### 4.2 `src/features.py`

**`get_all_features`** — current signature:

```python
def get_all_features(physio_data, physio_ch_names, caisr_data, caisr_ch_names, demographics) -> dict
```

**Proposed (signature unchanged; contract tightened):**

```python
def get_all_features(
    physio_data: np.ndarray,
    physio_ch_names: list[str],
    caisr_data: dict[str, np.ndarray] | None,
    caisr_ch_names: list[str],
    demographics: dict,
) -> dict[str, float]:
    """Return the per-patient feature dict.

    INVARIANT (must be guaranteed): the returned dict's KEY SET is a function
    only of (which canonical channels are present, whether CAISR is present),
    NOT of signal values. Every value is a finite float or np.nan — never a
    string, None, or inf. Missing-because-channel-absent is represented by the
    KEY BEING ABSENT, and reconciled downstream by the union-and-fill step.
    """
```

- **No argument change.** The five-argument shape is already called identically by
  `team_code.train_model`, `team_code.run_model`, and `src/extract_features.py`.
  Changing it would force edits in three call sites for no gain.
- **Tightened invariants the caller may depend on:**
  1. **Key set depends only on presence**, not on values — so two patients with the
     same channel/CAISR availability produce identical key sets. This is what makes
     the union-and-fill (`pd.DataFrame(X_list).fillna(0)` / `reindex`) well-defined.
  2. **Values are finite floats or `np.nan`** — never strings/None/inf. (Today some
     branches can emit `0` vs omit-key inconsistently; this invariant forces a
     decision and is the seam Agent 2 needs for a principled missing-value policy
     instead of `fillna(0)` — see Section 5.3.)
  3. **No leaky keys.** The `_LEAKY_DEMO_COLS` exclusion (`src/features.py:19`)
     remains authoritative; identifiers/survival/label fields must never appear.

**`extract_*` sub-functions** — **no change** to signatures. They are internal to
`get_all_features` and not part of the cross-agent contract.

### 4.3 Persisted model dict (`model.sav`) — contract note

The keys written by `save_model` (`team_code.py:156–165`) — `model`, `age_reg`,
`age_feats`, `features`, `all_features`, `transformers`, `global_transformer`,
`numeric_cols` — are an implicit contract between `train_model` and `run_model`.
**Any agent that adds state** (e.g. Agent 2 persisting a tuned threshold or a
missing-value mask) **must add keys, never rename or remove existing ones**, and
`run_model` must tolerate older dicts. This is the only channel by which train-time
decisions reach inference.

**Concrete implementation requirement (not just a contract note).** The current
`run_model` reads every existing key by hard indexing (`model_data['model']`,
`model_data['age_reg']`, etc., team_code.py:175–182). For **new** keys Agent 2 adds
(threshold, missing-value mask, etc.), `run_model` **must** read them with
`.get(key, default)` — e.g. `threshold = model_data.get('threshold', 0.5)` — never
hard indexing. Hard-indexing a new key would raise `KeyError` against any model dict
written before that key existed. This is an explicit Agent 2 task in Section 6.

---

## Section 5 — Design Improvements Beyond Parallelization

These are recommendations for Agent 2 (ML pipeline). They are not required by the
parallelization work and must not block it.

### 5.1 Site normalization at inference for an unseen site

At inference, an unseen site falls back to the **global** transformer
(`team_code.py:205–206`). The global transformer was fit on the **pooled** training
distribution, which is a mixture of site distributions; applying it to a brand-new
site does not align that site to the training feature space — it merely rank-maps
using the wrong reference. Since the grader's test sites are by design unseen, the
fallback path is the **common** case, not the exception, and site-wise normalization
provides no domain alignment there. **Recommendation:** evaluate whether per-site
normalization helps the age-conditioned metric at all on held-out sites; if not,
prefer a single global normalization (simpler, identical train/infer behavior) or a
per-recording standardization that needs no training-site reference.

### 5.2 ABD site-accuracy threshold (45%) calibration

The 0.45 absolute accuracy ban (`team_code.py:120`) is **not** referenced to chance.
With `k` roughly-balanced sites, chance accuracy is ~`1/k`. For many sites 0.45 is
far above chance and bans almost nothing; for 2 sites chance is 0.5 and a perfectly
uninformative feature can exceed 0.45, banning useful features. The research script
(`src/train.py:49`) already uses a **chance-relative** threshold
(`site_acc <= chance + 0.02`). **Recommendation:** replace the absolute 0.45 with a
chance-relative threshold (`max-class frequency + margin`) so the ban means
"predicts site **better than chance**," and unify with `src/train.py`.

### 5.3 `fillna(0)` appropriateness

As established in 2.6, `fillna(0)` (and `reindex(fill_value=0)`) inject raw zeros
**before** quantile normalization, so "missing" becomes a real, non-neutral value.
**Recommendation:** decide a principled policy and persist it: (a) impute on the
**normalized** scale (e.g. fill with 0 *after* the normal-output transform, which is
the distribution median); or (b) add explicit `*_missing` indicator features and
impute with the training median; or (c) fill with `np.nan` and let
`HistGradientBoostingClassifier` handle missing natively (it supports NaN). Option
(c) is the smallest change and removes the OOD artifact entirely. This depends on
the `get_all_features` value invariant in 4.2.2.

### 5.4 Age-conditioned alignment (the central metric problem)

Because the scored metric is age-conditioned (Sections 2.2–2.4), Agent 2 should:
- Change ABD **selection** to reward **within-age-bin** discrimination (e.g. compute
  per-feature AUROC within age bins and require it to exceed chance within bins, not
  pooled).
- **Re-evaluate BAI** against the age-conditioned metric specifically; if it
  re-injects age, drop or redefine it (e.g. regress age-features on age across a
  **healthy-only** reference and use the residual).
- **Tune and persist a decision threshold** (fix 2.5): select the threshold that
  maximizes F-measure (or a balanced criterion) on a held-out split, store it in the
  model dict, and use it in `run_model` instead of the hardcoded 0.5.

### 5.5 Dockerfile and model persistence under the grader

- `requirements.txt` pins `python:3.10-slim` deps; the local dev convention is
  `uv`/Python 3.12 (CLAUDE.md). These differ. The **grader uses the Dockerfile**, so
  the Docker Python (3.10) is authoritative; ensure all code is 3.10-compatible
  (e.g. avoid `X | None` annotations at runtime unless `from __future__ import
  annotations` is present — relevant to the Section 4 signatures, which use
  `| None`). **Action for both agents:** add `from __future__ import annotations` to
  any module using PEP 604 unions, or keep annotations in docstrings only.
- The committed `final_sleep_ci_model.joblib` and the `model.sav` written under
  `model_folder` are **separate** artifacts; the official path uses `model.sav`. The
  stray top-level joblib is dead weight and a source of confusion — recommend
  removing it from the image (it is not loaded by `team_code.load_model`).
- Model persistence relies on joblib/pickle compatibility between train and run
  containers; since both use the same image this holds, but adding new object types
  to the dict (5.4) must remain picklable.

### 5.6 Structural

- **Collapse the two pipelines.** The research path (`src/preprocess.py::process_site`,
  `src/extract_features.py`, `src/train.py`) and the official path
  (`team_code.py`) duplicate normalization and ABD with **different thresholds**.
  Recommend the official `team_code.py` import the same ABD function the research
  path uses, so there is one source of truth. (Coordinate ownership — Section 6.)

---

## Section 6 — Implementation Agent Boundaries

Both agents edit `team_code.py`, so the carve is **by function**, not by line
range, to eliminate merge conflicts. The seam is: Agent 1 extracts the data-loading
loop into a **separate collector function**; Agent 2 owns everything from
`df = pd.DataFrame(...)` onward. If Agent 1's refactor produces a function Agent 2
never opens, the two agents edit **disjoint** functions.

### Agent 1 — Parallelization. MAY touch:

- `team_code.py`: add module-level `_extract_patient_features(record, data_folder)`
  (Section 3.1) and a new **collector** function (e.g.
  `_collect_patient_data(data_folder, patients, verbose) -> (X_list, y_list,
  site_list, age_list)`) that owns the parallel pool, ordering, and per-patient
  error logging. Replace the loop body at `team_code.py:55–82` with a call to that
  collector. **Do not modify** any code from `df = pd.DataFrame(...)` (line 87)
  onward.
- `src/preprocess.py`: change **only** `preprocess_edf` to the
  return-`(None, [])`-on-failure contract (Section 4.1). May add a parallel helper
  for the research `process_site` path **without** altering `preprocess_edf`'s
  output shape/dtype.
- **Inference None-guard in `run_model`** (C1; assigned to Agent 1 because the
  `(None, [])` contract is Agent 1's change and the guard is `feats = {}` plumbing,
  not ML semantics). When `preprocess_edf` returns `(None, [])` in `run_model`
  (team_code.py:197–199), leave `feats = {}` (the default already at
  team_code.py:196) and **skip the `get_all_features` call entirely**. This is the
  one inference-path edit Agent 1 makes; it does not touch the ML body. Without it,
  an unreadable EDF at inference raises through the uneditable `run_model.py` harness
  (which defaults to `allow_failures=False`, run_model.py:76–82) and aborts the whole
  run, writing zero predictions for every patient.
- Add `max_workers` configuration (env var / default 4).
- Tests for the worker/collector (ordering determinism, exception isolation), and a
  test that `run_model` with an unreadable physio EDF returns a prediction (does not
  raise).

### Agent 1 — MAY NOT touch:

- The harness scripts (`train_model.py`, `run_model.py`, `evaluate_model.py`).
- Normalization, ABD, BAI, classifier code, or the threshold (everything from
  `team_code.py:87` to `save_model`, and all of `run_model` **except** the single
  inference None-guard around `preprocess_edf`/`get_all_features` at
  team_code.py:197–199, explicitly assigned to Agent 1 above).
- `src/features.py` feature logic or `get_all_features` keys/values.
- The `model.sav` dict schema.

### Agent 2 — ML pipeline. MAY touch:

- `team_code.py` **from `df = pd.DataFrame(...)` (line 87) onward**: normalization
  (5.1), ABD thresholds and within-age-bin selection (5.2, 5.4), the silent-fallback
  guard (2.6), BAI definition (5.4), missing-value policy replacing `fillna(0)`
  (5.3), threshold tuning + persistence (2.5/5.4), and the corresponding parts of
  `run_model` (apply persisted threshold, missing-value handling, BAI).
- **Break the `final_cols`/`numeric_cols` list alias** (M2; team_code.py:135). When
  assigning the ABD fallback, use `final_cols = list(robust_features) if
  robust_features else list(numeric_cols)` so `final_cols.append('BAI')` (line 149)
  cannot mutate `numeric_cols` in place.
- **`.get`-with-default reads in `run_model` for any new model-dict key** (M4). Any
  state Agent 2 adds (threshold, missing-value mask) must be read as
  `model_data.get(key, default)`, never hard-indexed (Section 4.3).
- **Build `evaluate_loso.py`, a local LOSO age-conditioned evaluator** (C2; required
  before any 5.4 recommendation can be validated). `evaluate_model.py` computes only
  raw macro AUROC and binary F1 (Section 1.1); the age-conditioned metric is computed
  server-side and is not reproducible by it. `evaluate_loso.py` must, over a LOSO
  split, compute and report:
  - Raw AUROC (overall, pooled).
  - Per-bin AUROC for age bins 50–59, 60–69, 70–79, 80–89.
  - Age-conditioned AUROC = unweighted mean of the per-bin AUROCs.
  - F-measure at the tuned decision threshold.
  Without this, within-bin feature selection (5.4), BAI re-evaluation (5.4), and
  threshold tuning (2.5/5.4) are all optimized blind.
- **`SPO2_T90` / event-rate padding distortion** (M5; Section 2.6). This is a feature
  *semantics* issue, not a parallelization issue, so it is Agent 2's. Constant zero
  padding to 8 hours pulls `SPO2_min`→0 and inflates `<90%` counts (`SPO2_T90`
  divides by `sfreq*60`, features.py:109), which biases short records (clustered by
  site/age) against the age-conditioned metric. Agent 2 must either fix the affected
  feature computations to ignore padded regions (e.g. carry a true-length mask) or
  **explicitly defer** it with a recorded rationale; it must not be left unowned.
- `src/features.py`: enforce the key-set / finite-value invariants of Section 4.2;
  may add features. Must keep `get_all_features`'s **argument** signature.
- The `model.sav` dict: **add** keys for new state (threshold, masks); never rename
  or drop existing keys; `run_model` must `.get`-with-default for new keys.
- Tests for selection criteria, threshold behavior, missing-value handling, and the
  `evaluate_loso.py` per-bin/age-conditioned aggregation.

### Agent 2 — MAY NOT touch:

- The harness scripts.
- `_extract_patient_features`, the collector function, the pool, or `max_workers`
  (Agent 1's surface).
- `preprocess_edf`'s output shape/dtype contract or `get_canonical_channels`.

### Shared / coordinated (neither edits unilaterally):

- The four-list interface between the collector (Agent 1 output) and the DataFrame
  assembly (Agent 2 input): `(X_list, y_list, site_list, age_list)`, each a list
  aligned by index, deterministic order. This is the integration contract; if it
  changes, both agents must agree.
- The decision to move `load_demographics`/`load_diagnoses` out of the per-patient
  worker into a parent-side single read (Section 3.5): this touches both the
  collector (Agent 1) and what scalars the worker needs. Recommend Agent 1 owns the
  single-read + lookup and passes label/age/site to the worker, since it is part of
  the loading refactor; Agent 2 consumes the resulting lists unchanged.
- `src/train.py` ABD unification (5.6): assign to **Agent 2** (ML semantics), since
  it concerns selection thresholds, not parallelism.
```
