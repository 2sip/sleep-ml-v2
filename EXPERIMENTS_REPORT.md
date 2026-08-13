# PhysioNet Challenge 2026 — Cognitive-Impairment Screening: Full Experiment Report

**Date:** 2026-08-13
**Repo:** `github.com/2sip/sleep-ml-v2` (master)
**Scope:** every experiment run in the classical-features pivot, with methods,
numbers, verdicts, and the reasoning that connects them.

---

## 1. Problem, metric, and constraints

**Task.** Predict a patient's FUTURE cognitive-impairment (CI) diagnosis from a
single-night sleep PSG + CAISR automated annotations + demographics.

**Decisive metric — age-conditioned AUROC (AC-AUROC).** Among all CI-positive /
CI-negative patient pairs whose ages are within ±2 years (`gap=2`), score 1 if the
positive's predicted probability exceeds the negative's, 0.5 on a tie; AC-AUROC =
wins / eligible-pairs. This is `evaluate_model.compute_auroc_age(gap=2)`. It
**neutralizes chronological age**: any model that merely ranks by age (or a brain-age
proxy) scores ≈ the age baseline (0.536). The entire difficulty is finding
**age-orthogonal** signal. A secondary reward metric exists but AC-AUROC drives the
ranking.

**Data.**
- Training: 6,600 records, 498 positive (7.5%). Three sites: **S0001 (n=5,139, 78%)**,
  I0006 (1,142), I0002 (319).
- Validation source **I0004**, test source **I0007** — both are DIFFERENT data
  sources from training and from each other. Test set is NOT balanced (CI
  prevalence 5–15%). I0007's CAISR lacks arousal/resp channels; I0004 has no ECG.
- Cross-site honesty proxy: **Leave-One-Site-Out (LOSO)** by SiteID.

**Hard constraints.**
- Test-time inputs only: raw PSG + CAISR *algorithmic* annotations + demographics.
  **Age and race excluded** as features (age neutralized by metric; race for
  fairness/leakage). Sex allowed. Human expert annotations are TRAIN-ONLY.
- Gain/units unreliable across sites (I0007 declares ±50µV but stores Volts) →
  all features must be within-recording ratios / relative thresholds.
- The grader already **FAILED a prior deep-net entry** for an unconfirmed reason
  (suspected torch/GPU/OOM/heavy raw-signal processing) → heavy pipelines are high
  operational risk.
- Submission is **best-of-10** entries (the max over up to 10 submissions is scored).

---

## 2. Baselines and the pivot

| approach | cross-site AC-AUROC | note |
|---|---|---|
| Age alone | 0.536 | the floor the metric enforces |
| Frozen-BENDR deep EEG embeddings | ~0.53 | a BRAIN-AGE PROXY; collapses cross-site; its grader entry also FAILED TO TRAIN |
| "Transductive" full-feature entry | **0.541** (real grader) | the one scored datapoint we have |
| **Lean CAISR-derived classical core** | **0.644 (LOSO)** | this report's subject |

The frozen-BENDR failure (cross-site collapse + grader crash) motivated the pivot to
**montage-robust, CAISR-derived classical features** with a pure-CPU
`HistGradientBoostingClassifier` (HGB) — no torch, no GPU.

**The lean core (29 features).** Sleep-stage TRANSITION dynamics + CAISR
SOFT-PROBABILITY microstructure, computed purely from the CAISR annotation series
(montage/gain/reference-free, available at every site):
- Transitions/hr, wake-transitions/hr, transition entropy, #REM periods,
  #awakenings, per-stage bout mean/CV, sleep-onset & REM latency, first/second-half
  wake fraction, specific pathological transition rates (N2→W, REM→W, N3→W, N2→N1,
  N2→REM).
- Soft-prob entropy (mean/p90), ambiguity fraction, epoch-to-epoch Jensen-Shannon
  divergence (mean/p90).

Repeatedly confirmed via paired-bootstrap: **"lean beats kitchen-sink"** — adding
more CAISR/EEG feature families does not improve cross-site transfer.

---

## 3. The AWS feature extraction (the one infrastructure spend)

To test features needing raw physio (RSWA) and to build one master table, the full
6,600-record extraction ran co-located with S3.

- **Instance:** `m5d.8xlarge` (32 vCPU, 128 GB RAM, local NVMe), driven via SSM,
  `--instance-initiated-shutdown-behavior terminate` + a dead-man `shutdown` cap.
- **Method:** stream each EDF from S3 → featurize → delete (bounded disk); output a
  tiny parquet. NVMe as scratch (`TMPDIR`) to avoid the gp3-throughput bottleneck.
- **Canary discipline:** two 200-record canaries first; the first exposed a real bug
  (`No module named 'helper_code'` — the repo-root module was missing from the code
  zip; the local test had passed only because it ran from the repo root). Fixed,
  re-canaried clean (8m16s/200, peak RSS 6.7 GB).
- **Result:** 6,600 rows, 152 columns, **errors = 0**, ~4 h, ~$8, instance
  self-terminated. Output: `features_master.parquet`.

All subsequent analysis ran locally on this few-MB table (no further AWS).

---

## 4. Experiments (each with the pre-registered gate)

**Gate used throughout:** a method is adopted only if it (a) beats the core's LOSO
**macro** AC (0.665), (b) is **positive on all three held-out folds** (a record-level
paired bootstrap cannot see "helps on a 4th site"), with I0002 (n=319) discounted as
the noisiest fold. `ac_vec` matches `compute_auroc_age(gap=2)` exactly.

### 4.1 RSWA (REM-without-atonia, raw chin EMG) — NULL
Hypothesis: RSWA is an age-orthogonal synucleinopathy/RBD prodrome marker (sleep
expert's #1 idea). Built from native-rate chin EMG (bandpass 10–100 Hz + 50/60 Hz
notch; tonic ratio, phasic burst rate, tone spread; resp-event REM epochs excluded).

- Cohort paired-delta `core+rswa − core`: **+0.0027, 95% CI [−0.010, +0.015]** → ns.
- Synucleinopathy subset (n=34 pos + 6,102 neg): **+0.0138, CI [−0.038, +0.058]** → ns.
- Verdict: NULL on both clauses. RSWA also needs raw chin EMG at inference (grader
  risk) → excluded. (`RSWA_ABLATION_RESULTS.md`)

Bonus from the same run: **EEG-spectral features are neutral cross-site**
(`all−eeg − all` = +0.0001) → further EEG-microstructure work (e.g. SO-spindle
coupling) is contraindicated.

### 4.2 In-distribution ceiling test — the decisive interpretation
Random 5-fold StratifiedKFold (ZERO domain shift) vs LOSO-by-site, same HGB / metric:

| config | in-distribution 5-fold CV | LOSO by-site |
|---|---|---|
| core (29) | 0.629 | 0.644 |
| all_caisr (77) | 0.667 | 0.625 |
| all (148) | **0.684** | 0.630 |

- Even with **zero domain shift**, the full feature space tops out at **~0.684** —
  ~0.12 below the 0.8+ leaderboard. The measured sleep-feature space cannot reach 0.8.
- The lean core shows **no in-vs-out gap** (0.629 vs 0.644) → genuinely robust, not
  overfit; richer sets lose ~0.05 cross-site (real domain shift).

### 4.3 Validation-instrument diagnostics (#1) + metric variance (#3)
Making the internal metric trustworthy, and sizing the metric's noise.
(`VALIDATION_DIAGNOSTICS.md`)

- **#1a Pair-aware CI:** 355k eligible ±2yr pairs on our data → the estimate is
  precise (core CI [0.616, 0.674], sd 0.015) — but this precision does NOT carry to
  the smaller test set.
- **#1b Site-weight equalization:** MACRO (equal-site) 0.665 vs S0001-dominated
  POOLED 0.644; between-site spread **~0.10** → new-site expectation uncertain to
  ±0.05–0.10.
- **#1c Recording-year holdout (decisive):** `all` transfers across YEARS
  (0.676 ≈ its in-distribution 0.684) but NOT across SITES (0.630) → **the gap is
  SITE domain-shift, not temporal or overfit** → domain adaptation is the right (only)
  evidence-backed lever.
- **#3 Metric variance at test scale:** AC-AUROC sampling sd depends on eligible-pair
  count, which collapses at small N / low prevalence:
  - N=500, prev 5% → sd **0.070** (95% CI width 0.263)
  - N=1000, prev 10% → sd 0.034
  - N=2000, prev 10% → sd 0.025
  - **Implication:** the leaderboard "top = 0.8" is the max over many entries, each
    carrying ±0.02–0.07 noise → inflated by winner's curse by ~+0.05 (large test) to
    ~+0.15 (small test). **True best ≈ 0.68–0.75; realistic target ≈ 0.70, not 0.80.**

### 4.4 Domain adaptation (grader-safe, no torch) — NULL
Motivated by #1c (site marginal-shift). Note HGB is internally quantile-binned, so
global monotonic transforms are no-ops; only site-conditional, feature-rotating, or
distribution-changing methods can move it. (`DOMAIN_ADAPTATION_RESULTS.md`)

| method | pooled | macro | folds S0001/I0006/I0002 | gate |
|---|---|---|---|---|
| core (baseline) | 0.644 | 0.665 | 0.624/0.644/0.729 | — |
| core + site-equal weights | 0.639 | 0.651 | −0.005/−0.027/−0.011 | no |
| all + site-equal weights | 0.635 | 0.650 | −0.007/+0.025/−0.064 | no |
| all + within-fold invariant-FS | 0.638 | 0.648 | −0.010/−0.003/−0.040 | no |
| all + both | 0.647 | 0.661 | +0.003/+0.018/−0.035 | no |
| all + transQT (transductive) | 0.633 | 0.675 | −0.016/−0.005/+0.049 | no |
| core + transQT | 0.607 | 0.632 | significantly WORSE (CI [−0.059,−0.015]) | no |
| all + CORAL | 0.634 | 0.661 | +0.001/−0.023/+0.009 | no |

- Train-only methods (weights, invariant-FS): hurt or neutral.
- `all+transQT` macro 0.675 > core, BUT the gain is **entirely from I0002** (+0.049)
  and it is negative on both reliable folds — the exact "macro win driven by the noisy
  fold" trap the gate guards against.
- `core+transQT` significantly worse → reconfirms the transductive rabbit hole.
- Verdict: no grader-safe DA recovers the site-transfer gap consistently.

### 4.5 Age-matched pairwise-ranking objective (Idea 1) — NULL
Hypothesis: prior numbers were trained on BCE but evaluated on age-conditioned
ranking; training the exact ±2yr pairwise objective (conditional logistic on
pair-difference vectors — the classical AC-AUROC estimator) could exceed the ceiling
without new data. (`RANKING_OBJECTIVE_RESULTS.md`)

- **Idea-5 pre-probe:** corr(HGB score, predicted-age) = +0.328 (headroom?), BUT
  orthogonalizing that direction out **dropped AC to 0.590** (from 0.644) → the
  age-collinear component carries real within-±2yr-band signal, not pure confound.
- Pairwise-linear (core): 0.628 / macro 0.645 (folds −0.020/−0.008/−0.032) → no.
- Pairwise + HGB re-rank (leakage-safe nested OOF): 0.629 / 0.645 → no.
- Verdict: NULL. The "objective mismatch" is not an exploitable gap; HGB-BCE's
  implicit conditioning already captures the age-orthogonal signal.

### 4.6 Label-side decomposition (Idea 2) — NULL
The CI label is a mixture (prodromal biology × comorbidity trajectory × healthcare
contact). Two train-only decompositions. (`PORTFOLIO_AND_LABELSIDE_RESULTS.md`)

| run | pooled | macro | folds | gate |
|---|---|---|---|---|
| 2a proximity-weighted (1/time-to-dx) | 0.638 | 0.660 | −0.008/+0.001/−0.011 | no |
| 2a fast-converter (≤3y) | 0.599 | 0.627 | −0.033/−0.027/−0.056 | no |
| 2b subtype heads (syn / other) | 0.628 | 0.640 | −0.020/−0.022/−0.033 | no |

- Proximity weighting neutral; dropping slow converters (median time-to-dx 3.3 y)
  HURTS → distant converters carry signal, not noise.
- Subtype sanity: syn-head AC on (syn-pos n=34 + neg) = **0.650** vs other-head
  **0.630** → the core does NOT separate synucleinopathy positives specifically →
  no mixture signal to exploit (consistent with the RSWA null).
- Verdict: NULL.

### 4.7 Best-of-10 portfolio sizing (Idea 3) — the ONLY positive
The challenge scores the max over up to 10 entries; decorrelated entries capture
metric variance. (`PORTFOLIO_AND_LABELSIDE_RESULTS.md`)

Candidate grader-safe entries (all CPU, train-only inference):

| entry | pooled | macro | decorrelation |
|---|---|---|---|
| core | 0.644 | 0.665 | best single |
| all148 | 0.630 | 0.660 | rank-corr 0.63 w/ core |
| all_caisr | 0.625 | 0.643 | 0.70 |
| core+siteweight | 0.639 | 0.651 | 0.92 (REDUNDANT) |
| pairwise | 0.628 | 0.645 | **0.48–0.56 (most decorrelated)** |

E[max of the 5-entry slate] at test scale (paired bootstrap over subjects):
- N=500, prev 10%: E[best single] 0.644 → E[max] 0.666 (**+0.022**)
- N=1000, prev 10%: 0.643 → 0.656 (**+0.013**)
- N=2000, prev 10%: 0.644 → 0.651 (**+0.007**)

**Best-of-10 buys ~+0.01–0.02** (variance capture) from what we already have. The
"null" models are not wasted — `pairwise` is the most decorrelated and contributes
despite being a weaker standalone. `core+siteweight` is redundant. (Caveat: this
captures sampling variance, not the site domain-shift to I0007.)

---

## 5. The shipped submission

**Entry:** lean CAISR-only, env-gated `SLEEP_ML_CAISR_ONLY=1` (mirrors the existing
toggle pattern; the two entries differ only by env var).

- `team_code.py`: `train_model`/`run_model` use the 29-feature core computed from the
  **algorithmic-annotation EDFs alone — the raw physio EDF is never opened.** HGB,
  native-NaN, 93rd-percentile decision threshold. Additive: the v19 path is
  byte-identical when the toggle is off.
- **Why this entry:** best cross-site config on LOSO (0.644) AND maximally
  grader-robust — no torch, no GPU, no raw-signal processing (the suspected cause of
  the prior grader failure), tiny I/O.
- **Verification:** 4 unit tests (`tests/test_caisr_only_submission.py`) + a REAL
  end-to-end run through the actual `team_code` path on **319 real I0002 CAISR EDFs
  with no `physiological_data/` present**: model trains (caisr_only, 29 feats), all
  319 predictions in [0,1], in-sample AUROC 0.984, physio-free confirmed. This closed
  the residual risk that the artifact had only ever run on synthetic fixtures.
- **State:** live on `origin/master`; `Dockerfile` sets `SLEEP_ML_CAISR_ONLY=1` +
  `SLEEP_ML_MAX_WORKERS=6`.

Honest caveat: **LOSO 0.644 is an internal cross-site proxy, not a test-set
prediction.** The only real-grader datapoint is 0.541 (a different config). Pitch this
entry as "best internal cross-site config + grader-robust," real-test score unknown.

---

## 6. Conclusions

1. **Realistic target ≈ 0.70, not 0.80.** The measured sleep-feature space caps at
   ~0.684 in-distribution (§4.2), and the 0.8 leaderboard top is materially inflated
   by winner's-curse metric variance (§4.3-#3). 0.8 is an aberration, not a target.
2. **Every grader-safe modeling lever tested is NULL:** RSWA (§4.1), domain
   adaptation ×4 (§4.4), pairwise-ranking objective (§4.5), label-side decomposition
   (§4.6). "Lean beats kitchen-sink" and the ceiling both hold.
3. **The cross-site gap is site domain-shift** (§4.3-#1c), but no grader-safe
   adaptation recovers it consistently.
4. **The only realizable lever left is best-of-10 variance capture (~+0.01–0.02)**
   via a decorrelated slate (core + all148 + pairwise + all_caisr) — not built, per
   decision to stop.
5. **Shipped:** a robust, verified, physio-free CAISR-only entry (LOSO 0.644) that
   improves on the 0.541 already scored and is far less likely to fail the way the
   deep-net entry did.

## 7. Ruled out — do not revisit
Frozen deep-EEG embeddings (brain-age proxy); RSWA / spindle / SO-coupling / any
EEG-spectral family (neutral or null); ECG/HRV (I0004 has no ECG); domain adaptation
(weights/invariant-FS/transQT/CORAL); pairwise-ranking objective; label-side
proximity/subtype; post-hoc age calibration (no-op without age, illegal with it);
seed-diversity portfolio entries (rank-corr ~0.97); SSL on raw PSG (brain-age +
grader risk); chasing 0.8.

## 8. Artifacts (all on master)
- Results: `RSWA_ABLATION_RESULTS.md`, `VALIDATION_DIAGNOSTICS.md`,
  `DOMAIN_ADAPTATION_RESULTS.md`, `RANKING_OBJECTIVE_RESULTS.md`,
  `PORTFOLIO_AND_LABELSIDE_RESULTS.md`, and this file.
- Scripts: `scripts/extract_all_aws.py` (AWS extraction), `scripts/loso_ablation.py`,
  `scripts/validation_diagnostics.py`, `scripts/domain_adaptation_loso.py`,
  `scripts/pairwise_ranking_loso.py`, `scripts/label_side_loso.py`,
  `scripts/portfolio_bestof10.py`.
- Submission: `team_code.py` (CAISR-only mode), `Dockerfile`,
  `tests/test_caisr_only_submission.py`.
