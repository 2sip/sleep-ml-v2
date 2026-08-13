# RSWA / full-table LOSO ablation results (2026-08-13)

Full 6600-record feature table extracted on AWS (m5d.8xlarge, ~4h, errors=0),
152 cols incl. RSWA (native-rate chin EMG). LOSO = 3-fold GroupKFold by SiteID
(S0001=5139, I0006=1142, I0002=319; pos=498). Metric: exact +/-2yr AC-AUROC
(== evaluate_model.compute_auroc_age gap=2). Paired bootstrap N=2000, shared
resample indices. Harness: HistGradientBoosting, native-NaN, identical to the
CAISR-only pass that produced 0.649. Script: scripts/loso_ablation.py.

## Point estimates (LOSO OOF)

| config | AC | 95% CI | per-site S0001/I0006/I0002 |
|---|---|---|---|
| core (29 feat, lean) | **0.6438** | [0.615,0.672] | 0.624/0.644/0.729 |
| core+rswa | 0.6463 | [0.618,0.675] | 0.626/0.639/0.719 |
| all_caisr (77) | 0.6254 | [0.595,0.655] | 0.598/0.643/0.687 |
| all_caisr+rswa | 0.6330 | [0.603,0.662] | 0.605/0.661/0.690 |
| all (148) | 0.6298 | [0.599,0.659] | 0.605/0.673/0.700 |
| all-rswa | 0.6274 | [0.597,0.656] | 0.606/0.667/0.685 |
| all-eeg | 0.6297 | [0.601,0.658] | 0.608/0.689/0.668 |

## Pre-registered RSWA gate (ship iff paired-delta 95% CI excludes 0) — NULL

- core+rswa - core:          +0.0027  CI[-0.010,+0.015]  ns
- all_caisr+rswa - all_caisr:+0.0075  CI[-0.001,+0.016]  ns
- all - all-rswa:            +0.0024  CI[-0.005,+0.009]  ns

RSWA does NOT clear the gate on the full cohort. Directionally positive, noise-sized.

## Lean-beats-kitchen-sink (full table)

- all-eeg - all: +0.0001 CI[-0.013,+0.013] ns  -> EEG-spectral is NEUTRAL (no lift)
- core - all:    +0.0143 CI[-0.011,+0.041] ns  -> lean core directionally best

## Synucleinopathy subset (SECONDARY GATE CLAUSE, n=34 pos + 6102 neg)

- core=0.7207, core+rswa=0.7338, all-rswa=0.7234, all=0.7186
- subset paired core+rswa - core:  +0.0138  CI[-0.038,+0.058]  ns
- subset paired all - all-rswa:     -0.0054  CI[-0.029,+0.021]  ns

RSWA fails the secondary (subset) clause too: at n=34 the delta CI spans 0 by a
wide margin. The null is airtight under BOTH readings of the pre-registered gate.

## In-distribution ceiling test (the decisive interpretation)

Random 5-fold StratifiedKFold (zero domain shift) vs LOSO-by-site, same ac_vec/HGB:

| config | in-distribution 5-fold CV | LOSO by-site |
|---|---|---|
| core (lean 29) | 0.629 | 0.644 |
| all_caisr | 0.667 | 0.625 |
| all (148) | **0.684** | 0.630 |

- Even with ZERO domain shift, the full measured feature space tops out at ~0.684
  age-orthogonal AUROC — ~0.12 BELOW the 0.8+ leaderboard. The sleep-feature space
  cannot reach 0.8; 0.8 must come from outside it (label/healthcare-trajectory
  entanglement, or AC-AUROC variance on sparse +/-2yr pairs). Confirms the
  effect-size->AUROC argument: no single sleep biomarker closes the gap.
- The lean core shows NO in-vs-out gap (0.629 vs 0.644) -> genuinely robust, not
  overfit. Richer sets lose ~0.05 cross-site (real domain shift) -> robustness/
  adaptation could recover ~0.05, not 0.15.

## Conclusions

1. **Exclude RSWA — operational reason first.** RSWA needs native-rate raw chin
   EMG *at inference* (the reason AWS was needed at all). The prior frozen-BENDR
   entry FAILED to run on the grader for unknown reasons; a CAISR-only entry reads
   only tiny annotation files (no raw physio, no torch) -> maximally grader-robust.
   Even a marginally-positive RSWA would not justify reintroducing raw-physio I/O
   into the inference path. RSWA is neutral-to-marginal AND operationally risky.
2. RSWA is a **statistical NULL** on both the full cohort and the synuclein subset.
3. EEG-spectral is **neutral** cross-site (all-eeg == all) -> SO-spindle coupling
   (another EEG-microstructure feature) is CONTRAINDICATED as the next idea.
4. The lean 29-feature CAISR-dynamics **core (AC 0.644, CI[0.615,0.672]) is the
   best config** and the safe entry. But the honest headline is a **PLATEAU**: the
   montage-robust CAISR/EEG/RSWA feature space tops out at ~0.64 LOSO vs a 0.8+
   leaderboard, and there is NO current validated lead on what closes that gap.
   "Ship the lean core" is a floor-improvement over the 0.541 that already scored,
   not a path to 0.8.
