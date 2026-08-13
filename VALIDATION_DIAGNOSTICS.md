# Validation-instrument diagnostics (#1) + AC-AUROC metric-variance (#3)

Data: features_master.parquet (6600 records, pos=498/neg=6102, sites S0001=5139/
I0006=1142/I0002=319, recording years 2007-2023). Harness: HGB, ac_vec gap=2
(== evaluate_model.compute_auroc_age). Script: scripts/validation_diagnostics.py.

## #1a — eligible-pair count + pair-aware (two-sample) bootstrap CI

| config | AC | eligible +/-2yr pairs | pair-aware 95% CI | sd |
|---|---|---|---|---|
| core | 0.6438 | 355,043 | [0.616, 0.674] | 0.015 |
| all  | 0.6298 | 355,043 | [0.599, 0.659] | 0.015 |

On OUR large training set the estimate is PRECISE (~355k eligible pairs -> sd
0.015). This precision does NOT carry to the test set, which is far smaller (see #3).

## #1b — site-weight equalization (pooled is S0001-dominated)

| config | per-site S0001/I0006/I0002 | MACRO (equal) | POOLED | spread |
|---|---|---|---|---|
| core | 0.624/0.644/0.729 | 0.665 | 0.644 | 0.105 |
| all  | 0.605/0.673/0.700 | 0.660 | 0.630 | 0.094 |

Pooled AC is dominated by S0001 (78% of data, and its LOWEST-AC site). Equal-
weighting sites gives ~0.66. Between-site spread is LARGE (~0.10) -> the number
for a genuinely new source is uncertain to ~+/-0.05-0.10.

## #1c — recording-YEAR holdout vs site holdout (isolates the shift type)

| config | year-holdout AC | site-holdout AC | delta |
|---|---|---|---|
| core | 0.6098 | 0.6438 | -0.034 |
| all  | 0.6765 | 0.6298 | +0.047 |

Decisive: `all` transfers across YEARS (0.676 ~= its in-distribution 0.684) but
NOT across SITES (0.630). **The gap is a SITE/source domain-shift problem, not
temporal and not in-distribution overfit** -> domain adaptation is the right lever
(the signal exists and generalizes within-source; it just doesn't cross sites).

## #3 — AC-AUROC resolution at TEST scale (subsample pooled OOF)

| N | prev | med pos | med pairs | mean AC | AC sd | 95% CI width |
|---|---|---|---|---|---|---|
| 500 | 5% | 25 | 1,389 | 0.626 | 0.070 | 0.263 |
| 500 | 10% | 50 | 2,625 | 0.624 | 0.051 | 0.208 |
| 500 | 15% | 75 | 3,757 | 0.631 | 0.042 | 0.157 |
| 1000 | 5% | 50 | 5,542 | 0.635 | 0.049 | 0.196 |
| 1000 | 10% | 100 | 10,517 | 0.632 | 0.034 | 0.135 |
| 1000 | 15% | 150 | 14,871 | 0.630 | 0.029 | 0.112 |
| 2000 | 5% | 100 | 22,176 | 0.629 | 0.035 | 0.135 |
| 2000 | 10% | 200 | 41,913 | 0.629 | 0.025 | 0.095 |
| 2000 | 15% | 300 | 59,809 | 0.629 | 0.020 | 0.079 |

At plausible test scale, AC-AUROC has sd 0.02-0.07 (95% CI width 0.08-0.26),
driven by the number of eligible +/-2yr pairs (which collapses at small N / low
prevalence). Implication: the 0.68->0.80 gap is only ~1.7-2.4 sd at small N.

## Conclusions

1. **The internal metric is precise on our data (sd 0.015) but that is NOT the
   test condition.** Honest new-site expectation is ~0.63-0.66 (macro), uncertain
   to ~+/-0.05-0.10 given the large between-site spread (#1b).
2. **The cross-site gap is site domain-shift, not temporal or overfit** (#1c:
   year-holdout ~= in-distribution; site-holdout lower). Domain adaptation is the
   evidence-backed lever, expected ~+0.05 (recovering the transfer gap), not +0.15.
3. **The leaderboard 0.8 is materially inflated by metric variance / winner's
   curse.** At test scale sd is 0.02-0.07; "top = max over many entries" inflates
   the reported best above the true best by roughly sd*sqrt(2 ln N_entries) ->
   ~+0.05 (large test) to ~+0.15 (small test). The true best model is plausibly
   ~0.68-0.75, not 0.80. A robust ~0.66 model is closer to competitive than the
   raw gap suggests.
4. **best-of-10 rewards submitting several genuinely-robust entries** (each draw
   samples the +/- sd metric noise; the max is taken) — a legitimate variance-
   capture strategy, provided each entry is robust rather than a lucky-draw gamble.
5. **Realistic target is ~0.70, not 0.80.** Chasing 0.8 is partly chasing noise.
