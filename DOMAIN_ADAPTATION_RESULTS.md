# Domain-adaptation LOSO experiment — NULL (2026-08-13)

Motivation: VALIDATION_DIAGNOSTICS.md #1c showed the cross-site gap is SITE
marginal-shift (`all` transfers across years 0.676 but not sites 0.630), so
domain adaptation was the one evidence-backed lever (~+0.05 hoped). HGB is
internally quantile-binned, so only site-conditional / feature-rotating /
distribution-changing methods can move it. Ship-gate (set before looking): beat
CORE macro (0.665) AND be POSITIVE on ALL THREE held-out folds (record-level
paired-bootstrap CI is necessary but cannot see 'helps on a 4th site'); I0002
(n=319) discounted as noisiest. Script: scripts/domain_adaptation_loso.py.

## Results (LOSO by site, AC-AUROC gap=2)

| run | pooled | macro | S0001/I0006/I0002 | gate |
|---|---|---|---|---|
| core (baseline) | 0.6438 | 0.6653 | 0.624/0.644/0.729 | — |
| all (baseline) | 0.6298 | 0.6595 | 0.605/0.673/0.700 | — |
| core + siteweight | 0.6385 | 0.6510 | 0.618/0.617/0.718 | no |
| all + siteweight | 0.6350 | 0.6498 | 0.616/0.669/0.665 | no |
| all + invarFS | 0.6379 | 0.6475 | 0.613/0.640/0.689 | no |
| all + both | 0.6474 | 0.6605 | 0.626/0.662/0.694 | no |
| all + transQT (transductive) | 0.6329 | 0.6746 | 0.607/0.639/0.777 | no |
| core + transQT (transductive) | 0.6073 | 0.6323 | 0.598/0.592/0.707 | no |
| all + CORAL (transductive) | 0.6343 | 0.6609 | 0.624/0.620/0.738 | no |

## Verdict: no method clears the gate

- **Train-only (zero inference risk):** site-equalized weights HURT (macro
  -0.014 to -0.016; downweighting S0001 loses real signal); invariant-FS HURTS
  (-0.018; with only 2 visible sites it drops useful features); `all+both` is
  ~neutral (pooled +0.004 but macro -0.005, I0002 fold negative).
- **Transductive (reintroduce whole-test-site featurization at inference):**
  `all+transQT` macro 0.675 > core, BUT the gain is ENTIRELY from I0002 (+0.049,
  noisiest fold) and it is NEGATIVE on both reliable folds (S0001 -0.016, I0006
  -0.005) — the exact 'macro win driven by the noisy fold' trap the gate guards
  against. `core+transQT` is significantly WORSE (macro -0.033, pooledΔ CI
  [-0.059,-0.015]) — reconfirms the transductive rabbit hole (prior grader 0.541).
  CORAL is negative on I0006.

## Conclusion

No grader-safe domain-adaptation method recovers the site-transfer gap
consistently. The cross-site gap is real but not closable with these methods on
this data. Combined with the ceiling test (~0.68 in-distribution) and the
metric-variance analysis (0.8 is winner's curse; realistic target ~0.70), the
grader-safe modeling levers within this signal space are EXHAUSTED. The shipped
lean CAISR-only core (pooled 0.644 / macro 0.665, robust, zero raw-physio inference
risk) remains the best entry. Remaining value is best-of-10 variance capture via
multiple genuinely-robust entries, not further single-model gains.
