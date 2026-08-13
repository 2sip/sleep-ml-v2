# Age-matched pairwise-ranking objective (Idea 1) + age-orthogonalization probe (Idea 5) — NULL

Hypothesis: prior numbers were trained on BCE but evaluated on age-conditioned
ranking, so an HGB "wastes" capacity on the age-collinear path AC-AUROC ignores ->
training the exact +/-2yr pairwise objective (conditional logistic on pair
differences) could exceed the ceiling without new data. Script:
scripts/pairwise_ranking_loso.py. Gate: beat core HGB macro AND positive on all 3
folds; I0002 discounted; paired bootstrap.

## Idea 5 pre-probe
- corr(HGB score, predicted-age) = +0.328; corr(HGB score, true age) = +0.126.
- Orthogonalized score s = f - beta*age_hat -> pooled AC 0.590 (vs 0.644): removing
  the predicted-age direction HURTS. => the age-collinear component carries real
  within-+/-2yr-band signal, NOT pure confound. This is why an age-matched objective
  that downweights it underperforms.

## Idea 1 results (LOSO, vs core HGB pooled 0.644 / macro 0.665)
| run | pooled | macro | folds S0001/I0006/I0002 | gate |
|---|---|---|---|---|
| pairwise-linear (core) | 0.628 | 0.645 | -0.020/-0.008/-0.032 | no |
| pairwise + HGB re-rank | 0.629 | 0.645 | -0.015/-0.012/-0.033 | no |

## Conclusion
NULL. Optimizing the exact scored metric does not beat BCE-HGB here; both variants
are worse on all three held-out folds. The age-collinearity is partly real signal
(Idea 5 probe), so the objective mismatch is not an exploitable gap. HGB-BCE's
implicit conditioning already captures the age-orthogonal signal. The shipped
CAISR-only core remains best. (LambdaRank/nonlinear pairwise untested — needs
lightgbm; given the re-rank null + the orthogonalization result, low expected value.)
