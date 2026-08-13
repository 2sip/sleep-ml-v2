# Best-of-10 portfolio sizing (Idea 3) + label-side decomposition (Idea 2)

## Idea 3 — best-of-10 portfolio (the ONE positive result)

Grader-safe candidate entries (all CPU, train-only inference), LOSO AC:
| entry | pooled | macro | most-decorrelated? |
|---|---|---|---|
| core | 0.644 | 0.665 | — (best single) |
| all148 | 0.630 | 0.660 | corr 0.63 w/ core |
| all_caisr | 0.625 | 0.643 | corr 0.70 |
| core+siteweight | 0.639 | 0.651 | corr 0.92 (redundant) |
| pairwise | 0.628 | 0.645 | corr 0.48-0.56 (MOST decorrelated) |

E[max of the 5-entry slate] at test scale (paired bootstrap over subjects):
- N=500, prev 10%:  E[best single]=0.644 -> E[max]=0.666  uplift +0.022
- N=1000, prev 10%: E[best single]=0.643 -> E[max]=0.656  uplift +0.013
- N=2000, prev 10%: E[best single]=0.644 -> E[max]=0.651  uplift +0.007

=> best-of-10 buys ~+0.01-0.02 (variance capture) from what we already have. The
"null" models are NOT wasted: `pairwise` is the most decorrelated and contributes
despite being a weaker standalone. `core+siteweight` (corr 0.92) is redundant.
Caveat: bootstrap captures sampling variance, not the site domain-shift to I0007.

## Idea 2 — label-side decomposition (NULL)

core baseline pooled 0.644 / macro 0.665.
| run | pooled | macro | folds S0001/I0006/I0002 | gate |
|---|---|---|---|---|
| 2a proximity-weighted (1/tte) | 0.638 | 0.660 | -0.008/+0.001/-0.011 | no |
| 2a fast-converter (<=3y) | 0.599 | 0.627 | -0.033/-0.027/-0.056 | no |
| 2b subtype heads (syn/other) | 0.628 | 0.640 | -0.020/-0.022/-0.033 | no |

- Proximity weighting neutral-to-negative; dropping slow converters (median
  time-to-dx 3.3y) HURTS -> "distant converters are noise" is false, they carry signal.
- Subtype sanity: syn-head AC on (syn-pos n=34 + neg)=0.650 vs other-head 0.630 ->
  the core does NOT separate synucleinopathy positives specifically. Mixture/subtype
  hypothesis has no exploitable signal (consistent with the RSWA null).

## Bottom line

Of the Fable-expert's ranked new lines: Idea 1 (pairwise ranking) NULL, Idea 2
(label-side) NULL, Idea 3 (portfolio) the only gain (~+0.01-0.02 via decorrelated
best-of-10). No new modeling line beats the core standalone. Realistic target ~0.70
stands. The concrete lever left is submitting a decorrelated best-of-10 slate
(core + all148 + pairwise + all_caisr), each grader-safe/CPU.
