# Experiment 1 · Few-shot plant species prediction

**Development protocol, 28 December 2026.** Can a classifier recover more
recorded species under the original half-inventory constraint by allowing
predictions for classes with weak adaptation support? The [scale study](geolifeclef_distillation_scale_v1.md)
and [frozen settings](../configs/geolifeclef_fewshot_v1.json) define the reference.
The same previously inspected 288 AusPlots and 500 NEON plots serve development.
No new geographic or taxonomic records enter the run.

## Matched comparison

Reuse the directly supervised Sentinel-2 student from the 20,000-survey
distillation run. Use five spatial folds, the same deterministic stratified
half of each adaptation pool, seeds 20261129 and 20261130, training median K,
20 epochs and batch size 24. Preserve the same batch permutations, weighted
binary loss, AdamW settings, source normalization, initial encoder and initial
head rows for each shared species. Three fits per fold and seed give 60 fits.
The loss averages over each head's actual width. The original threshold requires
at least three fitting plots across at least two groups. Never use outer labels
to decide the vocabulary, K, adaptation subset, prototypes or proportions.

| Output | Construction |
|---|---|
| Baseline | Original supervised half-budget fit and decoder |
| Expanded | Train and decode all species seen in the adaptation subset |
| Prototype | Use the baseline's adapted image features. Center on the adaptation mean, L2-normalize and average each seen species' positive examples. Rank by cosine similarity to the mean vector. Break ties by descending adaptation frequency, then class index |
| Hybrid | Keep the baseline prefix and fill the last floor(K/10) slots (at least one) from the previously excluded, observed species by prototype similarity |
| Three plots | Train another head with at least three plots, dropping the geographic group threshold |
| Expanded restricted | Decode the expanded fit on baseline classes only. This isolates the effect of expanding the training labels at a fixed prediction vocabulary |
| Hybrid frequency | Same slot allocation as the hybrid, using adaptation frequency and index for the added species |

The prototype and hybrid reuse the baseline encoder without extra updates.
This tests new decision rules on its features. The contrast with the frequency
control checks whether image similarity earns the slots. The three additional
controls are descriptive.

## Endpoints and interpretation

Primary comparisons are expanded, prototype and hybrid versus the rerun
baseline. Sample-F1 scores the complete confirmed visit inventory including
unsupported occurrences. Average paired differences over seeds per plot, then
bootstrap geographic groups with replacement 10,000 times, preserving plot
weighting. Use the original seed and one-sided lower tail .05/6 for three
methods and two cohorts. A candidate meets the practical target if its mean
gain is at least .01 with positive simultaneous lower bounds in both cohorts.
All estimates are conditional on fitted models and the fixed label subsets.
The original scale-study failures remain unchanged.

Secondary metrics include macro-F1 over the complete cohort's confirmed species
computed from pooled out-of-fold predictions for each seed, then averaged.
Report pooled recall separately for no adaptation occurrences, 1–2 plots,
at least three plots in one group only, supported species below ten plots,
and supported species in at least ten plots. Record the average number of
confirmed hits gained and lost relative to baseline. A ranking that improves
rare recall while losing overall F1 is a trade-off. Scores describe agreement
with recorded species, subject to field identification uncertainty.

## Execution

Run one private, offline Kaggle GPU job with a 35-minute execution limit,
reusing the existing private numeric field dataset and source checkpoint.
No competition attachment or submission. Retain numbered rankings privately
and validate the exported aggregates against the original field arrays.
Check whether the new baseline reproduces the archived rankings and report
any drift. A fallback to the archived CSV would invalidate this comparison.
