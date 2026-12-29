# Experiment 2A · Geographic sampling at equal inventory counts

**29 December 2026. Development protocol fixed before comparing the new samples.**
Follow [Experiment 1](geolifeclef_fewshot_v1_results.md) using the existing
288 AusPlots and 500 NEON inventories. The five outer folds and geographic
groups remain intact. This is a local coverage study without model training.
The [settings](../configs/geolifeclef_sampling_v1.json) specify all seeds.

## Selection

Use floor(N/2) of the N plots outside each test fold. The 20 base seeds are
821971 + 1000i, i from 0 to 19. Add the zero-based fold number. Reuse the
same within-group permutation across rules. Use a second random stream
for a uniform permutation of training groups shared by the two new rules.
No species, images, test locations or performance statistics enter selection.
The design measures representation of pre-existing groups. It imposes no
distance ranking or adjacency constraint. Equal plot counts can have
different travel costs, survey effort and realized counts of species records.

- **Stratified** uses the original half of each group's plots, randomly
  rounding up enough odd groups to meet the overall budget. Seed zero in
  the sequence reproduces the earlier study.
- **Spread** takes a plot from each nonempty group per round, skipping
  exhausted groups. Use the group permutation to fill the final partial
  round. This covers as many groups as possible and balances counts subject
  to capacity.
- **Concentrated** takes entire groups in the same random order, truncating
  the final group. This avoids systematically selecting only large groups.
- **Full** uses all N training plots and is a higher-budget reference.

Report numbers of groups, effective groups (inverse concentration of plot
shares), overlapping plots and group counts, total confirmed training
records, pairwise overlap and selection digests. Never choose a favorable
seed. No location, species or plot identifiers are exported.

## Outcomes

A confirmed test plot–taxon occurrence is exposed if that species occurs in
at least one selected training plot in that fold. Divide exposed occurrences
by all confirmed test occurrences pooled across folds. The primary comparison
is Spread minus Concentrated on this fraction in each dataset. Also report
comparisons to Stratified, the unseen fraction, and exposure among species
seen on 1–2, 3–9 or at least 10 plots in the whole cohort. These retrospective
counts are used only for scoring. Quantify how much of the exposure attainable
with the full training folds is retained. For the 1–2 band, independently
compute expected exposure under the selection rules by inclusion probabilities
of the only possible conspecific training plot. Compare this with the 20 draws.

Measure eligibility under the historical minimum of three selected plots in
at least two groups. For this vocabulary and for every observed training
species, compute the upper limit to sample-F1 assuming perfect ranking.
For plot i it is 2 min(K, eligible confirmed richness) / (K + confirmed richness).
Use the historical Experiment 1 K per fold for every comparison, including
Full, to remove list-length variation. These limits use test labels for
evaluation and are not achieved scores. Retain the verified supervised
Experiment 1 result as a reference only.

## Variation and checks

Use paired mean differences over the same 20 subset seeds. Report their
range, sign counts and Monte Carlo standard error conditional on this
cohort. Resample whole test groups with replacement, and independently
resample paired seed indices with replacement, using common weights across
rules and folds within a dataset. Compute both group-only and crossed
group/seed percentile intervals with 50,000 draws. Recompute denominators
on every resample. Equal plot weighting applies to F1 and equal occurrence
weighting to exposure. Present nominal 95% intervals and a two-sided
Bonferroni sensitivity for the two primary contrasts (0.0125 per tail).
Other comparisons are exploratory. Dependence through shared training
pools remains. The 20 subsets do not increase the number of independent
field groups. No claim of independent confirmation or improvement in
prediction accuracy is supported by this design.
