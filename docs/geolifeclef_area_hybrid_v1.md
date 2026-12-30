# Experiment 5C · Can a satellite model improve a geographic predictor?

**Exploratory follow-up, 30 December 2026.** The geographic rule had
the highest absolute sample-F1 in both layouts in the previous studies.
Test one fixed hybrid against that rule on the same inspected sites.
[Experiment 5B](geolifeclef_area_seeds_v1_results.md) supplies all five
training seeds. This study does not change the original decisions or
provide independent geographic confirmation.

## One fixed prediction rule

The archived Sentinel-2 and 100 km distance predictors supply ordered
top-k species lists, with the same eligible vocabulary per fit. Keep the
original k in every comparison. Assign k points to the first species,
k − 1 to the second, down to one point at rank k. An unlisted species
gets zero. Sum the two point scores, take the k highest scoring species
in the union and break ties by better geographic rank, then better
neural rank. Use k + 1 as the missing rank. A species present on both
lists can be selected only once. Apply this equal-weight truncated
Borda rule to each seed separately. No fitting, score calibration,
weight search or ensembling across seeds.

Preserve NEON's 20 paired allocation draws over 500 plots in 24 groups
and five geographic folds, and EPA NWCA's 50 paired draws over 204
held-out sites in 104 groups. Wide surveys 100 locations at 200 m²
each. Dense surveys 50 at 400 m². Both use the same two hectares,
100 supervised updates and 2,000 training presentations per fit.
Only the geographic component receives query coordinates.

## Site matching control

For each NEON test fold and the NWCA holdout separately, draw one
fixed random permutation of site indices. Use cyclic shifts 1 through
8 of that order to assign eight distinct other sites' neural lists
to each geographic query. Reuse these pairings across training seeds,
layouts and allocation draws. Every shifted list comes from the same
fitted model, with the same vocabulary and k. Each shift preserves
the marginal distribution of neural predictions. Average the eight
control F1 scores within the query before inference. These are paired
diagnostics of site matching, not additional geographic observations
or a randomization test. They do not isolate an ecological mechanism.

## Frozen comparison and uncertainty

The primary outcome is hybrid minus distance in site-weighted mean
sample-F1 for each study and layout. Average paired differences across
the five seeds and allocation draws. Report all four estimates. For
each setting, evidence of improvement requires a positive adjusted
lower endpoint. Require this in all four to describe a consistent
advantage across settings. Keep the earlier +0.01 survey allocation
criterion specific to the earlier supervised studies.

Use the same 50,000 crossed group and draw replicates as 5B, with
identical weights across methods, seeds and layouts. Primary intervals
condition on the five tested seeds. Also resample the five seeds with
replacement using the 5B stream as a sensitivity check. Report ordinary
95% intervals and Bonferroni percentile intervals targeting 95% joint
coverage across the four primary estimates. Adjust a separate family
of ten secondary estimates together. These comprise four hybrid minus
supervised comparisons, four matched minus shifted comparisons, and
two Wide minus Dense hybrid gains. Report per-seed directions and the
mean number of true species added and removed relative to distance.
No tuning or substitution of the primary outcome after scoring.

## Execution and audit

Use one private offline Kaggle T4 run capped at ten minutes. Reuse
the verified inputs from 5B, including the original seed. Generate the
geographic rankings locally and verify their provenance. The only
new private input consists of shuffled, row-relative overlap positions,
grouped by list length. For each neural rank store its matching
geographic position or a missing marker. No site or species codes,
global rankings, coordinates, images, labels, weights or donor maps
are uploaded. The GPU computes the 202,000 matched and 1,616,000 shifted
hybrid decisions. It returns two position masks per decision.

Check the CUDA code path on CPU with artificial lists before submission.
Require exact agreement with a separate CPU sort for every returned
mask before local outcome scoring. Verify both component estimates
against all 350 [5B draw summaries](../results/geolifeclef_area_seeds/draws_v1.csv).
Keep the private arrays and predictions outside Git. Release the
[configuration](../configs/geolifeclef_area_hybrid_v1.json), code and
aggregate results regardless of direction.
