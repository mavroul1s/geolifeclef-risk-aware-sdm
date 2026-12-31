# Experiment 5D · Does the gain survive a common species vocabulary?

**Exploratory sensitivity analysis, 31 December 2026.** The original
[NEON](geolifeclef_neon_area_v1_results.md) development result and failed
[NWCA](geolifeclef_nwca_v1_results.md) replication remain unchanged. Both
sets of sites have already been examined. The
[hit partition](../results/geolifeclef_inventory_maps/README.md#was-the-same-set-of-species-eligible)
described existing rankings. This study retrains both models.

## Paired comparison

Reuse the [5B design](geolifeclef_area_seeds_v1.md), geographic roles,
source encoder, image processing, site pairs, parent subplots, class
weight formula and original prediction lengths K. Dense uses four
100 m² plots at each of 50 locations. Wide uses two at each of 100.
Each layout covers two hectares with identical area within every group.

For each training fold and draw, compute eligibility separately in the
two layouts, before repeating any row. Require at least three distinct
training sites in two or more training groups. Intersect the two sets and
use increasing species-column order in both models. This uses the two
training samples jointly. It is an experimental control, not a way to
choose a vocabulary in the field. Do not select species using test outcomes.
All 100 NEON and 50 wetland pairs support the original K. Stop if that changes.
Retain sites with no positive labels after restriction, including them as
all-zero target vectors. Use the original per-layout class weights.

Start each paired fit with the same supervised source weights and the same
fresh seeded classifier. Verify both classifier hashes and vocabulary
digests. Reuse 5B ordering, dropout, batch size 24, AdamW and 20 epochs.
Repeat Dense rows twice per epoch after eligibility. Each fit makes 100
updates across 2,000 presentations. Use the five training seeds from 5B,
all 20 draws across five NEON folds and all 50 NWCA holdout draws.
This gives 1,500 new fits, 150,000 updates and 3,000,000 presentations.

Use a single private offline Kaggle T4 notebook capped at 90 minutes.
Reuse the three private inputs and source checkpoint. The wetland test
inventories stay local. Verify the input and split digests and run CPU
checks on training examples before launch. Verify the uploaded code,
all subsets, initializations, updates and 202,000 output lists before
scoring. Keep individual lists, images, numeric field arrays and weights
private. Use the [configuration](../configs/geolifeclef_area_common_v1.json)
and retain all results, regardless of direction.

## Analysis specified before training

Score site F1 as 2 × hits / (K + recorded richness). Keep the complete
inventory in the denominator, even when the species was ineligible.
Compute paired Wide minus Dense differences and average equally over
test sites, draws and training seeds. Give per-seed estimates and numbers
of hits. Recompute the original distance rule using the full scores
restricted to the same intersection before ranking, with its original
bandwidth and tie handling. This is a secondary comparator with coordinates.

Use the 5B crossed bootstrap with 50,000 replicates per study. Resample
whole test groups and paired draws with the original independent study
streams. Resample the five seeds with replacement using the same indices
across studies, layouts and vocabulary conditions. Use these intervals
as primary and also report intervals conditional on the five seeds.
For the neural gains report ordinary 95% percentile intervals and adjust
over the two studies by Bonferroni. Describe whether the mean reaches
+0.01 with a positive adjusted lower endpoint. This is a descriptive
benchmark on reused observations.

In a second family of two contrasts, subtract the original five-seed
gain from the common-vocabulary gain within the same site, draw and seed.
Use the same bootstrap weights for both conditions. A negative change
indicates attenuation. Report the adjusted interval before interpreting
any reduction. Show the distance gains and their paired changes separately
with pointwise intervals. Do not infer a difference by comparing whether
two separate intervals include zero.

An advantage under a shared vocabulary could reflect different landscapes,
label completeness or class frequencies. Restriction changes competition
for list slots, output dimension and optimization. No single contrast
identifies the mechanism or an effect on species detection in the field.
