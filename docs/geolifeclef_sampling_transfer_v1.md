# Experiment 2B · Does balanced geographic sampling improve predictions?

**Development design, 29 December 2026.** The [2A analysis](geolifeclef_sampling_v1_results.md)
found greater exposure across all 20 matched half samples. Test realized
prediction quality on those exact samples. No new geography is opened.
[Configuration](../configs/geolifeclef_sampling_transfer_v1.json)

## Fixed design

Use all 20 base seeds, two policies (Spread and Stratified), the original
five spatial folds, 288 AusPlots and 500 NEON plots. Keep the 2A K per fold
as a predetermined prediction budget across policies. Its historical value
was chosen from the first Stratified subset. All training and support
calculations use the selected training plots only. Match all 400 selection
hashes to the 2A design before fitting.

For each allocation train a fresh head on each of the three verified
20,000-survey source encoders, separately frozen and fine-tuned. Use
one common optimization seed (20261129, the first historical seed) per fit
to isolate allocation variability and bound cost. This omits optimization
seed uncertainty. Reset initialization and order for each fit. Vocabularies
can vary between selected training sets. Within a set the six fits share
the initial head, training order, class weights and original three-plot,
two-group support rule. Keep the original 20 epochs, batch size 24, AdamW
and gradient clipping. Expect 2,400 fits and 336,000 updates. Reconcile
the first Stratified supervised fine-tuned ordered rankings against the
matching Experiment 1 seed and report drift.

Compute frequency and geographic baselines locally. For the latter, rank
species by the sum of exp(−distance in km / 100) across positive training
plots using great-circle distance. This uses the query location and only
training inventories. Break equal scores by species index. Keep coordinates
and image linkage local. Evaluate both controls with the same core vocabulary
as the models and again over every observed species. For the low-support
comparison use the original centroid decoder on the fine-tuned supervised
features, over all species seen in the selected training subset. It adds
no new fit. Full-cohort frequency bands are retrospective scoring labels.

## Analysis

The primary contrast is Spread minus Stratified in supervised fine-tuned
sample-F1. Use every confirmed occurrence in the test inventory, including
unsupported species. Average paired differences across all 20 draws within
each plot. Cross independent resamples of intact test groups with paired
seed resamples as in 2A, 50,000 draws per cohort. Report a simultaneous
one-sided 95% lower bound with tail 0.05/2, plus pointwise two-sided
intervals. A practically positive development result requires a gain
of at least 0.01 and positive simultaneous lower bound in both cohorts.
Keep negative results. Dependence through overlapping training sets remains.

Report all controls and encoder comparisons, macro-F1 over the full cohort
vocabulary, seed variation, group wins and losses and recall on taxa
recorded in 1–2, 3–9 or at least 10 cohort plots. Separate availability from
recall conditional on availability. Also show recall for species supported
by one or two selected training plots. All secondary analyses are exploratory.
No result on these inspected plots qualifies as independent confirmation.

## Execution

One private offline Kaggle GPU job, 150-minute execution limit, with only
the two original private numeric inputs. No competition attachment,
competition submission, credential, coordinates or raw inventory files in
the notebook. Retain numbered rankings privately. Archive only aggregate
results after checking the version, digest, training records and rescoring.
The geographic control runs solely on the local machine.
