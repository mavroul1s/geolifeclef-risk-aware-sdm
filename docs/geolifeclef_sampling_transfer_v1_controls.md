# Experiment 2B · Local geographic and frequency controls

**29 December 2026.** The geographic baseline benefited from balanced
allocation in AusPlots. The corresponding change in NEON is smaller and the
interval includes zero. These are exploratory **measured scores** for the
local controls on the [2B design](geolifeclef_sampling_transfer_v1.md).
See the [completed T4 comparison](geolifeclef_sampling_transfer_v1_results.md)
for the primary tuned Sentinel-2 model.

## Design and verification

All 400 allocations match the [Experiment 2A design](geolifeclef_sampling_v1.md).
At each fold the geographic baseline sums exp(−distance / 100 km) for the
selected positive training plots of each species. Frequency gives all
training plots equal weight. Both rank only species in the stated vocabulary.
Ties use ascending species index. The test location is an input to the
geographic baseline. Test inventories enter scoring only. K is the same
historical list length within each fold for all comparisons.

The [local scorer](../scripts/score_geolifeclef_sampling_transfer.py) checked
the input manifests and matched all 788 images by exact pixel bytes to
the original survey coordinates, order, groups and folds. The shortest
distances between folds were 21.07 km in AusPlots and 22.69 km in NEON.
A [separate replay](../scripts/audit_geolifeclef_sampling_controls.py)
selected the samples by group traversal and computed great-circle distances
via spherical chord lengths and sparse matrix products. All 320 dataset,
method, allocation and seed combinations reproduced both F1 scores within
1e−12 and matched the integer hits and prediction counts.
Coordinates, inventories and individual rankings remain private.

## Realized sample-F1

The original vocabulary requires three fitting plots across at least two
groups. The observed vocabulary permits any species recorded in at least
one selected training plot. Each score is a mean over the 20 planned
selections. Δ is Spread minus Stratified. The exploratory pointwise 95%
intervals resample test groups and paired selection seeds 50,000 times.

| Dataset | Method | Vocabulary | Stratified | Spread | Δ [95% interval] | Draws above zero |
|---|---|---|---:|---:|---:|---:|
| AusPlots | Frequency | Original | 0.07986 | 0.08794 | +0.00808 [+0.00279, +0.01418] | 20/20 |
| AusPlots | Distance | Original | 0.19061 | 0.20496 | +0.01435 [+0.00720, +0.02135] | 20/20 |
| AusPlots | Frequency | Observed | 0.07986 | 0.08794 | +0.00808 [+0.00279, +0.01418] | 20/20 |
| AusPlots | Distance | Observed | 0.19786 | 0.21260 | +0.01473 [+0.00718, +0.02225] | 20/20 |
| NEON | Frequency | Original | 0.07197 | 0.06089 | −0.01108 [−0.03982, +0.01645] | 1/20 |
| NEON | Distance | Original | 0.17983 | 0.18460 | +0.00477 [−0.00081, +0.01046] | 19/20 |
| NEON | Frequency | Observed | 0.07173 | 0.06089 | −0.01084 [−0.03950, +0.01667] | 1/20 |
| NEON | Distance | Observed | 0.19672 | 0.20316 | +0.00644 [−0.00299, +0.01773] | 18/20 |

With Spread and the original vocabulary, the geographic rule beat frequency
by 0.11702 in AusPlots and 0.12370 in NEON. These are substantial references
for the neural models. Screening only against a simple global frequency list
would miss the value of location. Among the original-vocabulary geographic
predictions, Spread increased average F1 in 53 of 81 AusPlots groups and 16
of 24 NEON groups. The group structure explains why counting positive
seeds alone can overstate certainty.

## Low survey frequency

For species recorded in at most two cohort plots, the observed-vocabulary
geographic model had the following results. Counts are means across seeds.
Exposure requires at least one selected training example. Conditional recall
uses only the exposed test occurrences.

| Data | Rule | Exposed / recorded | Hits | Overall recall | Conditional recall |
|---|---|---:|---:|---:|---:|
| AusPlots | Stratified | 230.25 / 2,334 | 15.35 | 0.66% | 6.67% |
| AusPlots | Spread | 290.20 / 2,334 | 18.35 | 0.79% | 6.32% |
| NEON | Stratified | 44.70 / 1,040 | 0 | 0% | 0% |
| NEON | Spread | 61.90 / 1,040 | 0 | 0% | 0% |

In AusPlots, the increase in exposure was accompanied by three additional
hits per draw on average while conditional recall was slightly lower. In
NEON, the additional opportunities produced zero matches in this band.
Across all taxa with one or two training examples, a different stratum,
the geographic rule with Spread recovered 15.40% in AusPlots and 0.44% in
NEON. These survey counts cannot establish ecological rarity.

## Where the F1 difference comes from

The [post-hoc partition](../results/geolifeclef_sampling_transfer/controls_partition.csv)
assigns each correct prediction to a species eligible under both policies
or only the policy that made that prediction in the same fold and draw.
Each hit contributes 2/(K + recorded richness) at its plot. Because both
prediction lists have length K, the two differences sum exactly to the
mean sample-F1 contrast before rounding.

| Distance baseline | Vocabulary | Eligible under one policy only | Eligible under both | Total Δ |
|---|---|---:|---:|---:|
| AusPlots | Original | +0.01156 | +0.00279 | +0.01435 |
| AusPlots | Observed | +0.00613 | +0.00861 | +0.01473 |
| NEON | Original | +0.00220 | +0.00257 | +0.00477 |
| NEON | Observed | 0.00000 | +0.00644 | +0.00644 |

With the original vocabulary, the larger term in AusPlots comes from
different eligibility. For the observed vocabulary in NEON, every hit
was for a taxon seen in both allocations. In that case the higher mean
coverage in 2A did not supply additional exclusive hits. Changing the
selected plots also changes the scores of shared species and their
competitors. The partition describes the predictions without identifying
a causal mechanism.

## Reproduction

[Receipt](../results/geolifeclef_sampling_transfer/controls_v1.json) ·
[Scores and recovery](../results/geolifeclef_sampling_transfer/controls_scores.csv) ·
[Comparisons](../results/geolifeclef_sampling_transfer/controls_comparisons.csv) ·
[Draw totals](../results/geolifeclef_sampling_transfer/controls_draws.csv)

From the repository root with the private inventories and chip archive
available, run the commands below. The first command checks the archived
control results. It requires `--write` for initial creation.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:scripts:.
.venv/bin/python scripts/validate_geolifeclef_sampling_transfer.py --controls-only
.venv/bin/python scripts/audit_geolifeclef_sampling_controls.py
```

For first-time retrieval of the completed private version, the following
commands fetch the two expected exports and validate rankings, training records,
selection digests, controls and ledger totals. They do not submit a job.
Use the private account's authenticated Kaggle CLI environment for retrieval.

```bash
.venv/bin/python scripts/build_geolifeclef_sampling_transfer.py collect
.venv/bin/python scripts/validate_geolifeclef_sampling_transfer.py --write
```
