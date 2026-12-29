# Experiment 2B · Local frozen-encoder replication

**29 December 2026. Secondary development analysis.** Balancing the
inventory allocation raised mean sample-F1 for all three frozen encoders
in AusPlots and lowered it for all three in NEON. The tuned supervised
model defines the [primary comparison](geolifeclef_sampling_transfer_v1.md).
The [completed T4 report](geolifeclef_sampling_transfer_v1_results.md)
compares the two computation environments.

## Field results

![Field results for matched local controls and frozen encoders](../results/geolifeclef_sampling_transfer/local_v1.png)

| Dataset | Pretraining | Stratified F1 | Spread F1 | Δ [pointwise 95% interval] | Positive seeds |
|---|---|---:|---:|---:|---:|
| AusPlots | Supervised | 0.09256 | 0.09513 | +0.00257 [−0.00406, +0.00902] | 17/20 |
| AusPlots | Image teacher | 0.09128 | 0.09844 | +0.00717 [+0.00040, +0.01425] | 20/20 |
| AusPlots | Climate and soil teacher | 0.09062 | 0.09684 | +0.00622 [+0.00021, +0.01221] | 19/20 |
| NEON | Supervised | 0.12991 | 0.12858 | −0.00132 [−0.00837, +0.00590] | 7/20 |
| NEON | Image teacher | 0.13580 | 0.13105 | −0.00475 [−0.01146, +0.00200] | 2/20 |
| NEON | Climate and soil teacher | 0.13168 | 0.12930 | −0.00238 [−0.00855, +0.00368] | 3/20 |

Scores and differences are rounded separately. The intervals use 50,000
paired resamples of geographic groups and subset indices. These estimates
are exploratory and conditional on the pretraining runs, one optimization
seed and previously inspected geography. They carry no adjustment for
the secondary contrasts. The CPU and GPU replays share data and seeds.
They cannot count as two independent studies.

- Under Spread, the image-teacher model scored highest among the frozen
  encoders in both datasets. Its differences against the frozen supervised
  model were +0.00331 [−0.00326, +0.00990] and +0.00247 [−0.01084, +0.01687].
  Neither comparison resolves the advantage.
- The [distance control](geolifeclef_sampling_transfer_v1_controls.md) using
  the same eligibility rule scored 0.20496 and 0.18460 with Spread. It
  receives query coordinates while the image models receive Sentinel-2.
  All three frozen encoders scored below that control and above the global
  frequency control under both policies and in both datasets.
- For the frozen image-teacher encoder, species eligible in both allocations
  contributed +0.00611 and −0.00456 to the change in F1. The corresponding
  contributions for species eligible under only one allocation were +0.00106
  and −0.00019. Training availability alone does not determine the outcome.
- The three-plot minimum prevents any of these heads from retrieving a
  correct species recorded on one or two plots in the full cohort. The
  separate prototype rule permits one training example.

## What was computed

While the private T4 job was queued, the [CPU replay](../scripts/check_geolifeclef_sampling_frozen.py)
ran the full frozen portion of 2B on one CPU thread. The three source
encoders remained in evaluation mode and were cached independently of
target labels. Every subset used a fresh linear head with the prescribed
initialization, selected fitting labels, order, loss, optimizer and update
count. The only computation shared across subsets was per-image feature
extraction. The main run contained 1,200 fits and 168,000 updates. It took
about 153 seconds including six extra direct reference fits.

For the first Stratified subset in fold zero of each dataset, the original
uncached routine reproduced the initial head hash, update count and all
471 ordered predictions across the three encoders. Validation of all 1,200
private rank matrices checked shape, uniqueness, permitted species, coverage
and exact reconstruction of the paired differences. Retain the CPU result
separately when comparing with the Kaggle software and hardware.

[Receipt](../results/geolifeclef_sampling_transfer/frozen_cpu_v1.json) ·
[Scores](../results/geolifeclef_sampling_transfer/frozen_cpu_scores.csv) ·
[Paired comparisons](../results/geolifeclef_sampling_transfer/frozen_cpu_comparisons.csv) ·
[Partitions](../results/geolifeclef_sampling_transfer/frozen_cpu_partition.csv) ·
[Draw totals](../results/geolifeclef_sampling_transfer/frozen_cpu_draws.csv)

With the private inputs and CPU archive present, run the following check.
Only the initial replay uses `--fit --write`. Existing ranks are preserved.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:scripts:. .venv/bin/python scripts/check_geolifeclef_sampling_frozen.py
```
