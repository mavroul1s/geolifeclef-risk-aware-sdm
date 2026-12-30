# Experiment 5A · Which predictor gained more from wider sampling?

**At the EPA wetland sites, the distance rule gained 0.01356 more
sample-F1 than the supervised Sentinel-2 model.** At NEON the supervised
model had the larger estimated gain, but the interval for the difference
includes zero. We chose this comparison after inspecting both studies.
It leaves the [missed wetland replication target](geolifeclef_nwca_v1_results.md)
unchanged.

![Gains at fixed area and paired differences with bootstrap intervals](../results/geolifeclef_area_interaction/interaction_v1.png)

## Two hectares in each layout

Dense samples 50 locations at 400 m² each. Wide samples 100 locations at
200 m² each. We averaged sample-F1 over the same held-out sites and
allocation draws for both predictors. The supervised model used 100
optimizer steps per fit. Within each layout, both predictors had the
same training inventories, eligible species and prediction lengths.

| Study | Predictor | Dense | Wide | Gain from Wide |
|---|---|---:|---:|---:|
| NEON | Supervised | 0.121606 | 0.140707 | +0.019102 |
| NEON | Distance | 0.165722 | 0.177323 | +0.011601 |
| EPA NWCA | Supervised | 0.103712 | 0.106279 | +0.002567 |
| EPA NWCA | Distance | 0.170031 | 0.186160 | +0.016129 |

The distance rule scored higher on average in both layouts in both studies.
Its lead over the image model narrowed from 0.04412 to 0.03662 on NEON
and widened from 0.06632 to 0.07988 on NWCA. Only the distance rule used
the query coordinates. This comparison therefore combines differences in
inputs and prediction methods.

## Paired difference in gains

For each site and draw, we subtracted the supervised Wide-minus-Dense
gain from the distance Wide-minus-Dense gain. Positive differences
favor the distance rule. We calculated all differences before rounding.

| Comparison | Difference | 95% interval | Adjusted interval |
|---|---:|---:|---:|
| NEON | −0.007500 | [−0.022219, +0.007017] | [−0.025768, +0.010229] |
| EPA NWCA | +0.013562 | [+0.006943, +0.020592] | [+0.005525, +0.022142] |
| NWCA minus NEON | +0.021062 | [+0.004945, +0.037411] | [+0.001624, +0.041084] |

The [analysis protocol](geolifeclef_area_interaction_v1.md) and
[configuration](../configs/geolifeclef_area_interaction_v1.json) specify
50,000 bootstrap replicates per study. We resampled geographic groups
and allocation draws independently, keeping all four scores together
and weighting sites equally. The cross-study calculation used independent
bootstrap streams. Bonferroni intervals use 0.05 / 6 in each tail for
nominal 95% simultaneous coverage across the three comparisons. That
adjustment does not account for choosing the question after seeing results.

The between-study difference remains positive after adjustment. We cannot
attribute it to ecosystem alone. [NEON](geolifeclef_neon_area_v1_results.md)
used five geographic folds, overlapping training pools and 400 m² targets.
[NWCA](geolifeclef_nwca_v1_results.md) used a single independent holdout
and 500 m² targets. Both analyses condition on the available imagery,
training pools and one optimizer seed. Equal area leaves travel and labor
costs uncontrolled.

## Sensitivity to geography and allocation draws

| Study | Distance gained more by draw | Distance gained more by group | Equal group weight | Omit one group | Omit one draw |
|---|---:|---:|---:|---:|---:|
| NEON | 4/20 | 10/24 | −0.00418 | [−0.01091, −0.00249] | [−0.00805, −0.00643] |
| EPA NWCA | 48/50 | 66/104 | +0.01649 | [+0.01233, +0.01423] | [+0.01309, +0.01390] |

Two NWCA groups tied. The other 36 favored the supervised gain. No single
omission reversed either study's estimate. The ranges show how the point
estimate changes without refitting. They are separate from the bootstrap
intervals. Draws reuse sites, so sign counts are descriptive.

## Reproduction and checks

The [local analysis](../scripts/analyze_geolifeclef_area_interaction.py)
used existing neural predictions, the locked NWCA distance lists and a
reconstruction of NEON's 100 km distance rule. It verified 40,000 lists
on 500 NEON plots and 40,800 on 204 NWCA test sites. All 280 published
draw means and hit counts matched, as did the four original gain intervals.
A second calculation grouped sites first and recovered all 100,000
bootstrap differences by measuring the change in each predictor's lead.
No new model training was required.

The [public reporting script](../scripts/report_geolifeclef_area_interaction.py)
checks the [70 paired draws](../results/geolifeclef_area_interaction/paired_draws_v1.csv)
against both published studies, verifies the three point estimates and
redraws the figure using the [interval table](../results/geolifeclef_area_interaction/effects_v1.csv)
and [analysis record](../results/geolifeclef_area_interaction/analysis_v1.json).
Run from the repository root with the project environment.

```bash
.venv/bin/python scripts/report_geolifeclef_area_interaction.py
```

Recomputing site scores and uncertainty requires the private study
archives. With those available, the following command checks the existing
results without replacing them.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:scripts:. \
  .venv/bin/python scripts/analyze_geolifeclef_area_interaction.py
```
