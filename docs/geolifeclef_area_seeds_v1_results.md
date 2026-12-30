# Experiment 5B · Training seeds and the benefit of surveying more sites

**Every training seed gave the same study decision.** On NEON, all five
seeds met the supervised target. On EPA wetlands (NWCA), all five point
estimates were positive and even the largest gain was below +0.01
sample-F1. The original seed gave the largest NEON gain and the smallest
NWCA gain. Relying on that seed alone exaggerated the contrast between
the two point estimates.

This exploratory analysis uses the same sites as [Experiment 3](geolifeclef_neon_area_v1_results.md)
and [Experiment 4](geolifeclef_nwca_v1_results.md). The independent
wetland replication still missed its target. The
[5B protocol](geolifeclef_area_seeds_v1.md) and
[notebook](../notebooks/geolifeclef_area_seeds_v1.ipynb) were
[committed before submission](https://github.com/mavroul1s/geolifeclef-risk-aware-sdm/commit/21a633a543049e11e57f51ac953c53f04594ccc1).

![Supervised gains and differences in gains by training seed and study](../results/geolifeclef_area_seeds/seeds_v1.png)

## Supervised model

Each layout uses two hectares. Dense allocates 400 m² to each of 50
locations and Wide allocates 200 m² to each of 100 locations. We paired
layouts within each site, training seed and allocation draw. We averaged
the resulting sample-F1 differences across sites, draws and seeds. Each
model made its own predictions. We did not combine predictions into an
ensemble.

| Study | Dense F1 | Wide F1 | Mean gain | Mean of four new seeds | SD across five seeds |
|---|---:|---:|---:|---:|---:|
| NEON | 0.122134 | 0.137916 | +0.015782 | +0.014952 | 0.002978 |
| EPA NWCA | 0.103599 | 0.107540 | +0.003941 | +0.004284 | 0.001433 |

### Individual training seeds

The original criterion required a mean gain of at least +0.01 and
a positive lower endpoint of the two-sided 95% interval. The table
shows ordinary 95% intervals. Both arms used 100 updates per fit.

| Seed | NEON gain [95% interval] | NWCA gain [95% interval] |
|---|---:|---:|
| 20261129 (original) | +0.019102 [+0.009997, +0.028671] | +0.002567 [−0.001496, +0.006541] |
| 20261130 | +0.013095 [+0.004663, +0.022999] | +0.002983 [−0.001159, +0.007434] |
| 20261201 | +0.015556 [+0.007762, +0.023732] | +0.005804 [+0.001640, +0.010057] |
| 20261202 | +0.018503 [+0.008467, +0.029227] | +0.005132 [+0.001044, +0.009321] |
| 20261203 | +0.012654 [+0.003960, +0.022131] | +0.003219 [−0.001381, +0.007908] |

The NEON gains ranged from +0.01265 to +0.01910. NWCA gains ranged
from +0.00257 to +0.00580. Two NWCA seeds had lower endpoints above
zero, yet neither reached the practical margin. The five seeds use the
same observations and therefore do not constitute five independent
geographic replications.

### Uncertainty across sites, draws and seeds

| Study | Ordinary 95% | Adjusted, seeds fixed | Adjusted, seeds resampled |
|---|---:|---:|---:|
| NEON | [+0.008204, +0.023835] | [+0.007182, +0.025125] | [+0.006571, +0.025899] |
| EPA NWCA | [+0.000601, +0.007449] | [+0.000144, +0.008006] | [−0.000312, +0.008359] |

NEON's estimated improvement stayed positive under both uncertainty
analyses. For NWCA the adjusted lower endpoint moved just below zero
when seeds were resampled. Both adjusted upper endpoints were below
+0.01. This supports a small estimated gain on wetlands with uncertainty
about its sign once training variability is included.

## Reassessing the geographic comparison

We kept the 100 km distance rule fixed. Its gain was +0.011601 on NEON
and +0.016129 on NWCA. Subtracting the supervised gain measures which
method benefited more from additional locations. Positive values favor
the distance rule. The last row compares the two differences.

| Contrast | Five-seed mean | Adjusted, seeds fixed | Adjusted, seeds resampled |
|---|---:|---:|---:|
| NEON | −0.004181 | [−0.023938, +0.012923] | [−0.024224, +0.013528] |
| EPA NWCA | +0.012188 | [+0.004848, +0.019921] | [+0.004612, +0.020165] |
| NWCA minus NEON | +0.016368 | [−0.002331, +0.037366] | [−0.002970, +0.037737] |

All five NEON estimates favored the supervised gain, although the
intervals include zero. All five wetland estimates favored the distance
rule, and its advantage remained positive after adjustment and seed
resampling. Only the distance rule received the query coordinates.

**The cross-study conclusion needs qualification.** In
[5A](geolifeclef_area_interaction_v1_results.md), the original seed gave
+0.021062 with an adjusted interval of [+0.001624, +0.041084].
All five cross-study estimates remained positive, but the adjusted
intervals for their average include zero. The paper can report the
wetland advantage and the uncertainty around a difference between the
studies. The studies also differ in test area and geographic design.

## Design and verification

- The source encoder weights, locations, subplots, class eligibility
  and list lengths were fixed. Seeds changed the classifier initialization,
  training order and stochastic network operations. We retained the
  original 20 draws over 500 NEON plots in 24 groups and 50 draws over
  204 NWCA sites in 104 groups. The NEON folds share training locations.
- In 50,000 replicates per study, we resampled geographic groups and
  allocation draws independently with replacement. All methods and
  layouts used the same resampled units within a study. The main
  calculation averages the five seeds first. The sensitivity analysis
  also resamples five seed indices shared across layouts and studies.
  Study resampling streams remain independent. Five seeds give a limited
  view of optimization variability.
- Bonferroni percentile intervals target 95% simultaneous coverage
  separately for the two supervised gains and the three geographic
  contrasts. The [full table](../results/geolifeclef_area_seeds/effects_v1.csv)
  also gives unadjusted intervals for both analyses.
- One private offline Kaggle Tesla T4 run completed in 2,338.75 seconds.
  The [training audit](../results/geolifeclef_area_seeds/validation_v1.json)
  verified 1,200 new fits and four checks, 120,400 updates and 2,408,000
  training presentations. All 604 replayed lists and their fit records
  matched the original archives. The checks were excluded from the
  estimates. The five seeds contributed 202,000 supervised list evaluations.
  NWCA test inventories remained local.

## Reproduction

The [public verification script](../scripts/report_geolifeclef_area_seeds.py)
checks the [analysis record](../results/geolifeclef_area_seeds/analysis_v1.json),
[350 paired draw summaries](../results/geolifeclef_area_seeds/draws_v1.csv),
[25 seed estimates](../results/geolifeclef_area_seeds/by_seed_v1.csv)
and five pooled contrasts against the original study and redraws the
figure. Run it from the repository root.

```bash
.venv/bin/python scripts/report_geolifeclef_area_seeds.py
```

Recomputing the intervals requires private site records and the
original rankings. The [local scorer](../scripts/score_geolifeclef_area_seeds.py)
runs the [training checks](../scripts/validate_geolifeclef_area_seeds.py)
before using those inputs and compares the output with the archived
tables.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:scripts:. \
  .venv/bin/python scripts/score_geolifeclef_area_seeds.py
```
