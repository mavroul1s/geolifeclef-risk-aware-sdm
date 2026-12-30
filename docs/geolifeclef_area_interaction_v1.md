# Experiment 5A · Does the benefit of broader sampling depend on the predictor?

**Local follow-up, 30 December 2026.** This question was chosen after
the [NEON](geolifeclef_neon_area_v1_results.md) and
[NWCA](geolifeclef_nwca_v1_results.md) results were known. Treat all
estimates here as exploratory. Preserve the original primary decisions.
No tuning, new fit, inventory selection or additional field work.

## Matched comparison

Each draw covers two hectares. Wide uses 100 sites at 200 m² each.
Dense uses 50 at 400 m² each. Compare the 100 km distance-weighted
rule to supervised Sentinel-2 at 100 updates per fit. Within each
allocation the two predictors share training inventories, eligible
species, test locations and list lengths. Only distance receives the
query coordinates. The comparison concerns these two prediction
pipelines, including their different inputs.

For each held-out site in each draw compute

```text
interaction = (distance Wide − distance Dense)
            − (supervised Wide − supervised Dense)
```

All four scores are sample-F1 for the same site. Positive values mean
distance benefited more from additional locations. Negative values
favor the neural model's gain. A predictor can have higher F1 in both
layouts and still gain less from changing layouts.

Use NEON's 20 paired draws over 500 plots in 24 groups and NWCA's 50
over 204 sites in 104 groups. Reuse the saved supervised rankings and
the NWCA prediction archive. Reproduce NEON's local distance rule
from its original geographic and training data. Exclude the shorter
Dense fit and the expanded distance vocabulary. Require agreement
with every published draw mean and hit count and both original
within-method gain intervals per cohort.

## Uncertainty

Average over sites and draws with equal site weight. In 50,000 replicates
per cohort, resample intact geographic groups and allocation draws
independently with replacement. Keep each site's four scores together
throughout. Retain the original seeds and site weighting under unequal
group sizes. For the difference between study estimates, subtract
independent NEON replicates from NWCA replicates. The cohorts do not
share sampling units, even where allocation seed numbers coincide.

Use percentile endpoints. Report ordinary 95% intervals and Bonferroni
intervals for a family of three comparisons (NEON, NWCA, NWCA minus
NEON). The latter use tails of 0.05 / 6 each, targeting 95% simultaneous
coverage under the bootstrap approximation. Use these adjusted intervals
to discuss direction. Absolute distance-minus-supervised differences
within each allocation are descriptive. Check equal group weighting and
single omissions of groups and draws without refitting.

Inference conditions on the fitted models, one optimizer seed, available
training pools and image selection. NEON uses five geographic folds with
overlapping training data and 400 m² targets. NWCA reserves a separate
test set with 500 m² targets. The cross-study difference cannot by itself
identify an ecological cause. Adjustment across three contrasts cannot
remove the effect of choosing this question after inspecting outcomes.
