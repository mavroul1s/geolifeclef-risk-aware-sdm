# Experiment 5C · Combining geographic and satellite species rankings

**The distance rule had the highest mean sample-F1 in all four settings.**
The fixed hybrid scored below distance for all five training seeds in
both studies and layouts. Both adjusted wetland intervals were negative.
Both adjusted NEON intervals included zero. None of the four comparisons
met the [prespecified improvement criterion](geolifeclef_area_hybrid_v1.md).

Matching a neural list to the right site still helped. The hybrid
outscored the same rule given another site's neural list in all four
settings. This provides evidence that the site match carries information.
It does not establish an accuracy gain over geography alone.

![Component scores and paired differences with adjusted bootstrap intervals](../results/geolifeclef_area_hybrid/hybrid_v1.png)

## Primary comparison

Dense surveys 50 locations at 400 m² each. Wide surveys 100 locations
at 200 m² each. Both cover two hectares. Within a site and allocation,
we combined the 100 km distance and supervised Sentinel-2 rankings,
giving each method equal weight. Each species received k points for
first place, down to one point for rank k, and zero when absent.
We selected the top k summed scores, breaking ties by geographic rank
and then neural rank. List length and eligible vocabulary were fixed.

| Study | Layout | Distance | Neural | Hybrid | Hybrid minus distance | Adjusted interval |
|---|---|---:|---:|---:|---:|---:|
| NEON | Dense | 0.16572 | 0.12213 | 0.15766 | −0.008057 | [−0.019311, +0.000864] |
| NEON | Wide | 0.17732 | 0.13792 | 0.17189 | −0.005434 | [−0.022007, +0.009668] |
| EPA NWCA | Dense | 0.17003 | 0.10360 | 0.15064 | −0.019395 | [−0.027098, −0.012187] |
| EPA NWCA | Wide | 0.18616 | 0.10754 | 0.16119 | −0.024975 | [−0.034931, −0.015448] |

Differences were calculated before rounding. The intervals condition on
the five training seeds. Resampling those seeds as an additional factor
gave the same conclusions. The [full interval table](../results/geolifeclef_area_hybrid/effects_v1.csv)
includes ordinary 95% and adjusted intervals for both analyses.

## Which predictions changed?

The hybrid replaced roughly 7 to 9 entries per geographic list. In every
setting, it dropped more correctly listed species than it added. The
largest loss was in the Wide wetland layout.

| Study | Layout | Entries replaced | Correct additions | Correct removals | Net correct species | Groups better / tied / worse |
|---|---|---:|---:|---:|---:|---:|
| NEON | Dense | 7.329 | 0.341 | 0.635 | −0.295 | 7 / 0 / 17 |
| NEON | Wide | 7.837 | 0.522 | 0.743 | −0.220 | 11 / 0 / 13 |
| EPA NWCA | Dense | 8.730 | 0.744 | 1.425 | −0.680 | 20 / 4 / 80 |
| EPA NWCA | Wide | 9.296 | 0.782 | 1.663 | −0.881 | 27 / 6 / 71 |

Counts are means per held-out list before rounding. Group directions
compare mean sample-F1 for the hybrid and distance rule. The change in
correct species counts measures a different quantity from sample-F1,
which accounts for the number of species observed at each site.

## Secondary comparisons

For each query we held its geographic list fixed. We replaced its
neural list with a prediction for each of eight other sites from the
same fitted model and averaged the resulting eight F1 scores. Each
shift used every neural list once inside the same test fold or
holdout. This preserves the distribution of predictions while
changing the site match.

| Study | Layout | Matched minus shifted hybrid [adjusted interval] | Hybrid minus neural [adjusted interval] |
|---|---|---:|---:|
| NEON | Dense | +0.019321 [+0.006806, +0.037599] | +0.035530 [+0.007339, +0.071176] |
| NEON | Wide | +0.026989 [+0.011322, +0.047944] | +0.033972 [−0.000479, +0.072984] |
| EPA NWCA | Dense | +0.014710 [+0.010093, +0.019928] | +0.047037 [+0.035736, +0.059760] |
| EPA NWCA | Wide | +0.018775 [+0.013336, +0.024684] | +0.053646 [+0.039611, +0.069058] |

The hybrid benefited from wider sampling in both studies. Wide minus
Dense was +0.014224 [+0.002614, +0.027107] for NEON and +0.010549
[+0.004479, +0.017252] for NWCA. Both estimates describe the hybrid.
The [original wetland criterion](geolifeclef_nwca_v1_results.md) was
defined for the supervised model and remains unmet.

## Interpretation for the paper

The tested hybrid used only the order of species in the archived lists.
It discarded any distinction between near ties and large differences
in model confidence. Adding satellite predictions this way did not
improve on the distance rule. A different way of combining the two
predictors would require its own evaluation. The shifted control cannot
distinguish habitat, location and other site-related signals in imagery.

This is an exploratory follow-up on previously inspected sites.
The five seeds and eight shifts give repeated predictions on those
same sites. They do not add independent geographic units.

## Design, execution and reproduction

- We used all [5B predictions](geolifeclef_area_seeds_v1_results.md),
  covering 20 allocation draws across 500 NEON plots in 24 groups and
  50 draws across 204 EPA wetland sites in 104 groups. Each seed was
  evaluated separately before averaging the paired differences.
- We used 50,000 bootstrap replicates per study. Geographic groups and
  allocation draws were sampled independently with replacement. The
  same sampled units were used for all methods and layouts. Bonferroni
  percentile intervals target 95% simultaneous coverage for the four
  primary comparisons and separately for the ten secondary comparisons.
- The [protocol and notebook](https://github.com/mavroul1s/geolifeclef-risk-aware-sdm/commit/b844ac1231ba86100f3a0553b73d5d5b44485b5c)
  were published before the run. One private offline Kaggle Tesla T4
  notebook processed shuffled, anonymous overlap positions in 4.59
  seconds. No new models were fitted. Site identities, coordinates,
  species codes, images and field outcomes stayed local for this run.
- The [audit](../results/geolifeclef_area_hybrid/validation_v1.json)
  verified the notebook, input and outputs. A separate CPU sort using
  the original species lists matched every decision, including 202,000
  matched predictions and 1,616,000 shifted controls. The local scorer
  recovered both component scores in all 350 original 5B draw summaries.

The [public reporting script](../scripts/report_geolifeclef_area_hybrid.py)
checks the [analysis record](../results/geolifeclef_area_hybrid/analysis_v1.json),
[700 layout summaries](../results/geolifeclef_area_hybrid/draws_v1.csv),
[70 seed estimates](../results/geolifeclef_area_hybrid/by_seed_v1.csv)
and 14 pooled contrasts, then redraws the figure from aggregate files.

```bash
.venv/bin/python scripts/report_geolifeclef_area_hybrid.py
```

With the private study archives available, the
[scorer](../scripts/score_geolifeclef_area_hybrid.py) runs the full
[verification](../scripts/validate_geolifeclef_area_hybrid.py) and
recomputes the intervals without replacing published results.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:scripts:. \
  .venv/bin/python scripts/score_geolifeclef_area_hybrid.py
```
