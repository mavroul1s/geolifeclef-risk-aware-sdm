# Experiment 4 · The supervised gain did not replicate in US wetlands

**Verified 30 December 2026.** On 204 held-out wetland sites, allocating
two hectares across 100 training sites raised supervised sample-F1
from **0.10371 to 0.10628** compared with 50 training sites. The paired
gain was **+0.002567** (95% interval **−0.001496 to +0.006541**).
The interval includes zero and its upper endpoint is below the
prespecified +0.01 target. Both parts of the replication criterion failed.

[Protocol](geolifeclef_nwca_v1.md) · [Data audit](geolifeclef_nwca_v1_data.md) · [Prediction lock](../results/geolifeclef_nwca/prediction_lock_v1.json) · [Execution and scoring receipt](../results/geolifeclef_nwca/field_v1.json)

![Paired effects of survey allocation on sample-F1 by prediction method and cohort](../results/geolifeclef_nwca/field_v1.png)

## Independent test

The US EPA National Wetland Condition Assessment supplied a new network
with five 100 m² plots per site. The adaptation pool contained 125 sites
in 37 geographic groups. The 204 test sites belonged to 104 other
groups, at least 34.65 km from adaptation sites. No test site was used
for training. Each test target was the union of its five plots.

Each of 50 paired draws allocated 200 training plots to 100 sites
with two plots each (Wide) or 50 sites with four plots each (Dense).
Area within each geographic group, nested effort, prediction length
(25 species), optimizer steps (100 per fit) and presentations (2,000)
were matched. All three methods used the same eligible species per
allocation. The distance rule additionally used query coordinates.

| Method | Dense F1 | Wide F1 | Paired change | 95% interval | Positive draws | Groups better / tied / worse |
|---|---:|---:|---:|---:|---:|---:|
| **Supervised Sentinel-2** | **0.10371** | **0.10628** | **+0.002567** | **[−0.001496, +0.006541]** | 32/50 | 52 / 4 / 48 |
| Distance | 0.17003 | 0.18616 | +0.016129 | [+0.010211, +0.022685] | 49/50 | 77 / 7 / 20 |
| Frequency | 0.10292 | 0.10465 | +0.001733 | [−0.000149, +0.003673] | 33/50 | 45 / 15 / 44 |

Only the supervised comparison was primary. Passing required a mean
change of at least +0.01 and a positive lower 95% endpoint. Each
interval uses 50,000 resamples of intact geographic groups and paired
allocation indices, weighting sites equally. Control intervals are
pointwise. Draws reuse sites. Weighting groups equally gave +0.001134
for the supervised model. Leaving out one test group at a time without
refitting gave +0.001885 to +0.003092.

[Scores](../results/geolifeclef_nwca/field_scores.csv) · [Paired intervals](../results/geolifeclef_nwca/field_comparisons.csv) · [All draw summaries](../results/geolifeclef_nwca/field_draws.csv)

## Coverage and retrieval

Of 7,184 confirmed site–species records spanning 1,746 species, Wide
exposed **72.68%** to at least one training example versus **67.77%**
under Dense. The difference was +4.91 percentage points [4.41, 5.44].
The share meeting the classifier rule of at least three selected sites
in two or more groups rose from **38.98% to 48.75%**, a gain of
+9.78 points [8.73, 10.81]. Both shares increased in every paired draw.

The additional coverage yielded a small net change in supervised hits.
Per draw, Wide made 700.64 correct predictions versus 693.54 under Dense,
a net gain of 7.10 across 5,100 prediction slots. The distance rule gained
99.14 correct predictions per draw. These net counts include both gains
and losses. They cannot identify the effect of eligibility alone.

| Frequency in the 204 test sites | Records | Dense supervised recall | Wide supervised recall | Contribution to F1 change |
|---|---:|---:|---:|---:|
| 1–2 sites | 1,338 | 0.19% | 0.47% | +0.000766 |
| 3–9 sites | 2,548 | 2.94% | 3.71% | +0.003841 |
| 10 or more sites | 3,298 | 18.68% | 18.18% | −0.002040 |

At a fixed prediction length, every correct species contributes
2 / (25 + site richness) to that site's F1. Summing by test frequency
shows that losses among the most frequently recorded species offset
part of the gains elsewhere. A species recorded on one test site
can still have several training sites. The bins describe the held-out
sample and cannot determine ecological rarity.

## Interpretation for the paper

The [NEON development result](geolifeclef_neon_area_v1_results.md)
was +0.019102. Broader allocation increased training coverage in both
networks. The supervised accuracy gain did not meet the locked target
in the independent network. The positive distance result motivates
studying how geographic information uses new observations. It is a
secondary result and cannot replace the primary test.

The two cohorts differ in ecosystem, test inventory size (400 versus
500 m²), site distribution and evaluation design. These comparisons
do not isolate the cause of the difference. Only 329 of 740 eligible
wetland sites had complete imagery. Selection varied across reporting
regions. The results condition on this sample, the adaptation pool,
one optimizer seed and the chosen classifier. Equal surveyed area
leaves travel and labor uncontrolled. Future model selection on these
wetlands makes them development data for any new claim.

## Verification and release

- The [protocol](https://github.com/mavroul1s/geolifeclef-risk-aware-sdm/commit/57de20447a8226f94150ac37d14db5519fd8e2a3)
  and [cohort](https://github.com/mavroul1s/geolifeclef-risk-aware-sdm/commit/b131e9adb1e88964265f6d40acd7b9af2b832280)
  were fixed before adaptation labels were extracted. The [training
  and scoring code](https://github.com/mavroul1s/geolifeclef-risk-aware-sdm/commit/ca73523b87f2be9d86aea845e9f65d8b62d76cc4)
  was published before submission.
- [Private Kaggle version 1](https://www.kaggle.com/code/nmavros/glc25-4-nwca-area-v1-20261230)
  ran offline on a Tesla T4 for 197.66 seconds. The source and files
  matched. The validator checked all 100 fits, initial heads, 10,000
  updates, 200,000 presentations and 100 allocation replays.
- The [prediction checksum](https://github.com/mavroul1s/geolifeclef-risk-aware-sdm/commit/ba44e82f30f2b1aab0c967bae582472986011748)
  covered 100 supervised and 200 control matrices before local test
  extraction. The scorer checked 61,200 lists against independent set
  calculations and verified the three F1 intervals with a second
  resampling implementation.
- The test inventory retained 19,289 resolved positive rows, giving
  19,283 unique plot–species pairs. It excluded 18,872 zero-cover rows
  and 1,879 unresolved or otherwise excluded positive rows. All 204
  five-plot inventories contained qualifying records.

To check the public summaries and reproduce the figure, run
`.venv/bin/python scripts/report_geolifeclef_nwca.py` from the repository
root. Full validation of the site-level intervals requires the private
archives. The public release contains no site coordinates, species
inventories, individual predictions or model weights.
