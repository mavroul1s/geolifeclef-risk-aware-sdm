# Experiment 5D · Training both layouts on the same eligible species

**Wide retained a small advantage in both studies.** At a fixed two hectares,
the Sentinel-2 model trained on 100 locations (Wide) outscored the model
trained on 50 locations (Dense) even when both could predict exactly the
same species. The adjusted intervals for both gains exclude zero. All ten
study-by-seed means fell below the +0.01 sample-F1 benchmark. Both pooled
intervals include +0.01, so larger gains remain compatible with the data.

This exploratory analysis reuses the [NEON development sites](geolifeclef_neon_area_v1_results.md)
and [EPA National Wetland Condition Assessment (NWCA) test sites](geolifeclef_nwca_v1_results.md).
The original wetland replication missed its criterion. We fixed the
[protocol](geolifeclef_area_common_v1.md), [configuration](../configs/geolifeclef_area_common_v1.json)
and [notebook](../notebooks/geolifeclef_area_common_v1.ipynb)
[before training](https://github.com/mavroul1s/geolifeclef-risk-aware-sdm/commit/db471f3385bee53e7b5b3147d611d0623c001124).

![The shared-vocabulary gain is about 0.007 in each study. Only the NEON change from the original gain has an adjusted interval below zero.](../results/geolifeclef_area_common/common_v1.png)

## What changed when we retrained?

The original comparison uses the [same five seeds in Experiment 5B](geolifeclef_area_seeds_v1_results.md).
Each layout originally learned the species eligible in its own training
sample. In 5D both learned the intersection for each fold and allocation.
We scored each site's list against its complete recorded inventory,
including species outside the intersection. Gains are Wide minus Dense.
All differences use unrounded scores.

| Study | Eligibility | Dense F1 | Wide F1 | Gain | Adjusted 95% interval |
|---|---|---:|---:|---:|---:|
| NEON | Original | 0.122134 | 0.137916 | +0.015782 | [+0.006571, +0.025899] |
| NEON | Shared | 0.120488 | 0.127288 | **+0.006801** | [+0.001923, +0.012251] |
| EPA NWCA | Original | 0.103599 | 0.107540 | +0.003941 | [−0.000312, +0.008359] |
| EPA NWCA | Shared | 0.103650 | 0.110557 | **+0.006907** | [+0.003674, +0.010395] |

We estimated the change directly, pairing the shared and original gains
within each site, allocation and training seed.

| Study | Shared gain minus original gain | Adjusted 95% interval | Interpretation |
|---|---:|---:|---|
| NEON | −0.008981 | [−0.018817, −0.000425] | Both scores fell. Wide lost more. |
| EPA NWCA | +0.002966 | [−0.001403, +0.007197] | The direction of the change remains uncertain. |

On NEON the estimated gain shrank by 57%. This percentage describes the
change in the point estimate. It cannot identify a causal share attributable
to species eligibility. Restricting the output changes classifier size,
competition for list positions and optimization. On NWCA the positive
shared gain and uncertain change answer different questions. The evidence
supports a small Wide advantage under shared eligibility but does not
establish that restricting the vocabulary enlarged it.

### Correct predictions at the same list length

| Study | Sites per draw | Dense hits | Wide hits | Net difference | Draws favoring Wide by mean F1 |
|---|---:|---:|---:|---:|---:|
| NEON | 500 | 1,641.05 | 1,738.71 | +97.66 | 19 / 20 |
| EPA NWCA | 204 | 697.612 | 740.624 | +43.012 | 45 / 50 |

Hits count matches to recorded site–species pairs, averaged over draws and
seeds. The final column first averages the five gains within each allocation.
At fixed list length the same net counts also measure the reduction in false
positives and false negatives relative to the inventories. A hit can recur at
different sites. These counts measure neither distinct taxa nor field discoveries.

### Post hoc accounting of correct records gained and lost

We compared correct site–species pairs within each allocation and seed.
Retained records appear in both correct lists, gained records only in
Wide and lost records only in Dense. The table averages within each study
over the same five seeds and the same allocations in both conditions.

| Study | Eligibility | Retained | Gained | Lost | Net |
|---|---|---:|---:|---:|---:|
| NEON | Original | 1,236.590 | 617.910 | 420.870 | +197.040 |
| NEON | Shared | 1,389.580 | 349.130 | 251.470 | +97.660 |
| EPA NWCA | Original | 344.728 | 364.876 | 350.748 | +14.128 |
| EPA NWCA | Shared | 433.900 | 306.724 | 263.712 | +43.012 |

In wetlands the larger net gain under shared eligibility coincided with
58.152 fewer gains and 87.036 fewer losses per draw. On NEON the number
of gains fell more than the number of losses. Each comparison uses its
own Dense reference. This describes changes in agreement with records,
without identifying a causal mechanism or testing a further hypothesis.
The [initial wetland comparison](geolifeclef_nwca_v1_results.md) used
only the first seed, which gained 361.52 and lost 354.42 records per draw.

The [turnover audit](../scripts/audit_geolifeclef_area_turnover.py)
checks the [seed means](../results/geolifeclef_area_common/turnover_v1.csv)
against both arms' public hit counts and the initial map analysis.
Run `.venv/bin/python scripts/audit_geolifeclef_area_turnover.py` for
these checks. With private inputs, add `--replay` to compare all 404,000
archived neural lists by site and species, using both masks and sets.

| Training seed | NEON shared gain | NEON change | NWCA shared gain | NWCA change |
|---|---:|---:|---:|---:|
| 20261129 | +0.006071 | −0.013031 | +0.006563 | +0.003996 |
| 20261130 | +0.005005 | −0.008091 | +0.006725 | +0.003742 |
| 20261201 | +0.007978 | −0.007578 | +0.007015 | +0.001211 |
| 20261202 | +0.006527 | −0.011976 | +0.007100 | +0.001968 |
| 20261203 | +0.008425 | −0.004230 | +0.007133 | +0.003914 |

### Why the earlier partition gave a different answer

The [earlier accounting of correct predictions](../results/geolifeclef_inventory_maps/README.md#was-the-same-set-of-species-eligible)
kept each original list intact. Hits on shared species contributed −0.001351
to the NEON gain and −0.009427 to the wetland gain. A species eligible in
one layout alone could take a slot away from a shared species. Training
both models from the start on the same columns allows them to rank the
remaining species differently. A positive gain after retraining shows that
the extra species available only to Wide were unnecessary for a positive
mean difference on these sites.

## Matched design

For each paired training allocation we counted a species as eligible if it
occurred at three or more distinct sites in at least two groups. We used
only training records. Both layouts received the same ordered intersection
and identical initial classifier weights within each pair. The two samples
jointly determine eligibility, which limits use of this control when a field
team can implement only one layout.

| Study | Training pairs | Mean Dense eligible | Mean Wide eligible | Mean shared | Original list length K | Minimum shared minus K |
|---|---:|---:|---:|---:|---:|---:|
| NEON | 20 draws × 5 folds | 159.60 | 224.44 | 147.69 | 22–27 | 95 |
| EPA NWCA | 50 draws × 1 holdout | 206.62 | 308.84 | 191.68 | 25 | 133 |

Dense covered 50 × 400 m² and Wide covered 100 × 200 m² with equal area
within each group. We retained all sites, including those with no remaining
positive labels. Dense and Wide averaged 0.73 and 2.49 such sites per
NEON fit and 2.42 and 7.52 per wetland fit. Dense rows were repeated after
eligibility was computed. Each model started from the same GeoLifeCLEF
encoder, used the original class weighting rule and received 100 updates
over 2,000 presentations.

## Uncertainty

We computed site F1 as twice the number of hits divided by K plus recorded
richness. Each estimate averages sites, allocation draws and training seeds
with equal weight within each dimension. For each study, 50,000 bootstrap
replicates resampled whole geographic groups (24 NEON and 104 NWCA), paired
allocations and training seeds. We used identical weights for all paired
conditions and shared the seed draws across studies. We applied Bonferroni
adjustment across the two studies separately for the shared gains and
for the changes. The primary adjusted intervals use the 1.25th and 98.75th
percentiles. Holding the five seeds fixed gives the same qualitative decisions.

| Study and contrast | Ordinary 95% interval | Adjusted 95% interval holding seeds fixed |
|---|---:|---:|
| NEON shared gain | [+0.002534, +0.011464] | [+0.002378, +0.011886] |
| NEON change | [−0.017416, −0.001417] | [−0.017899, −0.001478] |
| NWCA shared gain | [+0.004066, +0.009930] | [+0.003856, +0.010256] |
| NWCA change | [−0.000859, +0.006667] | [−0.001032, +0.006689] |

## Geographic comparison

We recomputed the distance scores from the training records, then selected
the top K from the shared columns. We kept the original bandwidth and tie
rule. These secondary intervals are pointwise. Distance used query coordinates
and had higher mean F1 than the image model in all four shared settings.

| Study | Dense F1 | Wide F1 | Shared gain [95% interval] | Change from original gain [95% interval] |
|---|---:|---:|---:|---:|
| NEON | 0.163825 | 0.166959 | +0.003134 [−0.000355, +0.007427] | −0.008467 [−0.021544, +0.003814] |
| EPA NWCA | 0.168733 | 0.179043 | +0.010310 [+0.007021, +0.013637] | −0.005819 [−0.011671, −0.000646] |

**Implication for biodiversity monitoring.** Sampling more locations at
fixed area yielded modest improvements in predicted plant lists even when
both image models could name the same taxa. These results leave open whether
the differences reflect landscape diversity, reporting completeness or
species frequencies. Travel time, survey cost and additional species found
by field crews were unmeasured. Fresh geography would be needed to confirm
the shared-vocabulary result.

## Verification and reproduction

Private offline Kaggle version 1 completed on a Tesla T4 in 2,859.56 seconds.
We verified the notebook source, all 150 training intersections, 750 paired
initializations, 1,500 fits, 150,000 updates, 3,000,000 presentations and
202,000 neural lists. We rescored the original lists against all 350
[paired draw summaries](../results/geolifeclef_area_common/draws_v1.csv)
and reproduced the archived gain intervals. Each vocabulary condition also
includes 40,400 deterministic geographic lists.

With the research dependencies installed, verify the public file hashes,
aggregate pairing, per-seed and pooled point estimates, and redraw the figure.

```bash
.venv/bin/python scripts/report_geolifeclef_area_common.py
```

To export the comparison as a vector figure and recover the F1 and hit
counts for each study, run the same public check with output paths.

```bash
.venv/bin/python scripts/report_geolifeclef_area_common.py --figure common.pdf --summary scores.csv
```

In the CSV, the original one-seed row reproduces the initial decision.
The original and common five-seed rows compare the two eligibility rules.
For wetlands the net changes in correctly predicted records per draw are
7.10, 14.128 and 43.012, respectively. Zero training seeds denotes the
deterministic distance rule. The count of positive draws averages F1
across training seeds before counting each allocation once.

See the [training receipt](../results/geolifeclef_area_common/validation_v1.json),
[analysis receipt](../results/geolifeclef_area_common/analysis_v1.json),
[eligible counts](../results/geolifeclef_area_common/vocabulary_v1.csv),
[seed intervals](../results/geolifeclef_area_common/by_seed_v1.csv) and
[pooled effects](../results/geolifeclef_area_common/effects_v1.csv).
The public tables preserve the computed intervals. Rebuilding the spatial
bootstrap requires the private site records and predictions. With the original
private inputs and both output archives available, the following commands
verify the GPU run and reproduce the tables without submitting a job.

```bash
.venv/bin/python scripts/validate_geolifeclef_area_common.py
.venv/bin/python scripts/score_geolifeclef_area_common.py
```
