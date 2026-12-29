# Experiment 2B · Does greater training coverage improve species lists?

**29 December 2026 · Completed development study.** The supervised Sentinel-2
model gained **0.00668** sample-F1 on AusPlots and **0.00074** on NEON.
Both intervals include zero. Neither cohort met the predeclared requirement
of a gain of at least 0.01 with a positive simultaneous lower bound.

[Design](geolifeclef_sampling_transfer_v1.md) · [Paper plan](geolifeclef_field_paper_plan.md) · [Execution receipt](../results/geolifeclef_sampling_transfer/field_v1.json) · [Scores](../results/geolifeclef_sampling_transfer/field_scores.csv) · [Paired comparisons](../results/geolifeclef_sampling_transfer/field_comparisons.csv)

## Primary result

At the same half-inventory budget, **Stratified** takes about half the
plots in each available training group. **Spread** takes one plot per
group per round. Each comparison uses the same held-out plots, within-group
ordering and number of predictions per plot. The target is the mean F1
of the predicted list for a plot. All confirmed test species contribute
to the denominator, even when no training plot contains them.

| Cohort | Stratified | Spread | Paired change [95% interval] | Positive draws | Groups better / worse |
|---|---:|---:|---:|---:|---:|
| AusPlots · 288 plots | 0.10899 | 0.11567 | +0.00668 [−0.00113, +0.01476] | 18/20 | 46 / 35 |
| NEON · 500 plots | 0.15307 | 0.15381 | +0.00074 [−0.00794, +0.00921] | 10/20 | 15 / 9 |

The intervals resample intact evaluation groups and paired allocation draws
independently 50,000 times per cohort. The lower endpoints also give the
one-sided simultaneous 95% lower bounds across two cohorts (0.05/2 per
cohort). Scores and differences are rounded separately. The 20 draws reuse
the same plots. They measure allocation variability with one optimization
seed, 20261129. Both datasets were inspected in earlier work.

In [2A](geolifeclef_sampling_v1_results.md), switching from Stratified to
Spread increased the share of test occurrences with a training example
by 1.915 and 2.284 percentage points. Availability increased on
every draw. In 2B the F1 difference varied from −0.00314 to +0.01559 in
AusPlots and from −0.01871 to +0.01526 in NEON. An improvement of 0.01
remains compatible with the AusPlots interval. The NEON upper endpoint
falls below that value. These results establish neither a consistent
predictive improvement nor equivalence.

**Geographic sensitivity.** Giving each test group equal weight in a
post-hoc check reduced the differences to +0.00232 and −0.00116. Omitting
one test group at a time from the scores, without refitting, gave ranges
of +0.00479 to +0.00807 and −0.00105 to +0.00261. Two of 24 NEON omissions
reversed the sign. Small differences depend on which places receive
the greatest weight.

![Mean sample-F1 and paired allocation effects for the original eligibility rule](../results/geolifeclef_sampling_transfer/field_v1.png)

## Which information helped?

These secondary comparisons use pointwise 95% intervals. They are exploratory.
The original rule requires at least three fitting plots across two groups.

| Model with Spread | AusPlots F1 | NEON F1 |
|---|---:|---:|
| Training frequency | 0.08794 | 0.06089 |
| Geographic distance | **0.20496** | **0.18460** |
| Supervised, frozen | 0.09512 | 0.12858 |
| Supervised, tuned | 0.11567 | 0.15381 |
| Image teacher, tuned | 0.11499 | 0.14508 |
| Climate and soil teacher, tuned | 0.12011 | 0.14857 |

- Fine-tuning the supervised encoder improved F1 over a frozen encoder by
  +0.02055 [+0.01303, +0.02881] and +0.02523 [+0.00596, +0.04476].
  The climate and soil student led the image models in AusPlots. Its
  differences against tuned supervision were +0.00443 in AusPlots and
  −0.00523 in NEON, with both intervals crossing zero.
- The [distance baseline](geolifeclef_sampling_transfer_v1_controls.md)
  had the highest mean under the original rule in both cohorts and under
  both policies. It uses query coordinates and weights confirmed training
  records by exp(−distance / 100 km). The image models receive Sentinel-2.
  Under Spread the tuned supervised model minus distance was −0.08929
  [−0.10462, −0.07518] in AusPlots and −0.03079 [−0.07991, +0.01489] in
  NEON. The NEON comparison remains uncertain.
- A [post-hoc accounting of correct predictions](../results/geolifeclef_sampling_transfer/field_partition.csv)
  splits the tuned supervised F1 change into contributions from species
  eligible under only one allocation and those eligible under both. The
  respective contributions were +0.00320 and +0.00348 in AusPlots, and
  +0.00031 and +0.00043 in NEON. This decomposition counts hits without
  isolating the causal effect of eligibility.

## Species with few recorded occurrences

For a species recorded on just one or two plots in the whole cohort, the
original three-plot rule precludes a correct prediction on a held-out
occurrence. The prototype decoder and a version of the distance rule can
use a single selected training example. The following values use **Spread**.
Exposure is the fraction of occurrences with such an example. Conditional
recall divides hits by exposed occurrences. Overall recall divides by
every recorded occurrence in the band.

| Cohort | Rule | Exposed / recorded | Mean hits per draw | Overall recall | Conditional recall |
|---|---|---:|---:|---:|---:|
| AusPlots | Prototype | 290.20 / 2,334 | 18.15 | 0.78% | 6.25% |
| AusPlots | Distance, all observed | 290.20 / 2,334 | 18.35 | 0.79% | 6.32% |
| NEON | Prototype | 61.90 / 1,040 | 3.10 | 0.30% | 5.01% |
| NEON | Distance, all observed | 61.90 / 1,040 | 0 | 0% | 0% |

With Stratified, the prototype recovered 0.60% and 0.27% of the same
low-frequency records. In NEON, Spread exposed 17.20 more of these
occurrences per draw yet yielded only 0.25 more correct predictions.

Among species on 3–9 plots the Spread prototype reached 5.82% and 2.47%
recall against 2.41% and 0.43% for tuned supervision. On species with
at least 10 occurrences it fell to 8.39% and 7.34% against 30.15% and
18.92%. The prototype raised macro-F1 from 0.01490 to 0.02414 and from
0.01886 to 0.02246 while reducing sample-F1 to 0.05787 and 0.06523.
The all-observed distance rule achieved sample-F1 of 0.21260 and 0.20316.

The [score table](../results/geolifeclef_sampling_transfer/field_scores.csv)
also reports the separate band with one or two selected **training**
examples, where the Spread prototype recovered 8.92% and 5.93%. These
bands use different denominators. Survey frequency alone cannot establish
ecological rarity.

## Verification and reproducibility

The private [Kaggle run](https://www.kaggle.com/code/nmavros/glc25-2b-sampling-transfer-v1-20261229)
completed version 1 on a Tesla T4 in 3,887.66 notebook seconds. The
[notebook](../notebooks/geolifeclef_sampling_transfer_v1.ipynb) ran offline
with the two specified inputs. The source, input digests, 400 selection
hashes, initial heads, 2,400 fits, 336,000 updates and 2,800 rank matrices
passed the [validator](../scripts/validate_geolifeclef_sampling_transfer.py).
At the first Stratified draw, all 788 supervised lists and 788 prototype
lists exactly matched the corresponding Experiment 1 seed in order.

The [independent recount](../scripts/audit_geolifeclef_sampling_transfer.py)
reconstructed sample-F1, macro-F1 and hit counts for all 560 learned-method
rows in the [draw table](../results/geolifeclef_sampling_transfer/field_draws.csv)
and reproduced both primary intervals within 1e−12. The earlier geographic
and frequency checks cover the remaining 320 rows.

**CPU check.** The [frozen replay](geolifeclef_sampling_transfer_v1_frozen.md)
completed all 1,200 fits. The maximum absolute CPU–T4 difference in
mean sample-F1 pooled over policies was below 0.000006 for the six
cohort and frozen-encoder combinations. The optional [supervised CPU
replay](../scripts/replay_geolifeclef_sampling_supervised.py) stopped after
110 of 400 fits. We compared the first five complete draws in each cohort
(100 fits), excluding the ten fits from the incomplete sixth draw.

| Five paired draws | CPU change | T4 change | Predicted sets differing |
|---|---:|---:|---:|
| AusPlots | +0.00583 | +0.00684 | 2,865 / 2,880 |
| NEON | +0.00024 | +0.00384 | 4,475 / 5,000 |

CPU PyTorch 2.5.1 and GPU PyTorch 2.11.0 produced different tuned lists
despite matched initialization and allocations. Hardware and software
changed together. The [matched subset](../results/geolifeclef_sampling_transfer/field_cpu_check.csv)
checks numerical sensitivity and supplies no additional independent
geography. The primary table uses all 20 T4 draws exclusively.
[Audit results](../results/geolifeclef_sampling_transfer/field_audit_v1.json)

With the private inputs and retrieved outputs, rerun these checks from the
repository root. The optional `--cpu` audit requires the frozen archive and
the first five complete supervised draws. These commands do not start a fit.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:scripts:.
.venv/bin/python scripts/validate_geolifeclef_sampling_transfer.py
.venv/bin/python scripts/audit_geolifeclef_sampling_transfer.py
.venv/bin/python scripts/audit_geolifeclef_sampling_controls.py
.venv/bin/python scripts/plot_geolifeclef_sampling_transfer.py --gpu
```

## Implication for the paper

The evidence supports a coverage benefit from balancing plots across
groups. The same allocation did not establish the planned improvement in
prediction quality. Keep query location as a strong benchmark alongside
imagery. In [stage 3](geolifeclef_field_paper_plan.md), compare location
count at fixed surveyed area, after verifying the reconstructed NEON
inventories. Reserve claims of geographic replication for a study on
previously unopened groups.
