# Experiment 3 · More locations improved supervised prediction at fixed area

**Verified 30 December 2026.** On the 500 NEON development plots, spreading
two hectares of survey effort across 100 training locations improved
mean sample-F1 from **0.12161 to 0.14071** compared with 50 locations
at the same training budget. The paired change was **+0.019102**
(95% interval **+0.009997 to +0.028671**). The mean was higher in all
20 allocation draws and in 20 of 24 geographic groups.

[Fixed protocol](geolifeclef_neon_area_v1.md) · [Data verification](geolifeclef_neon_area_v1_data.md) · [Local controls](geolifeclef_neon_area_v1_controls.md) · [Execution receipt](../results/geolifeclef_neon_area/field_v1.json) · [Scores](../results/geolifeclef_neon_area/field_scores.csv) · [Paired contrasts](../results/geolifeclef_neon_area/field_comparisons.csv)

![NEON coverage and sample-F1 changes across matched allocations](../results/geolifeclef_neon_area/field_v1.png)

## Primary comparison

Wide samples two 100 m² units at each of 100 locations. Dense samples
four units at each of 50 locations, one location chosen at random from
each of 50 within-group pairs. Each arm contains 200 parent units, with 300 nested 10 m² and 300 nested 1 m² units.
Area matches within each group. All evaluation lists cover a full 400 m².
The experiment changes both location count and training-list completeness.
Travel time, labor and monetary cost can differ.

The two primary fits each used 100 optimizer steps and 2,000 training
presentations. Dense achieved this by repeating its 50 training locations
after species eligibility was determined. All models used the same
prediction budget in each fold. The relative change in the primary mean
was +15.7% against matched Dense.

| Supervised model | Updates | Sample-F1 | Macro-F1 | Correct occurrences per draw |
|---|---:|---:|---:|---:|
| Dense, one presentation per epoch | 60 | 0.11541 | 0.01063 | 1,552.10 |
| Dense, matched updates | 100 | 0.12161 | 0.01162 | 1,645.95 |
| Wide | 100 | 0.14071 | 0.01473 | 1,892.75 |

| Paired change in sample-F1 | Mean | 95% interval | Positive draws | Groups better / worse |
|---|---:|---:|---:|---:|
| **Wide − Dense, matched updates** | **+0.019102** | **[+0.009997, +0.028671]** | **20/20** | **20 / 4** |
| Wide − Dense, one presentation per epoch | +0.025301 | [+0.015154, +0.036480] | 20/20 | 22 / 2 |
| Dense, matched − one presentation per epoch | +0.006199 | [+0.001267, +0.011410] | 19/20 | 21 / 3 |

**The primary development criterion passed.** It required a point
estimate of at least 0.01 and a lower endpoint above zero. The lower
endpoint is just below 0.01, so the interval still allows effects smaller
than 0.01. Adding 40 updates to Dense reduced the observed gap by 0.00620.
The remaining advantage persisted at equal update counts.

Each interval uses 50,000 crossed resamples of intact geographic groups
and paired allocation indices. Secondary intervals are pointwise. The 20
draws share the same plots and overlapping training pools. The optimization
seed was fixed at 20261129. These results remain conditional on this
pipeline and previously inspected geography.

## Which records account for the difference?

[Exposure](../results/geolifeclef_neon_area/field_coverage.csv) rose from
51.37% to 55.13% and the share meeting the classifier rule rose from 21.79%
to 26.59%. On average, 159.60 species qualified in Dense versus 224.44 in
Wide. The minimum was three distinct selected plots in two or more
geographic groups. Across all held-out plots, Wide produced 246.8 more
correct predictions per draw than matched Dense.

Two **post-hoc** partitions describe the same gain. Each correct hit
contributes 2 / (K + confirmed richness) to that plot's sample-F1. The
first partition checks whether the species qualified under both designs
for the same fold and draw. The second uses its recorded frequency in
the entire development cohort. Contributions sum within each partition.

| Partition | Category | Net correct predictions per draw | Contribution to ΔF1 |
|---|---|---:|---:|
| Eligibility | Eligible in only one arm | +242.30 | +0.018036 |
| Eligibility | Eligible in both | +4.50 | +0.001065 |
| Survey frequency | 1–2 plots | 0.00 | 0.000000 |
| Survey frequency | 3–9 plots | +3.60 | +0.000179 |
| Survey frequency | At least 10 plots | +243.20 | +0.018923 |

Species eligible in just one arm accounted for 94.4% of the net F1 change.
The training selection also changes rankings and competition for list
slots, so this is a descriptive accounting of hits. The frequency split
attributes 99.1% of the gain to species on at least 10 plots. Recall on
those records rose from 15.05% to 17.28%. On species recorded on 3–9
plots it rose from 0.09% to 0.19%. Both classifiers necessarily scored
zero on species recorded on just one or two plots in the cohort.
Recorded frequency cannot establish ecological rarity.

Giving each test group equal weight yielded a +0.01534 difference.
Omitting one test group at a time from the scores without refitting
left the change between +0.01710 and +0.02042. These sensitivity checks
use exactly the original predictions.
[Calculation](../scripts/explain_geolifeclef_neon_area.py) · [Aggregate checks](../results/geolifeclef_neon_area/field_explanation_v1.json)

## Scope of the paper claim

The supervised allocation comparison supports distributing survey area
across more locations in this NEON development sample. The distance rule
with query coordinates and the original vocabulary still reached 0.17732
on Wide and 0.16572 on Dense. Under Wide, supervision minus distance was
−0.03662 [−0.07460, −0.00225]. With every observed taxon eligible, Wide
distance reached 0.19425. The supervised method used satellite imagery.

[Experiment 2B](geolifeclef_sampling_transfer_v1_results.md) changed the
balance of geographic groups at fixed plot count. Experiment 3 held area
per group fixed and changed how many locations were visited within each
group. These are distinct interventions. Keep both findings visible.
The remaining [prospective study](geolifeclef_field_paper_plan.md) should
prioritize the equal-area contrast on unopened geography with comparable
subplot data, subject to eligibility and precision checks before scoring.

## Verification

The [private version 1 run](https://www.kaggle.com/code/nmavros/glc25-3-neon-area-v1-20261229)
completed offline in 559.96 seconds on a Tesla T4. Its source matched
the [pinned notebook](../notebooks/geolifeclef_neon_area_v1.ipynb).
The [validator](../scripts/validate_geolifeclef_neon_area.py) checked all
[200 allocations](../results/geolifeclef_neon_area/field_design.csv),
300 fits and rankings, initial heads, 26,000 updates and 500,000 training
presentations. The [independent audit](../scripts/audit_geolifeclef_neon_area.py)
recovered all 220 [draw scores](../results/geolifeclef_neon_area/field_draws.csv)
and 13 intervals. The alternative geographic calculation changed 45
of 40,000 sets at numerical ties without changing any plot F1.
[Audit receipt](../results/geolifeclef_neon_area/field_audit_v1.json)

With the private archives available, the following commands recheck
the saved results and redraw the figure without launching training.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:scripts:.
.venv/bin/python scripts/validate_geolifeclef_neon_area.py
.venv/bin/python scripts/audit_geolifeclef_neon_area.py
.venv/bin/python scripts/explain_geolifeclef_neon_area.py
.venv/bin/python scripts/plot_geolifeclef_neon_area.py
```
