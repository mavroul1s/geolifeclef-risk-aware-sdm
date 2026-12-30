# Experiment 3 · Coverage and local controls at equal area

**29 December 2026.** On the same NEON plots used in 2B, allocating two
hectares across 100 locations yielded **583.5 more held-out occurrences**
with a training example per draw than allocating the area across 50.
The gain averaged 3.75 percentage points. The local distance rule gained
0.01160 sample-F1, with a 95% interval spanning zero. The primary
[supervised comparison](geolifeclef_neon_area_v1_results.md) is reported separately.

[Data verification](geolifeclef_neon_area_v1_data.md) · [Design table](../results/geolifeclef_neon_area/controls_design.csv) · [Coverage by draw](../results/geolifeclef_neon_area/controls_coverage.csv) · [Scores](../results/geolifeclef_neon_area/controls_scores.csv) · [Contrasts](../results/geolifeclef_neon_area/controls_comparisons.csv)

![NEON training coverage and control differences at two hectares](../results/geolifeclef_neon_area/controls_v1.png)

## What the area budget buys

The allocation changes both the number of locations and the completeness
of the list at each training location. The same 50 within-group pairs are
used in each comparison. The prediction targets remain intact 400 m² plots.
Means below cover 20 paired draws in each of five spatial folds.

| Training quantity | Dense | Wide |
|---|---:|---:|
| Locations × 100 m² units | 50 × 4 | 100 × 2 |
| Nested 10 m² units and nested 1 m² units | 300 each | 300 each |
| Geographic groups per fold | 19.2 | 19.2 |
| Confirmed parent–species pairs per hectare | 2,328.28 | 2,316.78 |
| Confirmed location–species pairs per hectare | 914.27 | 1,475.65 |
| Confirmed species per location | 36.57 | 29.51 |
| Distinct species in training | 930.80 | 1,068.54 |
| Species eligible for the classifier | 159.60 | 224.44 |

The number of parent–species observations per hectare was similar.
Combining two subplots at each location collapses fewer repeated records
than combining four. Wide retained more distinct location–species pairs
while providing fewer confirmed species at each location. This comparison
does not estimate travel or financial costs.

## Coverage of 15,545 held-out occurrences

Each occurrence is a confirmed species at one evaluation plot. Exposure
requires one selected training example. Eligibility requires at least
three distinct training plots in two or more geographic groups.

| Requirement | Dense | Wide | Change in percentage points [95% interval] |
|---|---:|---:|---:|
| Exposed | 51.37% | 55.13% | +3.75 [+2.85, +4.77] |
| Eligible | 21.79% | 26.59% | +4.80 [+3.64, +6.04] |

Both gains occurred in all 20 paired draws and in the draw averages of
all 24 geographic groups. There were still losses for individual species.
Wide alone exposed 910.15 occurrences on average and Dense alone exposed
326.65. The equivalent counts for eligibility were 876.05 and 129.20.

## Local prediction quality

| Method | Dense F1 | Wide F1 | Change [95% interval] | Groups better / worse |
|---|---:|---:|---:|---:|
| Frequency, original | 0.05079 | 0.05793 | +0.00713 [+0.00039, +0.01526] | 14 / 10 |
| Distance, original | 0.16572 | 0.17732 | +0.01160 [−0.00182, +0.02521] | 17 / 7 |
| Frequency, all observed | 0.05079 | 0.05793 | +0.00713 [+0.00039, +0.01526] | 14 / 10 |
| Distance, all observed | 0.18688 | 0.19425 | +0.00737 [−0.00151, +0.01679] | 16 / 8 |

Frequency ranks taxa by the number of selected locations recording them.
Distance also uses the query coordinates, weighting each training record by
exp(−distance in km / 100). Both use the same fixed per-fold K as 2B.
The original vocabulary applies the three-plot rule. The all-observed
variant includes every taxon recorded at a selected training location.

The all-observed distance rule recovered only 0.10 of 1,040 occurrences
per draw under Wide and 0.25 under Dense for species on one or two cohort
plots. These averages represent two and five hits, respectively, across
20 reuses of the same evaluation records. They cannot establish an effect
on ecologically rare species.

Each estimate is a secondary development result. The intervals use
50,000 crossed resamples of intact groups and paired allocation draws.
They are pointwise, with overlapping fitting pools and one previously
inspected geographic sample. All values are rounded after calculation.

## Verification

The [validator](../scripts/validate_geolifeclef_neon_area.py) checked all
200 allocations. A [second implementation](../scripts/audit_geolifeclef_neon_area.py)
recovered the draws using cyclic pairs, accumulated individual parent
sets and reproduced all 160 [score rows](../results/geolifeclef_neon_area/controls_draws.csv)
and six intervals. Recomputing geographic weights by spherical chord
lengths and sparse sums changed 45 of 40,000 predicted sets at numerical
ties. The largest relative gap at a changed cutoff was 3.66 × 10⁻¹⁶ or
less. No per-plot F1 changed. The maximum absolute change in macro-F1
for one draw was 0.00000369. The original implementation and results
were preserved.

[Main receipt](../results/geolifeclef_neon_area/controls_v1.json) · [Independent check](../results/geolifeclef_neon_area/controls_audit_v1.json)

With the private arrays and original chip cache present, run the following
from the repository root. Add `--write` on first creation of each result.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:scripts:.
.venv/bin/python scripts/validate_geolifeclef_neon_area.py --controls-only
.venv/bin/python scripts/audit_geolifeclef_neon_area.py --controls-only
.venv/bin/python scripts/plot_geolifeclef_neon_area.py --controls-only
```
