# Experiment 3 · NEON inventories at equal surveyed area

**Development protocol, 29 December 2026.** The [source checks](geolifeclef_neon_area_v1_data.md)
precede scoring. The 500 plots have already been inspected. This exercise
asks how many locations to sample given the same area and nested effort.
A fixed area leaves travel, monetary cost and staff time uncontrolled.

## Paired design

Keep the five geographic folds, 20 allocation seeds and fold-specific
list lengths (25, 27, 22, 26, 25) of [2B](geolifeclef_sampling_transfer_v1.md).
For each draw and fold, seed the allocation generator with the fixed
stream in [the configuration](../configs/geolifeclef_neon_area_v1.json),
the draw seed and the fold number. Permute groups, shuffle locations
within group and form disjoint adjacent pairs in the shuffled order.
Take one pair per available group per round until 50 pairs are selected.
Selection uses group membership and random numbers only.

- **Wide.** Use both locations of each pair. At each location select one
  parent uniformly from 31 and 41, and one independently from 32 and 40.
- **Dense.** Uniformly select one location in each pair and use all four
  parents. The other location provides no inventory to this model.
- Each arm covers 20,000 m² across 200 parent units, 300 nested 10 m²
  units and 300 nested 1 m² units. Per-group area and nested counts
  coincide. Each location has one label set obtained by union over the
  selected parents, with the original 640 m Sentinel-2 chip. Lists used
  for evaluation retain all four parents, including unsupported taxa.
  A partial inventory can miss a species elsewhere on its plot. Missing
  recorded positives enter the same supervised loss as other unrecorded
  species. The contrast includes this change in label completeness.
- For both arms compute the original vocabulary from distinct selected
  locations (at least three occurrences in two or more groups). Stop if
  any vocabulary is smaller than the fixed list length. No resampling
  based on species. The 200 label masks and row selections are pinned by
  the combined SHA-256 `cb6ea6eb96dd555807ab5aa1104ae3c2b15cb433ce4038a6d2237510ef4637e1`.

## Models and budget

Use the same 20,000-survey supervised source encoder, new head, optimizer
seed 20261129, class weighting, AdamW, clipping and training order rule as
2B. Keep 20 epochs, batch size 24. Train three models per fold and draw.

| Condition | Distinct locations | Presentations per epoch | Updates per fit |
|---|---:|---:|---:|
| Wide | 100 | 100 | 100 |
| Dense with equal updates | 50 | 100 | 100 |
| Dense with one presentation per epoch | 50 | 50 | 60 |

The matched dense model shuffles two copies of each location every epoch
after eligibility is determined. This leaves class ratios unchanged.
The two dense fits share initialization. The wide model is used in both
comparisons. Expect 300 fits and 26,000 updates on one private offline
Kaggle GPU with a 35-minute execution limit. Export numbered rankings
and a training ledger privately. Run frequency and 100 km distance
controls locally with both the original and the all-observed vocabulary.
Only the distance control receives the query coordinates.

## Outcomes and decision

The single primary contrast is Wide minus Dense with equal updates in
mean per-plot sample-F1 across 20 paired draws. A gain of at least 0.01
with a positive lower endpoint of the two-sided 95% percentile interval
meets the development target. Use 50,000 crossed resamples, drawing 24
intact test groups and 20 paired allocation indices independently with
replacement. Reweight by the sampled plot counts. The same indices apply
to both arms. One optimization seed and overlapping training pools limit
the interpretation of uncertainty.

Report the natural-update contrast, the effect of extra dense updates,
controls, macro-F1, number of groups gaining and losing, frequency-band
recall and coverage as secondary analyses. Exposure is the share of all
confirmed held-out plot–species records with a selected training example.
Also compute the share meeting the original vocabulary rule, the number
of distinct training taxa, parent–species pairs and deduplicated
location–species pairs per hectare. Count 10,000 m² per hectare. Distinguish
cohort survey frequency from training frequency and ecological rarity.
Keep failed targets visible. Independent inference requires fresh geography.
