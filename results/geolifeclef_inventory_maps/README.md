# Field inventory figures and error counts

These figures describe the [plant inventory studies](../../docs/geolifeclef_field_paper_plan.md).
Each field inventory is a species list. The network produces one list for a
640 m window. The maps show means for sampled locations in broad grid cells.
They provide no pixel labels, abundance estimates or predictions for unsurveyed land.

![Site-level recorded and predicted species, illustrated](list_example_v1.png)

## Where do the lists disagree?

![Maps of site-level agreements, extra predictions and omissions](inventory_errors_v1.png)

The three columns count correctly predicted species (TP), predictions missing
from the confirmed record (FP) and confirmed species missing from the list (FN).
An FP does not establish true absence. The separate scales give counts per
site. Printed means use the full cohorts. The two NEON rows use the same
500 sites under different training designs.

![Change in mean site F1 under Wide versus Dense](allocation_geography_v1.png)

The second map shows mean paired changes, with tighter color bins near zero.
Every estimate uses the original training seed. The 5° grid is for display.
The original geographic groups determine the bootstrap intervals. Cell signs
are descriptive. No location-wise hypothesis test was conducted.

The [cell table](cells_v1.csv) uses the floor of latitude or longitude divided
by five for row and column, respectively. All cells contain at least five
evaluation sites. The display includes 278/288 AusPlots sites, 500/500 NEON
plots and 162/204 NWCA sites. Grey areas include cells without sufficient sites.
Alaska appears as an inset. Outlines use [Natural Earth 1:50m](https://www.naturalearthdata.com/downloads/50m-cultural-vectors/).
Only the country outlines come from the map archive.

## What changes with the allocation?

[Full-cohort averages](cohorts_v1.csv) first average within each site over
paired draws. F1 uses each site's denominator. FN is partitioned into species
that failed the training rule and eligible species that the ranking missed.
In 2B, compare Spread against Stratified. In 3 and 4, compare Wide against
Dense with matched updates. The final two columns give **total correct records
per draw gained and lost**, respectively, against the reference layout.
Reference rows compare a layout with itself and therefore contain zeros.

![Training area by site](sampling_design_v1.png)
![Model architecture](architecture_v1.png)
![Allocation changes with bootstrap intervals](allocation_effects_v1.png)
![Recorded species by eligibility and recovery](eligibility_v1.png)
![Gross and net changes in correctly listed species](turnover_v1.png)

Wetland supervision gained 361.52 and lost 354.42 confirmed site–species
matches per draw. The net increase of 7.10 across 5,100 predictions occurred
alongside 702.24 more eligible occurrences and 695.14 more eligible misses.
All three differences are net counts across the same test inventories.
These descriptive partitions leave the [primary decision](../../docs/geolifeclef_nwca_v1_results.md)
unchanged.

## Sensitivity to training and predictor

![Wide minus Dense by training seed and allocation](seed_heatmap_v1.png)

Rows follow the five seeds in [5B](../../docs/geolifeclef_area_seeds_v1.md).
Columns follow the fixed allocation order. Wide gained F1 for every seed in
17/20 NEON allocations and 15/50 NWCA allocations. The same test geography
is reused throughout. The heat map shows 350 estimates, each averaged over sites.

![Five-seed gains and rank fusion effects](robustness_v1.png)

Panel A shows the two adjusted seed-resampling intervals and the original
0.01 criterion. Panel B shows the four adjusted intervals for hybrid minus
distance conditional on the five seeds. The [5C results](../../docs/geolifeclef_area_hybrid_v1_results.md)
include a separate matched-site control.

## Verification

Run the following command at the repository root with the research dependencies
from pyproject.toml. The script reads only public aggregate tables and a
checksum-pinned Natural Earth country archive. Pass an existing archive with
`--basemap` to skip downloading it. Use `--out` for a separate destination.

```bash
.venv/bin/python scripts/plot_geolifeclef_inventory_maps.py
```

With the original private archives, the following command reconstructs the
two aggregate CSV files. It checks all 143,840 list evaluations in the two
selected predictors and two layouts against 440 published draw summaries,
using the 2B, 3 and 4 data checks. It independently verifies correct additions
and removals by set difference. It performs no training.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:scripts:. \
  .venv/bin/python scripts/aggregate_geolifeclef_inventory_maps.py
```

The [tests](../../tests/test_geolifeclef_inventory_maps.py) also check the
architecture against a forward pass and verify count identities, cell
suppression, paired allocations and the 5B heat map. The list example and
model glyphs are schematic. Field results come from the recorded evaluations.
