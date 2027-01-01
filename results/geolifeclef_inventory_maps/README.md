# Field inventory figures and error counts

These figures describe the [plant inventory studies](../../docs/geolifeclef_field_paper_plan.md).
Each field inventory is a species list. The network produces one list for a
640 m window. The maps show means for sampled locations in broad grid cells.
They provide no pixel labels, abundance estimates or predictions for unsurveyed land.

## Which data were used where?

![European pretraining surveys and field evaluation cohorts](study_geography_v2.png)

The [GeoLifeCLEF 2025 task](https://www.imageclef.org/GeoLifeCLEF2025) was
European. Our supervised source fit used [20,000 surveys in 151 blocks](../geolifeclef_distillation/source_scale_v1.json)
from its training set. A further 384 surveys in 12 other blocks were used
for development. Panel A uses only the 20,000 training surveys. Denmark,
the Netherlands and France contributed 10,540, 3,701 and 3,238 of them.
The [counts](source_cells_v2.csv) are surveys in 1° cells. We display
176 cells containing at least five surveys each (19,928 of 20,000).
Cells along coasts retain their entire footprint to make island surveys visible.

Panels B–D show **evaluated** sites. Each field fit starts with the European
image encoder and a new local species classifier. AusPlots (Australia) and
NEON (US) use five spatial folds. The independent EPA NWCA split has
125 adaptation sites and 204 separate test sites. Panel D shows only the
test role. The field maps use 5° cells clipped to land and omit cells
with fewer than five sites. Their support differs from panel A. All four
maps summarize observed locations. They are separate from the Sentinel-2
inputs used for training and the hidden European competition test.

![Sentinel-2 residual convolutions, transformer, pooling and head replacement](architecture_v2.png)

The [encoder](../../src/geolifeclef/transfer_sentinel.py) uses the image
branch of [SensorAttention](../../scripts/v29_notebook_core.py).
The first two downsampling stages include normalization, GELU and a
[residual block](../../scripts/v27_notebook_core.py). A learned classification
token and 64 spatial tokens receive positional embeddings. Concatenating the
encoded classification token and mean spatial token gives 384 features
before layer normalization. The supervised field model fine-tunes the
encoder and new local head together. The tensor shapes in the diagram
are literal. Channel stacks, tokens and score bars are schematic.

## What did the European image encoder see?

The local paper illustrates three **original Sentinel-2 training windows**
from Denmark, the Netherlands and France. For the three most represented
countries we sorted the training surveys by numeric ID and selected the
middle row, using the upper middle for even counts. The selection uses
neither pixel values nor prediction accuracy. These are examples of input
data. They provide no information about which pixels contain a species.

The [source receipt](../geolifeclef_distillation/source_scale_v1.json)
records native 64 × 64 four-band rasters at 10 m per pixel for the 20,000
training surveys and 384 development surveys. Each patch spans 640 × 640 m.
The [2025 task overview](https://ceur-ws.org/Vol-4038/paper_234.pdf)
describes the four optical bands. We use the geometry of the actual
Kaggle TIFFs for this study.

To reproduce the plate, use the authorized
[GeoLifeCLEF 2025 files](https://www.kaggle.com/competitions/geolifeclef-2025/data)
with `data/raw/GLC25_PA_metadata_train.csv` in place. Pass the original
`SatelitePatches/PA-train` tree or a folder of extracted TIFFs.

```bash
PYTHONPATH=src:scripts:. .venv/bin/python scripts/plot_geolifeclef_source_patches.py \
  /path/to/SatelitePatches/PA-train
```

The script checks the pinned training split, band names, dimensions, pixel
spacing, masks and survey centering. Each survey is within half a pixel of
the window center along both axes. It uses the original source reader and
the model's NDVI and NDWI routines. The visible composite maps red, green
and blue to the display channels. The false-color composite uses near
infrared, red and green in that order. The linear display limits are
0.015–0.15 for visible reflectance and 0.05–0.50 for near infrared, with
clipping at both ends. The model inputs are unchanged. The NDVI and NDWI
scales cover all displayed pixels and differ between the two indices.

The local plate contains modified Copernicus Sentinel data from GeoLifeCLEF
2025. The repository includes the [plotting code](../../scripts/plot_geolifeclef_source_patches.py)
and synthetic tests. The TIFFs, plate and site metadata stay outside Git.
Confirm the imagery credits and reproduction terms before circulating it.

![Site-level recorded and predicted species, illustrated](list_example_v1.png)

## Where do the lists disagree?

![Maps of site-level agreements, extra predictions and omissions](inventory_errors_v2.png)

The three columns count correctly predicted species (TP), predictions missing
from the confirmed record (FP) and confirmed species missing from the list (FN).
An FP does not establish true absence. The separate scales give counts per
site. Printed means use the full cohorts. The two NEON rows use the same
500 sites under different training designs.

![Change in mean site F1 under Wide versus Dense](allocation_geography_v2.png)

The second map shows mean paired changes, with tighter color bins near zero.
Every estimate uses the original training seed. The 5° grid is for display.
The original geographic groups determine the bootstrap intervals. Cell signs
are descriptive. No location-wise hypothesis test was conducted.

The [cell table](cells_v1.csv) uses the floor of latitude or longitude divided
by five for row and column, respectively. All cells contain at least five
evaluation sites. The display includes 278/288 AusPlots sites, 500/500 NEON
plots and 162/204 NWCA sites. Grey areas include cells without sufficient sites.
Alaska appears as an inset. Outlines use [Natural Earth 1:50m](https://www.naturalearthdata.com/downloads/50m-cultural-vectors/).
Country and state boundaries provide geographic context. The projections are
ETRS89 / LAEA Europe (EPSG 3035), GDA94 / Australian Albers (3577),
NAD83 / Conus Albers (5070) and NAD83 / Alaska Albers (3338).
The display grid uses WGS84 latitude and longitude before projection.

For the 162 displayed wetland sites, the site-weighted supervised gain
was +0.002734. For the other 42 it was +0.001921, compared with +0.002567
overall. Only the original full-sample inference addresses the study criterion.
On AusPlots the corresponding Spread gains were +0.007239 on the 278 sites
shown and −0.008869 on the other ten (+0.006680 overall). Small subgroups
are descriptive. The plotting program reports these checks from the public
totals and site-weighted cell sums.

## What changes with the allocation?

[Full-cohort averages](cohorts_v1.csv) first average within each site over
paired draws. F1 uses each site's denominator. FN is partitioned into species
that failed the training rule and eligible species that the ranking missed.
In 2B, compare Spread against Stratified. In 3 and 4, compare Wide against
Dense with matched updates. The final two columns give **total correct records
per draw gained and lost**, respectively, against the reference layout.
Reference rows compare a layout with itself and therefore contain zeros.

![Training area by site](sampling_design_v1.png)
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

## Was the same set of species eligible?

For each draw and test fold, we split the archived F1 gain according to
whether a correctly predicted species met the support rule under both
allocations or just one. Each correct species contributes 2 / (K + recorded
richness) at its site. We subtract Dense from Wide separately in each
category, keeping each original list and its full denominator.

| Study | Predictor | Both eligible | Only one eligible | Total gain |
|---|---|---:|---:|---:|
| NEON | Sentinel-2 | −0.001351 | +0.017133 | +0.015782 |
| EPA NWCA | Sentinel-2 | −0.009427 | +0.013368 | +0.003941 |
| NEON | Distance | −0.010985 | +0.022587 | +0.011601 |
| EPA NWCA | Distance | −0.007465 | +0.023594 | +0.016129 |

The [per-seed ledger](eligibility_credit_v2.csv) averages sites and paired
allocations. Neural results above also average five training seeds. Seed 0
denotes the single deterministic distance rule. Shared eligibility contributed
negatively for three of five NEON seeds and all five wetland seeds.
The original NEON value was +0.001065. The split is descriptive and
post hoc. Ranking competition can displace an eligible species. No lists
were truncated again, and no models were retrained.

The subsequent [Experiment 5D](../../docs/geolifeclef_area_common_v1_results.md)
retrained both layouts on each pair's shared eligible species. Wide gained
0.006801 sample-F1 on NEON and 0.006907 on NWCA. Those estimates describe
new rankings. The table above describes which hits contributed to the
original rankings.

## Verification

Reproduce the revised geography, architecture, error maps and paired
changes with the research dependencies from pyproject.toml.

```bash
.venv/bin/python scripts/plot_geolifeclef_inventory_atlas.py
```

This checks the two public count tables against the original results,
the source cell support and all 12 contribution rows against 5B. It downloads
checksum-pinned Natural Earth country and state outlines once. For offline
use pass both archives via `--basemap` and `--states`. Use `--out` for a separate
directory and `--vector` to include PDF files. The [tests](../../tests/test_geolifeclef_inventory_atlas.py)
check the pooling and head swap against a forward pass, map support and
the eligibility partition.

With the original local inputs, rebuild the two new tables using the next
command. It checks the source metadata, training IDs, checkpoint receipt
and all 350 archived seed-by-allocation rows. It replays 202,000 neural and
40,400 geographic lists and verifies the contributions by set intersection.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:scripts:. \
  .venv/bin/python scripts/audit_geolifeclef_inventory_atlas.py
```

### Earlier figures and field counts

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
