# GeoLifeCLEF distillation pilot v1

## Question

Can a Sentinel-2 student trained with supervision from a climate-and-soil
teacher use half the field inventories in a new region and match a Sentinel-2
student trained on all of them? The source task uses the official GeoLifeCLEF
2025 PA train data. The pilot measures the added value of environmental
information at training time.

[GeoLifeCLEF 2025 benchmark](https://ceur-ws.org/Vol-4038/paper_234.pdf) ·
[Cross-modal distillation](https://arxiv.org/abs/1507.00448) ·
[Fixed pilot configuration](../configs/geolifeclef_distillation_pilot_v1.json).

## Source pilot

Use the previously verified 2,048 fitting and 384 development surveys,
separated by 100 km blocks. The teacher uses one reduced-input v32 attention
specialist with Sentinel-2 and the official bioclimatic normals and SoilGrids
tables. Use the same architecture and input dimensions for a second teacher
with its environmental vector fixed at zero. The teachers get identical
initialization, fitting examples, schedule and v32 asymmetric loss within
each of two spatial folds. Fit environmental statistics only on the teacher's
fitting rows. Fit common Sentinel normalization on the 2,048 source fitting
surveys, including the teacher prediction folds. Each student survey receives
both teachers' predictions from a fit that excluded the survey's entire spatial
block. Restrict soft supervision
to species observed at least three times in the teacher's fitting fold.

The three students use the same v32-lineage Sentinel-2 network, initialization,
source surveys, order, label vocabulary and update budget. All use the same
weighted multilabel loss. Two additionally learn from one teacher with
temperature-two Bernoulli distillation. Freeze epoch eight, export weights
for a new field classifier and verify source roles, predictions and update
counts. Report fixed top-K sample-F1 on the original development partition
within the source vocabulary. Those rows have already served development.
One private Kaggle job has a 35-minute execution cap.

## Field pilot

Use the same 288 AusPlots and 500 NEON plots from the previous field
assessment in development roles for this study. Preserve their five spatial
folds. As before, all evaluation plots in an outer fold remain separate from
target adaptation. For each outer fold select half of the adaptation plots
with a fixed, spatially stratified rule. Use that same subset and target head
initialization across the three pretraining arms. For the full-label
supervised reference, restore all adaptation plots and use the same
architecture, optimizer and epoch count. Each condition derives its eligible
classes and prediction cardinality solely from its adaptation subset. Apply
the preceding transfer study's inventory, matching and scoring rules.
Score the documented species set on every evaluation plot and count
occurrences outside the fold's supported vocabulary. The field notebook
uses two paired seeds and a 35-minute private GPU execution cap.

Report three paired mean differences with geographic bootstrap uncertainty.
Use a lower-tail probability of .05/6 for the six reported contrasts.

- Environmental-teacher half-label student versus supervised half-label
  student. The proposed practical improvement is .01 sample-F1.
- Environmental-teacher half-label student versus supervised full-label
  student. The proposed noninferiority margin is .005 sample-F1.
- Environmental-teacher half-label student versus image-teacher half-label
  student. A positive difference tests the environmental supervision.

The pilot estimates direction, magnitude and variability. Its scans and
threshold checks use previously inspected field geography. Confirmation
requires new spatially independent regions, adequate label support and
precision, and uncertainty rules fixed before the new outcomes are inspected.
A source fit can enter the field pilot when the independent validation
checks pass and it supplies distinct, structurally matched encoder weights.

## Observed pilot results

Across 384 GeoLifeCLEF development surveys, the environment teacher scored
.27387 sample-F1 and the image teacher .24498. The students scored .25885
with the environment teacher, .25588 with the image teacher and .24556 with
labels alone. Each student used 344 matched updates on the same 2,048 fitting
surveys. [Verified source results](../results/geolifeclef_distillation/source_pilot_v1.json).

| Contrast | AusPlots gain / lower bound | NEON gain / lower bound |
|---|---:|---:|
| Environment half versus supervised half | −.00293 / −.00941 | −.00786 / −.02010 |
| Environment half versus supervised full | −.01166 / −.02648 | −.00419 / −.03320 |
| Environment half versus image teacher half | −.00305 / −.00907 | +.00111 / −.00793 |

The equal-label point gain misses the .01 threshold on both cohorts. The
NEON point difference against the full-label reference falls within .005,
with lower bounds below that margin on both cohorts. At half budget, the
training vocabularies cover 34.15% of recorded held-out occurrences in
AusPlots and 34.82% in NEON. At full budget, these shares are 47.11% and
40.23%. The matched full-label reference uses the same 2,048-survey source
budget as the other pilot arms. [Verified field results](../results/geolifeclef_distillation/field_pilot_v1.json).

## Fresh geography

The existing pinned metadata leaves four AusPlots candidate locations in two
independent groups after excluding all geographic groups touched by previous
outcomes or prior eligible visits. None has an image in the verified cache.
The NEON metadata leaves zero independent groups. A follow-up needs additional
geography before it can open a fresh assessment. The metadata join used only
geographic roles, identifiers and verified image receipts.
[Remaining geography audit](../results/geolifeclef_distillation/confirmation_geography_v1.json).

The MIREN v3 road survey has 538 candidate transects in 15 regions after
requiring all three subplot identifiers from 2017 onward and applying the
source and previous-field geography screens. Its public CSV gives survey
years. Exact dates, imagery and inventory checks are pending. The preflight
projected metadata columns at byte level before decoding and retained only
aggregate counts for publication. [MIREN v3 data](https://doi.org/10.5281/zenodo.15749536) ·
[MIREN metadata audit](../results/geolifeclef_distillation/miren_metadata_v1.json).

The older BioTIME mirror supplies no valid month and day combination for the
recent years in that copy. The smaller Dryad companion lists a plot metadata
workbook with visit dates. Its two file endpoints returned HTTP 403 and 401.
[BioTIME study](https://biotime.st-andrews.ac.uk/selectStudy.php?study=571) ·
[Dryad metadata workbook](https://doi.org/10.5061/dryad.0p2ngf27s).

Field notebook inputs reuse the existing private transfer arrays. GitHub
receives aggregate results and reproducible code.
