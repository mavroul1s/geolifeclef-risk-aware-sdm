# GeoLifeCLEF encoder transfer to AusPlots and NEON

## Thesis question

Does supervised pretraining on GeoLifeCLEF 2025 improve plant species-set
prediction in independently held-out areas of Australia and North America?
The shared model reuses the v32 attention specialist's Sentinel CNN and
Transformer encoder with Sentinel tokens, a 65-position sequence and a new
dataset-specific classifier. The source is the GeoLifeCLEF presence–absence
survey set. The Sentinel-only export is a new checkpoint from this architecture;
the Kaggle v32 score describes the historical multimodal ensemble.

## Outcome-blind expansion and inputs

Start with the pinned AusPlots site manifest and eligible visit dates from 2017
onward. Recheck one-hectare survey effort and barcode linkage with the existing
field projection. Screen NEON RELEASE-2026 for 2022–2025, including the audited
2023 metadata. Require compatible coordinate and nested-plot quality from both
sampling tables. Keep repeat visits to the same plot or site in the same role.
Prefer the earliest qualifying visit with an admitted image per unit. AusPlots
revisits with historical SAGE field overlap and sites within 1 km of a historical
AEKOS plot are development candidates. Keep all NEON sites previously opened in
E4 in development. Compare against the GeoLifeCLEF PA training coordinates and
tabulate distances. A 10 km source separation is the initial screen. The
earlier SAGE presence-only grid and Human Footprint raster requirements apply to
the original SAGE experiment. Record site, plot, 100 km block and visit counts,
and retain rejected rows and their reasons in the local audit cache.

The source branch consumes canonical red, green, blue and near-infrared bands
on a 128×128, 10 m footprint, resized to 64×64, followed by NDVI and NDWI. Measure
the source input's TIFF structure and range on official mounted files. Pilot
public Sentinel‑2 L2A acquisitions through Earth Search with B04/B03/B02/B08
and the scene classification layer. Use declared scale and offset and check
pixel coverage, visit-date distance and band alignment before admitting an image.
Compare source TIFF and newly extracted imagery on fixed GeoLifeCLEF locations.
If differences in season, reflectance or compositing make those inputs unsuitable
as a shared contract, test extracting source and target imagery by the same
procedure. Record the processing contract once it is verified. Store imagery or
tensor caches with provenance outside Git. Run fitting and scientific scoring
only on Kaggle.

## Target experiment and success condition

Freeze target source snapshots, label quality criteria, species vocabulary rule,
spatial folds, decoder, seeds, training budget and costs before target assessment.
Use geographically separated outer folds with whole NEON stations and grouped
AusPlots spatial blocks. Buffer adjacent training and evaluation groups by 20 km
or retain the chosen stronger separation if the geography supports it. A repeated
visit can never move across roles. Select eligible species and tune the decoder
from adaptation and calibration data only. Apply the same observation contract
to both models. Record unknown labels and the fraction of recorded presences
having support. Interpret sample-F1 as agreement with the evaluated inventory.

Compare full adaptation from GeoLifeCLEF weights with full adaptation from
random weights using the same architecture, newly initialized classifier, image
inputs, labels, ordering, seeds, decoder and target update budget. Use a paired
comparison in each outer fold. Train and evaluate a target frequency baseline.
Treat a separate frozen-encoder test as a diagnostic with both arms frozen.
Report reduced-label-budget sensitivity as secondary. Decide the classifier
contract and exact fold assignment after input and metadata work, before opening
target evaluation records. Predictions and decisions from previously inspected
sites serve development only.

The proposed primary claim requires both datasets to show a held-out mean
sample-F1 gain of at least **.01** and simultaneous 95% lower confidence bounds
above zero, based on independent geographic units. As a feasibility floor for a
two-dataset confirmation, plan for at least 200 distinct assessment plots across
outer folds and 12 assessment groups in each dataset. Check group concentration
and achievable precision using development estimates before assessment. These
floors provide a design check. Publish actual support and uncertainty, including
negative or inconclusive results. If only one dataset qualifies, scope the
evidence to that source and describe the smaller follow-up as a pilot.

## Kaggle stages

First execute a bounded source-only job on the competition mount. Measure data
preparation and GPU time, verify a weights-only checkpoint round trip, and use
development scores to identify gross pipeline failures. Keep this pilot out of
the target assessment. Scale source training only after the smoke checks pass.
Build the field input cache in short resumable batches with fixed policies and
record transfer progress. A new competition submission requires separate approval.

## Primary references

- [GeoLifeCLEF 2025 task, source inputs and official protocol](https://www.imageclef.org/GeoLifeCLEF2025).
- [GeoLifeCLEF 2025 benchmark overview](https://ceur-ws.org/Vol-4038/paper_234.pdf).
- [TERN AusPlots survey network](https://www.tern.org.au/plots-transects/).
- [NEON plant presence and percent cover release](https://data.neonscience.org/data-products/DP1.10058.001/RELEASE-2026).
- [Earth Search Sentinel-2 L2A, COG scaling and offsets](https://github.com/Element84/earth-search/blob/main/docs/collections/sentinel-2-l2a.md).
