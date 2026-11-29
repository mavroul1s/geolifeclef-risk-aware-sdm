# Target adaptation design — 29 November 2026

## Inventory and images

The primary outcome is sample-F1 agreement with the confirmed species recorded
at a selected visit. AusPlots supplies a screened 100 × 100 m plot, with
10 full point-intercept transects and unique linked vouchers. Use the TERN
`genus_species` field, checked against the standardized name, for vouchers with
an explicit false uncertainty flag. In the prior-site pilot, 14 of 40 visits
had confirmed species under that check alone. Where both standardized fields
are blank, accept a herbarium determination with the same false uncertainty
flag only if the full name uniquely matches an accepted species or a synonym
of one in the 15 November 2026 Australian Plant Census archive. This recovered
1,167 vouchers in the pilot. Keep uncertain, conflicting and ambiguous records
unresolved. [TERN voucher data and methods](https://portal.tern.org.au/metadata/TERN/6a2b44c1-97d3-4c3f-b096-567672c06fc0) · [ausplotsR species-list documentation](https://cloud.r-project.org/web/packages/ausplotsR/refman/ausplotsR.html) · [Pinned APCalign archive](https://github.com/traitecoevo/APCalign/releases/tag/2026-11-15).

NEON supplies the full 400 m² nested plot on an eligible bout in RELEASE-2026.
Verify each selected table against its published file checksum and the
pinned subplot and quality requirements. Union affirmative plant species
from the two nested tables. Use the provider's species-rank or
infraspecific identification with an unqualified record and an acceptable
quality flag where supplied, collapsed to the reported genus and species. Both
primary basic survey tables lack a record-level `dataQF` column in the checked
release. Apply the published nested effort, presence and identification checks.
Refresh signed file URLs and verify the original manifest identity, size and
MD5 before decoding rows. Preserve the
uncertainty for obscured, qualified or unresolved identifications.
[NEON plant presence and percent cover](https://data.neonscience.org/data-products/DP1.10058.001/RELEASE-2026) · [NEON nested-plot quick-start guide](https://data.neonscience.org/api/v0/documents/quick-start-guides/NEON.QSG.DP1.10058.001v2?fallback=html&inline=true).

Deduplicate confirmed species at each visit. Track unresolved records and
their compatible genera. A record without a reliable genus has unknown
compatibility across the classifier vocabulary. Preserve confirmed positives
within these groups. The observation audit counts empty confirmed lists,
unresolved records, modeled occurrence coverage and exclusions. Plots with
no confirmed species contribute to attrition. An evaluation-only sensitivity
excludes unresolved-compatible predictions from their precision denominator
while keeping confirmed positives in the recall denominator. The primary task
describes agreement with identified records, conditional on the survey.

Use the measured 64 × 64 Sentinel-2 window at 10 m with red, green, blue and
near-infrared bands. Require all contributing pixels from scenes on or
within 30 days before the selected visit. Prefer the earliest qualifying
visit among available hash-checked images. Record archive and acquisition
lag. Two verified archives contribute AusPlots coverage, so report a
Planetary Computer-only sensitivity using the original predictions.
Apply the same checkpoint-derived normalization and vegetation indices to
both arms. Record the measured source–target NIR discrepancy.

## Geographic roles

The development pilot uses a bounded metadata-selected sample from
previously inspected stations or historic field groups. Keep those groups
outside assessment. Group all candidate visits within 20 km by connected
components, with whole NEON stations and whole AusPlots 100 km blocks linked
before selection. Reserve each connected group touching an eligible prior visit,
including prior sites that did not enter the pilot fit. Hold each remaining
assessment group out as a unit. Retain one admissible visit
per plot or site. An assessment unit contributes one out-of-fold prediction
per seed. Use the other folds for adaptation.

Use four folds and two fixed seeds for development, and five folds and
three fixed seeds for assessment. The development pilot estimates variance
and checks the inventory and matching procedures. Freeze the selected
assessment images, visit roles, source files and policy before decoding
their species fields. The assessment still needs at least 200 scored plots
and 12 groups in each cohort after inventory attrition.

## Model and scoring

For every fold and seed, initialize the same architecture twice with
identical target heads. In the pretrained arm load the verified epoch-eight
GeoLifeCLEF encoder. In the random arm retain the initialized encoder.
Tune all parameters with the same batches, schedule, update count and
class-weighted membership loss. Use a training-only vocabulary with at
least three observed adaptation plots across at least two adaptation
groups. Use the same fixed top-K in all arms, given by the median confirmed
adaptation richness rounded down and clamped to the vocabulary size. The
frequency control predicts the K most frequently documented adaptation
species. The target F1 denominator includes all confirmed species at a
plot, including species outside that fold's training vocabulary.

Average the paired per-plot sample-F1 difference across seeds. Bootstrap
whole geographic groups and compute the sampling distribution of the
plot-weighted mean conditional on the fitted models. Simultaneous lower
bounds use the 2.5th percentile for each comparison, corresponding to
Bonferroni-adjusted one-sided 95% joint coverage. The two-cohort primary
claim requires a mean gain of at least .01 and a positive lower bound
in each admitted cohort. Report individual fold and seed results, group
concentration and the development precision estimate.

### Secondary diagnostics

Use the same held-out folds and three seeds. Fit a linear classifier on
both frozen encoders using the whole adaptation set and the same classifier
initialization and update budget for each arm. Separately, adapt all parameters
using half the adaptation plots, with an equal deterministic subset in the two
arms and an unchanged evaluation set. Allocate the subset proportionally across
training groups with seeded tie-breaking and recompute the vocabulary and top-K
from the subset. Record the paired sample-F1, frequency reference and confirmed
occurrence coverage. These comparisons are descriptive. Retain the original
primary decision from the full adaptation comparison.

Training and scientific scoring run on a private Kaggle GPU with a fixed
35-minute cap. Fit packages contain numeric arrays and fold codes. Raw
species names, field identifiers, coordinates, visit dates and credentials
stay in the local data workspace. The policy, frozen manifest and exact
checkpoint are independently hash-checked.
[Machine-readable policy](../configs/geolifeclef_target_transfer_v1.json).

## Reproduction entry points

Build assessment image roles with `scripts/freeze_geolifeclef_transfer_assessment.py`.
The inventory tool uses the verified public APC Parquet file from the archive
above and a Parquet reader. Use the two numbered inventory arrays to build the
private Kaggle notebook with `scripts/build_geolifeclef_target_transfer_job.py`.
Collect the pinned notebook version with `scripts/collect_geolifeclef_target_transfer.py`
and reconcile downloaded scores with `scripts/validate_geolifeclef_target_transfer.py`.
Run its `plan-assessment` task after pilot validation to record the geographic
precision calculation before accessing the assessment species records.
