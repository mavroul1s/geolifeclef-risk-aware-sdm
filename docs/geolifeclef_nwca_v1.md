# Experiment 4 · Independent wetland survey allocation

**Prospective analysis protocol · 30 December 2026.** Lock this document,
the [configuration](../configs/geolifeclef_nwca_v1.json), the geographic
split and its planning audit before extracting species observations.
This is a new application of the [NEON comparison](geolifeclef_neon_area_v1_results.md)
to a separate inventory network and ecosystem. The EPA data already exist.
Prospective here refers to the order of analysis and access to outcomes.

## Source and survey units

Use the US EPA National Wetland Condition Assessment (NWCA) 2021 release,
including the 2022 field visits in that cycle. The [EPA catalog](https://www.epa.gov/national-aquatic-resource-surveys/data-national-aquatic-resource-surveys)
provides the site, layout, alternate locations, species cover and
taxonomy tables. See the [release record](https://catalog.data.gov/dataset/national-wetland-condition-assessment-2021-datafiles-for-report-national-wetland-condition),
[EPA terms](https://pasteur.epa.gov/license/sciencehub-license.html) and
[field manual, chapter 5](https://www.epa.gov/system/files/documents/2021-12/nwca_2021_fom_v1.0_2021.04.13.pdf).
We acknowledge the field, laboratory, data and quality teams of the EPA,
states, Tribes and other NWCA partners. This secondary analysis is ours.
Contains modified Copernicus Sentinel data (2021–2022) via
[Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a).
See [Copernicus Sentinel-2](https://dataspace.copernicus.eu/data-collections/copernicus-sentinel-missions/sentinel-2).

Each of the five vegetation plots is 100 m² with two corner nests
at 1 and 10 m². Preserve the recorded plot number. The cover table can
include **zero** for a plant absent from that plot. Only positive cover
(including explicit nonzero trace codes) counts. Missing cover cannot
establish presence. Use a valid EPA species identifier and a vascular
SP, SSP or VAR entry, excluding flagged hybrids. Collapse to the first
two words of the EPA accepted name, deduplicate within plots and union
within sampled sites. Keep all sampled sites, including a site with no
qualifying species in a selected subset. Report empty inventories and
unresolved records. No abundance prediction or inference of true absence.

## Outcome-blind admission

1. Verify the pinned checksums. Before locking, project only visit
   identifiers, date, plot number and the not-sampled flag from the cover
   file. Use the public taxonomy dictionary separately. Take visit 1 per
   unique site, require five sampled plot numbers, layout information,
   five wetland-type entries, no layout flag and agreement of visit dates.
   Use DATE_COL when ACTUAL_DATE is blank. Exclude conflicting dates.
2. Use sampled analysis coordinates. Accept the standard layout and
   require all five alternate coordinates for other layouts. All supplied
   alternate positions must be within 250 m of the site. Exclude sites
   within 20.5 km of recorded earlier study locations, including original
   PA coordinates, SAGE evaluation plots, earlier analysis cells, NEON
   and AusPlots. The buffer concerns the data in this project's records.
3. Use the [existing Sentinel-2 L2A extractor](../scripts/probe_geolifeclef_alternate_imagery.py)
   on a 64 × 64 grid at 10 m. Use its cloud ordering and maximum eight
   scenes between the visit and 30 days earlier, inclusive. Keep only
   complete chips from scene classes 4–6 with valid red, green, blue
   and near-infrared values. Check scene dates, pixel counts, numeric
   range, unique chip hashes and group separation. Retry read errors.
4. Sort accepted visits by UID. Join sites in the same 200 km EPSG:5070
   grid cell, then join any pair within 20.5 km, including across cells.
   Keep connected components intact. Randomly order groups with at least
   two sites using the configured seed. Assign whole groups to adaptation
   until they contain at least 55 disjoint pairs. Reserve every other
   group, including singletons, for **one** independent test. No test site
   serves as an adaptation example. Store the role manifest privately.

## Planning and estimand

Estimate the mean change in per-site sample-F1 on **all five** intact
test plots combined (500 m²) for the geographic holdout, averaged over
50 paired training allocations. The test area differs from NEON's 400 m².
Each site has equal weight. The selected sample is conditional on imagery,
spatial exclusions and usable survey effort. These are not survey-weighted
national estimates.

Use only the original NEON predictions for planning. Let G* be the square
of the number of test sites divided by the sum of squared group sizes.
Estimate the variance of the difference by adding the variance of the
24 NEON group means divided by G*, the pooled within-group variance of
the draw-averaged site changes divided by the test site count, and the
mean of five within-fold draw variances divided by 50. This conservative
working approximation allows some overlap of variance components.
Use a normal approximation for the probability of exceeding both 0.01
and 1.96 projected standard errors. Require at least 100 test sites,
30 test groups, 15 effective groups and 80% projected probability at
the observed NEON effect of +0.019102. Report probability at +0.01 as
well. It cannot exceed 50% there under this decision rule. The projection
assumes comparable variation across networks and is not a guarantee.

## Matched training and locked scoring

Randomly permute the five plot indices once per adaptation site with
the configured subplot stream and keep the first four, in this order.
For each seed (821971 + 1000 × draw index, starting at zero), reuse
[Experiment 3's pairing](../scripts/run_geolifeclef_neon_area.py)
on the adaptation groups with held-out role 0. Form 50 disjoint pairs
in rounds across groups. Wide takes two of four plots at both sites
of each pair. Dense takes all four at one randomly selected site.
This matches 200 plots, two hectares, and 400 nests of each size per
arm, including the same area within every group. Actual travel and
person-hours are unconstrained.

Use the same supervised source checkpoint, original classifier eligibility
(three distinct selected sites and two groups), optimizer seed, 20 epochs
and batch size of 24. Repeat Dense only after computing eligibility.
Both arms receive 100 updates and 2,000 presentations per fit. Fix list
length to 25 (median of the NEON budgets), capped for **all** predictions
by the smallest eligible adaptation vocabulary across the 100 fits.
Stop on an empty vocabulary. No draw replacement or tuning.

Upload only numeric chips, anonymous groups and roles, and four-plot
membership bits for adaptation sites to a private dataset. Use one
private offline Kaggle T4 notebook capped at 20 minutes. Verify the
input hashes, source, all 100 fits, seeded heads, eligibility and prediction
lists. Freeze frequency and 100 km distance-weighted controls on the
same eligible vocabularies. Only the latter uses test coordinates. Keep
test outcomes local and extract them **after** predictions are fixed.

The sole primary contrast is supervised Wide minus Dense. Resample
whole test groups and paired draw indices independently with replacement
50,000 times using the same weights across arms. Retain the site-weighted
mean and percentile 95% interval. Replication requires a mean of at least
+0.01 and a lower endpoint above zero. This does not require the entire
interval to exceed 0.01. Report the result whatever its direction.
Secondary summaries include per-arm scores, controls, coverage, group
losses, and species frequency on the held-out sites. Frequency describes
records in this sample. The interval conditions on the adaptation pool,
source model and one optimization seed. No extrapolation to unsampled
ecosystems, equal monetary costs or species conservation status.
