# Field inventory paper · experiment plan

**1 January 2027. All five original stages and exploratory follow-ups
5A through 5D are complete.** Wider sampling at equal area increased
training coverage on NEON and NWCA.
The supervised gain met the development criterion in NEON and missed
it in the [independent wetland test](geolifeclef_nwca_v1_results.md).
With [shared eligible species](geolifeclef_area_common_v1_results.md),
the five-seed mean gains were positive and below +0.01 in both studies.

**Question.** With a fixed number of plant inventories, does balancing the
number of surveyed plots across geographic groups increase the set of
predictable species and improve the accuracy of complete plant lists at
unseen plots? How much of the result survives a matched-area comparison?

| Stage | State | Deliverable and decision |
|---|---|---|
| [1. Species eligibility](geolifeclef_fewshot_v1_results.md) | Verified | Expanded, Prototype and Hybrid all lowered plot F1. Retain the original supervised rule. Explain the cost of replacing correct species. |
| [2A. Geographic coverage](geolifeclef_sampling_v1_results.md) | Verified | Spread increased exposure over Stratified by 1.915 and 2.284 percentage points across the 20 matched half samples. Carry every paired seed to 2B. |
| [2B. Prediction quality](geolifeclef_sampling_transfer_v1_results.md) | Verified, primary target missed | Supervised F1 gained 0.00668 on AusPlots and 0.00074 on NEON. Both intervals include zero. Keep the geographic control in the next study. |
| [3. Survey area and location count](geolifeclef_neon_area_v1_results.md) | Verified, primary development target met | At two hectares, 100 × 200 m² outscored 50 × 400 m² by 0.019102 F1 with equal updates. All 20 draws and 20 of 24 groups improved. |
| [4. Independent geographic confirmation](geolifeclef_nwca_v1_results.md) | Verified, primary target missed | Across 204 held-out wetland sites, supervised F1 changed by +0.002567 [−0.001496, +0.006541]. The distance baseline gained +0.016129. |
| [5A. Which predictor gains more?](geolifeclef_area_interaction_v1_results.md) | Verified, exploratory | Distance gained 0.013562 more F1 than supervision on NWCA. On NEON the difference was −0.007500 with an interval spanning zero. |
| [5B. Training seeds](geolifeclef_area_seeds_v1_results.md) | Verified, exploratory | Supervised F1 gained 0.015782 on NEON and 0.003941 on NWCA. All five seeds met the NEON target and none met the wetland target. |
| [5C. Geographic and neural predictions](geolifeclef_area_hybrid_v1_results.md) | Verified, exploratory target missed | Distance led on mean F1 in all four settings. Matching each site's neural predictions improved the hybrid over the shifted control. |
| [5D. Shared eligible species](geolifeclef_area_common_v1_results.md) | Verified, exploratory benchmark missed | Retraining on shared species gave gains of +0.006801 on NEON and +0.006907 on NWCA. Only NEON showed a clear decrease from the original five-seed gain. |

## 2B · Is the extra coverage usable?

![Verified 2B results with geographic and sampling uncertainty](../results/geolifeclef_sampling_transfer/field_v1.png)

- The [local control results](geolifeclef_sampling_transfer_v1_controls.md)
  give a geographic benchmark with the original vocabulary. Spread minus
  Stratified changes sample-F1 by +0.01435 on AusPlots and +0.00477 on
  NEON. The NEON interval includes zero. Keep these exploratory scores
  separate from the primary supervised comparison.
- All [1,200 frozen CPU fits](geolifeclef_sampling_transfer_v1_frozen.md)
  are complete. Spread increased average F1 on AusPlots and decreased
  it on NEON for all three encoders. The distance control scored above
  every frozen encoder. Preserve the CPU replay as a separate check.
- The [T4 run](../results/geolifeclef_sampling_transfer/field_v1.json)
  covered all 400 allocations, 2,400 fits and 2,800 ranking matrices.
  The [fixed design](geolifeclef_sampling_transfer_v1.md) required a
  supervised gain of at least 0.01 and positive simultaneous lower bounds
  in both cohorts. The bounds were −0.00113 and −0.00794. The 20 draws
  reuse the same inventories and add no independent geographic units.
- The [full results](geolifeclef_sampling_transfer_v1_results.md) support
  greater training coverage. Gains in list accuracy remain uncertain.
  Under Spread the prototype recovered 0.78% and 0.30% of occurrences
  for species recorded on just one or two cohort plots. Keep coverage,
  low-frequency retrieval and overall list accuracy separate in the paper.

## 3 · More locations or more area within a location?

The [original survey verification](geolifeclef_neon_area_v1_data.md)
recovered 2,000 parent subplots from the exact 142 NEON tables and
reproduced all 500 inventories. Each training allocation covers two
hectares with the same area per group and identical nested effort.

- The [local results](geolifeclef_neon_area_v1_controls.md) show that
  sampling 100 locations instead of 50 raised exposure by 3.75 percentage
  points and eligibility by 4.80 points. Distance-based sample-F1 rose
  by 0.01160 with an interval spanning zero.
- The [fixed design](geolifeclef_neon_area_v1.md) and
  [offline notebook](../notebooks/geolifeclef_neon_area_v1.ipynb)
  compare tuned supervision with 100 optimizer steps per fit. The extra
  60-step dense fit quantifies the effect of matching epochs alone.
  Equal surveyed area leaves labor and travel costs uncontrolled.
- The [verified T4 results](geolifeclef_neon_area_v1_results.md)
  give a matched-update difference of +0.019102 [0.009997, 0.028671].
  The distance control still scored higher. Species recorded on at
  least 10 plots accounted for 99.1% of the supervised F1 gain in a
  post-hoc partition. Keep this finding specific to allocation and the
  current classifier.

## 4 · Can we confirm the result in new geography?

The [EPA NWCA study](geolifeclef_nwca_v1.md) preserves the two-hectare
training contrast and evaluates the union of five intact 100 m² plots
at each held-out site. It uses separate adaptation and test groups.
The earlier [MIREN screen](../results/geolifeclef_distillation/miren_metadata_v1.json)
lacked exact dates. AusPlots and NEON remain development data.

1. The [screen and independent audit](geolifeclef_nwca_v1_data.md)
   checked exact dates, plot effort, taxonomy, geography and complete
   Sentinel-2 inputs. The 125 adaptation sites and 204 test sites
   are at least 34.65 km apart. Only 329 of 740 geographically
   eligible sites had complete imagery. Report that selection.
2. The [geographic lock](../results/geolifeclef_nwca/cohort_v1.json)
   passed the prespecified planning check before extracting observations.
   At the NEON reference gain, estimated pass probability was 98.9%.
   At a true 0.01 gain, the estimated probability was 50%.
3. The [offline notebook](../notebooks/geolifeclef_nwca_v1.ipynb)
   ran without test labels. The [prediction lock](../results/geolifeclef_nwca/prediction_lock_v1.json)
   covered all 100 model and 200 control predictions before test access.
   The [primary gain](geolifeclef_nwca_v1_results.md) was below 0.01 and
   the lower 95% endpoint was negative. Although eligibility rose by 9.78
   percentage points, the model gained only 7.10 net hits per draw.
   The positive distance result is secondary.

![Supervised and baseline allocation effects](../results/geolifeclef_nwca/field_v1.png)

## 5A · Which predictor gains more from surveying more locations?

The [paired comparison](geolifeclef_area_interaction_v1_results.md)
used the original fits. On NWCA, the distance rule's lead over the
image model grew from 0.06632 to 0.07988 F1 when the number of sites
doubled at fixed area. The increase was +0.013562 with an adjusted
interval of [+0.005525, +0.022142]. On NEON the lead narrowed by
0.007500, with an adjusted interval for the change of
[−0.025768, +0.010229].

The difference between study estimates was +0.021062
[+0.001624, +0.041084] after adjustment for all three comparisons.
The studies differed in test area and geographic design. Only the
distance rule used query coordinates. Keep this analysis exploratory
because both outcomes were known before we chose the comparison.

## 5B · Does the training seed change the conclusion?

The [offline T4 notebook](../notebooks/geolifeclef_area_seeds_v1.ipynb)
added four training seeds under the [fixed protocol](geolifeclef_area_seeds_v1.md).
All 604 lists in four reference fits matched the archives. The
[five-seed analysis](geolifeclef_area_seeds_v1_results.md) retained the
same 70 allocation draws, source model and matched training budgets.

All five NEON gains exceeded +0.01 and had positive 95% lower bounds.
The largest NWCA gain was +0.005804. The wetland advantage of the
distance gain over the supervised gain remained positive at +0.012188
[+0.004612, +0.020165] after adjustment and seed resampling. The
difference between studies was +0.016368 [−0.002970, +0.037737].
Treat the difference between studies as uncertain in the manuscript.

## 5C · Does adding satellite predictions improve the geographic rule?

The [fixed comparison](geolifeclef_area_hybrid_v1.md) combined the
archived rankings at equal weight across all five training seeds.
The [T4 notebook](../notebooks/geolifeclef_area_hybrid_v1.ipynb)
used anonymous overlap positions. A local sort reproduced all
1,818,000 GPU decisions.

The [hybrid](geolifeclef_area_hybrid_v1_results.md) trailed distance
by 0.008057 and 0.005434 on NEON (Dense and Wide). Both adjusted
intervals included zero. On NWCA it trailed by 0.019395 and 0.024975
with both adjusted intervals below zero. In every setting the hybrid
lost more correct species than it added. It still benefited from
matching the neural list to the right site, compared with using
predictions from eight other sites evaluated by the same model.

## Figures for the field inventory paper

The [figure collection and replay instructions](../results/geolifeclef_inventory_maps/README.md)
cover the neural architecture, sampling design, allocation effects, species
eligibility, record turnover and variation across training seeds. The
[error maps](../results/geolifeclef_inventory_maps/inventory_errors_v2.png)
show where the image model recovered, missed or added species relative to
the field record. The [paired maps](../results/geolifeclef_inventory_maps/allocation_geography_v2.png)
compare equal-area gains for both predictors. They aggregate site lists
into cells of at least five sites. They cannot resolve species within pixels.

The [geography panel](../results/geolifeclef_inventory_maps/study_geography_v2.png)
separates the European encoder fit from the Australian and US evaluation
cohorts. The [architecture](../results/geolifeclef_inventory_maps/architecture_v2.png)
shows exactly what transfers into each field fit.

The local paper also shows three GeoLifeCLEF training windows alongside
their false-color composites and the two spectral indices used in the model.
The [reproduction instructions](../results/geolifeclef_inventory_maps/README.md#what-did-the-european-image-encoder-see)
explain the selection and native 10 m resolution. Keep the imagery local
pending a review of credits and redistribution terms.

## 5D · Does Wide retain its advantage with the same eligible species?

Across five seeds, the net contribution to Wide minus Dense F1 from hits
on species eligible in both layouts was −0.001351 on NEON and −0.009427
on NWCA. Hits on species eligible in one layout contributed +0.017133 and
+0.013368. This [partition](../results/geolifeclef_inventory_maps/eligibility_credit_v2.csv)
does not estimate performance under a fixed vocabulary.

The [paired refits](geolifeclef_area_common_v1_results.md) used the
intersection of eligible training species in each fold and allocation.
All 100 NEON and 50 NWCA pairs retained the original list length. We
matched initial weights and updates, then scored the full inventories.
Wide gained +0.006801 [+0.001923, +0.012251] on NEON and +0.006907
[+0.003674, +0.010395] on NWCA. Each of the five seeds favored Wide
in both studies. No seed reached +0.01.

Relative to 5B, the paired change was −0.008981 [−0.018817, −0.000425]
on NEON and +0.002966 [−0.001403, +0.007197] on NWCA. The
[figure](../results/geolifeclef_area_common/common_v1.png) shows intervals
adjusted over studies separately for gains and changes. Restricting the
classifier changes competition between species. This comparison cannot
isolate a causal mechanism or replace the original independent test.

## Manuscript readiness

- **Author review.** Add the 5D figure and paired changes to the next draft.
  Distinguish the descriptive partition of old lists from the new fits.
  Lead with the gap between species eligibility and realized F1.
  Include the sampling diagrams, cohort table, analysis of lost and
  gained hits, frequency definitions and geographic availability.
  Keep [failed supervised-transfer and distillation criteria](thesis_paper_status.md)
  visible. No leaderboard submission is needed.
- **Before submission.** Keep the missed independent criterion visible
  in the abstract, results and conclusions. Distinguish exposure from
  measured F1, training frequency from survey frequency, and the number
  of plots from actual field costs. Report geographic losses as well as
  averages. Update the literature comparison, check data and code release
  permissions, rerun verification and obtain author review.
- **Scope.** The original plan and the four follow-ups are complete.
  All four exploratory checks reused previously inspected sites.
  A new model selected on these outcomes would require fresh
  geography for confirmation.
