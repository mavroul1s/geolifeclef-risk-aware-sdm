# Field inventory paper · experiment plan

**30 December 2026. Four stages verified. One planned experiment remains.**
The equal-area allocation met the primary development criterion in NEON.
The manuscript can now report the development studies. Independent
confirmation requires a suitable cohort with comparable survey units.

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
| 4. Independent geographic confirmation | Proposed, data admission pending | Test one locked sampling contrast on previously unopened geography. Limit the claims if adequate data cannot be secured. |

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

Prioritize the Experiment 3 area contrast. First check whether independent
regions have divisible, comparable inventories and intact test plots. A
plot-count comparison alone cannot replicate the area contrast.
Run an outcome-blind feasibility screen in parallel with manuscript drafting.
Potential sources include EPA NWCA and MIREN. Their metadata are leads only.
The [earlier MIREN screen](../results/geolifeclef_distillation/miren_metadata_v1.json)
identified a visit-date limitation. The existing AusPlots and NEON test
plots are development data. Check overlap with all earlier inspected sites
and source imagery before admitting additional regions.

1. Establish access, use rights, exact visit dates, identities, taxonomic
   resolution, field effort, comparable records and Sentinel-2 geometry and
   timing. Freeze the spatial separation and reserve intact independent
   geographic groups. Verify eligibility without opening test inventories.
2. Use Experiment 3 group-level dispersion and planned group sizes to project
   precision and power. Define the replication estimand, minimum important
   gain, confidence procedure, target power, exclusions and minimum number
   of independent groups **before** test-label access. Do not infer power
   from the number of plot–species observations.
3. Lock the reference pipeline and one primary contrast. Refit only on
   permitted adaptation data, score once and report the full result.
   Archive the decision even on failure. If no qualifying cohort exists,
   keep the paper developmental and explicitly drop the independent
   confirmation claim.

## Manuscript readiness

- **Can start now.** Methods, sampling diagrams, cohort table, analysis of
  lost and gained hits, frequency definitions and geographic availability.
  Keep [failed supervised-transfer and distillation criteria](thesis_paper_status.md)
  visible. No leaderboard submission is needed.
- **Before submission.** Complete stage 4, or document why no suitable
  cohort was available and narrow the claims. Distinguish exposure from
  measured F1, training frequency from survey frequency, and the number
  of plots from actual field costs. Report geographic losses as well as
  averages. Update the literature comparison, check data and code release
  permissions, rerun verification and obtain author review.
- **Scope.** No additional architecture search is required for this plan.
  A negative result can complete a stage. Independent confirmation is
  required to claim that the finding replicated on new geography.
