# Field inventory paper · experiment plan

**29 December 2026. Working plan for the field paper.** Two stages are
complete. Three remain including 2B, which has been submitted to the private
GPU queue. Two remain after 2B. This count includes a proposed prospective
test. It does not imply that the data for that test have passed admission.

**Question.** With a fixed number of plant inventories, does balancing the
number of surveyed plots across geographic groups increase the set of
predictable species and improve the accuracy of complete plant lists at
unseen plots? How much of the result survives a matched-area comparison?

| Stage | State | Deliverable and decision |
|---|---|---|
| [1. Species eligibility](geolifeclef_fewshot_v1_results.md) | Verified | Expanded, Prototype and Hybrid all lowered plot F1. Retain the original supervised rule. Explain the cost of replacing correct species. |
| [2A. Geographic coverage](geolifeclef_sampling_v1_results.md) | Verified | Spread increased exposure over Stratified by 1.915 and 2.284 percentage points across the 20 matched half samples. Carry every paired seed to 2B. |
| [2B. Prediction quality](geolifeclef_sampling_transfer_v1.md) | [Controls](geolifeclef_sampling_transfer_v1_controls.md) and [CPU frozen heads](geolifeclef_sampling_transfer_v1_frozen.md) verified, GPU version 1 submitted | Compare realized F1 with controls, separated by species support. Complete once all rankings and uncertainty checks pass, regardless of sign. |
| 3. Survey area and location count | [Metadata feasible](../results/geolifeclef_sampling_transfer/neon_area_metadata_v1.json), reconstruction pending | Test whether spreading a fixed area across more NEON locations improves coverage and retrieval. Verify reconstructed field inventories before fitting. |
| 4. Independent geographic confirmation | Proposed, data admission pending | Test one locked sampling contrast on previously unopened geography. Limit the claims if adequate data cannot be secured. |

## 2B · Is the extra coverage usable?

![Local 2B results with geographic and sampling uncertainty](../results/geolifeclef_sampling_transfer/local_v1.png)

- The [local control results](geolifeclef_sampling_transfer_v1_controls.md)
  give a geographic benchmark with the original vocabulary. Spread minus
  Stratified changes sample-F1 by +0.01435 on AusPlots and +0.00477 on
  NEON. The NEON interval includes zero. Keep these exploratory scores
  separate from the primary supervised comparison.
- All [1,200 frozen CPU fits](geolifeclef_sampling_transfer_v1_frozen.md)
  are complete. Spread increased average F1 on AusPlots and decreased
  it on NEON for all three encoders. The distance control scored above
  every frozen encoder. Preserve the CPU replay as a separate check.
- Reuse the two inspected field datasets and every one of the 20 paired
  half samples per fold. One private T4 job contains the six training
  conditions, covering the three source encoders with a frozen or a tuned
  encoder. Frequency and geographic controls run locally. Reuse the tuned
  supervised features for a one-example alternative.
- Primary outcome is the change in mean per-plot sample-F1 for the tuned
  supervised model, Spread minus Stratified. The development target is a
  gain of at least 0.01 and positive simultaneous lower bounds in both
  datasets. Hold K fixed by fold. Apply the [2B analysis](geolifeclef_sampling_transfer_v1.md).
- A gain in exposure without a gain in F1 supports a finding about survey
  coverage and retrieval limits. Preserve a loss or an inconclusive
  result. Model comparisons beyond the primary one remain exploratory.
- Exit after checking the version, 400 selected subsets, 2,400 fits, 2,800
  ranking matrices, baseline replay, paired uncertainty, per-group losses
  and low-frequency recall. Count 20 draws as repeated selections of the
  same inventories. They add no independent geographic units.

## 3 · More locations or more area within a location?

The [metadata check](../scripts/check_geolifeclef_area_metadata.py) verified
500 complete nested plots in 142 previously staged metadata tables. Each
training fold permits 195–196 disjoint within-group location pairs across
19–20 groups. The design below needs 50 such pairs. No species outcomes
were read for this check. The original source tables were not retained.
Recover the pinned files by verified identity and reconstruct the original
confirmed plot-level lists from the component records and quantify every
discrepancy. Keep only comparisons with a documented, identical inventory
definition. Provenance failures or a change in the target list require a
new design and a new version.

- Proposed target per training fold is 100 locations × two
  100 m² subplots versus 50 locations × four 100 m² subplots, 20,000 m²
  per arm. Verify that these units were sampled, are non-overlapping within
  location, and can be evaluated under the existing inventory definition.
  Pair 100 training locations within geographic groups. At both locations
  in each pair sample two parent units, one containing a single nested
  10 m² unit and the other containing two. Each 10 m² unit has a nested
  1 m² unit. Randomize among eligible parents. In the dense allocation
  select one of those two locations at random and take all four parents.
  Both allocations then contain 200 parent units, 300 nested 10 m² units
  and 300 nested 1 m² units. Never add nested area to parent area. Freeze
  the pairing and sampling seeds before scoring. Preserve intact test plots.
- Keep the 2B reference, spatial evaluation, prediction budget and paired
  draws. Report exposure and realized sample-F1, field labels per unit area,
  uncertainty and group-level losses. Separate extra sample diversity from
  extra optimizer steps through a matched-update comparison.
- Equal area does not measure equal labor, travel or monetary cost. If the
  reconstruction or comparable area fails, record the failed admission and
  remove the area claim. Do not silently substitute plot counts.

## 4 · Can we confirm the result in new geography?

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
2. Use 2B group-level dispersion and planned group sizes to project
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
- **Before submission.** Close 2B and the two proposed stages, or record
  explicit exclusions and narrow the claims. Distinguish exposure from
  measured F1, training frequency from survey frequency, and the number
  of plots from actual field costs. Report geographic losses as well as
  averages. Update the literature comparison, check data and code release
  permissions, rerun verification and obtain author review.
- **Scope.** No additional architecture search is required for this plan.
  A negative result can complete a stage. Independent confirmation is
  required to claim that the finding replicated on new geography.
