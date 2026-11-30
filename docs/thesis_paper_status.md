# Thesis progress and paper path — 30 November 2026

## Current thesis goal

Test whether knowledge distillation from a climate-and-soil teacher lets a
Sentinel-2 model match a conventional supervised model with half as many field
inventories. Compare both students at the same half-label budget to measure
the gain from distillation. An image-teacher control tests the added value of
environmental information. The first GeoLifeCLEF test uses a reduced-input
v32 attention specialist and the same Sentinel-2 architecture in all student
arms. The field pilot uses previously inspected geography.
[Distillation pilot design](geolifeclef_distillation_pilot_v1.md).

## Distillation pilot progress

The verified source pilot finished on Tesla T4 in 933.33 seconds. It used
2,048 GeoLifeCLEF training surveys in 151 blocks and 384 development surveys in
12 blocks, with 512 species in the source vocabulary. Average sample-F1 for
the same Sentinel-2 student was .24556 with labels, .25588 with the image
teacher and .25885 with the climate-and-soil teacher. All students used 344
updates. The environmental and image teacher scores were .27387 and .24498.
Reading the 2,432 source patches took 874.44 seconds. Verified checkpoints
load into new field classifiers. [Source pilot results](../results/geolifeclef_distillation/source_pilot_v1.json).

The matched field pilot finished on Tesla T4 in 269.07 seconds and reused
the 288 AusPlots and 500 NEON plots in five outer folds and two seeds.

| Cohort | Supervised half | Image teacher half | Climate and soil teacher half | Supervised full |
|---|---:|---:|---:|---:|
| AusPlots | .11724 | .11735 | .11430 | .12596 |
| NEON | .14656 | .13758 | .13869 | .14289 |

At the same half-label budget, the climate-and-soil student scores
.00293 lower on AusPlots and .00786 lower on NEON than supervision alone. Against
full-label supervision, the differences are −.01166 and −.00419, with
descriptive lower bounds −.02648 and −.03320. Both lower bounds are below
the proposed −.005 margin. The pilot leaves the label-saving target unmet.
These estimates describe the previously inspected field cohorts under the
2,048-survey source budget. [Verified field pilot](../results/geolifeclef_distillation/field_pilot_v1.json).

## Distillation scale replication

The completed comparison expands GeoLifeCLEF training to 20,000 surveys in
the same 151 blocks with the same 384 development surveys and 512 species.
Both private source runs return identical weights and predictions. Student
source sample-F1 is .24149 with direct supervision, .29143 with the image
teacher and .29843 with the climate-and-soil teacher.
[Verified source run](../results/geolifeclef_distillation/source_scale_v1.json).

On the same AusPlots and NEON field folds, the climate-and-soil model's
half-label advantage over half-label supervision is +.00183 and −.00303.
The lower bounds are −.00586 and −.01340. Against full-label supervision,
the gaps are −.00940 and −.00248, with lower bounds −.02233 and −.02975.
The joint label-saving target remains unmet. The paired changes in the
equal-budget advantage since the pilot are +.00476 and +.00483, with both
lower bounds below zero. These estimates use previously inspected geography.
[Scale protocol](geolifeclef_distillation_scale_v1.md) ·
[Verified field run](../results/geolifeclef_distillation/field_scale_v1.json).

The next proposed diagnostic tests the three verified source encoders as
frozen features with matched fresh field classifiers. The contrast with
fine-tuning will test whether adapting the encoder changes the value of
distillation at a fixed half-label budget.

## Fresh geography

The pinned field archive provides no new geographic group with verified imagery
after reserving exposed areas. An outcome-blind metadata screen of MIREN v3
found 538 candidate transects in 15 regions. Its public release records years,
and exact visit dates and imagery still need verification.
[Existing field geography](../results/geolifeclef_distillation/confirmation_geography_v1.json) ·
[MIREN preflight](../results/geolifeclef_distillation/miren_metadata_v1.json).

## Previous supervised-transfer question

The earlier GeoLifeCLEF 2025 study tested whether
its Sentinel-2 encoder, pretrained to predict plant species in Europe, improves
species-set predictions in independently held-out regions of Australia's AusPlots
and North America's NEON. The matched comparison uses the same network, target
inputs, inventory labels and adaptation budget for pretrained and randomly
initialized weights. The historical v32 competition score is the source benchmark.
Target performance will be measured separately with paired sample-F1.

The original criterion was a held-out improvement of at least
**0.01 sample-F1 in each dataset**, with simultaneous 95% lower confidence bounds
above zero. The design targets at least 200 distinct assessment plots and
12 spatial groups per dataset, subject to field-record quality, satellite
coverage and geographic independence. Check feasible precision before opening
assessment inventories. Report realized counts, uncertainty and any failed gates.
[Transfer protocol](geolifeclef_transfer_protocol.md) ·
[Target inventory and adaptation design](geolifeclef_target_transfer_v1.md).

## Current transfer work

1. **Source model.** The Sentinel-only port reuses the image CNN and attention
   blocks from one v32 specialist. The first private Kaggle version stopped
   at the fixed 128×128 assertion. Version 2 used the v32 resizing rule and
   confirmed **64×64 at 10 m** across all 2,432 files. On Tesla T4 it fit
   2,048 GeoLifeCLEF surveys and scored **.19608 sample-F1** across 384
   spatial development surveys. The training-frequency baseline scored
   **.18201**. The weights-only checkpoint reproduced its features exactly
   and loaded into a new classifier locally.
   [Initial run](../results/geolifeclef_transfer/source_pilot_attempt1.json) ·
   [Completed source pilot](../results/geolifeclef_transfer/source_pilot.json).
   The larger private run finished eight epochs on Tesla T4 with 20,000
   training and 2,048 development surveys. The fixed epoch-eight export scored
   **.21789 source development sample-F1**, with **.18404** for the frequency
   reference and 2,778 source classes. All 22,048 TIFFs were native 64 × 64
   at 10 m. Local checks reproduced both geographic split hashes and verified
   the downloaded encoder, including identical synthetic activations with two
   fresh target heads. Image reads took 126.64 of 128.28 minutes.
   [Completed scale run](../results/geolifeclef_transfer/source_scale.json).
2. **Field cohorts.** The expanded AusPlots metadata pass identifies **422
   candidate sites in 120 100-km blocks**, from 524 date-eligible sites. These
   sites passed the recorded effort, voucher-linkage metadata and geographic
   screens. Satellite and species-level checks remain.
   [Aggregate AusPlots receipt](../results/geolifeclef_transfer/ausplots_metadata.json).
   The corresponding NEON audit identifies **733 candidate plots across 31
   stations**, after reserving all 16 previously inspected stations. The
   RELEASE-2026 manifest supplied data for 2022–2024 and returned no 2025
   packages. [Aggregate NEON receipt](../results/geolifeclef_transfer/neon_metadata.json).
3. **Spatial feasibility.** Grouping AusPlots by 100-km blocks, NEON by whole
   stations, and joining locations within 20 km leaves **102 and 30 groups**
   respectively. Five metadata-only folds preserve a minimum interfold distance
   of 21.07 km in AusPlots and 22.69 km in NEON.
   [Geographic feasibility receipt](../results/geolifeclef_transfer/geographic_feasibility.json).
   A planning illustration with a .10 standard deviation in paired plot
   differences and .05 within-group correlation gives a .0185 lower-bound
   allowance at 200 plots in 12 balanced groups. The allowance falls to about
   .011 with all metadata candidates. Use development estimates and realized
   group counts to assess precision before freezing the assessment.
   [Precision scenarios](../results/geolifeclef_transfer/precision_planning.json).
4. **Sentinel inputs.** The preflight uses a 640 m window at 10 m resolution
   to match the observed Kaggle source files. Seven matched public scene
   windows expose a 1,000-DN offset discrepancy in the older Earth Search
   archive. Use Collection 1 with agreement between the catalog and GeoTIFF
   scale and offset. The corrected fixed pilot yields **11/12 AusPlots** and
   **5/12 NEON** chips. Five of its NEON visits lack a suitable catalog scene
   and the median image age among the usable NEON chips is 103 days.
   [Offset check](../results/geolifeclef_transfer/earth_search_public_offset_check.json) ·
   [Fixed field pilot](../results/geolifeclef_transfer/imagery_field_r4.json).
   On the same fixed NEON visits, the Microsoft Planetary Computer pilot
   yields **9/12** complete chips within 30 days, with a **3-day** median lag.
   Three matched public acquisitions provide an independent four-band
   check of its processing-baseline offset.
   [Alternate NEON pilot](../results/geolifeclef_transfer/imagery_neon_alternate.json) ·
   [Four-band check](../results/geolifeclef_transfer/alternate_archive_reflectance_probe.json).
5. **Resumable field preparation.** A separate first batch caches **12/12
   AusPlots** and **9/12 NEON** images. One AusPlots site and three NEON plots
   use a later qualified visit. Median acquisition lags are five and 16 days.
   The current combined cache verifies **112/156 AusPlots** and **122/156 NEON**
   images. All contributing scenes are within 30 days for 103 AusPlots images
   and all 122 NEON images. The near-visit shortlist spans 95 and 28 provisional
   20-km groups in the initial cache. The larger Collection 1 AusPlots batch stopped after 44 read
   failures in 60 locations. A second archive recovered 25 of 32 tested sites.
   [Verified field cache](../results/geolifeclef_transfer/field_cache_progress_latest.json) ·
   [Collection 1 interruption](../results/geolifeclef_transfer/ausplots_collection1_batch_interruption.json) ·
   [Alternate archive recovery](../results/geolifeclef_transfer/ausplots_alternate_recovery_300ae5916fb1.json).
   A geographically dispersed follow-up reconstructs eight of ten official
   reference locations. Median per-chip absolute reflectance differences
   range from .015 to .017 in RGB and reach .077 in NIR. The source metadata
   gives an observation year, so this comparison includes differences in
   acquisition timing and processing. Four of 13 independently checked source
   TIFFs mark over 10% of pixels as nodata. The NIR difference remains .075
   when the paired comparison uses only observed source pixels.
   [Batch validation](../results/geolifeclef_transfer/field_cache_batch1_validation.json) ·
   [Source image pairing](../results/geolifeclef_transfer/imagery_source_r2.json) ·
   [Observed-pixel check](../results/geolifeclef_transfer/source_reflectance_valid_pixels.json).
6. **Inventory preparation.** The public schemas confirm AusPlots voucher
   identifiers, standardized scientific names and uncertainty flags, and
   NEON taxon identifiers, record types and identification qualifiers.
   Both providers publish their field data under CC BY 4.0. The checked
   development inputs admit all 40 AusPlots and 37 NEON inventories. In
   AusPlots, an exact published Australian Plant Census match recovered
   1,167 otherwise unnamed vouchers with an unambiguous herbarium entry.
   NEON checks reproduced the selected nested plot visits against 50 pinned
   public files. The remaining unresolved records are retained in a sensitivity.
   [AusPlots schema](../results/geolifeclef_transfer/ausplots_voucher_schema.json) ·
   [NEON schema](../results/geolifeclef_transfer/neon_taxon_schema.json) ·
   [TERN attribution](https://github.com/ternaustralia/ausplotsR) ·
   [NEON data policy](https://data.neonscience.org/data-api/data-use-policy/) ·
   [Development inventory receipt](../results/geolifeclef_transfer/development_inventory_v1.json).
7. **Development pilot.** One private Tesla T4 run completed in 29.98 seconds
   with four spatial folds and two paired seeds in each cohort. Local
   validation reconciled the fold budgets and all published scores from the
   numbered output. The pilot uses previously inspected geographic groups.

   | Cohort | Plots / groups | Pretrained F1 | Random F1 | Frequency F1 | Paired gain | Simultaneous lower bound |
   |---|---:|---:|---:|---:|---:|---:|
   | AusPlots | 40 / 18 | .18620 | .17609 | .14839 | +.01011 | −.00110 |
   | NEON | 37 / 16 | .05034 | .05148 | .04532 | −.00115 | −.00605 |

   Training-vocabulary support covers 24.25% and 5.78% of confirmed occurrence
   entries across the held-out development folds. Report these pilot results
   as an implementation and precision check. The primary test is on separately
   withheld geography. [Verified pilot](../results/geolifeclef_transfer/target_development_v1.json).
8. **Assessment inputs.** The 30-day image cache verifies 348 of 422 candidate
   AusPlots sites and 600 of 733 candidate NEON plots. Excluding all connected
   groups touching eligible prior visits leaves 291 images in 81 geographic
   groups and 500 images in 24 groups. The minimum distances across five
   held-out folds are 21.07 and 22.69 km. The nearest eligible prior visits
   are 31.20 and 60.16 km away. Confirmed species inventories admit 288 and
   500 plots in the same 81 and 24 groups. Three AusPlots inventories have no
   confirmed species. Reproduce the NEON nested survey screen with 142 public
   files. The pilot-based lower-bound allowances before inventory attrition
   are about .00448 and .00322 sample-F1. These estimates are conditional on
   the development differences and the observed geographic concentration.
   [Frozen assessment inputs](../results/geolifeclef_transfer/assessment_input_v1.json) ·
   [Precision calculation](../results/geolifeclef_transfer/assessment_precision_v1.json) ·
   [Assessment inventory](../results/geolifeclef_transfer/assessment_inventory_v1.json).
9. **Primary assessment.** Kaggle completed 60 matched model fits on a Tesla
   T4 in 315.69 seconds. Both cohorts pass geographic and inventory admission.
   The joint primary criterion fails. AusPlots misses the .01 effect threshold
   and has a negative lower bound. The NEON mean exceeds .01 while its lower
   bound remains slightly below zero. Reconciled scores follow.

   | Cohort | Plots / groups | Pretrained F1 | Random F1 | Frequency F1 | Paired gain | Simultaneous lower bound |
   |---|---:|---:|---:|---:|---:|---:|
   | AusPlots | 288 / 81 | .11701 | .11456 | .08368 | +.00245 | −.00749 |
   | NEON | 500 / 24 | .14985 | .13547 | .07250 | +.01438 | −.00027 |

   Adaptation vocabularies cover 47.11% and 40.23% of confirmed held-out
   occurrences. Masking predictions compatible with unresolved records yields
   gains of .00238 and .02090 with lower bounds −.01237 and −.00341. Restricting
   AusPlots to the archive shared by both cohorts yields .00398 with a lower
   bound of −.00673. The realized differences between each estimate and its
   lower bound exceed the small pilot's planning allowances. The evidence
   supports reporting cohort-specific estimates for agreement with field
   records. [Verified primary assessment](../results/geolifeclef_transfer/target_assessment_v1.json).

10. **Secondary diagnostics.** The identical private notebook on nmavros
    completed in 223.27 seconds. The matched schedules and numbered outputs
    were verified on the same held-out plots.

    | Scenario | AusPlots F1 gain / lower bound | NEON F1 gain / lower bound |
    |---|---:|---:|
    | Frozen encoder | +.00667 / −.00588 | +.01193 / −.01239 |
    | Half of adaptation labels | +.00220 / −.00486 | +.01291 / −.00204 |

    Both scenarios favor pretraining on average, with larger gains in NEON.
    All four lower bounds are below zero. Treat these comparisons as
    descriptive evidence. Any new confirmatory comparison needs fresh
    held-out geography and a design fixed before outcome access.
    [Verified diagnostics](../results/geolifeclef_transfer/target_diagnostics_v1.json).

## Completed GeoLifeCLEF and reliability work

The project contains a working multimodal GeoLifeCLEF pipeline, archived scored
models, presence-only training components, species-set decoding/calibration and
spatially structured evaluation. The best recorded competition model remains
v32: **.24225 public / .21514 private**, against the recorded winning private
score **.23021**. It is a substantial engineering foundation, but no benchmark
victory or proof that improvement is impossible has been established.

The research extends this into fixed-policy reliability and ecological-service
evaluation. R1 runs six neural fits; decision-alignment studies and E1/E2/E3 add
strong controls, source/spatial comparisons and ecological-service tests.
Several intended claims fail: regional safeguards, the rare-service target and
universal learned-versus-scalar confidence superiority are unsupported. These
failures identify limits of the initial proposals and remain useful evidence.

The released SAGE MLP has a verified CPU/T4 inference bridge to NEON inputs.
Published-output reproduction excludes a failing ResNet path. Field evaluation
does not pass its admission rule: the original 65-cell/10-site result, separately
corrected 77/11 morphospecies replay, and final A3u 33/6 contract all remain below
100 cells/12 sites. Previously omitted join handling and later uncertainty
corrections are disclosed; E4's original failed primary is preserved.

## What we have learned about measurement

T1 runs 60 controlled taxonomic-censoring settings with fixed predictions.
Approximately 98.3–98.4% known class labels coexist with about 26% hidden positive
occurrences at the moderate setting. Its declared spatial criterion fails and
no policy point ordering reverses. Separate diagnostics identify 268 nonempty
recorded inventories receiving false perfect scores after censoring under the
empty/empty-one convention. Simulator-supported genus constraints tighten ranges;
their field applicability is not established.

A1/A2/A3/A3u audit taxonomy, current records, history and explicit aliases. On
the same 77 cells, stricter uncertainty masks raise observed F1 by **.026839**
without changing predictions or confirmed positives. Explicit synonym links
recover **123 supported modeled cell–species presences**. These are label/score
contract effects, not predictive accuracy gains or biological species discovery.

T2 adds **100 CPU query trajectories / 700 checkpoints**. Its 25% practical
criterion fails because local support controls already saturate. Predeclared
secondary costs to identify a practical finite-cohort ordering use **27.7% fewer
median shared queries** and **39.5% fewer local queries** than the best tested
controls. These are conditional synthetic query costs, not measured taxonomist
time. Focused comparison queries can cover fewer countries and recover fewer
rare labels than broader inventory-oriented queries.

## Latest linkage/cost study

T3 completes **360 CPU trajectories / 2,520 checkpoints** with 417 passing tests.
All wrong-link scenarios preserve each cell's true hidden inventory. At 1%/5%
nominal membership error, every unchecked trajectory has a reported range that
excludes the true contrast at some checkpoint; no wrong point ordering is
observed. Ideal audited procedures preserve validity, at an explicit cost.

The declared reference criterion fails: paired acquisition improves mean cost
only 9.34% / 7.71% against the strongest matched shared-query control, below the
10% target. At the assumed audit price .1, verified comparison-focused sharing
is 66.3% / 56.2% cheaper than the best local reference; this advantage disappears
at higher prices. Checking only comparison members and choosing a representative
among them changes the cost frontier, while leaving other inventories unresolved.
These are conditional simulator findings, not measured field error rates or time.
See [T3 results and figure](linkage_robustness_t3_results.md). T2/T3 failed criteria
are preserved; no new general-method success is claimed.

## Evidence for a paper on ecological model evaluation

The [T4 stronger-baseline package](adaptive_baselines_t4_results.md) is now
completed: **300 executed CPU trajectories / 360 priced paths**, six generic
controls, zero fits/inference/GPU jobs. It establishes that equal-quota static
paired width is ordinary width restricted to the same verification scope up to
a constant. That closes the standalone score-novelty branch. Canonical static
first-ordering costs exactly match all 60 repriced saved T3 paired costs.

Generic learned-cost adaptation reduces mean charged cost **4.25–9.03%** against
the per-mask best static reference and is cheaper on every mask. The frozen 10%
gate nevertheless fails in all four nonzero-error/price strata. Width updates
help, but learning the mismatch forecast adds little consistent value; simpler
adaptive controls are competitive. No new algorithm or published-method
superiority follows. **426 tests**, 288 independent dense prefixes, 108 batch
choices and 720 cost endpoints validate the implementation, not external truth.

The existing reliability manuscript studies **observation contracts and
verification costs in ecological model evaluation**. It quantifies how apparent
quality, policy ordering and verification effort depend on which labels are
known and what a query reveals. This evidence can inform the interpretation
of field inventories in the transfer study.

Active testing, paired model selection, linkage-error propagation and performance
partial identification already have prior art. The current static heuristic is
mathematically redundant with a matched generic baseline; it cannot anchor a
new-method claim in this setting. Neither the adaptive controls nor elementary
bounds establish new theory.
The empirical combination still requires careful novelty review and replication.
See the [claim matrix](paper_claim_evidence_matrix.md) and
[T2 prior-work review](taxonomic_verification_t2_prior_work.md).

I consider a paper a plausible outcome of this thesis, but a strong submission
is not yet earned by the experiment count. Its credibility must come from a
precise contribution, fair comparisons, realistic assumptions, robustness and
adequate validation. No acceptance or venue-level guarantee follows here.

## New model and survey-contributor evidence

T5 uses a shared taxonomic universe and the same known labels for the MLP and
two additional verified SAGE prediction settings. It covers all 5,251 cells
and three distinct contributing survey inventories within that cohort. At
moderate synthetic censoring about 98% of class pairs stay known while 26% of
positive occurrences disappear. Known-only F1 increases for the original MLP
under the empty=1 convention, decreases for both additional models and
decreases for all three under empty=0. The VegBank rarity-weighted masks
reverse the small MLP–DeepSDM point ordering in all ten repetitions.
[T5 results](observation_replication_t5_results.md).

T6 carries the same unknown species labels into the scores of both models.
Compared with subtracting separate score ranges, this reduces mean width by
59.3% and identifies a practical order in 80/240 evaluated cases versus 0/240.
All ten VegBank reversals remain indeterminate under the shared inventory.
This is a finite-cohort result under binary completion and correct known
labels. Existing work gives sharp F1 comparison bounds for binary classifiers
after disagreement labeling. In this thesis the ecological estimand is mean
per-cell species-set F1 and arbitrary species can be unresolved.
[T6 results](paired_completion_t6_results.md) ·
[Related F1 work](https://arxiv.org/abs/2611.01712).

T5 also replays six shared verification controls and two local controls. At
5% nominal link error, an audit price of .1 saves 38.6–67.2% across the six
model/cohort settings at the same .002 target width. Raising the price to .5
makes AEKOS 10.7% costlier than local identification. Unchecked propagation
excludes the benchmark contrast in all 48 paths at some checkpoint. Ideal
paid audits preserve the tested endpoint validity. These are normalized
synthetic costs.

In a separate imperfect-audit replay, double review reduces benchmark
exclusions from 74/80 to 44/80 noisy paths. All first endpoints retain the
benchmark. Reviewers who share errors give a smaller benefit, and the higher
assumed audit price increases cost relative to local identification.
[Imperfect-audit results](imperfect_audit_results.md).

## Pending work on the reliability manuscript

The draft leads with the effect of unresolved species on **which ecological
model comparisons the observations support**. The charged verification results
and the NEON taxonomy audit explain how that uncertainty arises and what resolving
it could cost. Preserve the earlier failed primary criteria and the exploratory
status of T6.

Within-benchmark replication is complete. The outcome-blinded AusPlots follow-up
checks 151 visits against both released presence-only training grids. The
combined record, region and >1 km screen leaves 87 sites across 84 input cells
and 45 blocks. A second model passes its prediction reference, and 44 of 52
features reproduce exactly on fixed released rows. The eight Human Footprint
components still require the original archive. The species-level observation
contract, external score comparison and measured verification effort remain
open. An exact metadata join on 29 November finds that GeoLifeCLEF transfer
read outcomes at 64 of the 87 candidate SAGE sites, including the exact
earliest screened visit at 53. Reserve that exposure in any later SAGE
assessment design. [AusPlots follow-up](ausplots_followup_results.md) ·
[Transfer overlap receipt](../results/geolifeclef_transfer/transfer_sage_ausplots_overlap_v1.json) ·
[Next evidence packages](next_experiment_budget.md).
