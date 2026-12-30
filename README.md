# GeoLifeCLEF Risk-Aware SDM

MSc thesis research on plant-community prediction from satellite imagery.
All five original stages of the [field paper plan](docs/geolifeclef_field_paper_plan.md)
are complete. The 288 AusPlots and 500 NEON plots served development.
The independent test used 204 held-out US wetland sites.

**Field sampling — 31 December 2026.** Expanding the training vocabulary
reduced plot F1 in [Experiment 1](docs/geolifeclef_fewshot_v1_results.md).
With half the inventories, [Experiment 2A](docs/geolifeclef_sampling_v1_results.md)
found that balancing the number of plots across geographic groups increased
training coverage by 1.915 and 2.284 percentage points over proportional
sampling. In [Experiment 2B](docs/geolifeclef_sampling_transfer_v1_results.md)
the supervised Sentinel-2 model gained 0.00668 and 0.00074 sample-F1.
Both intervals include zero. Neither cohort reached the 0.01 target.
In [Experiment 3](docs/geolifeclef_neon_area_v1_results.md), allocating
two hectares across 100 NEON locations instead of 50 raised supervised F1
from 0.12161 to 0.14071 at equal update counts. The paired 95% interval
was [+0.009997, +0.028671]. This passed the development criterion.
In [Experiment 4](docs/geolifeclef_nwca_v1_results.md), the supervised
gain on the independent EPA wetland sample was +0.002567
[−0.001496, +0.006541]. The +0.01 target did not replicate. Broader
sampling raised classifier eligibility by 9.78 percentage points.
The secondary distance rule gained 0.016129 F1.
In the exploratory [Experiment 5A](docs/geolifeclef_area_interaction_v1_results.md),
wider sampling benefited the distance rule by 0.013562 F1 more than the
supervised model on wetlands. The difference on NEON was inconclusive.
In [Experiment 5B](docs/geolifeclef_area_seeds_v1_results.md), all five
training seeds met the supervised target on NEON and none met it on
wetlands. Mean gains were +0.015782 and +0.003941. The distance rule
retained its advantage in wetland gains. The adjusted interval for
the difference between studies included zero.
In [Experiment 5C](docs/geolifeclef_area_hybrid_v1_results.md), the
equal-weight hybrid trailed the distance rule on mean F1 in both
layouts on both datasets. The losses were clear on wetlands and
uncertain on NEON. Using the correct site's neural list improved
the hybrid over a control using other sites' predictions.

**Distillation — 30 November 2026.** At 20,000 GeoLifeCLEF fitting surveys,
the climate-and-soil student scores .29843 source development F1, compared
with .24149 for direct supervision. In the reused field cohorts, its gain
at the same half-label budget is .00183 on AusPlots and −.00303 on NEON.
The joint label-saving target remains unmet.
[Scale comparison](docs/geolifeclef_distillation_scale_v1.md) ·
[2,048-survey pilot](docs/geolifeclef_distillation_pilot_v1.md).

The preceding supervised transfer comparison finished
on Kaggle with 288 AusPlots and 500 NEON plots in independent held-out groups.
GeoLifeCLEF pretraining improves mean sample-F1 by .00245 and .01438,
respectively. Both simultaneous lower bounds are below zero, and the joint
primary criterion fails. The verified source checkpoint scores .21789 on
2,048 GeoLifeCLEF development surveys against .18404 for the frequency control.
[Thesis goals and progress](docs/thesis_paper_status.md) ·
[Target adaptation design](docs/geolifeclef_target_transfer_v1.md) ·
[Primary assessment receipt](results/geolifeclef_transfer/target_assessment_v1.json).

## What we have achieved

| Work | Completed evidence | Interpretation |
|---|---|---|
| GeoLifeCLEF competition | Best official v32: **0.24225 public / 0.21514 private**; recorded winning private target **0.23021** | Real gains and failed successors are preserved. Remaining private-score gap .01507; no benchmark victory claimed |
| R1 and decision alignment | Six neural fits; confidence/metadata, fixed-decoder and regional diagnostics | The geographic safeguard fails; stronger decision-aligned controls narrow learned gains |
| Locked E1 | 5,251 assessment cells, 73 blocks; rare-service gain +0.536 percentage points versus +3-point target | The proposed ecological constraint fails its primary target |
| E2 / E3 | Eight ranking procedures reject corrections; 654-cell larger-plot confirmation fails joint superiority | Magnitude fit and selective utility differ; comparator ordering changes across domains |
| NEON E4 | Verified MLP CPU/T4 inference; 163 evaluated cells. Original contract admits 65 cells/10 sites; corrected morphospecies replay 77/11, below 100/12 | Scientific admission fails. Corrections do not turn consumed outcomes into fresh confirmation |
| Taxonomic study T1 | **60 mask settings**, fixed predictions, 5,251 consumed cells, zero new backbone fits | About 98.3–98.4% known class labels coexist with ~26% hidden positive occurrences at nominal 20% censoring. Statistical criterion fails; no policy ordering reverses |
| Taxonomy audit A1 | **93,698 dictionary entries / 94 verified pages**, 44,721 cell–genus metadata screens | Accepted-name links, parent candidates and unresolved concepts are distinguished. Field-level genus guarantees remain unestablished |
| A2 selected-record audit | Six linked history records; eight component controls; unchanged predictions/positive labels | Conservative uncertainty masks reduce eligible cells 77→31 while known-label F1 rises +.026839 on the same 77 cells; this is an observation-contract effect |
| A3 / A3u exact synonyms and uncertainty guard | 553 dictionary links; **123 additional modeled cell–species presences**; alias uncertainty propagated conservatively | Original A3 admits 34 cells; guarded A3u admits **33 cells / six sites**, still below the original field rule; no model is retrained |
| Verification-cost study T2 | **100 CPU query trajectories**, 700 checkpoints, identical censored records under shared/local costs | Frozen 25% criterion fails through local-control saturation. Predeclared secondary ordering costs fall 27.7% / 39.5% versus the best tested controls, conditional on the synthetic contract |
| Linkage/cost robustness T3 | **360 CPU trajectories**, 2,520 checkpoints, 1,440 price evaluations; invariant recorded inventories | Unchecked links invalidate ranges under synthetic errors. Ideal audits preserve validity; sharing savings depend on audit price/scope. Reference criterion fails: 9.34% / 7.71% versus strongest matched shared control, below 10% |
| Matched adaptive controls T4 | **300 executed CPU trajectories / 360 priced paths**, six controls, 30 score-equivalence cases | Static paired width is ordinary scope-restricted width up to a constant. Generic adaptation reduces mean charged costs 4.25–9.03% versus best static controls; the 10% gate fails. No new acquisition algorithm is established |

T1 separately diagnoses 268 nonempty recorded inventories receiving apparent
perfect scores after censoring under empty/empty F1 = one. Retaining the
simulator's positive-genus information narrows completion ranges by 64–66% at
the moderate dose. These are **post-hoc, synthetic findings**; the constraints
are not automatically valid for real NEON observations.

## GeoLifeCLEF transfer

The field models share the Sentinel-2 inputs, architecture, fresh target
classifier and training budget. The comparison changes the encoder's initial
weights. Each cohort uses five geographically disjoint assessment folds.
[Verified results and limitations](docs/thesis_paper_status.md#current-transfer-work).

## Completed and pending reliability studies

- **T5** reuses three verified model settings and three survey contributors
  within SAGE. At nominal 20% genus censoring, roughly 98% of eligible
  class pairs remain known while 26% of recorded positives are hidden.
  Known-only F1 can rise or fall across fixed model predictions. One small
  MLP–DeepSDM ordering reverses in ten VegBank censoring masks.
  [T5 results](docs/observation_replication_t5_results.md).
- **T6** scores both models against the same possible per-cell inventory.
  Mean F1 contrast ranges narrow by 59.3%. A practical ordering is identified
  in 80/240 cases versus 0/240 when separate bounds are subtracted. Both
  orderings remain feasible for all ten reversed VegBank examples.
  [T6 results](docs/paired_completion_t6_results.md).
- **AusPlots follow-up** reproduces 44 of 52 environmental inputs and verifies a
  second released SAGE model. Record and spatial checks leave 87 candidate sites
  in 45 blocks. The remaining eight Human Footprint inputs and species-level
  inventory checks are needed for field confirmation.
  [Follow-up results](docs/ausplots_followup_results.md) ·
  [Initial metadata audit](docs/ausplots_metadata_audit_results.md) ·
  [Thesis status](docs/thesis_paper_status.md).
- **Imperfect verification** replays 200 trajectories with single and double
  review, abstention and correlated errors. Double review reduces later range
  exclusions, with cost depending on the price of an audit.
  [Sensitivity results](docs/imperfect_audit_results.md).

## Research reports and evidence

- [Claim/evidence matrix](docs/paper_claim_evidence_matrix.md),
  [methods/results draft](docs/paper_methods_results_draft.md) and
  [working outline](docs/paper_outline_working.md).
- [T4 matched adaptive-control results and figure](docs/adaptive_baselines_t4_results.md)
  and [frozen protocol](docs/adaptive_baselines_t4_protocol.md).
- [T1 results and figure](docs/taxonomic_resolution_t1_results.md),
  [frozen protocol](docs/taxonomic_resolution_t1_protocol.md) and
  [post-hoc diagnosis](docs/taxonomic_resolution_t1_posthoc.md).
- [T3 linkage/cost results and figure](docs/linkage_robustness_t3_results.md),
  [frozen protocol](docs/linkage_robustness_t3_protocol.md) and
  [overall paper-readiness assessment](docs/thesis_paper_status.md).
- [T2 verification-cost results and figure](docs/taxonomic_verification_t2_results.md),
  [frozen protocol](docs/taxonomic_verification_t2_protocol.md) and
  [active-comparison positioning](docs/taxonomic_verification_t2_prior_work.md).
- [A1 taxonomy audit](docs/neon_taxonomy_a1.md) and
  [evaluation prior work](docs/taxonomic_evaluation_prior_work.md).
- [A2/A3 results and figure](docs/neon_taxonomy_a2_a3_results.md),
  [A2 protocol](docs/neon_taxonomy_a2_protocol.md),
  [A3 protocol](docs/neon_taxonomy_a3_protocol.md),
  [A3u uncertainty guard](docs/neon_taxonomy_a3u_protocol.md) and
  [completed T2 results](docs/taxonomic_verification_t2_results.md).
- [E1](docs/external_reliability_e1_results.md),
  [E2](docs/ranking_study_e2_results.md),
  [E3](docs/confirmation_e3_results.md),
  [E4](docs/confirmation_e4_results.md), and
  [MLP/reference engineering](docs/neon_bridge_status.md).
- [Next steps and compute budget](docs/next_experiment_budget.md),
  [results index](results/README.md), and
  [competition-score registry](results/experiment_registry.json).

Protocols, source snapshots and hash manifests preserve each study's actual
analysis role. Identification ranges are not statistical confidence intervals.
Recorded benchmark labels are not perfect occupancy truth; original backbone
training support limits independence claims.

## Installation and tests

The current snapshot passes **all 426 local tests**, including artifact-backed
checks after restoring the documented inputs, plus independent A2/A3/A3u/T2/T3/T4
validation. T4 independently checks 288 dense stopping prefixes, 108 batch choices
and 720 charged-operation endpoints, including the score-equivalence/repricing
audit. T3 independently checks 108 dense checkpoints, 240 primary stopping
prefixes, 720 charged-operation endpoints and 12 acquisition orders. T2 independently reconstructs 60 dense checkpoints, 20 acquisition
orders and 400 stopping-boundary prefixes; see the [T2 report](docs/taxonomic_verification_t2_results.md).
Earlier checks are preserved in the [A2/A3 release report](docs/taxonomy_audits_validation_2026_11_19.md)
and [reproduction/portability report](docs/reproduction_validation_2026_11_17.md).

Use **Python 3.12** for research. The original competition package supports
Python 3.10–3.12; research plotting dependencies require >=3.11.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,research]"
pytest -q
```

The CPU numerical environment is recorded in
[`configs/external_reliability_e1_environment.txt`](configs/external_reliability_e1_environment.txt).
See individual protocols for input versions, weights, calibration roles, GPU
reference tolerances and targeted validation. Tests include synthetic cases and
artifact-backed competition checks. The full suite additionally needs the
documented competition metadata/species cache; the legacy v23 control fixture
can be restored without a download using
`python scripts/restore_legacy_test_control.py`. Add `--competition-root data/raw`
to mirror downloaded, extracted official metadata and derive the PA species
vocabulary in the legacy fixture paths. The committed consumed-ID union
has explicit provenance and replaces unavailable per-version CSVs only where
their union is needed. Full study reproduction requires its documented inputs.

## Data access and reproduction

Keep credentials outside Git. Competition downloads require Kaggle access and
acceptance of the [GeoLifeCLEF 2025 rules](https://www.kaggle.com/competitions/geolifeclef-2025/rules).
NEON uses its own account/API token where required by the download service.
Neither key belongs in notebooks, reports or committed files.

```bash
python scripts/download_data.py --list-only
python scripts/download_data.py --dry-run
python scripts/download_data.py
```

Research entry points include `scripts/run_external_e1.py`,
`scripts/study_ranking_e2.py`, `scripts/run_confirmation_e3.py`,
`scripts/run_neon_e4.py`, `scripts/run_taxonomic_resolution_t1.py` and
`scripts/audit_neon_taxonomy_contract.py`, `scripts/run_neon_taxonomy_a2.py`,
`scripts/run_neon_taxonomy_a3.py`, `scripts/run_neon_taxonomy_a3u.py` and
`scripts/run_taxonomic_verification_t2.py`, `scripts/run_linkage_robustness_t3.py`
and `scripts/run_adaptive_baselines_t4.py`. Read each
protocol and CLI help first.
Completed frozen phases refuse overwrites. Restoring inputs requires the original
sources; a hash manifest does not include ignored local data.

Original sources include [SAGE](https://arxiv.org/abs/2609.31082),
[NEON plant presence and percent cover](https://data.neonscience.org/data-products/DP1.10058.001/RELEASE-2026),
and GeoLifeCLEF. Follow source attribution and usage terms. Large data, model
checkpoints and working caches remain ignored; compact scientific results and
reproducibility snapshots are public.

## Competition pipeline

The multimodal pipeline supports Landsat, bioclimatic and Sentinel inputs,
presence-only training, spatial validation and calibration-only set selection.
V32 remains the best scored model. V33 was unchanged at submission; v34 regressed.
The v35 full-set attention notebook has local validation but **no recorded new
official score**. Current work is the separate thesis reliability/audit program.

```bash
python scripts/audit_data.py --data-root data/raw
python scripts/train.py --config configs/frequency.yaml
python scripts/train.py --config configs/landsat_tcn.yaml
python scripts/evaluate.py --checkpoint artifacts/landsat_tcn/best.pt --split data/processed/val.npz
```

Research docs describe scientific progress, limitations and plans. Machine-local
agent instructions, chat handoffs and assistant worklogs stay local and are
excluded from the public repository. The active documentation is this README,
the evidence matrix, next-step budget and linked results.

## Layout

`src/geolifeclef/`: reusable methods; `scripts/`: entry points; `tests/`: checks;
`configs/`: study settings; `docs/`: research protocols/reports; `results/`:
compact evidence; `notebooks/`: competition and private-inference workflows.
