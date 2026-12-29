# Few training records, geographic coverage and plant inventory prediction

**Experiment 1 · 29 December 2026 · Development analysis of the user's Kaggle run**

The original rule gives the strongest sample-F1 among the four primary methods
in both datasets. Allowing every species recorded in the training subset nearly
doubles the fraction of held-out records eligible for prediction, yet lowers
sample-F1. Image prototypes identify more species across the evaluation as a
whole, at a large cost to individual plot inventories. Most of their gain in
macro-F1 comes from species recorded on **3–9 plots** in the respective dataset.

The distinction that matters for field sampling is between **having a training
record**, **retrieving that species at the right plot**, and **retaining the
other correct predictions in a fixed-length list**. Each can be measured here.
The results support a study of sampling and evaluation. They do not establish
a model improvement or generalization to fresh regions.

[Design](geolifeclef_fewshot_v1.md) · [Run record](geolifeclef_fewshot_v1_run.md) · [Verified scores](../results/geolifeclef_fewshot/field_v1.json) · [Paired comparisons](../results/geolifeclef_fewshot/paired_comparisons.csv) · [Support strata](../results/geolifeclef_fewshot/training_support.csv) · [Macro-F1 contributions](../results/geolifeclef_fewshot/macro_by_frequency.csv)

## 1. What was verified

The user's [private version 1](https://www.kaggle.com/code/nmavros/notebookc5103ef6b8)
ran on a Tesla T4 in 176.87 notebook seconds. The downloaded code cell matches
the local source exactly. Kaggle reported the two intended private inputs and
no competition input. The runner checks the numeric packages, policy and
20,000-survey source checkpoint by digest. The local verification checked
the original design hash, both output digests, the 140 rank matrices and
the reported training budgets, list rules and scores. All 1,576 baseline
plot–seed lists matched the earlier supervised half-budget run in order.
The 1,576 lists represent 788 plots evaluated twice. No model was refitted
during this audit.

**Execution deviation.** Kaggle had Internet enabled. The design required
it off. The source reads the mounted inputs and contains no data download
step. The provenance receipt retains `offline_requirement_met=false`.
The successful numerical verification cannot certify an offline session.

| Field data | Plots | Geographic groups | Recorded taxa | Plot–taxon records | Predictions per plot | Fits | Updates |
|---|---:|---:|---:|---:|---:|---:|---:|
| AusPlots | 288 | 81 | 3,027 | 10,760 | 34–37 | 30 | 3,000 |
| NEON | 500 | 24 | 1,936 | 15,545 | 22–27 | 30 | 5,400 |

Each dataset uses five spatial folds, a single stratified half of the training
pool per fold (base subset seed 821971 plus fold index) and two matched adaptation seeds (20261129,
20261130). Each fold and seed trains three heads for 20 epochs from the same
directly supervised Sentinel-2 encoder. Four other rules reuse these fits.
The training median inventory size sets K for all seven lists in each fold.
All confirmed held-out occurrences count, including species with no training
record. The plots and splits were inspected in the [scale study](geolifeclef_distillation_scale_v1.md).
All results are conditional on these fits, subsets and previously inspected data.

## 2. Original decision and additional uncertainty checks

Sample-F1 at a plot with R confirmed species, H hits and K predictions is
2H/(R + K). The target was a mean gain of **at least 0.01** and a **positive
simultaneous lower bound in each dataset** for a given candidate. The original
analysis averages paired differences over seeds at each plot, then resamples
whole geographic groups with replacement 10,000 times, weighting plots equally
in the resampled set. The one-sided lower tail is 0.05/6 for three candidates
and two datasets. **None of the three candidates passes.** All six mean
differences are negative. A negative lower bound alone would not demonstrate harm.

Baseline requires three fitting plots across at least two groups. Expanded
trains and decodes all observed training species. Prototype ranks them by
similarity to their mean image features. Hybrid replaces the last 10% of
the baseline list, rounded down, using prototype rankings for observed
species excluded by Baseline. The other three rows per dataset are controls.
Restricted uses the expanded fit with the original eligible labels. Three
plots drops the two-group requirement. Frequency hybrid uses training
frequency for the same number of replacements as Hybrid.

Macro-F1 averages species F1 over all recorded taxa after pooling out-of-fold
predictions separately by seed, then averages seeds. It is secondary. Only the
last column below uses the planned inference. Pointwise intervals are additional
two-sided percentile intervals for differences from Baseline. Scores and
differences are rounded independently.

| Data | Rule | Sample-F1 | Macro-F1 | Δ sample-F1 | Pointwise 95% CI for Δ | Planned lower bound |
|---|---|---:|---:|---:|---:|---:|
| AusPlots | Baseline | 0.11367 | 0.01401 | — | — | — |
| AusPlots | Expanded | 0.10319 | 0.01388 | −0.01047 | [−0.01838, −0.00200] | −0.02031 |
| AusPlots | Prototype | 0.05263 | 0.02176 | −0.06104 | [−0.07604, −0.04693] | −0.07939 |
| AusPlots | Hybrid | 0.11079 | 0.01583 | −0.00288 | [−0.00477, −0.00104] | −0.00513 |
| AusPlots | Three plots | 0.11684 | 0.01599 | +0.00317 | [−0.00280, +0.00962] | — |
| AusPlots | Restricted | 0.10520 | 0.01134 | −0.00846 | [−0.01560, −0.00054] | — |
| AusPlots | Frequency hybrid | 0.10669 | 0.01367 | −0.00697 | [−0.00901, −0.00511] | — |
| NEON | Baseline | 0.15061 | 0.01787 | — | — | — |
| NEON | Expanded | 0.11340 | 0.01680 | −0.03721 | [−0.06339, −0.01615] | −0.07065 |
| NEON | Prototype | 0.06245 | 0.02146 | −0.08816 | [−0.12880, −0.05342] | −0.13834 |
| NEON | Hybrid | 0.14470 | 0.01897 | −0.00591 | [−0.00974, −0.00313] | −0.01067 |
| NEON | Three plots | 0.12928 | 0.01948 | −0.02133 | [−0.04074, −0.00522] | — |
| NEON | Restricted | 0.13526 | 0.01538 | −0.01536 | [−0.03029, −0.00004] | — |
| NEON | Frequency hybrid | 0.14273 | 0.01709 | −0.00789 | [−0.01174, −0.00472] | — |

![Sample-F1 differences, planned bounds and changes in confirmed hits](../results/geolifeclef_fewshot/field_v1.png)

### Robustness of the six comparisons

The follow-up analysis uses 100,000 paired, whole-group draws per dataset
(seeds 20261229 and 20261230) with identical weights for all rules in a draw.
The table reports two-sided Bonferroni percentile intervals with tail 0.05/12
and, separately, approximate two-sided cluster t tests with Holm correction
over the six primary contrasts. Delete-one ranges omit one evaluation group
at a time without refitting. Wins, ties and losses refer to the seed-averaged
plot difference.

| Data | Candidate | Family 95% CI for Δ | Holm p | Δ by seed | Delete-one range | Win/tie/loss |
|---|---|---:|---:|---:|---:|---:|
| AusPlots | Expanded | [−0.02109, +0.00107] | 0.0143 | −0.01091, −0.01004 | [−0.01210, −0.00839] | 90/67/131 |
| AusPlots | Prototype | [−0.08140, −0.04246] | 3.13e-11 | −0.05936, −0.06271 | [−0.06403, −0.05844] | 34/39/215 |
| AusPlots | Hybrid | [−0.00542, −0.00037] | 0.0113 | −0.00302, −0.00275 | [−0.00333, −0.00247] | 29/183/76 |
| NEON | Expanded | [−0.07411, −0.01069] | 0.0131 | −0.02514, −0.04929 | [−0.04225, −0.02841] | 89/143/268 |
| NEON | Prototype | [−0.14438, −0.04368] | 0.000906 | −0.08802, −0.08830 | [−0.09801, −0.07389] | 32/104/364 |
| NEON | Hybrid | [−0.01125, −0.00256] | 0.0113 | −0.00547, −0.00635 | [−0.00657, −0.00439] | 27/326/147 |

For G groups and N plots, the squared standard error of the paired mean D
in the t check is G/(G−1) × Σ(Sg − ng D)²/N², using the sum Sg and size ng
in each group and G−1 degrees of freedom. Five family intervals lie strictly
below zero. Expanded on AusPlots crosses zero with this bootstrap, despite
the small adjusted t-test p. Evidence of a loss in that comparison depends on
the procedure. The original practical decision is unchanged.

All six effects remain negative under either seed, omission of any one
evaluation group, equal weighting of groups, stratification by available
imagery provider and the unresolved-identification sensitivity below. The
largest groups contain 17 and 54 plots. The size concentration measure
N²/Σng² is 49.3 and 18.0 groups. Dependence across groups, overlapping
training pools and only 24 NEON groups limit inference. The bootstrap does
not estimate variation from new source training, new half samples or fresh
regions. Folds, seeds, plot–species pairs and overlapping lists are not
independent replicates. All further intervals are pointwise exploratory
95% intervals unless specified. The expanded analyses do not alter the
original decision rule.

## 3. Which species are recovered?

**Training support** is computed separately in each outer fold using the
fitted half only. A species may change categories across folds. **Cohort
frequency** uses the complete 288 or 500 inventories retrospectively for
scoring. Neither quantity identifies range size, abundance or conservation
status. No cohort-wide frequency was used for fitting or ranking.

| Data | Unseen | 1–2 fitting plots | ≥3 in one group | 3–9 in ≥2 groups | ≥10 in ≥2 groups |
|---|---:|---:|---:|---:|---:|
| AusPlots records | 3,974 | 2,940 | 171 | 2,853 | 822 |
| NEON records | 5,892 | 2,371 | 1,869 | 2,148 | 3,265 |

Recall below divides confirmed hits by records in each column. Every method
has zero recall on unseen species by construction. The [full table](../results/geolifeclef_fewshot/training_support.csv)
includes Restricted and the zero strata. Fractional counts throughout are
means over the two adaptation seeds.

| Data | Rule | 1–2 plots (%) | ≥3 in one group (%) | 3–9 in ≥2 groups (%) | ≥10 in ≥2 groups (%) |
|---|---|---:|---:|---:|---:|
| AusPlots | Baseline | 0.00 | 0.00 | 24.73 | 55.60 |
| AusPlots | Expanded | 1.45 | 24.56 | 17.88 | 55.47 |
| AusPlots | Prototype | 7.57 | 25.15 | 8.53 | 4.87 |
| AusPlots | Hybrid | 1.43 | 2.34 | 22.61 | 53.89 |
| AusPlots | Three plots | 0.00 | 26.90 | 24.92 | 54.38 |
| AusPlots | Frequency hybrid | 0.00 | 2.34 | 22.61 | 53.89 |
| NEON | Baseline | 0.00 | 0.00 | 17.53 | 51.30 |
| NEON | Expanded | 0.23 | 9.58 | 7.68 | 36.42 |
| NEON | Prototype | 5.42 | 9.84 | 9.08 | 11.59 |
| NEON | Hybrid | 0.72 | 0.83 | 15.36 | 49.19 |
| NEON | Three plots | 0.00 | 13.56 | 9.03 | 40.23 |
| NEON | Frequency hybrid | 0.00 | 0.11 | 15.36 | 49.19 |

### Species supported by one or two fitting plots

| Data | Rule | Hits / predictions | Precision | Recall 95% CI (%) | Distinct taxa hit by seed | Groups with hits in either seed / groups with records |
|---|---|---:|---:|---:|---:|---:|
| AusPlots | Expanded | 42.5 / 1,300 | 3.27% | [0.80, 2.20] | 31 / 33 | 24 / 81 |
| AusPlots | Prototype | 222.5 / 7,302 | 3.05% | [5.53, 10.09] | 146 / 159 | 59 / 81 |
| AusPlots | Hybrid | 42 / 830.5 | 5.06% | [0.81, 2.30] | 25 / 31 | 27 / 81 |
| NEON | Expanded | 5.5 / 348 | 1.58% | [0.06, 0.41] | 5 / 3 | 5 / 23 |
| NEON | Prototype | 128.5 / 5,257.5 | 2.44% | [3.98, 6.99] | 73 / 68 | 21 / 23 |
| NEON | Hybrid | 17 / 682.5 | 2.49% | [0.35, 1.19] | 13 / 14 | 11 / 23 |

Prototype gains 6.12 percentage points of recall over Expanded on AusPlots
[4.23, 8.50] and 5.19 on NEON [3.80, 6.73]. It spends 72.03% and 42.09%
of all predictions in this stratum. The two rules allocate very different
numbers of slots. These figures cannot establish superior ranking at equal
allocation. Recall on species with at least ten training plots across
multiple groups drops from 55.60% to 4.87% and from 51.30% to 11.59%.

A single training plot gives every species unique to that plot the same
prototype direction. Among held-out records with one fitting example,
1,801/1,831 and 1,407/1,518 share that example with another one-example
species. Uniform tie breaking within these shared profiles, holding the
number selected per profile fixed, would yield 134.44 and 71.64 expected
Prototype hits versus 134 and 71 observed. Changing index order alone
offers little average gain here.

### Species recorded on few plots in the whole cohort

Among 222.5 and 128.5 Prototype hits in the **one or two fitting plots**
category, only 7.5 and 1.5 concern taxa recorded at most twice in the entire
dataset. Those are 3.37% [1.47, 5.90] and 1.17% [0.00, 2.81] of low-support
hits. Their shares among the available low-support records were also small
(7.52% and 2.15%). These raw fractions alone cannot establish discrimination
against a particular species group.

The table varies the retrospective frequency cutoff. The denominators of the
last two columns are all records and all Prototype hits, respectively, in
the **1–2 fitting plots** category. The recall denominator includes all
confirmed records under the stated cohort cutoff, including unseen species.
The cutoffs remain fixed during group resampling. Ratios omit draws with
zero denominator and record their count in the [sensitivity file](../results/geolifeclef_fewshot/field_v1_thresholds.json).

| Data | Plots in cohort | Records | Seen in fitted half | Prototype recall % [95% CI] | Share of low-support records | Share of low-support hits |
|---|---|---:|---:|---:|---:|---:|
| AusPlots | 1–2 | 2,334 | 9.47% | 0.32 [0.14, 0.55] | 7.52% | 3.37% |
| AusPlots | 1–5 | 5,070 | 31.87% | 2.14 [1.50, 2.95] | 52.89% | 46.29% |
| AusPlots | 1–9 | 7,185 | 45.41% | 3.51 [2.48, 4.78] | 86.19% | 81.12% |
| NEON | 1–2 | 1,040 | 4.90% | 0.14 [0.00, 0.32] | 2.15% | 1.17% |
| NEON | 1–5 | 2,653 | 16.89% | 1.09 [0.64, 1.62] | 17.97% | 21.01% |
| NEON | 1–9 | 4,630 | 26.83% | 1.79 [1.21, 2.51] | 40.24% | 46.30% |

![Prototype recall under different definitions and full-cohort frequencies of the hits](../results/geolifeclef_fewshot/field_v1_rarity.png)

At the strict threshold, the two runs found 7 and 8 records across 10
AusPlots groups combined, and 2 and 1 across 3 NEON groups. Expanding the
threshold to nine changes the interpretation materially. Of Prototype's
hits in the 1–2 training category, 18.88% in AusPlots and 53.70% in NEON
are for taxa recorded in **at least ten** plots in the cohort.

### What raises macro-F1?

For each frequency band, multiply the within-band change in mean species
F1 by its fraction of all cohort taxa. These contributions sum to the
pooled macro-F1 difference before rounding. This is a descriptive breakdown
of the secondary endpoint. The [full breakdown](../results/geolifeclef_fewshot/macro_by_frequency.csv)
covers every rule.

| Prototype minus Baseline | 1–2 cohort plots | 3–9 | ≥10 | Total Δ macro-F1 | Δ sample-F1 |
|---|---:|---:|---:|---:|---:|
| AusPlots | +0.00083 | +0.00957 | −0.00265 | +0.00774 | −0.06104 |
| NEON | +0.00022 | +0.00457 | −0.00121 | +0.00359 | −0.08816 |

The largest positive term is the intermediate group in both datasets. A
higher macro score alone is weak evidence for recovery of the least recorded
species. Prototype correctly identifies 287 and 280 distinct species across
AusPlots in the two runs versus 217 and 216 for Baseline. The corresponding
NEON counts are 234 and 212 versus 146 and 145. The field user seeking an
accurate list at a given plot gives up many confirmed matches for this breadth.

## 4. Where does coverage stop?

For every confirmed held-out record, classify the other records of its species
by geographic group, fold and inclusion in the actual half sample. The five
rows below partition records of species seen on **one or two plots in total**.
There are 1,778 such taxa in AusPlots and 771 in NEON.

| Availability of a conspecific record | AusPlots | NEON |
|---|---:|---:|
| No second cohort record | 1,222 | 502 |
| All other records in the same geographic group | 552 | 436 |
| Another group, still confined to the same test fold | 96 | 10 |
| Outside the test fold, missed by the fitted half | 243 | 41 |
| Present in the fitted half | 221 | 51 |
| **Total records** | **2,334** | **1,040** |

For a rule restricted to species seen in the adaptation data, the last row
bounds recovery at **9.47% and 4.90%**. Using every training plot outside
the held-out fold makes 464 and 92 records eligible, raising that bound
to **19.88% and 8.85%**. This calculation changes availability only. It
requires no retraining and gives no estimate of realized full-budget recall.
The largest restriction at this threshold is the lack of a record elsewhere.
Even among the 221 and 51 accessible records, Prototype recovers just 3.39%
[1.48, 5.68] and 2.94% [0.00, 6.25]. Both availability and ranking matter.

Over **all** taxa, 1,120 of 3,974 unseen AusPlots records and 891 of 5,892
unseen NEON records have a training occurrence missed by the fixed half.
The other 2,854 and 5,001 have no record anywhere outside their test fold.
The [exposure audit](../results/geolifeclef_fewshot/field_v1_opportunities.json)
also separates the 3–9 and ≥10 frequency bands.

| Data | Rule | Share of observed records eligible | Best possible sample-F1 at fixed K | Observed sample-F1 |
|---|---|---:|---:|---:|
| AusPlots | Baseline | 34.15% | 0.33819 | 0.11367 |
| AusPlots | Expanded | 63.07% | 0.58771 | 0.10319 |
| NEON | Baseline | 34.82% | 0.32631 | 0.15061 |
| NEON | Expanded | 62.10% | 0.54971 | 0.11340 |

The upper limit substitutes min(K, eligible confirmed species) for H at
each test plot. It uses test truth for diagnosis only. A wider vocabulary
increases potential coverage while making selection among candidates harder.

## 5. Why did the alternatives lose matches?

### Training and list selection

Restricted minus Baseline compares two fits decoded over the original
vocabulary. Mean Δ sample-F1 is −0.00846 [−0.01560, −0.00054] and −0.01536
[−0.03029, −0.00004]. Expanded minus Restricted holds the expanded fit fixed
and allows additional species at prediction time. Its additional change is
−0.00201 [−0.00510, +0.00101] and −0.02186 [−0.04286, −0.00526].
These paired terms sum to the Expanded effect. The training comparison
changes output width and loss averaging as well as which labels enter the
fit. It cannot isolate a particular encoder mechanism.

### Cost of forced list replacement

Hybrid exchanges three positions per AusPlots plot and two per NEON plot.
With K fixed, each added hit contributes 2/(K + R) and each removed hit
subtracts the same amount at that plot. The analysis verifies this identity
for every plot and also checks Expanded versus Restricted.

| Data | Swaps | New hits | Lost hits | Precision of additions | Precision of removals | Difference in percentage points [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| AusPlots | 864 | 46 | 74.5 | 5.32% | 8.62% | −3.30 [−5.48, −1.13] |
| NEON | 1,000 | 32.5 | 115.5 | 3.25% | 11.55% | −8.30 [−12.95, −4.80] |

Hybrid improves on forced frequency replacements in all ten folds, with
Δ +0.00409 [0.00211, 0.00671] and +0.00197 [0.00086, 0.00323]. That control
never selects a species with one or two training plots. Both forced rules
score below the original list. A future selection rule needs to earn the
specific position it displaces and be free to leave the list unchanged.

### How local is the signal?

Hold the model and lists fixed. Uniformly reassign complete predicted lists
to test plots within their fold or within their geographic group. The exact
expected number of confirmed matches is the sum of the corresponding block
prevalences for the selected species. This diagnostic uses evaluation labels
only after prediction. It measures agreement preserved by the block structure alone.

| Hybrid additions | Observed hits | Expected within fold | Expected within group | Excess over group expectation per 100 plots [95% CI] |
|---|---:|---:|---:|---:|
| AusPlots | 46 | 12.33 | 45.33 | +0.23 [−1.27, +1.62] |
| NEON | 32.5 | 10.79 | 29.99 | +0.50 [−0.77, +2.09] |

Much of Hybrid's agreement survives reassignment inside the same group.
Twenty-one AusPlots groups contain one plot and necessarily have zero
within-group excess. Finer localization by Hybrid remains unresolved.
For Prototype alone in the 1–2 training stratum, excess matches per 100 plots
are +4.58 [−1.17, +10.28] and +3.83 [+0.85, +6.51]. The NEON observation
merits a matched geographic baseline in a separate study.

### Why the Three plots control differs across datasets

Removing the group minimum while keeping three training plots adds only
171 eligible records in AusPlots and 1,869 in NEON. Newly eligible taxa
take 514.5/10,137 predictions (5.08%) and 4,032/12,492 (32.28%). They supply
46 and 253.5 hits. Net matches among previously eligible species change by
−4.5 and −544, for overall changes of +41.5 and −290.5. One group contributes
39.1% of the new AusPlots hits. The mean is positive in three of five
AusPlots folds and negative in four of five NEON folds.

The AusPlots change (+0.00317) is smaller than the practical threshold and
its pointwise interval includes zero. NEON loses 0.02133. The exploratory
difference between these changes is +0.02450 [0.00709, 0.04475], using
independent group resamples by dataset. Dataset differences in sampling,
richness and geography prevent a causal interpretation. Promoting this
control on the basis of AusPlots alone would select a result after inspection.

## 6. What this supports in a paper

**Proposed question.** At a fixed inventory budget, how much of a spatially
held-out plant community is represented in training, and what does recovering
additional species cost in the predicted list?

Sampling-aware evaluation already has clear precedents. The
[SAGE preprint by Arens et al.](https://arxiv.org/abs/2609.31082) stratifies
species by sampling effort and relative prevalence.
[Modeling the rarest of the rare](https://doi.org/10.1111/ecog.06500)
compares distribution models with very few occurrences. The contribution
to develop here is the empirical link between geographic availability,
retrieval conditional on exposure and displacement at a fixed list length
in two field surveys. Priority or generality would require more evidence.

**Suggested results paragraph.** Across 288 Australian and 500 US evaluation
plots, expanding the prediction vocabulary increased the share of recorded
occurrences represented in the candidate set from 34.15% to 63.07% and
from 34.82% to 62.10%, respectively. Plot-level sample-F1 declined by 0.01047
and 0.03721. A prototype rule raised macro-F1 by 0.00774 and 0.00359, driven
mainly by species recorded on three to nine plots in each dataset. Among
species recorded on at most two plots, only 9.47% and 4.90% of occurrences
had a corresponding record in the adaptation subsample. The results
distinguish the effect of spatial sampling on eligibility from the cost of
selecting additional taxa at fixed list length.

**Scope and identification limits.** The evaluation measures agreement with
confirmed inventories. The [field policy](geolifeclef_target_transfer_v1.md)
allows a record lacking a reliable genus to be compatible with every
unconfirmed class. This broad mask includes 100% of unmatched predictions
in AusPlots and about 95% in NEON. These are compatibility flags, without
probabilities of true presence. Omitting flagged predictions from the
precision denominator while retaining confirmed recall keeps the sign of
all six contrasts. Do not equate unmatched predictions with verified
absences, infer ecological rarity from survey counts, or treat a
development analysis as a geographic replication. The earlier label-saving
and transfer targets remain unmet.

### Recommended sequence before a new GPU run

1. **Vary the sampling design first.** On the same development folds,
   predefine 20 paired training-subset seeds. Keep the same number of
   training plots in every comparison within a fold. Compare the original
   stratified policy with sampling spread over as many available training
   groups as possible and sampling concentrated in fewer groups.
   Select using training geography only, check feasibility and report
   realized group counts and overlap. Include the full training pool as a
   reference. Before any fits, calculate held-out exposure, fixed-K
   upper limits and the fraction still outside the training vocabulary.
   Never select a subset seed by its held-out coverage.
2. **Measure retrieval at equal cost.** In Experiment 2, fix the label
   vocabulary, K and training subset within each comparison. Compare
   training-frequency and distance-based predictions with frozen and
   fine-tuned versions of the existing supervised, image-distilled and
   climate-and-soil-distilled encoders. Use only permitted training
   locations and available prediction covariates. Select any thresholds or
   optional swaps inside nested spatial validation. Measure confirmed
   gains and losses at equal slot counts. Retain the original supervised
   rule as the reference. Average paired seeds within held-out plots,
   report sensitivity across subsets and keep group-level uncertainty.
   Extra draws of the same plots do not enlarge the independent test set.
3. **Choose the claim before confirmation.** For a claim about recovering
   species with zero local examples, obtain an independently sourced,
   taxonomically linked species pool with date, location and leakage checks.
   Preserve the spatial separation. For a survey-effort study, first check
   whether NEON subplot records reconstruct the original plot inventories
   before comparing more locations with greater within-location coverage at
   equal area. Develop the evaluation on these inspected plots. Freeze
   endpoints, practical thresholds, power and exclusion rules before
   opening inventories from any fresh geography.

## 7. Reproduction and data handling

Keep the numbered ranks and private arrays outside version control.
The local [provenance checker](../scripts/verify_geolifeclef_fewshot_user.py)
uses the [original validator](../scripts/validate_geolifeclef_fewshot.py)
and matches the downloaded Kaggle version against the pinned source.
The [paired analysis](../scripts/analyze_geolifeclef_fewshot.py) and
[table generator](../scripts/report_geolifeclef_fewshot.py) require the
private input package, archived baseline and the local version-1 bundle.
From the repository root, the default commands verify immutable JSON
receipts. Initial generation requires `--write` on each script in the same
order. Passing it to the table generator also refreshes the CSVs and rarity
figure. The final plotting script needs only the aggregate score receipt.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:scripts:.
.venv/bin/python scripts/verify_geolifeclef_fewshot_user.py
.venv/bin/python scripts/analyze_geolifeclef_fewshot.py
.venv/bin/python scripts/report_geolifeclef_fewshot.py --write
.venv/bin/python scripts/plot_geolifeclef_fewshot.py
```

[Paired diagnostics and spatial checks](../results/geolifeclef_fewshot/field_v1_diagnostics.json) · [Retrospective frequency breakdown](../results/geolifeclef_fewshot/field_v1_rarity.json) · [Code tests](../tests/test_geolifeclef_fewshot_analysis.py)
