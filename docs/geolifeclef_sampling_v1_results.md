# Experiment 2A · Distributing a fixed number of field inventories across groups

**Local analysis, 29 December 2026.** The most balanced allocation, Spread,
increased coverage in all 20 paired repeats on both datasets. Against the
original Stratified allocation it made a net **206 more AusPlots records**
and **355 more NEON records** eligible for a predictor that can use any
observed species. These are counts of test plot–species records, averaged
over draws. They measure training availability only.

[Fixed design](geolifeclef_sampling_v1.md) · [Settings](../configs/geolifeclef_sampling_v1.json) · [Verification record](../results/geolifeclef_sampling/field_v1.json) · [Summary](../results/geolifeclef_sampling/summary.csv) · [Paired uncertainty](../results/geolifeclef_sampling/contrasts.csv) · [Gains and losses](../results/geolifeclef_sampling/turnover.csv)

![Coverage in the full inventory and for taxa recorded on one or two plots](../results/geolifeclef_sampling/field_v1.png)

## What changed

We used the existing five geographic folds, 288 AusPlots plots in 81 groups
and 500 NEON plots in 24 groups. A recorded test occurrence is **exposed**
if its species appears on any selected training plot for that fold. Coverage
is the fraction exposed across the 10,760 and 15,545 confirmed test records,
respectively. Previously inspected folds remain development data.

For each of 20 paired seeds, the three rules share the ordering of plots
within each training group. Stratified allocates about half of each group's
plots. Spread takes one per available group per round. Concentrated takes
whole groups in random order until the budget is met. Groups need not be
adjacent. These policies vary representation across predefined groups,
without optimizing a distance or looking at species during selection.

Training counts by fold were 114, 115, 116, 115, 115 for AusPlots and
201, 200, 199, 200, 199 for NEON. Full uses all plots outside the test fold.
No labels from another test group in that same fold enter training. All
reported half-budget values average the 20 draws. The original seed
reproduces [Experiment 1](geolifeclef_fewshot_v1_results.md), including
63.07% and 62.10% overall coverage and 9.47% and 4.90% for species recorded
on one or two plots.

| Data | Rule | Groups per fold | Effective groups | Records in training | All exposed | Unseen | Share of Full exposure retained |
|---|---|---:|---:|---:|---:|---:|---:|
| AusPlots | Concentrated | 33.44 | 21.32 | 4,278 | 57.61% | 42.39% | 78.40% |
| AusPlots | Stratified | 56.12 | 38.17 | 4,298 | 63.67% | 36.33% | 86.65% |
| AusPlots | **Spread** | **64.80** | **60.18** | 4,217 | **65.58%** | **34.42%** | **89.25%** |
| AusPlots | Full | 64.80 | 39.53 | 8,608 | 73.48% | 26.52% | 100% |
| NEON | Concentrated | 10.21 | 7.67 | 6,293 | 49.03% | 50.97% | 72.29% |
| NEON | Stratified | 19.20 | 14.47 | 6,205 | 62.56% | 37.44% | 92.23% |
| NEON | **Spread** | **19.20** | **18.11** | 6,900 | **64.84%** | **35.16%** | **95.60%** |
| NEON | Full | 19.20 | 14.48 | 12,436 | 67.83% | 32.17% | 100% |

Effective groups is the inverse sum of squared shares of selected plots by
group. In NEON, Stratified already includes every available training group.
Spread changes allocation within that same set of groups. It selects plots
with 11.19% more confirmed records on average. In AusPlots, Spread covers
8.68 extra groups on average with 1.89% fewer records than Stratified.
This design holds plot count fixed. Survey time, travel costs and total
identified records can vary. Spread shares 76.09% and 82.03% of its selected
plots with Stratified and 52.45% and 52.25% with Concentrated.

## Paired differences in exposure

Differences below are in percentage points before rounding. Primary intervals
use Bonferroni correction across the two datasets. Other intervals here and
below are pointwise 95% exploratory checks. Each of 50,000 draws resamples
intact evaluation groups and the 20 paired seed indices independently.
Weights are shared between the policies within each comparison. The
denominator is recomputed for each draw.

| Comparison | Data | Mean | 95% interval | Range across 20 seeds | Positive |
|---|---|---:|---:|---:|---:|
| Spread − Concentrated, primary | AusPlots | +7.975 | [+5.71, +10.45] | +4.11 to +10.62 | 20/20 |
| Spread − Concentrated, primary | NEON | +15.807 | [+12.20, +19.92] | +9.57 to +23.89 | 20/20 |
| Spread − Stratified | AusPlots | +1.915 | [+0.39, +3.48] | +0.26 to +3.75 | 20/20 |
| Spread − Stratified | NEON | +2.284 | [+0.92, +3.51] | +1.49 to +3.44 | 20/20 |

With the seeds held fixed and only groups resampled, the pointwise intervals
for Spread minus Stratified are [+0.44, +3.36] and [+0.94, +3.25]. The
Monte Carlo standard errors from seed variation alone are 0.21 and 0.11
percentage points. These intervals describe sensitivity on the inspected
cohorts. Shared training pools, spatial dependence and the small number of
NEON groups limit extrapolation. Twenty seeds do not constitute twenty
independent surveys.

## Which records account for the difference?

The frequency classes use the entire cohort **only for scoring**. They
describe survey frequency and cannot establish abundance, threat status
or ecological rarity. Gains and losses below are mean changes in training
availability relative to Stratified. Each cell pools test records from all five folds.

| Data | Plots in cohort | Records | Stratified | Spread | Δ in points [95% interval] | Newly exposed | Lost | Net |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| AusPlots | 1–2 | 2,334 | 9.87% | 12.43% | +2.569 [+1.67, +3.55] | 95.10 | 35.15 | +59.95 |
| AusPlots | 3–9 | 4,851 | 64.24% | 66.87% | +2.626 [−0.33, +5.37] | 359.25 | 231.85 | +127.40 |
| AusPlots | ≥10 | 3,575 | 98.01% | 98.53% | +0.523 [−0.03, +1.31] | 25.80 | 7.10 | +18.70 |
| NEON | 1–2 | 1,040 | 4.30% | 5.95% | +1.654 [+0.73, +2.65] | 21.30 | 4.10 | +17.20 |
| NEON | 3–9 | 3,590 | 33.88% | 37.73% | +3.850 [+1.99, +5.44] | 183.40 | 45.20 | +138.20 |
| NEON | ≥10 | 10,915 | 77.54% | 79.37% | +1.829 [+0.40, +3.25] | 246.40 | 46.75 | +199.65 |

The largest net contribution in AusPlots comes from the 3–9 band. In NEON
the ≥10 band supplies 199.65 of 355.05 net records. Gains at one location
can coexist with losses elsewhere. Mean net coverage rose in 49 AusPlots
groups and fell in 32. In NEON it rose in 15, fell in eight and tied in one.
This matters for evaluating geographic reliability in the next study.

### Independent expectation for the lowest-frequency band

A held-out occurrence of a species recorded at most twice has at most one
possible training partner. Sum that partner's inclusion probability over
test records and divide by all records in the band. Zero partners contribute
zero. For Stratified use the odd-group rounding probability. For Spread
use the number of complete rounds plus the final-round probability. For
Concentrated, condition on the number of groups before the partner's group
in a uniform permutation. Count predecessor subsets by capacity and average
the fraction of that group's plots that fit in the remaining budget.
This calculation integrates over random selection under the design, with
recorded inventories and folds fixed.

| Data | Concentrated expected | Stratified expected | Spread expected | Spread, 20 draws | Full limit |
|---|---:|---:|---:|---:|---:|
| AusPlots | 9.92% | 9.91% | 12.44% | 12.43% | 19.88% |
| NEON | 4.42% | 4.42% | 6.02% | 5.95% | 8.85% |

The direction of the Spread advantage for this band holds after integrating
over all possible random draws. Most records still lack a partner outside the
test fold. Even an exposed species in this band can supply at most **one**
training example at a positive test plot. The original three-plot classifier
therefore cannot retrieve any of these records, regardless of the allocation.

## What a model might achieve

The original classifier allows species recorded on at least three training
plots in at least two groups. We evaluated that stricter rule and a rule
allowing all observed training species. The sample-F1 ceiling gives every
test plot as many correct entries as possible from that vocabulary. It
keeps the [historical list length](../results/geolifeclef_fewshot/field_v1.json)
fixed by fold and uses the test inventory only to assess potential. These
are **upper bounds for an ideal ranking**. No model was fitted or scored
on the new subsets.

| Data | Rule | Eligible with original classifier | Outside original classifier | F1 ceiling, original | F1 ceiling, any seen |
|---|---|---:|---:|---:|---:|
| AusPlots | Concentrated | 29.71% | 70.29% | 0.29579 | 0.54234 |
| AusPlots | Stratified | 33.59% | 66.41% | 0.33305 | 0.59147 |
| AusPlots | Spread | 35.83% | 64.17% | 0.35153 | 0.60219 |
| AusPlots | Full | 47.11% | 52.89% | 0.45678 | 0.65920 |
| NEON | Concentrated | 17.86% | 82.14% | 0.17138 | 0.44375 |
| NEON | Stratified | 34.61% | 65.39% | 0.32883 | 0.55585 |
| NEON | Spread | 36.23% | 63.77% | 0.33696 | 0.56771 |
| NEON | Full | 40.23% | 59.77% | 0.37145 | 0.58673 |

Spread minus Stratified improves the original vocabulary's sample-F1
ceiling by +0.01849 [+0.00860, +0.02838] in AusPlots and +0.00813
[−0.00117, +0.01746] in NEON. Under the expanded vocabulary these changes
are +0.01071 [−0.00059, +0.02487] and +0.01186 [+0.00088, +0.02430].
The intervals quantify variability of ceilings. They cannot establish
a gain in achieved F1. The observed one-subset supervised baselines from
Experiment 1 remain 0.11367 and 0.15061. A different subset may also change
the quality of the ranking.

## Implication for the paper

**Draft result.** With half of the training inventories, balancing the
number of plots per geographic group preserved 89.25% and 95.60% of the
occurrences represented by the respective full training pools. The gains
over proportional stratification were 1.915 and 2.284 percentage points
of all held-out occurrences. In NEON both allocations represented the same
training groups. The balanced samples contained more confirmed records,
and eight of 24 test groups lost coverage. For species recorded on only
one or two cohort plots, expected coverage remained below 13% in both
datasets.

**Next test.** Retain all paired seeds. In 2B, first compare Spread with
Stratified on realized sample-F1 for the original supervised encoder and
simple frequency and spatial controls. Match the rules, K and training
budget within each pair. Keep the 2A ceilings separate from these scores.
On the same subsets compare the frozen and tuned encoders with the two
distilled alternatives. Report gains and losses by test group and training
support, together with actual recall where a prediction is possible. For the
1–2 cohort band, report a rule that can score a single training example
separately. Keep independent geographic confirmation for a later stage.

## Reproduction and safeguards

The [runner](../scripts/run_geolifeclef_sampling.py) checks the fixed protocol,
settings, historical receipts, inventory policy and field arrays. It preserves
existing result files on disagreement. The [independent audit](../scripts/validate_geolifeclef_sampling.py)
replays all 610 selections (600 paired half samples across folds plus ten
full training folds) by traversing the groups. It matches the ordered-by-index
plot digests and recomputes 122 pooled evaluations using sets of recorded
species. The runner checks all four historical exposure bands at the original
seed and with the full pool. The [tests](../tests/test_geolifeclef_sampling.py)
cover enumeration of group orders, held-out pairs, fixed-length bounds and
paired resampling. [Design table](../results/geolifeclef_sampling/design.csv) · [Per-seed results](../results/geolifeclef_sampling/by_seed.csv)

With the private numeric field package present, run from the project root.
The default commands check the archived tables. Add `--write` to each of
the first two commands only for initial creation. The [chart](../scripts/report_geolifeclef_sampling.py)
can be regenerated from aggregate results alone.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:scripts:.
.venv/bin/python scripts/run_geolifeclef_sampling.py
.venv/bin/python scripts/validate_geolifeclef_sampling.py
.venv/bin/python scripts/report_geolifeclef_sampling.py
.venv/bin/python -m pytest -q tests/test_geolifeclef_sampling.py
```
