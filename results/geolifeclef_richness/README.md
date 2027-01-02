# Recorded richness relative to list length

This exploratory analysis reuses the [five-seed paired comparisons](../geolifeclef_area_common).
We chose the split after inspecting the results. The locked wetland test still missed
its replication target. No model was fitted for this analysis.

Each site is classified by whether its confirmed inventory would fit within its
original list length K. K is the fold-specific limit of 22–27 on NEON and 25 on NWCA.
The two groups comprise 253 and 247 NEON sites and 70 and 134 wetlands. A test
inventory would be unknown when predicting at a new site.

[Paired draws](paired_draws.csv) gives the Wide minus Dense mean site F1 and
total change in correct matches per subset, allocation, training seed and
eligibility rule. Weight the two F1 changes by site counts and add the two
hit changes to recover each of the 350 seed-by-allocation comparisons for each
rule. Original eligibility differs by layout. Common eligibility uses the
intersection of species supported by both training samples.

[Estimates](effects.csv) gives pointwise percentile limits using the same 50,000
spatial group, allocation and training seed resamples across conditions and
subsets. Recompute the site denominator separately within each subset in each
replicate. The gap is the gain where the inventory fits minus the gain where it
exceeds K. The final contrast subtracts the original gap from the common gap
before calculating percentiles. The limits have no multiplicity or selection
adjustment. Differences in the F1 denominator, recording effort, geography
and training task limit ecological interpretation.

The original wetland five-seed gains were +0.011329 and +0.000082. Under shared
eligibility they were +0.005584 and +0.007598. The original gap was +0.011247
[+0.003509, +0.019853]. The paired change in the gap was −0.013262
[−0.021083, −0.005729]. The NEON gap intervals included zero under both rules.

Run the aggregate checks from the repository root.

```bash
.venv/bin/python scripts/audit_geolifeclef_richness.py
```

Rebuilding the intervals requires the verified private 5B and 5D lists and
field inputs. For exact geographic rank checks use single-threaded BLAS.
Multiple threads reordered some entries in checks on the wetland reference.
The selected sets and their F1 scores agreed. Preserve the archived ordering
when combining ranks.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:scripts:. \
  .venv/bin/python scripts/audit_geolifeclef_richness.py --rebuild
```
