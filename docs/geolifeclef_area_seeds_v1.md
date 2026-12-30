# Experiment 5B · Does the sampling result depend on the training seed?

**Exploratory robustness study, 30 December 2026.** Revisit the neural
gains from [NEON](geolifeclef_neon_area_v1_results.md) and
[EPA NWCA](geolifeclef_nwca_v1_results.md), then the
[paired comparison with the distance rule](geolifeclef_area_interaction_v1_results.md).
Both study outcomes are known. Additional training seeds provide no new
sites and cannot change the independent replication decision.

## What changes

Reuse the supervised predictions for seed 20261129. Fit four additional
seeds, 20261130, 20261201, 20261202 and 20261203, in the same order for
both studies. The seed controls classifier initialization, shuffled
training order and any stochastic network operations. Source weights
stay fixed. Use every seed, with no tuning, selection or ensembling.

Keep all 20 allocation draws across the five NEON folds and all 50 NWCA
draws on the original holdout. For every allocation use the original
two hectares, locations, subplots, vocabulary, prediction lengths,
normalization and optimizer settings. Wide uses 100 × 200 m². Dense
uses 50 × 400 m² with each training location presented twice per epoch
after calculating eligibility. Both receive 100 updates and 2,000
training presentations. Exclude the shorter NEON Dense fit.

## GPU plan and validation

Use one private offline Kaggle T4 notebook capped at 75 minutes. Reuse
the three existing private datasets and the original source checkpoint.
No NWCA test inventories are mounted. Verify the input hashes and both
allocation designs locally and in the notebook. Run CPU checks of the
packaged code on adaptation examples before launch.

Run four additional reference fits with the original seed on the first
Wide and Dense pair of each study (fold zero for NEON). Compare their
rankings and fit metadata to the archives. Do not count them as extra
observations. The [configuration](../configs/geolifeclef_area_seeds_v1.json)
therefore specifies 4 × (200 + 100) new fits and four checks, 120,400
updates and 2,408,000 presentations. Verify the actual GPU, notebook,
seeded classifier heads, training subsets, budgets and all ranking
matrices before local scoring. Stop on a failed replay and investigate
before pooling. Keep ranked lists, input arrays and weights private.

## Analysis fixed before the new runs

For each seed and study, compute the site-weighted mean change in
sample-F1 from Dense to Wide using the same sites and draws in both
layouts. Show the five changes, their range, sample standard deviation,
mean, and mean over the four new seeds alone. Count positive changes and
changes reaching +0.01. Call the direction consistent across the tested
seeds only when all five have the same strict sign. Report any change
in whether the original study rule (mean at least +0.01 and ordinary
95% lower bound above zero) would be met for each individual seed.

Average paired site differences across the five seeds before resampling.
Use the original 50,000 crossed geographic-group and allocation-draw
resamples per study from 5A. Give ordinary 95% percentile intervals
and Bonferroni intervals for the two supervised gains. For the secondary
5A family, subtract supervised gain from the fixed distance gain within
each pairing and compare NWCA minus NEON, adjusting across those three
contrasts separately. Preserve the independent study resampling streams.
Show per-seed estimates and report any sign changes.

The main intervals condition on these five seeds. As a sensitivity
check, resample five training seeds with replacement as a third factor
in the same bootstrap, using shared seed indices across layouts and
studies. Report the resulting intervals separately. Five seeds cannot
characterize all optimization variability. Training samples overlap,
the two study designs differ and only distance receives query
coordinates. Preserve all earlier results regardless of direction.
