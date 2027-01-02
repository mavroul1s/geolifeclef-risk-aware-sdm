# Which design choices survived geographic evaluation?

Run `.venv/bin/python scripts/audit_geolifeclef_validation.py` from the project root.
It checks the two derived tables against country means, the score registry and
four version summaries. With the original local per-survey tables, add
`--rebuild` to validate their recorded hashes, align fold, survey, block and
country, recompute each paired F1 change and replace the three CSV files.
The released records contain aggregate differences only.

## Matched removals

In ablations.csv the difference is the full rule minus the variant without
that component. Both gains use the same within-run comparator. The sample and
baseline change between versions. Removing the learned count erased the
v25 gain. Removing candidate ranking cost 0.01042 in v27. The v32
specialist removal cost 0.00155, compared with 0.00066 for removing the bag.
Two v25 removals and one v27 removal left mean performance unchanged.
These changes can interact. Their sum has no interpretation as a total gain.
The v25 and v27 assessments were fresh at the time. The later folds were reused.

## Reused development geography

Each of the five versions was compared with its own refitted reference on
31,570 common surveys in 109 blocks. Denmark and the Netherlands contribute
22,917. The outside-core mean weights all other surveys equally. The country
mean weights the 15 countries with at least 30 surveys equally. The pooled
remainder of eight smaller samples contributes only to survey-weighted means.
v33 repeated the v32 output. For the other four changes the pooled direction
agreed twice with the reported private score difference. Both geographic
summaries agreed three times. For v34 even an improvement in 11 of the 15
countries coincided with a private decline. The comparisons share data and
models. Evaluation rules were examined retrospectively, and the four outcomes
cannot establish the reliability of a selection rule.
