# Experiment 3 · Reconstructing the NEON subplots

**29 December 2026. Passed before model fitting.** All 500 NEON plot
inventories used in Experiment 2B were reproduced exactly from the
[RELEASE-2026 plant product](https://data.neonscience.org/data-products/DP1.10058.001/RELEASE-2026).
The plots remain development data from 24 geographic groups in five folds.

The [NEON Quick Start Guide, Figure 1](https://data.neonscience.org/api/v0/documents/quick-start-guides/NEON.QSG.DP1.10058.001v2?fallback=html&inline=true#page=3)
shows the four adjacent 100 m² units. They cover 400 m² per full plot.
The [plant diversity guide, section on list aggregation](https://data.neonscience.org/documents/10179/2237401/NEON_plantDiv_userGuide_vG/f33b2f8f-81f2-558b-b993-392fc2eaf782?version=1.0#page=15)
explains why larger-scale records alone can omit taxa in smaller nested units.
Each parent list here includes confirmed species from the parent and all of
its 10 m² and 1 m² descendants. Duplicate taxa count once within the union.
Area is counted at the parent scale only. Geometry follows the survey
protocol and recorded unit IDs. We have no independent field measurements
of subplot boundaries.

| Parent | Nested corners at both smaller scales |
|---|---|
| 31 | 1 |
| 32 | 2 and 4 |
| 40 | 1 and 3 |
| 41 | 4 |

The [reconstruction script](../scripts/prepare_geolifeclef_neon_area.py)
checked the original visit, release, code, image and policy digests.
It renewed the signed URLs without changing the source identities. All
142 files (48,731,643 bytes) matched the published sizes and MD5 sums.
Only the frozen plot and bout pairs were decoded. The 76,156 selected
rows passed date, table, subplot and survey-effort checks. Applying the
original quality, identification and name rules gave the following results.

| Check | Result |
|---|---:|
| Complete parent units | 2,000 |
| Empty confirmed parent lists | 0 |
| Confirmed parent–species pairs | 40,548 |
| Confirmed plot–species pairs | 15,545 |
| Species in the plot union | 1,936 |
| Unresolved records excluded from confirmed positives | 9,668 |
| Full plot lists differing from 2B | 0 |

All six reference arrays agreed element by element, including the unresolved
compatibility mask, imagery, provider, group and fold. The new private
matrix uses four bits per plot–species cell in parent order 31, 32, 40, 41.
No coordinates, visit keys, dates or taxon names are required on the GPU.
Raw source tables were discarded. The aggregate [verification record](../results/geolifeclef_neon_area/reconstruction_v1.json)
contains the file and matrix digests.

To reconstruct from the original local manifests, imagery and NEON access,
run `PYTHONPATH=src:scripts:. .venv/bin/python scripts/prepare_geolifeclef_neon_area.py --write`.
Existing results are checked before reuse.
