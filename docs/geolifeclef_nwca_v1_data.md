# Experiment 4 · Why the US wetland cohort qualified

**30 December 2026.** The [EPA National Wetland Condition Assessment](https://catalog.data.gov/dataset/national-wetland-condition-assessment-2021-datafiles-for-report-national-wetland-condition)
supports the area comparison in a second survey network. The site
and plot files have exact visit dates and location identifiers. Each
visit includes five 100 m² plots with two corner nests at each scale.
The [field manual](https://www.epa.gov/system/files/documents/2021-12/nwca_2021_fom_v1.0_2021.04.13.pdf)
describes the layout and species records in chapter 5. The
[study protocol](geolifeclef_nwca_v1.md) gives sources, terms,
acknowledgments, matching rules and the decision criterion.

![Two allocations and the proportion of sites with complete imagery in each reporting region](../results/geolifeclef_nwca/design_v1.png)

## From field visits to the geographic holdout

| Rule applied in order | Remaining | Excluded |
|---|---:|---:|
| NWCA 2021 cycle, sampled visits | 1,155 | |
| First visit per site | 1,060 | 95 |
| Five sampled plots with layout and effort checks | 1,052 | 8 |
| Consistent visit day | 995 | 57 |
| Standard layout or verified alternate footprint | 994 | 1 |
| More than 20.5 km from earlier project coordinates | 740 | 254 |
| Complete Sentinel-2 chip, no future pixels | 329 | 411 |

The [metadata screen](../results/geolifeclef_nwca/screen_v1.json)
uses only visit identities, dates, plot numbers and sampling flags
from the cover table. The other tables supply layouts, coordinates,
sampling metadata and a public dictionary of taxa. The first pass
checked the five data files and their five dictionaries against
[fixed checksums](../configs/geolifeclef_nwca_v1.json).
It used the EPA analysis coordinates for sampled locations. The
selection includes 320 visits in 2021 and nine in 2022.

Each admitted site has a complete 640 m Sentinel-2 image with 64 × 64
pixels per band. The maximum pixel age per site had a median of six
days and a maximum of 30 days. All image and site identifiers are
unique. The admission rate among geographically eligible sites was
44.5%. It ranged from 53/177 (29.9%) in the Coastal Plains to 41/58
(70.7%) in the Upper Midwest. Both roles cover all nine reporting
regions. The contrast is conditional on successful image extraction.
It cannot estimate effects across all US wetlands using the survey weights.

The [geographic lock](../results/geolifeclef_nwca/cohort_v1.json)
assigned 125 sites in 37 groups to adaptation. The other 204 sites in
104 groups remain exclusively for scoring, including 54 groups with
one site. The adaptation pool provides 55 within-group pairs. Each
draw uses 50. Site weighting gives 70.06 effective test groups under
the planning formula. The smallest distance to the prior coordinates
was 20.69 km. The nearest adaptation site was 34.65 to 774.81 km from
each test site, with a median distance of 224.55 km. A second calculation
using three-dimensional unit vectors and chord distances checked all
17 historical coordinate files and the role separation.

At the NEON reference gain of 0.019102, the working model projects
98.9% probability of satisfying the joint decision criterion. Its
projected 95% half-width is 0.00776. At exactly 0.01 the probability
is 50%, since the estimate must itself reach 0.01. The 80% target
corresponds to a gain of about 0.01333. The actual interval must come
from the wetland results. These projections use no wetland outcomes.

## Adaptation inputs and execution

The [protocol commit](https://github.com/mavroul1s/geolifeclef-risk-aware-sdm/commit/57de20447a8226f94150ac37d14db5519fd8e2a3)
and [role lock](https://github.com/mavroul1s/geolifeclef-risk-aware-sdm/commit/b131e9adb1e88964265f6d40acd7b9af2b832280)
preceded adaptation label extraction. The local parser filters by
visit ID before decoding the species and cover fields. Data for
test locations stay outside the training labels and classifier dictionary.

- The [adaptation audit](../results/geolifeclef_nwca/adaptation_v1.json)
  found 12,763 resolved positive rows with both corner codes, 635
  unresolved or excluded positives and 12,217 explicit zero-cover rows.
  Deduplication gave 12,760 plot–species pairs and 4,810 site–species
  pairs over 1,272 taxa across the five plots. Selecting four plots
  per site left 1,205 represented taxa.
- An [independent reconstruction](../results/geolifeclef_nwca/input_audit_v1.json)
  reproduced every one of the 150,625 training membership entries.
  A second implementation of pairing and eligibility reproduced
  100 allocations. The smallest eligible vocabulary had 287 species
  for Wide and 176 for Dense, so the 25-species cap stayed fixed.
  Wide included an average of 0.24 empty partial inventories per draw.
  These stayed in the training data.
- The [private T4 notebook](https://www.kaggle.com/code/nmavros/glc25-4-nwca-area-v1-20261230)
  uses the prior supervised encoder and a 7.5 MiB numeric archive.
  The archive contains chips for both roles, anonymous groups and roles,
  and only the four-plot training memberships. Two private files,
  including the attribution notice, matched after download. The
  [offline notebook](../notebooks/geolifeclef_nwca_v1.ipynb) passed
  CPU forward, training and ranking checks on adaptation inputs.

## Reproduction

Use the repository Python environment and the same archived project
inputs for previous studies. Data files, local roles and numbered
predictions are excluded from Git. The image catalog is live. Reuse
the original hashed chips to check this exact realization.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src:scripts:.
.venv/bin/python scripts/screen_geolifeclef_nwca.py --fetch --write
.venv/bin/python scripts/cache_geolifeclef_nwca.py --retry
.venv/bin/python scripts/freeze_geolifeclef_nwca.py --write
.venv/bin/python scripts/prepare_geolifeclef_nwca.py --write
.venv/bin/python scripts/audit_geolifeclef_nwca.py
.venv/bin/python scripts/validate_geolifeclef_nwca.py --preflight
.venv/bin/python scripts/build_geolifeclef_nwca.py build
.venv/bin/python scripts/plot_geolifeclef_nwca.py
```

The build action has no remote effect. For the existing private version,
use the same builder with `status`, then `collect` once after completion.
Run `scripts/validate_geolifeclef_nwca.py --write` to check the model
outputs and lock predictions before `scripts/score_geolifeclef_nwca.py
--write` can read test inventories. Omit `--write` to verify existing
receipts.
