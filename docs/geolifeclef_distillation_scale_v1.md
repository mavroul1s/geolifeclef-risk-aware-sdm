# GeoLifeCLEF distillation at 20,000 source surveys

Does a larger GeoLifeCLEF training sample improve the benefit of transferring
environmental supervision to a Sentinel-2 student? The earlier 2,048-survey
pilot improved source sample-F1 through distillation, and field sample-F1 fell
against supervision at the same half-label budget in both cohorts.
[Pilot experiment](geolifeclef_distillation_pilot_v1.md) ·
[Frozen scale configuration](../configs/geolifeclef_distillation_scale_v1.json).

## Source comparison

The 20,000-survey fitting set includes all 2,048 pilot fitting surveys and
spans the same 151 geographic blocks. Preserve each pilot block's teacher
fold and sample 8,976 additional surveys per fold. Each teacher fit uses
10,000 surveys and produces soft targets for the other 10,000. Use the same
384 development surveys in the same 12 held-out blocks, the same ordered 512
species and the same 13 predictions per development survey. The frozen
configuration pins the official source metadata, both scale split hashes,
both teacher prediction orders and the pilot anchors. The source verifier
also checks the climate and soil table hashes against the pilot.

Repeat the two matched teachers and all three Sentinel-2 students. Preserve
the architecture, optimizer, loss, batch size and eight-epoch schedule.
At this batch size, each student uses 3,336 updates, compared with 344 in
the pilot. The scale comparison measures a larger fitting sample under fixed
epochs. Update counts and training-derived normalization and label statistics
vary with the sample size. All student arms at a given scale share the same
fitting rows and update budget. Source development is descriptive on the same
previously inspected surveys. The private Kaggle source job has a 165-minute
execution cap.

## Field comparison

Reuse 288 AusPlots and 500 NEON plots in their original five spatial folds.
The same two seeds, half-label subsets, target heads, field scoring, supported
vocabularies and adaptation budgets apply. Only the source settings used to
produce the checkpoints and their Sentinel normalization change. Evaluate
the three half-label arms and the full-label supervised reference using the
same numeric input package and target policy hashes. The private field job
has a 35-minute execution cap.

Report sample-F1 and paired geographic lower bounds. Use the pilot's
.01 practical gain against supervision at the same half-label budget,
.005 noninferiority margin against full-label supervision and positive
difference against the image-teacher student. To measure scale sensitivity,
also compute each field contrast's change between the 2,048- and 20,000-survey
runs on the same evaluation plots, with the same geographic bootstrap.
Treat these as descriptive estimates on development geography. Independent
confirmation requires new regions with verified satellite imagery and
inventories and a fixed prospective analysis.

## Source results

Both private Kaggle executions completed on Tesla T4. The con1los notebook
took 124.87 minutes and nmavros took 128.36 minutes. The runs returned
byte-identical encoder checkpoints and rankings, and the reports differ
only in timing. The verified con1los checkpoint was the input to field
adaptation. All 20,384 native 64 × 64 Sentinel-2 patches passed the geometry
checks. The source verifier reconciled the split, environmental tables,
matched training updates, ranks and scores, and loading each encoder into
new target heads. [Verified source receipt](../results/geolifeclef_distillation/source_scale_v1.json).

| GeoLifeCLEF model | 2,048 fitting surveys | 20,000 fitting surveys |
|---|---:|---:|
| Supervised student | .24556 | .24149 |
| Image-teacher student | .25588 | .29143 |
| Climate-and-soil student | .25885 | .29843 |
| Image-only teacher | .24498 | .28454 |
| Climate-and-soil teacher | .27387 | .32227 |
| Frequency reference | .18201 | .18201 |

The climate-and-soil student's source advantage over direct supervision
increases from .01329 to .05695 sample-F1. Its advantage over the
image-teacher student increases from .00298 to .00700. These estimates use
the same 384 GeoLifeCLEF development surveys in both runs.

## Field results

The matched field run finished on Tesla T4 in 287.02 seconds. It evaluated
288 AusPlots plots in 81 groups and 500 NEON plots in 24 groups. The field
verifier reproduced the outer folds, label budgets, numbered predictions,
matched updates and sample-F1 from the two seeds.
[Verified field receipt](../results/geolifeclef_distillation/field_scale_v1.json).

| Cohort | Supervised half | Image teacher half | Climate and soil teacher half | Supervised full |
|---|---:|---:|---:|---:|
| AusPlots | .11367 | .11618 | .11550 | .12490 |
| NEON | .15061 | .14079 | .14758 | .15005 |

| Contrast for climate and soil at half budget | AusPlots gain / lower bound | NEON gain / lower bound |
|---|---:|---:|
| Versus supervised half | +.00183 / −.00586 | −.00303 / −.01340 |
| Versus supervised full | −.00940 / −.02233 | −.00248 / −.02975 |
| Versus image teacher half | −.00068 / −.00748 | +.00679 / −.00450 |

Both equal-budget point gains fall below .01. The NEON point gap against the
full-label reference falls within .005, and both lower bounds fall below
−.005. The joint label-saving target remains unmet. The change in the
equal-budget advantage since the 2,048-survey pilot is +.00476 in AusPlots
and +.00483 in NEON, with lower bounds of −.00387 and −.01017. The direction
of this change remains uncertain. The field receipts use the same previously
inspected cohorts and support a descriptive comparison.

## Next diagnostic

Compare the same three 20,000-survey encoders with frozen image features and
fresh target classifiers. Keep the field folds, half-label sites, species
sets and initial target heads matched. Compare each distillation advantage
under frozen features with its corresponding advantage under the completed
fine-tuning protocol. A larger frozen-feature advantage would support the
hypothesis that adaptation changes the value of the transferred features.
The existing field folds provide development evidence for that diagnostic.
