# Experiment 1 · Kaggle execution guide and record

The [notebook](../notebooks/geolifeclef_fewshot_v1.ipynb) contains the full
training and scoring code. The user's private nmavros version 1 completed.
The [verified analysis](geolifeclef_fewshot_v1_results.md) records the
results and execution deviation. All five earlier assistant-submitted
notebooks were deleted while queued. The instructions below document the
original setup. No additional execution is needed for this analysis.

## Upload

1. Import the notebook into a private Kaggle notebook. Select a T4 GPU and
   turn Internet off.
2. Use **Add Input** to attach the inputs for one account from the same
   row below. No competition attachment is required.
3. Use **Save Version** and **Save & Run All**. The first progress line
   identifies the GPU. Each completed fold and seed prints a line with
   the cohort and three fits. The last line reports the seven sample-F1
   scores per cohort.

| Account | Dataset | Notebook output |
|---|---|---|
| Combined-input account | Private combined dataset with all six verified files | Already in the dataset |
| con1los | [glc25-transfer-assessment-inputs-v1-20261129](https://www.kaggle.com/datasets/con1los/glc25-transfer-assessment-inputs-v1-20261129) | [glc25-distill-source-scale-v1-20261129](https://www.kaggle.com/code/con1los/glc25-distill-source-scale-v1-20261129/output) |
| nmavros | [glc25-transfer-assessment-inputs-v1-20261129](https://www.kaggle.com/datasets/nmavros/glc25-transfer-assessment-inputs-v1-20261129) | [glc25-distill-source-scale-v1-20261129](https://www.kaggle.com/code/nmavros/glc25-distill-source-scale-v1-20261129/output) |

The dataset supplies the two field arrays, inventory policy and input
manifest. The combined dataset includes `source_distillation_encoders.pt`.
On the other two accounts the source notebook supplies that file.
The code checks file hashes before training. Each required file must appear
exactly once under `/kaggle/input`.

## Outputs and verification

Keep both `fewshot_report.json` and `fewshot_ranks.npz` from the same version
in a private folder. The first contains aggregate scores, training records
and the digest of the second, which contains numbered rankings. The local
validator recomputes scores against the original field arrays. Files
provided by the user establish numerical consistency. Remote execution
provenance requires a separate check against the actual Kaggle version.

For a downloaded pair in `data/geolifeclef_fewshot_manual/`, choose the local
reference package below. The combined input uses the con1los reference.
Add `--write` to archive a verified aggregate receipt. If
another copy finishes, keep its outputs in a different folder and use
`--replica` to compare with the first receipt.

```bash
PYTHONPATH=src:scripts:. .venv/bin/python scripts/validate_geolifeclef_fewshot.py \
  --user-output data/geolifeclef_fewshot_manual --account nmavros
```

## Execution record

On 28 December 2026 the [original protocol](geolifeclef_fewshot_v1.md)
specified a single private GPU execution. With the first job still queued,
the user requested an identical copy on the second account. Both private
jobs use version 1 and the same 35-minute execution limit per job.
The user then requested deletion and re-upload of both queued notebooks.
Kaggle confirmed deletion of notebook IDs 155713088 and 155719193 while
both were still queued. Neither yielded predictions. The replacements
have the suffix `-r2` and preserve the original notebook bytes.
The notebook file has SHA-256
`219bede21c79cb19b8d9d9ab8ed15e11fcbf974c470f4d7b546c45bc35c4e741`.
The two Kaggle sources have the same code digest and use the same local
hashes for the adaptation arrays, policy and 20,000-survey source weights.
Only the account and its private mount names differ.

The user requested the notebook for manual upload. Kaggle confirmed deletion
of both replacements (155723599 and 155723595) while queued. All four
deleted jobs produced zero field scores. The source notebooks remain intact.

The user then authorized a third account GPU job and an explicit private
copy of the inputs because the account could not access the other private
mounts. The combined dataset contains six files including attribution,
the original two inventory arrays and the exact encoder checkpoint. It
excludes field identifiers, species names, exact dates and coordinates.
The private dataset and notebook both use version 1. The notebook runs
offline with a Tesla T4 request and has no competition inputs.

The six files total 34,682,536 bytes. Each SHA-256 digest matched after
downloading the private copy from Kaggle. At the user's request Kaggle
confirmed deletion of the last notebook (155724898) while it was queued.
The combined private dataset remains available for manual use. No assistant
job produced predictions. No competition submission was made.

## User execution and verification on 29 December 2026

The user uploaded [nmavros version 1](https://www.kaggle.com/code/nmavros/notebookc5103ef6b8)
with the two nmavros inputs in the table. The authenticated Kaggle check
verified notebook 155725420, private status, completed version 1 and
the identical executable source. The reported Tesla T4 computation took
176.87 seconds. Kaggle reported **Internet enabled** despite the offline
requirement. The [verification record](../results/geolifeclef_fewshot/field_v1.json)
keeps that deviation explicit. The original offline checks remain intact.

The [user-run verifier](../scripts/verify_geolifeclef_fewshot_user.py)
checks the private exports and pinned code, then calls the local numerical
validator. It found no difference in any of the 1,576 ordered baseline
lists. The [analysis and reproduction commands](geolifeclef_fewshot_v1_results.md)
use the first validated output. Any identical copy would share the
development geography and seeds and could only check reproducibility.
