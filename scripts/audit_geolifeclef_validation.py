"""Audit the geography of the reused v30–34 GeoLifeCLEF development folds.

Run without options to verify the released aggregate tables. With --rebuild,
read the local, hash-checked development scores and recreate the geographic CSVs.
Each comparator is the refit within the same run. No survey rows are exported.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
VERSIONS = {30: 29, 31: 29, 32: 31, 33: 32, 34: 32}
CORE = ["Denmark", "Netherlands"]
OTHER = "Pooled smaller samples"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_contrasts(folder):
    anchored = None
    for v, control in VERSIONS.items():
        name = f"regression_per_survey_v{v}.csv"
        path = folder / f"v{v}_kaggle_output" / name
        artifacts = json.loads((folder / f"v{v}_summary.json").read_text())["artifacts"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        require(digest == artifacts.get("hashes", artifacts)[name], f"v{v} input drift")
        rows = pd.read_csv(path).set_index(["fold", "surveyId"], verify_integrity=True).sort_index()
        require(len(rows) == 31570 and rows.spatial_block.nunique() == 109, "Wrong sample")
        require(rows.index.get_level_values("surveyId").is_unique, "Survey reused across folds")
        geography = rows[["country", "spatial_block"]]
        require(not geography.isna().any().any(), "Missing geography")
        if anchored is None:
            anchored = geography.copy()
        pd.testing.assert_frame_equal(anchored[geography.columns], geography)
        scores = rows[[f"v{v}_f1", f"matched_v{control}_f1"]]
        require(((scores >= 0) & (scores <= 1)).all().all(), "Invalid F1")
        delta = scores.iloc[:, 0] - scores.iloc[:, 1]
        np.testing.assert_allclose(delta, rows.delta_f1, atol=1e-12, rtol=0)
        anchored[f"v{v}"] = delta
    return anchored.drop(columns="spatial_block")


def pool(rows):
    sizes = rows.country.map(rows.country.value_counts())
    labels = rows.country.where(sizes >= 30, OTHER)
    groups = rows.drop(columns="country").groupby(labels)
    table = groups.mean()
    table.insert(0, "surveys", groups.size())
    return table.sort_values("surveys", ascending=False, kind="stable").reset_index()


def summarize(table, scores):
    require(table.country.is_unique and not table.isna().any().any(), "Invalid group")
    require(table.surveys.sum() == 31570 and len(table) == 16, "Group coverage")
    require((table.surveys >= 30).all() and set(CORE + [OTHER]) <= set(table.country), "Scope")
    named = table.country.ne(OTHER)
    outside = ~table.country.isin(CORE)
    results = []
    for v, control in VERSIONS.items():
        x = table[f"v{v}"]
        require(x.between(-1, 1).all(), "Bad difference")
        weighted = np.average(x, weights=table.surveys)
        private = scores[v] - scores[control]
        # The unchanged v33 file is a check, never a successful prediction of direction.
        changed = v != 33
        if not changed:
            require((x == 0).all() and private == 0, "Unchanged reference drifted")
        results.append(
            dict(
                version=v, control=control, changed=changed,
                pooled=weighted, outside_core=np.average(x[outside], weights=table.surveys[outside]),
                country_mean=x[named].mean(), countries_up=int((x[named] > 0).sum()),
                countries_down=int((x[named] < 0).sum()), private_delta=private,
            )
        )
    return pd.DataFrame(results)


def ablations():
    """Only matched within-run changes. Effects cannot be added across removals."""
    rows = []
    for v in (25, 27, 31, 32):
        record = json.loads((RESULTS / f"v{v}_summary.json").read_text())
        if v == 25:
            study = record["internal_assessment"]
            effects = {k.removeprefix("without_"): -x
                       for k, x in study["ablations_delta_vs_full"].items()}
        elif v == 27:
            study = record["assessment"]
            effects = {k.removesuffix("_ablation_delta"): -x
                       for k, x in record["diagnosis"].items() if k.endswith("_ablation_delta")}
        else:
            study = record["repeated_spatial_regression"]
            effects = {k[8:-5]: study["gain"] - x for k, x in study.items()
                       if k.startswith("without_") and k.endswith("_gain")}
        for component, effect in effects.items():
            rows.append(dict(version=v, surveys=study["surveys"], component=component,
                             full_gain=study["gain"], reduced_gain=study["gain"] - effect,
                             full_minus_reduced=effect))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    out = RESULTS / "geolifeclef_validation"
    path = out / "country_effects.csv"
    checks = out / "validation_effects.csv"
    registry = json.loads((RESULTS / "experiment_registry.json").read_text())
    scores = {r["version"]: r["private_score"] for r in registry["official_submissions"]}
    table = pool(read_contrasts(RESULTS)) if args.rebuild else pd.read_csv(path)
    effects = summarize(table, scores)
    variants = out / "ablations.csv"
    if args.rebuild:
        out.mkdir(exist_ok=True)
        for data, file in [(table, path), (effects, checks), (ablations(), variants)]:
            data.to_csv(file, index=False, float_format="%.15f")
    pd.testing.assert_frame_equal(effects, pd.read_csv(checks), rtol=0, atol=1e-12)
    pd.testing.assert_frame_equal(ablations(), pd.read_csv(variants), rtol=0, atol=1e-12)
    tested = effects.loc[effects.changed]
    print(effects.to_string(index=False))
    for metric in ("pooled", "outside_core", "country_mean"):
        n = (np.sign(tested[metric]) == np.sign(tested.private_delta)).sum()
        print(f"{metric} agrees in {n}/{len(tested)} changed comparisons")


if __name__ == "__main__":
    main()
