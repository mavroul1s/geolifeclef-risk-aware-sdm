"""Evaluate the fixed prediction archive on five-plot wetland inventories, locally only."""

import argparse
import json
from collections import defaultdict

import numpy as np
from audit_geolifeclef_sampling_transfer import check_contrast, check_numbers
from freeze_geolifeclef_nwca import LOCK
from prepare_geolifeclef_neon_area import save
from prepare_geolifeclef_nwca import BASE, OUT, RECEIPT, SEAL, prepare, read_role
from run_geolifeclef_sampling import PairedResampling, as_csv, file_digest, require
from screen_geolifeclef_nwca import CFG, record
from validate_geolifeclef_neon_area import contrast

METHODS = ("supervised", "distance", "frequency")


def per_site(truth, calls):
    require(
        len(calls) == len(truth)
        and np.issubdtype(calls.dtype, np.integer)
        and calls.min() >= 0
        and calls.max() < truth.shape[1]
        and (np.diff(np.sort(calls, axis=1), axis=1) > 0).all(),
        "Invalid list",
    )
    correct = np.take_along_axis(truth, calls, axis=1)
    f1 = 2 * correct.sum(1) / (truth.sum(1) + calls.shape[1])
    # Independently decode the prediction lists as sets including for empty inventories.
    other = []
    for y, p in zip(truth, calls, strict=True):
        target = set(np.flatnonzero(y))
        preds = set(p)
        other.append(2 * len(target & preds) / (len(target) + len(preds)))
    np.testing.assert_array_equal(f1, other)
    return f1, correct


def summarize(truth, groups, jobs, ids, archive):
    boot = PairedResampling(
        groups, CFG["draw_count"], CFG["bootstrap_draws"], CFG["bootstrap_seed"]
    )
    freq = truth.sum(0)
    bands = {
        "one_two": (freq > 0) & (freq <= 2),
        "three_nine": (freq >= 3) & (freq < 10),
        "ten_plus": freq >= 10,
    }
    total = truth.sum(1)
    values = defaultdict(list)
    draw_scores = []
    for key, (_, _, y, core, _, _) in jobs.items():
        seed, arm = key.split("_")
        seen = ids[y.any(0)]
        eligible = ids[core]
        for prop, columns in [("exposure", seen), ("eligibility", eligible)]:
            values[prop, arm].append(truth[:, columns].sum(1))
        for method in METHODS:
            calls = archive[key + "_" + method]
            require(np.isin(calls, eligible).all(), "Prediction outside locked classes")
            f1, correct = per_site(truth, calls)
            values[method, arm].append(f1)
            row = {
                "seed": int(seed),
                "arm": arm,
                "method": method,
                "sample_f1": float(f1.mean()),
                "hits": int(correct.sum()),
            }
            for name, band in bands.items():
                hit = (correct & band[calls]).sum(1)
                row[name + "_hits"] = int(hit.sum())
                row[name + "_f1"] = float((2 * hit / (total + calls.shape[1])).mean())
            require(
                abs(sum(row[k + "_f1"] for k in bands) - row["sample_f1"]) < 1e-12,
                "Incorrect F1 decomposition",
            )
            draw_scores.append(row)
    summaries = []
    comparisons = []
    sensitivity = {}
    for method in (*METHODS, "exposure", "eligibility"):
        counts = method not in METHODS
        denominator = total if counts else np.ones(len(total))
        a, b = [np.stack(values[method, arm]) for arm in ("wide", "dense")]
        require(a.shape == b.shape == (CFG["draw_count"], len(groups)), "Incomplete draw set")
        for arm, mat in (("wide", a), ("dense", b)):
            summary = {
                "method": method,
                "arm": arm,
                "mean": float(mat.sum(1).mean() / denominator.sum()),
            }
            if not counts:
                rows = [r for r in draw_scores if r["method"] == method and r["arm"] == arm]
                summary["hits_per_draw"] = float(np.mean([r["hits"] for r in rows]))
                for name, band in bands.items():
                    n = int(freq[band].sum())
                    summary[name + "_occurrences"] = n
                    summary[name + "_recall"] = (
                        float(np.mean([r[name + "_hits"] for r in rows]) / n) if n else None
                    )
                    summary[name + "_f1"] = float(np.mean([r[name + "_f1"] for r in rows]))
            summaries.append(summary)
        row = contrast(
            boot,
            a,
            b,
            denominator,
            {"target_gain": CFG["minimum_gain"]},
            method + "_wide_minus_dense",
            method == "supervised",
        )
        if not counts:
            alt, details = check_contrast(
                a - b, groups, CFG["bootstrap_draws"], CFG["bootstrap_seed"]
            )
            check_numbers(alt, row)
            sensitivity[method] = details
        comparisons.append(row)
    return {"draws": draw_scores, "scores": summaries, "comparisons": comparisons}, sensitivity


def evaluate(write):
    plan, _, _, _, g, adapt, _, ids, jobs = prepare()
    prediction = json.loads(SEAL.read_text())
    path = BASE / "locked_predictions.npz"
    require(
        prediction["predictions_sha256"] == file_digest(path)
        and prediction["cohort_sha256"] == file_digest(LOCK)
        and prediction["design_sha256"] == plan["design_sha256"]
        and prediction["fits"] == 100
        and not prediction["test_labels_used"],
        "Unsealed test",
    )
    with np.load(path, allow_pickle=False) as archive:
        require(
            set(archive.files) == {key + "_" + method for key in jobs for method in METHODS},
            "Unexpected predictions",
        )
        bits, counts = read_role("test")
        tables, checks = summarize(bits > 0, g[~adapt], jobs, ids, archive)
    digests = {}
    for name, rows in tables.items():
        dest = OUT / f"field_{name}.csv"
        save(dest, as_csv(rows), write)
        digests[dest.name] = file_digest(dest)
    (primary,) = [r for r in tables["comparisons"] if r["primary"]]
    result = {
        "study": CFG["study"],
        "protocol_sha256": plan["protocol_sha256"],
        "config_sha256": plan["config_sha256"],
        "cohort_sha256": file_digest(LOCK),
        "adaptation_sha256": file_digest(RECEIPT),
        "prediction_lock_sha256": file_digest(SEAL),
        "test_sites": plan["test_sites"],
        "test_groups": len(np.unique(g[~adapt])),
        "test_area_per_site_m2": 500,
        "test_inventory": counts,
        "bootstrap_draws": CFG["bootstrap_draws"],
        "paired_draws": CFG["draw_count"],
        "independent_set_score_checks": len(tables["draws"]) * plan["test_sites"],
        "sensitivity": checks,
        "replication_passed": primary["passes_target"],
        "tables": digests,
    }
    record(OUT / "field_v1.json", result, write)
    print(json.dumps(result, indent=2))
    print((OUT / "field_comparisons.csv").read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    evaluate(p.parse_args().write)
