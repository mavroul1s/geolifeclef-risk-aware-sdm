"""Check matched budget, aggregate claims and numbered row results from Kaggle."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import numpy as np

from prepare_geolifeclef_target_inputs import COHORTS, OUT, TARGET, digest
from prepare_geolifeclef_target_inventories import POLICY, picked_inputs
from run_geolifeclef_target_transfer import arrays, development_precision, paired, supported_classes


METRICS = ("pretrained", "random", "masked_pretrained", "masked_random", "frequency")


def compare(actual, expected):
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            raise ValueError("A Kaggle result uses unexpected metric keys")
        for key, value in expected.items():
            compare(actual[key], value)
    elif expected is None:
        if actual is not None:
            raise ValueError("A missing pilot precision parameter changed")
    elif not isinstance(actual, (int, float)) or not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12):
        raise ValueError("A printed score does not match its numbered row output")


def validate_cohort(name, source, roles, report, values, policy):
    fields = source["cohorts"][name]
    _, truth, _, fold, group, provider = arrays(
        roles / f"{name}.npz", fields["array_sha256"], policy[source["role"]]["folds"])
    n = len(fold)
    seeds = policy[source["role"]]["seeds"]
    for field, expected in (("fold", fold), ("group", group), ("provider", provider)):
        np.testing.assert_array_equal(values[f"{name}_{field}"], expected)
    scores = {label: values[f"{name}_{label}"] for label in METRICS}
    for label, matrix in scores.items():
        if matrix.shape != ((n,) if label == "frequency" else (len(seeds), n)) or (
                not np.isfinite(matrix).all() or matrix.min() < 0 or matrix.max() > 1):
            raise ValueError("Kaggle returned invalid per-plot F1")
    result = report["cohorts"][name]
    fit = policy["fit"]
    occurrences = 0
    for fold_no, row in enumerate(result["folds"]):
        train, test = fold != fold_no, fold == fold_no
        classes = supported_classes(truth[train], group[train], policy["inventory"])
        occurrences += int(truth[test][:, classes].sum())
        if (row["fold"] != fold_no or row["training_plots"] != int(train.sum())
                or row["evaluation_plots"] != int(test.sum())
                or row["evaluation_groups"] != len(np.unique(group[test]))
                or row["vocabulary_species"] != fields["adaptation_vocabulary_by_fold"][fold_no]
                or row["vocabulary_species"] != len(classes)
                or row["top_k"] != min(len(classes), max(1, int(np.median(truth[train].sum(1)))))
                or [item["seed"] for item in row["seeds"]] != seeds):
            raise ValueError("Kaggle evaluated a different fold or label vocabulary")
        steps = math.ceil(train.sum() / fit["batch_size"]) * fit["epochs"]
        compare(row["frequency_sample_f1"], float(scores["frequency"][test].mean()))
        for j, item in enumerate(row["seeds"]):
            if item["matched_updates"] != steps:
                raise ValueError("Kaggle arms have an unexpected target update count")
            compare(item["pretrained_sample_f1"], float(scores["pretrained"][j, test].mean()))
            compare(item["random_sample_f1"], float(scores["random"][j, test].mean()))
    if len(result["folds"]) != policy[source["role"]]["folds"]:
        raise ValueError("A required held-out fold is missing")
    delta = (scores["pretrained"] - scores["random"]).mean(0)
    expected = paired(delta, group, policy["bootstrap"])
    compare(result["paired"], expected)
    compare(result["masked_inventory_sensitivity"], paired(
        (scores["masked_pretrained"] - scores["masked_random"]).mean(0), group, policy["bootstrap"]))
    pc = provider == 1
    compare(result["planetary_computer_sensitivity"],
            paired(delta[pc], group[pc], policy["bootstrap"]) if pc.any() else None)
    for key, label in (("pretrained", "pretrained"), ("random", "random"), ("frequency", "frequency")):
        compare(result[f"{key}_sample_f1"], float(scores[label].mean()))
    compare(result["confirmed_occurrences_with_adaptation_support"], float(occurrences / truth.sum()))
    if source["role"] == "development":
        compare(result["development_precision"], development_precision(delta, group))
    else:
        p = policy["assessment"]
        admitted = n >= p["minimum_assessed_plots"] and expected["groups"] >= p["minimum_assessed_groups"]
        passes = admitted and expected["mean_gain"] >= p["minimum_paired_sample_f1_gain"] and expected["simultaneous_lower_bound"] > 0
        if result["admitted"] is not admitted or result["passes"] is not passes:
            raise ValueError("The paper claim does not match the preregistered target gate")


def validate(role):
    bundle = TARGET / f"{role}_kaggle"
    source = json.loads((bundle / "contract.json").read_text())
    path = bundle / "dataset"
    policy = json.loads((path / "target_transfer_policy.json").read_text())
    output = TARGET / f"{role}_kaggle_output"
    file = output / "target_transfer_report.json"
    row_scores = output / "target_transfer_row_scores.npz"
    retrieval = json.loads((output / "kaggle_retrieval.json").read_text())
    if (retrieval["status"] != "complete" or retrieval["kernel"] != source["notebook"]
            or retrieval["notebook_code_sha256"] != source["notebook_code_sha256"]
            or retrieval["files_sha256"] != {file.name: digest(file), row_scores.name: digest(row_scores)}):
        raise ValueError("The target output differs from the recorded private Kaggle version")
    report = json.loads(file.read_text())
    if (report["status"] != "passed" or report["role"] != role
            or report["role"] != source["role"] or report["policy_sha256"] != source["policy_sha256"]
            or digest(path / "target_transfer_policy.json") != source["policy_sha256"]
            or report["checkpoint_sha256"] != source["checkpoint_sha256"]
            or report["package_sha256"] != source["package_sha256"]
            or digest(path / "target_transfer_inputs_v1.json") != source["package_sha256"]
            or digest(TARGET / f"{role}_inventory" / "manifest.json") != source["local_inventory_manifest_sha256"]
            or report["row_scores_sha256"] != digest(row_scores)
            or report["elapsed_seconds"] > 60 * policy["fit"]["maximum_minutes"]
            or set(report["cohorts"]) != set(COHORTS)):
        raise ValueError("The downloaded job does not match its frozen input and output receipts")
    with np.load(row_scores, allow_pickle=False) as values:
        expected_names = {f"{cohort}_{label}" for cohort in COHORTS
                          for label in (*METRICS, "fold", "group", "provider")}
        if set(values.files) != expected_names:
            raise ValueError("Kaggle output contains unexpected arrays")
        for name in COHORTS:
            validate_cohort(name, source, path, report, values, policy)
    if role == "assessment" and report["joint_primary_success"] is not all(
            row["passes"] for row in report["cohorts"].values()):
        raise ValueError("The recorded joint decision does not match the component decisions")
    report["local_validation"] = {"numbered_scores_and_gates_reconciled": True, "kernel": source["notebook"],
                                  "version": retrieval["version"],
                                  "notebook_code_sha256": retrieval["notebook_code_sha256"],
                                  "inventory_code_sha256": source["inventory_code_sha256"],
                                  "remote_report_sha256": digest(file)}
    with (OUT / f"target_{role}_v1.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report, indent=2, allow_nan=False))


def plan_assessment():
    development = OUT / "target_development_v1.json"
    checked = json.loads(development.read_text())
    folder, selected = picked_inputs("assessment")
    manifest = json.loads((folder / "manifest.json").read_text())
    policy = json.loads(POLICY.read_text())
    policy_sha = digest(POLICY)
    inventory_code = digest(Path(__file__).with_name("prepare_geolifeclef_target_inventories.py"))
    if (checked["status"] != "passed" or checked["role"] != "development" or checked["policy_sha256"] != policy_sha
            or inventory_code != checked["local_validation"]["inventory_code_sha256"]):
        raise ValueError("Assessment planning requires the validated pilot and matching inventory code")
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "status": "planned",
              "assessment_species_outcomes_opened": False, "policy_sha256": policy_sha,
              "assessment_margin_sample_f1": policy["assessment"]["minimum_paired_sample_f1_gain"],
              "development_report_sha256": digest(development), "inventory_code_sha256": inventory_code,
              "frozen_assessment_input_sha256": digest(folder / "manifest.json"), "cohorts": {}}
    for cohort in COHORTS:
        if not manifest["cohorts"][cohort].get("prior_groups_removed_before_outcomes"):
            raise ValueError("An assessment cohort overlaps the prior geographic roles")
        precision = checked["cohorts"][cohort]["development_precision"]
        counts = selected[cohort].spatial_group.value_counts().to_numpy()
        n, g = len(selected[cohort]), len(counts)
        squared_share = float(np.square(counts / n).sum())
        sd, icc = precision["paired_standard_deviation"], precision["nonnegative_icc_estimate"]
        if icc is None or not (0 <= icc <= 1 and math.isfinite(sd)):
            raise ValueError("The pilot cannot estimate paired spatial precision")
        report["cohorts"][cohort] = {"numbered_images": n, "geographic_groups": g,
            "concentration_effective_group_count": 1 / squared_share,
            "largest_group_fraction": float(counts[0] / n), "pilot_paired_f1_sd": sd, "pilot_nonnegative_icc": icc,
            "planning_lower_bound_allowance_before_inventory_attrition": 1.96 * sd * math.sqrt(
                (1 - icc) / n + icc * squared_share),
            "reference_allowance_at_minimum_balanced_plot_and_group_counts":
                precision["reference_lower_bound_allowance_at_200_plots_12_balanced_groups"]}
    with (OUT / "assessment_precision_v1.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("development", "assessment", "plan-assessment"))
    task = parser.parse_args().task
    if task == "plan-assessment":
        plan_assessment()
    else:
        validate(task)
