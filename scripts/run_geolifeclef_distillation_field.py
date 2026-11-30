"""Test matched distillation encoders on the previously inspected field cohorts."""

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch

from geolifeclef.transfer_sentinel import sentinel_channels
from scripts.geolifeclef_target_diagnostics import stratified_half
from scripts.run_geolifeclef_transfer_source import WIDTH
from scripts.run_geolifeclef_target_transfer import (
    arrays, file_digest, paired, score, supported_classes, train_arm, unique_file,
)


FIELD_ARMS = {
    "labels_half": "labels",
    "image_teacher_half": "image_teacher",
    "environment_teacher_half": "environment_teacher",
    "labels_full": "labels",
}
CONTRASTS = {
    "environment_vs_labels_half": ("environment_teacher_half", "labels_half"),
    "environment_half_vs_labels_full": ("environment_teacher_half", "labels_full"),
    "environment_vs_image_teacher_half": ("environment_teacher_half", "image_teacher_half"),
}


def field_plans(truth, fold, group, field, policy):
    """Return the fixed field budgets and training vocabularies."""
    plans = []
    for number in range(field["folds"]):
        full = np.flatnonzero(fold != number)
        heldout = np.flatnonzero(fold == number)
        half = stratified_half(full, group, field["subset_seed"] + number)
        choices = {}
        for name, fitting in (("half", half), ("full", full)):
            classes = supported_classes(truth[fitting], group[fitting], policy["inventory"])
            if len(classes) < 2:
                raise ValueError("One field adaptation subset has fewer than two supported species")
            k = max(1, min(len(classes), int(np.median(truth[fitting].sum(1)))))
            choices[name] = (fitting, classes, k)
        plans.append((heldout, choices))
    return plans


def paired_field_contrasts(scores, group, policy):
    options = dict(policy["bootstrap"], per_cohort_lower_tail=.05 / (len(CONTRASTS) * len(policy["cohorts"])))
    differences = {key: paired((scores[left] - scores[right]).mean(0), group, options)
                   for key, (left, right) in CONTRASTS.items()}
    return differences, options["per_cohort_lower_tail"]


def summarize_field(scores, group, field, policy):
    differences, lower_tail = paired_field_contrasts(scores, group, policy)
    same = differences["environment_vs_labels_half"]
    fewer = differences["environment_half_vs_labels_full"]
    advantage = differences["environment_vs_image_teacher_half"]
    return {
        "sample_f1": {arm: float(values.mean()) for arm, values in scores.items()},
        "descriptive_paired_differences": differences,
        "pilot_point_targets": {
            "equal_label_gain": same["mean_gain"] >= field["equal_label_practical_gain"],
            "full_reference_noninferiority": fewer["mean_gain"] >= -field["full_label_noninferiority_margin"],
            "environmental_teacher_advantage": advantage["mean_gain"] > 0,
        },
        "descriptive_per_comparison_lower_tail": lower_tail,
    }


def field_array_metadata(fitting, classes, k, fit):
    return {"adaptation_plots": len(fitting), "supported_species": len(classes), "top_k": k,
            "updates": math.ceil(len(fitting) / fit["batch_size"]) * fit["epochs"]}


def run_field_cohort(path, array_sha, weights, field, policy, device):
    reflectance, truth, unknown, folds, groups, _ = arrays(path, array_sha, field["folds"])
    features = torch.from_numpy(sentinel_channels(reflectance, weights["mean"].numpy(), weights["std"].numpy())).to(device)
    plans = field_plans(truth, folds, groups, field, policy)
    fit = policy["fit"]
    scores = {arm: np.full((len(field["seeds"]), len(truth)), np.nan) for arm in FIELD_ARMS}
    predictions, records = {}, []
    coverage = {"half": 0, "full": 0}
    for fold, (heldout, choices) in enumerate(plans):
        observations, unresolved = truth[heldout], unknown[heldout]
        record = {"fold": fold, "evaluation_plots": len(heldout),
                  "evaluation_groups": len(np.unique(groups[heldout])),
                  "budgets": {}, "seeds": []}
        for budget, (fitting, classes, k) in choices.items():
            coverage[budget] += int(observations[:, classes].sum())
            record["budgets"][budget] = field_array_metadata(fitting, classes, k, fit)
        for i, seed in enumerate(field["seeds"]):
            by_arm = {}
            for arm, encoder in FIELD_ARMS.items():
                budget = "full" if arm == "labels_full" else "half"
                fitting, classes, k = choices[budget]
                ranked, initial, updates = train_arm(features, truth, fitting, heldout, classes,
                                                     k, seed, weights["encoders"][encoder], fit, device)
                if updates != record["budgets"][budget]["updates"]:
                    raise AssertionError("The field adaptation used an unexpected update budget")
                by_arm[arm] = {"head_initial_sha256": initial, "updates": updates}
                predictions[f"{fold}_{seed}_{arm}"] = ranked.astype(np.int16)
                scores[arm][i, heldout] = score(observations, unresolved, ranked)[0]
            if len({value["head_initial_sha256"] for arm, value in by_arm.items() if arm.endswith("_half")}) != 1:
                raise AssertionError("Matched half-label models did not start with identical field heads")
            record["seeds"].append({"seed": seed, "arms": by_arm})
        records.append(record)
        print(json.dumps({"stage": "field_fold", "dataset": path.stem, "fold": fold,
                          "evaluation_plots": len(heldout)}), flush=True)
    if not all(np.isfinite(values).all() for values in scores.values()):
        raise AssertionError("The field pilot is missing predictions")
    summary = summarize_field(scores, groups, field, policy)
    summary["heldout_occurrence_support"] = {budget: count / int(truth.sum()) for budget, count in coverage.items()}
    return {**summary, "folds": records}, predictions


def field_run(config, config_sha, input_sha, checkpoint_sha, target_policy_sha, output):
    field = config["field"]
    if not torch.cuda.is_available():
        raise RuntimeError("The field distillation pilot requires a private Kaggle GPU")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    root = Path("/kaggle/input")
    began = time.monotonic()

    def expire(*_):
        raise TimeoutError("Fixed field distillation wall time exceeded")

    signal.signal(signal.SIGALRM, expire)
    signal.alarm(field["maximum_minutes"] * 60)
    try:
        path = unique_file(root, "target_transfer_inputs_v1.json")
        policy_path = unique_file(root, "target_transfer_policy.json")
        checkpoint = unique_file(root, "source_distillation_encoders.pt")
        if (file_digest(path) != input_sha or file_digest(checkpoint) != checkpoint_sha
                or file_digest(policy_path) != target_policy_sha):
            raise ValueError("The mounted inputs differ from the pinned field pilot package")
        inputs = json.loads(path.read_text())
        target_policy = json.loads(policy_path.read_text())
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if weights["width"] != WIDTH or set(weights["encoders"]) != set(FIELD_ARMS.values()):
            raise ValueError("Unexpected source distillation encoders")
        if inputs["role"] != "assessment":
            raise ValueError("The field pilot requires the exact previously inspected field arrays")
        device = torch.device("cuda")
        results, predictions = {}, {}
        for name in target_policy["cohorts"]:
            package = path.parent / f"{name}.npz"
            aggregate, values = run_field_cohort(package, inputs["cohorts"][name]["array_sha256"],
                                                 weights, field, target_policy, device)
            results[name] = aggregate
            predictions.update({f"{name}_{key}": array for key, array in values.items()})
        score_path = output / "field_distillation_ranks.npz"
        np.savez_compressed(score_path, **predictions)
        report = {"status": "passed", "role": "previously_inspected_field_development",
                  "config_sha256": config_sha, "inputs_sha256": input_sha, "checkpoint_sha256": checkpoint_sha,
                  "target_policy_sha256": target_policy_sha, "ranks_sha256": file_digest(score_path),
                  "cohorts": results, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                  "elapsed_seconds": time.monotonic() - began, "finished_utc": datetime.now(timezone.utc).isoformat(),
                  "fresh_assessment": False, "competition_submission": False}
        (output / "field_distillation_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(report, allow_nan=False), flush=True)
    finally:
        signal.alarm(0)
