"""Build and validate the two secondary Kaggle transfer comparisons."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import tempfile
from time import monotonic

import numpy as np
import torch
from torch import nn

from build_geolifeclef_target_transfer_job import notebook_code, select, write_json
from prepare_geolifeclef_target_inputs import OUT, TARGET, digest
from run_geolifeclef_target_transfer import (
    WIDTH, arrays, file_digest, make_model, paired, score, sentinel_channels,
    supported_classes, train_arm, unique_file,
)
from validate_geolifeclef_target_transfer import compare


METHODS = ("frozen", "half_labels")
METRICS = ("pretrained", "random", "frequency")


def stratified_half(rows, groups, seed):
    rng = np.random.default_rng(seed)
    strata = [rows[groups[rows] == label] for label in np.unique(groups[rows])]
    counts = np.array([len(values) // 2 for values in strata])
    odd = [i for i, values in enumerate(strata) if len(values) % 2]
    counts[rng.permutation(odd)[:len(rows) // 2 - counts.sum()].astype(int)] += 1
    return np.sort(np.concatenate([rng.permutation(values)[:count] for values, count in zip(strata, counts)]))


def setup_fold(truth, group, fitting, policy):
    classes = supported_classes(truth[fitting], group[fitting], policy["inventory"])
    if len(classes) < 2:
        raise ValueError("A diagnostic fit has fewer than two supported species")
    k = min(len(classes), max(1, int(np.median(truth[fitting].sum(1)))))
    frequency = truth[fitting][:, classes].sum(0)
    preferred = classes[np.argsort(-frequency, kind="stable")[:k]]
    fit = policy["fit"]
    updates = math.ceil(len(fitting) / fit["batch_size"]) * fit["epochs"]
    return classes, k, preferred, updates


def fit_frozen(images, truth, fitting, evaluation, classes, k, seed, state, fit, device):
    torch.manual_seed(seed)
    model = make_model(len(classes))
    head = model.head
    initial = hashlib.sha256(b"".join(tensor.detach().numpy().tobytes()
                                     for tensor in head.parameters())).hexdigest()
    if state is not None:
        loaded = model.load_state_dict(state, strict=False)
        if set(loaded.missing_keys) != {"head.weight", "head.bias"} or loaded.unexpected_keys:
            raise ValueError("The frozen encoder does not match the pinned target architecture")
    model.to(device).eval()
    size = fit["batch_size"]
    joined = np.concatenate((fitting, evaluation))
    with torch.no_grad():
        features = torch.cat([model.features(images[joined[start:start + size]])
                              for start in range(0, len(joined), size)])
    train_y = truth[fitting][:, classes]
    labels = torch.as_tensor(train_y, dtype=torch.float32, device=device)
    weight = torch.as_tensor(np.sqrt(len(fitting) / train_y.sum(0) - 1).clip(1, 32),
                             dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight)
    optimizer = torch.optim.AdamW(head.parameters(), lr=fit["learning_rate"], weight_decay=fit["weight_decay"])
    rng = np.random.default_rng(seed)
    updates = 0
    for _ in range(fit["epochs"]):
        order = rng.permutation(len(fitting))
        for start in range(0, len(fitting), size):
            selected = order[start:start + size]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(features[selected]), labels[selected])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite frozen probe optimization")
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), fit["gradient_norm_limit"], error_if_nonfinite=True)
            optimizer.step()
            updates += 1
    with torch.inference_mode():
        logits = head(features[len(fitting):])
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite frozen probe predictions")
        ranking = torch.argsort(logits, descending=True, stable=True)[:, :k].cpu().numpy()
    return classes[ranking], initial, updates


def diagnostic_summary(scores, groups, policy):
    return {**{f"{key}_sample_f1": float(scores[key].mean()) for key in METRICS},
            "paired": paired((scores["pretrained"] - scores["random"]).mean(0), groups, policy["bootstrap"])}


def evaluate_diagnostics(path, expected, weights, policy, device):
    rules = policy["assessment"]
    reflectance, truth, unknown, fold, group, _ = arrays(path, expected, rules["folds"])
    images = torch.from_numpy(sentinel_channels(reflectance, weights["mean"].numpy(), weights["std"].numpy())).to(device)
    output, stored = {}, {}
    shape = (len(rules["seeds"]), len(truth))
    for method in METHODS:
        fitter = fit_frozen if method == "frozen" else train_arm
        scores = {key: np.empty(shape, dtype=float) for key in METRICS}
        fits, supported = [], 0
        for number in range(rules["folds"]):
            full, evaluation = np.flatnonzero(fold != number), np.flatnonzero(fold == number)
            for j, seed in enumerate(rules["seeds"]):
                fitting = full if method == "frozen" else stratified_half(full, group, seed + 10000 * number)
                classes, k, preferred, updates = setup_fold(truth, group, fitting, policy)
                observed, unresolved = truth[evaluation], unknown[evaluation]
                supported += int(observed[:, classes].sum())
                for arm, state in (("pretrained", weights["state_dict"]), ("random", None)):
                    ranked, head, count = fitter(images, truth, fitting, evaluation, classes, k, seed, state,
                                                 policy["fit"], device)
                    if count != updates or (arm == "random" and head != first_head):
                        raise ValueError("Secondary comparison changed the shared head or update count")
                    first_head = head
                    scores[arm][j, evaluation], _ = score(observed, unresolved, ranked)
                scores["frequency"][j, evaluation], _ = score(observed, unresolved, np.tile(preferred, (len(evaluation), 1)))
                fits.append({"fold": number, "seed": seed, "training_plots": len(fitting), "matched_updates": updates,
                             "vocabulary_species": len(classes), "top_k": k})
            print(json.dumps({"method": method, "fold": number, "images": len(images)}), flush=True)
        output[method] = {**diagnostic_summary(scores, group, policy), "fits": fits,
                          "occurrence_coverage": supported / (truth.sum() * len(rules["seeds"]))}
        stored.update({f"{method}_{key}": value for key, value in scores.items()})
    return output, stored


def run_diagnostics(policy_sha, package_sha, checkpoint_sha):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if not torch.cuda.is_available():
        raise RuntimeError("Secondary transfer fitting requires a Kaggle GPU")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    root = Path("/kaggle/input")
    package = unique_file(root, "target_transfer_inputs_v1.json")
    source = unique_file(root, "sentinel_encoder.pt")
    config = package.parent / "target_transfer_policy.json"
    if (file_digest(package) != package_sha or file_digest(source) != checkpoint_sha
            or file_digest(config) != policy_sha):
        raise ValueError("A mounted diagnostic input differs from the primary assessment package")
    inputs, policy = json.loads(package.read_text()), json.loads(config.read_text())
    weights = torch.load(source, map_location="cpu", weights_only=True)
    if inputs["role"] != "assessment" or weights["width"] != WIDTH:
        raise ValueError("Invalid assessment role or encoder width for the secondary run")
    started = monotonic()

    def exceeded(*_):
        raise TimeoutError("Secondary experiment exceeded its fixed wall budget")

    signal.signal(signal.SIGALRM, exceeded)
    signal.alarm(int(60 * policy["fit"]["maximum_minutes"]))
    try:
        cohorts, per_plot = {}, {}
        for cohort in policy["cohorts"]:
            cohorts[cohort], values = evaluate_diagnostics(package.parent / f"{cohort}.npz",
                inputs["cohorts"][cohort]["array_sha256"], weights, policy, torch.device("cuda"))
            per_plot.update({f"{cohort}_{key}": value for key, value in values.items()})
        working = Path("/kaggle/working")
        scored = working / "target_transfer_row_scores.npz"
        np.savez_compressed(scored, **per_plot)
        report = {"status": "passed", "role": "diagnostics", "gpu": torch.cuda.get_device_name(),
                  "policy_sha256": policy_sha, "package_sha256": package_sha, "checkpoint_sha256": checkpoint_sha,
                  "row_scores_sha256": file_digest(scored), "elapsed_seconds": monotonic() - started,
                  "finished_utc": datetime.now(timezone.utc).isoformat(), "cohorts": cohorts}
        (working / "target_transfer_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    finally:
        signal.alarm(0)


def build_diagnostics():
    assessment = TARGET / "assessment_kaggle"
    bundle = json.loads((assessment / "contract.json").read_text())
    note = json.loads((assessment / "notebook" / "kernel-metadata.json").read_text())
    keys = ("policy_sha256", "package_sha256", "checkpoint_sha256")
    arguments = tuple(bundle[key] for key in keys)
    primary, last, _ = notebook_code("assessment", *arguments).rsplit("\n", 2)
    if not last.startswith("run("):
        raise ValueError("The primary notebook has an unexpected entry point")
    functions = ("stratified_half", "setup_fold", "fit_frozen", "diagnostic_summary", "evaluate_diagnostics",
                 "run_diagnostics")
    body = select(Path(__file__).read_text(), functions)
    code = (f"{primary}\n\nMETHODS = {METHODS!r}\nMETRICS = {METRICS!r}\n\n{body}\n\n"
            f"run_diagnostics{arguments!r}\n")
    compile(code, "target_diagnostics.ipynb", "exec")
    note["id"] = note["id"].replace("-assessment-", "-diagnostics-")
    note["title"] = "GLC25 Sentinel Transfer Diagnostics V1 20261129"
    with tempfile.TemporaryDirectory(prefix=".diagnostics-", dir=TARGET) as scratch:
        destination = TARGET / "diagnostics_kaggle"
        if destination.exists():
            raise FileExistsError(destination)
        staging = Path(scratch) / destination.name
        job = staging / "notebook"
        job.mkdir(parents=True)
        template = json.loads((assessment / "notebook" / note["code_file"]).read_text())
        template["cells"][0]["source"] = code.splitlines(keepends=True)
        write_json(job / note["code_file"], template)
        write_json(job / "kernel-metadata.json", note)
        write_json(staging / "contract.json", {
            **{key: bundle[key] for key in keys}, "role": "diagnostics", "notebook": note["id"],
            "notebook_code_sha256": hashlib.sha256(code.encode()).hexdigest(),
        })
        staging.rename(destination)
    print(note["id"])


def validate_diagnostics():
    stored = TARGET / "diagnostics_kaggle_output"
    receipt = json.loads((stored / "kaggle_retrieval.json").read_text())
    report_path = stored / "target_transfer_report.json"
    report = json.loads(report_path.read_text())
    row_file = stored / "target_transfer_row_scores.npz"
    contract = json.loads((TARGET / "diagnostics_kaggle" / "contract.json").read_text())
    bundle = TARGET / "assessment_kaggle" / "dataset"
    policy = json.loads((bundle / "target_transfer_policy.json").read_text())
    inputs = json.loads((bundle / "target_transfer_inputs_v1.json").read_text())
    if (receipt["status"] != "complete" or receipt["kernel"] != contract["notebook"]
            or receipt["notebook_code_sha256"] != contract["notebook_code_sha256"]
            or receipt["files_sha256"] != {report_path.name: digest(report_path), row_file.name: digest(row_file)}
            or report["status"] != "passed" or report["role"] != "diagnostics"
            or report["elapsed_seconds"] > 60 * policy["fit"]["maximum_minutes"]
            or report["row_scores_sha256"] != digest(row_file)
            or any(report[key] != contract[key] for key in ("policy_sha256", "package_sha256", "checkpoint_sha256"))):
        raise ValueError("Secondary results differ from the pinned execution or output receipt")
    rules = policy["assessment"]
    with np.load(row_file, allow_pickle=False) as numbered:
        for cohort in policy["cohorts"]:
            _, truth, _, fold, group, _ = arrays(bundle / f"{cohort}.npz",
                inputs["cohorts"][cohort]["array_sha256"], rules["folds"])
            for method in METHODS:
                result = report["cohorts"][cohort][method]
                scores = {key: numbered[f"{cohort}_{method}_{key}"] for key in METRICS}
                if any(x.shape != (len(rules["seeds"]), len(truth)) or not np.isfinite(x).all()
                       or x.min() < 0 or x.max() > 1 for x in scores.values()):
                    raise ValueError("Invalid numbered diagnostics")
                summary = diagnostic_summary(scores, group, policy)
                compare({key: result[key] for key in summary}, summary)
                expected, supported = [], 0
                for number in range(rules["folds"]):
                    full = np.flatnonzero(fold != number)
                    for seed in rules["seeds"]:
                        fitting = full if method == "frozen" else stratified_half(full, group, seed + 10000 * number)
                        classes, k, _, updates = setup_fold(truth, group, fitting, policy)
                        supported += int(truth[fold == number][:, classes].sum())
                        expected.append({"fold": number, "seed": seed, "training_plots": len(fitting),
                                         "matched_updates": updates, "vocabulary_species": len(classes), "top_k": k})
                if result["fits"] != expected:
                    raise ValueError("Diagnostic class and update budget validation failed")
                compare(result["occurrence_coverage"], float(supported / (truth.sum() * len(rules["seeds"]))))
    report["local_validation"] = {"kernel": receipt["kernel"], "version": receipt["version"],
                                  "numbered_scores_and_matched_budgets_reconciled": True}
    with (OUT / "target_diagnostics_v1.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("build", "validate"))
    if parser.parse_args().task == "build":
        build_diagnostics()
    else:
        validate_diagnostics()
