"""Fit the matched Sentinel transfer comparison on a private Kaggle GPU."""

import hashlib
import json
import math
import os
from pathlib import Path
import signal
from datetime import datetime, timezone
from time import monotonic

import numpy as np
import torch
from torch import nn

from geolifeclef.transfer_sentinel import sentinel_channels
from run_geolifeclef_transfer_source import WIDTH, make_model


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unique_file(root, name):
    paths = sorted(root.rglob(name))
    if len(paths) != 1:
        raise ValueError(f"Kaggle mount must contain one {name}")
    return paths[0]


def arrays(path, expected, folds):
    if file_digest(path) != expected:
        raise ValueError("The local inventory array package changed")
    with np.load(path, allow_pickle=False) as file:
        if set(file.files) != {"imagery", "confirmed", "unresolved_compatible", "fold", "group", "provider"}:
            raise ValueError("A target archive contains unexpected values")
        images = file["imagery"]
        truth, unknown = file["confirmed"], file["unresolved_compatible"]
        fold, group, provider = file["fold"], file["group"], file["provider"]
    n = len(images)
    if (images.shape != (n, 4, 64, 64) or images.dtype != np.float16
            or not np.isfinite(images).all() or images.min() < 0 or images.max() > 2
            or truth.ndim != 2 or truth.shape[0] != n or unknown.shape != truth.shape
            or truth.dtype != np.bool_ or unknown.dtype != np.bool_ or np.any(unknown & truth)
            or not truth.any(1).all() or any(x.shape != (n,) for x in (fold, group, provider))
            or not all(np.issubdtype(x.dtype, np.integer) for x in (fold, group, provider))
            or set(fold) != set(range(folds)) or group.min() < 0 or not set(provider) <= {0, 1}
            or any(len(set(fold[group == key])) != 1 for key in np.unique(group))):
        raise ValueError("Target arrays do not satisfy their fixed geometry, inventory or fold contract")
    return images, truth, unknown, fold, group, provider


def supported_classes(truth, groups, inventory):
    occurrences = truth.sum(0)
    seen = np.stack([truth[groups == key].any(0) for key in np.unique(groups)]).sum(0)
    return np.flatnonzero((occurrences >= inventory["minimum_adaptation_plot_occurrences_per_class"])
                          & (seen >= inventory["minimum_adaptation_groups_per_class"]))


def predict(model, images, rows, batch_size, k):
    model.eval()
    result = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            logits = model(images[rows[start:start + batch_size]])
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite adaptation predictions")
            result.append(torch.argsort(logits, descending=True, stable=True)[:, :k].cpu().numpy())
    return np.concatenate(result)


def train_arm(images, labels, train, evaluation, selected_classes, k, seed, weights, fit, device):
    torch.manual_seed(seed)
    model = make_model(len(selected_classes))
    initial_head = hashlib.sha256(b"".join(tensor.detach().numpy().tobytes()
                                          for tensor in model.head.parameters())).hexdigest()
    if weights is not None:
        missing = model.load_state_dict(weights, strict=False)
        if set(missing.missing_keys) != {"head.weight", "head.bias"} or missing.unexpected_keys:
            raise ValueError("The pretrained encoder does not match the target architecture")
    model.to(device)
    train_labels = labels[train][:, selected_classes]
    frequency = train_labels.sum(0)
    label_tensor = torch.as_tensor(train_labels, dtype=torch.float32, device=device)
    weight = torch.as_tensor(np.sqrt(len(train) / frequency - 1).clip(1, 32),
                             dtype=torch.float32, device=device)
    objective = nn.BCEWithLogitsLoss(pos_weight=weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=fit["learning_rate"], weight_decay=fit["weight_decay"])
    generator = np.random.default_rng(seed)
    updates = 0
    for _ in range(fit["epochs"]):
        model.train()
        order = generator.permutation(len(train))
        for start in range(0, len(order), fit["batch_size"]):
            indices = order[start:start + fit["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(images[train[indices]]), label_tensor[indices])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite adaptation loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), fit["gradient_norm_limit"], error_if_nonfinite=True)
            optimizer.step()
            updates += 1
    predicted = predict(model, images, evaluation, fit["batch_size"], k)
    return selected_classes[predicted], initial_head, updates


def score(truth, unknown, predicted):
    row = np.arange(len(truth))[:, None]
    hits = truth[row, predicted].sum(1)
    total = truth.sum(1)
    covered_predictions = (~unknown[row, predicted]).sum(1)
    return 2 * hits / (total + predicted.shape[1]), 2 * hits / (total + covered_predictions)


def paired(values, groups, config):
    names, inverse = np.unique(groups, return_inverse=True)
    counts = np.bincount(inverse)
    totals = np.bincount(inverse, weights=values)
    draws = np.random.default_rng(config["seed"]).integers(len(names), size=(config["repetitions"], len(names)))
    distribution = totals[draws].sum(1) / counts[draws].sum(1)
    return {"mean_gain": float(values.mean()), "simultaneous_lower_bound": float(np.quantile(
        distribution, config["per_cohort_lower_tail"])), "groups": len(names),
            "plots": len(values), "largest_group_fraction": float(counts.max() / len(values))}


def development_precision(values, groups):
    grouplabels, inverse = np.unique(groups, return_inverse=True)
    count = np.bincount(inverse)
    average = np.bincount(inverse, weights=values) / count
    variance = float(values.var(ddof=1))
    correlation = None
    if len(grouplabels) > 1 and len(values) > len(grouplabels):
        ms_between = (count * np.square(average - values.mean())).sum() / (len(grouplabels) - 1)
        ms_within = np.square(values - average[inverse]).sum() / (len(values) - len(grouplabels))
        effective_count = (len(values) - np.square(count).sum() / len(values)) / (len(grouplabels) - 1)
        denominator = ms_between + (effective_count - 1) * ms_within
        correlation = float(np.clip((ms_between - ms_within) / denominator, 0, 1)) if denominator else 0.
    reference_width = None if correlation is None else 1.96 * math.sqrt(
        variance * ((1 - correlation) / 200 + correlation / 12))
    return {"paired_standard_deviation": math.sqrt(variance), "nonnegative_icc_estimate": correlation,
            "reference_lower_bound_allowance_at_200_plots_12_balanced_groups": reference_width}


def evaluate_cohort(name, path, expected, weights, policy, role, device):
    rules = policy[role]
    reflectance, truth, unknown, folds, groups, provider = arrays(path, expected, rules["folds"])
    images = torch.from_numpy(sentinel_channels(reflectance, weights["mean"].numpy(), weights["std"].numpy())).to(device)
    seeds = rules["seeds"]
    fit = policy["fit"]
    supported = np.zeros(len(images), dtype=int)
    shape = (len(seeds), len(reflectance))
    pre, fresh, pre_known, fresh_known = (np.empty(shape, dtype=float) for _ in range(4))
    frequency_score = np.empty(len(reflectance), dtype=float)
    report = []
    for fold in range(rules["folds"]):
        fitting = np.flatnonzero(folds != fold)
        evaluation = np.flatnonzero(folds == fold)
        classes = supported_classes(truth[fitting], groups[fitting], policy["inventory"])
        if len(classes) < 2:
            raise ValueError("An adaptation fold lacks two supported species")
        k = min(len(classes), max(1, int(np.median(truth[fitting].sum(1)))))
        frequency = truth[fitting][:, classes].sum(0)
        preferred = classes[np.argsort(-frequency, kind="stable")[:k]]
        observed, unresolved = truth[evaluation], unknown[evaluation]
        frequency_score[evaluation], _ = score(observed, unresolved, np.tile(preferred, (len(evaluation), 1)))
        supported[evaluation] = observed[:, classes].sum(1)
        update_budget = math.ceil(len(fitting) / fit["batch_size"]) * fit["epochs"]
        by_seed = []
        for j, seed in enumerate(seeds):
            start = monotonic()
            pre_rank, pre_head, pre_updates = train_arm(
                images, truth, fitting, evaluation, classes, k, seed, weights["state_dict"], fit, device)
            random_rank, random_head, random_updates = train_arm(
                images, truth, fitting, evaluation, classes, k, seed, None, fit, device)
            if pre_head != random_head or pre_updates != update_budget or random_updates != update_budget:
                raise ValueError("The two arms do not share the initial classifier and step budget")
            pre[j, evaluation], pre_known[j, evaluation] = score(observed, unresolved, pre_rank)
            fresh[j, evaluation], fresh_known[j, evaluation] = score(observed, unresolved, random_rank)
            fit_row = {"seed": seed, "pretrained_sample_f1": float(pre[j, evaluation].mean()),
                       "random_sample_f1": float(fresh[j, evaluation].mean()), "matched_updates": update_budget,
                       "seconds": monotonic() - start}
            by_seed.append(fit_row)
            print(json.dumps({"cohort": name, "fold": fold, **fit_row}), flush=True)
        report.append({"fold": fold, "training_plots": len(fitting), "evaluation_plots": len(evaluation),
                       "evaluation_groups": len(np.unique(groups[evaluation])), "vocabulary_species": len(classes),
                       "top_k": k, "frequency_sample_f1": float(frequency_score[evaluation].mean()),
                       "seeds": by_seed})
    delta = (pre - fresh).mean(0)
    bootstrap = policy["bootstrap"]
    qualified = provider == 1
    output = {"paired": paired(delta, groups, bootstrap), "frequency_sample_f1": float(frequency_score.mean()),
              "pretrained_sample_f1": float(pre.mean()), "random_sample_f1": float(fresh.mean()),
              "masked_inventory_sensitivity": paired((pre_known - fresh_known).mean(0), groups, bootstrap),
              "planetary_computer_sensitivity": paired(delta[qualified], groups[qualified], bootstrap) if qualified.any() else None,
              "confirmed_occurrences_with_adaptation_support": float(supported.sum() / truth.sum()), "folds": report}
    if role == "development":
        output["development_precision"] = development_precision(delta, groups)
    else:
        evidence = output["paired"]
        output["admitted"] = (evidence["plots"] >= rules["minimum_assessed_plots"]
                              and evidence["groups"] >= rules["minimum_assessed_groups"])
        output["passes"] = (output["admitted"] and evidence["mean_gain"] >= rules["minimum_paired_sample_f1_gain"]
                            and evidence["simultaneous_lower_bound"] > 0)
    values = {"pretrained": pre, "random": fresh, "masked_pretrained": pre_known,
              "masked_random": fresh_known, "frequency": frequency_score, "fold": folds, "group": groups,
              "provider": provider}
    return output, values


def run(role, policy_sha, package_sha, checkpoint_sha):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if not torch.cuda.is_available():
        raise RuntimeError("Scientific transfer fitting requires a Kaggle GPU")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    root = Path("/kaggle/input")
    package = unique_file(root, "target_transfer_inputs_v1.json")
    source = unique_file(root, "sentinel_encoder.pt")
    config = package.parent / "target_transfer_policy.json"
    if (file_digest(package) != package_sha or file_digest(source) != checkpoint_sha
            or file_digest(config) != policy_sha):
        raise ValueError("A mounted input differs from the verified package")
    inventory, policy = json.loads(package.read_text()), json.loads(config.read_text())
    if inventory["role"] != role or inventory["policy_sha256"] != policy_sha or inventory["checkpoint_sha256"] != checkpoint_sha:
        raise ValueError("The numbered dataset is not assigned to this experiment")
    weights = torch.load(source, map_location="cpu", weights_only=True)
    if weights["width"] != WIDTH:
        raise ValueError("Unexpected correspondence between source and target architecture")
    began = monotonic()

    def exceeded(*_):
        raise TimeoutError("Transfer experiment exceeded its fixed wall budget")

    signal.signal(signal.SIGALRM, exceeded)
    signal.alarm(int(policy["fit"]["maximum_minutes"] * 60))
    try:
        cohorts, scores = {}, {}
        for name in policy["cohorts"]:
            cohorts[name], per_plot = evaluate_cohort(name, package.parent / f"{name}.npz",
                inventory["cohorts"][name]["array_sha256"], weights, policy, role, device)
            scores.update({f"{name}_{key}": value for key, value in per_plot.items()})
        output = Path("/kaggle/working")
        scored = output / "target_transfer_row_scores.npz"
        np.savez_compressed(scored, **scores)
        report = {"status": "passed", "role": role, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                  "policy_sha256": policy_sha, "package_sha256": package_sha, "checkpoint_sha256": checkpoint_sha,
                  "row_scores_sha256": file_digest(scored), "elapsed_seconds": monotonic() - began,
                  "finished_utc": datetime.now(timezone.utc).isoformat(), "cohorts": cohorts}
        if role == "assessment":
            report["joint_primary_success"] = all(row["passes"] for row in cohorts.values())
        (output / "target_transfer_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(report, allow_nan=False), flush=True)
    finally:
        signal.alarm(0)
