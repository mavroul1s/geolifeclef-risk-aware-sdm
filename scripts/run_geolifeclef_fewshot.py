"""Half-budget field vocabulary and prototype comparison. Production entry requires CUDA."""

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from geolifeclef.transfer_sentinel import sentinel_channels
from geolifeclef_target_diagnostics import stratified_half
from run_geolifeclef_target_transfer import arrays, file_digest, paired, supported_classes, unique_file
from run_geolifeclef_transfer_source import WIDTH, make_model


FITS = ("baseline", "three_plots", "expanded")
ARMS = (*FITS, "expanded_restricted", "prototype", "hybrid", "hybrid_frequency")
BINS = ("unseen", "one_or_two", "one_group_ge3", "supported_lt10", "common_ge10")


def design(truth, folds, groups, number, config, policy):
    pool = np.flatnonzero(folds != number)
    held = np.flatnonzero(folds == number)
    rows = stratified_half(pool, groups, config["subset_seed"] + number)
    if len(rows) != len(pool) // 2 or np.intersect1d(groups[rows], groups[held]).size:
        raise ValueError("Invalid spatial or label budget")
    labels = truth[rows]
    counts = labels.sum(0)
    core = supported_classes(labels, groups[rows], policy["inventory"])
    three = np.flatnonzero(counts >= 3)
    seen = np.flatnonzero(counts > 0)
    k = max(1, min(len(core), int(np.median(labels.sum(1)))))
    if len(core) < k or len(seen) - len(core) < max(1, k // config["hybrid_divisor"]):
        raise ValueError("Insufficient supported or excluded species")
    bins = np.zeros(len(counts), dtype=np.int8)
    bins[seen] = 1
    bins[three] = 2
    bins[core] = 3 + (counts[core] >= config["common_minimum_plots"]).astype(np.int8)
    return rows, held, dict(zip(FITS, (core, three, seen))), k, bins


def head_digest(head, indices):
    content = b"".join(x.detach().cpu().numpy()[indices].tobytes() for x in head.parameters())
    return hashlib.sha256(content).hexdigest()


def paired_model(weights, seed, core, seen, classes):
    # The core head starts exactly as in the original labels_half fit. Add the same
    # freshly seeded row to both larger heads for each shared, newly eligible class.
    torch.manual_seed(seed)
    model = make_model(len(core))
    missing = model.load_state_dict(weights, strict=False)
    if set(missing.missing_keys) != {"head.weight", "head.bias"} or missing.unexpected_keys:
        raise ValueError("The encoder is incompatible with the new head")
    if len(classes) != len(core):
        with torch.random.fork_rng(devices=[]):
            extra = np.setdiff1d(seen, core)
            head = nn.Linear(model.head.in_features, len(seen))
            ids = np.argsort(np.concatenate([core, extra]), kind="stable")
            select = ids[np.searchsorted(seen, classes)]
            with torch.no_grad():
                for initial, larger in zip(model.head.parameters(), head.parameters()):
                    larger[:len(core)].copy_(initial)
                target = nn.Linear(model.head.in_features, len(classes))
                for dst, src in zip(target.parameters(), head.parameters()):
                    dst.copy_(src[select])
            model.head = target
    return model


def adapt(images, labels, fitting, vocab, arm, seed, weights, fit):
    classes = vocab[arm]
    model = paired_model(weights, seed, vocab["baseline"], vocab["expanded"], classes)
    hashes = {key: head_digest(model.head, np.searchsorted(classes, subset))
              for key, subset in vocab.items() if np.isin(subset, classes).all()}
    model.to(images.device)
    train_y = labels[fitting][:, classes]
    pos = np.sqrt(len(fitting) / train_y.sum(0) - 1).clip(1, 32)
    y = torch.as_tensor(train_y, dtype=torch.float32, device=images.device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.as_tensor(pos, device=images.device,
                                                               dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=fit["learning_rate"], weight_decay=fit["weight_decay"])
    rng = np.random.default_rng(seed)
    steps = 0
    size = fit["batch_size"]
    for _ in range(fit["epochs"]):
        model.train()
        order = rng.permutation(len(fitting))
        for start in range(0, len(fitting), size):
            idx = order[start:start + size]
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(images[fitting[idx]]), y[idx])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), fit["gradient_norm_limit"], error_if_nonfinite=True)
            opt.step()
            steps += 1
    return model.eval(), {"initial_head_hashes": hashes, "updates": steps}


def infer_blocks(function, images, rows, size):
    blocks = [function(images[rows[i:i + size]]) for i in range(0, len(rows), size)]
    result = torch.cat(blocks)
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite features or logits")
    return result


def prototypes(support, memberships, queries):
    # Center on adaptation images only. Normalize the individual embeddings
    # before averaging each class so that each positive plot has equal weight.
    center = support.mean(0, keepdim=True)
    positives = torch.as_tensor(memberships, dtype=support.dtype, device=support.device)
    n = positives.sum(0)
    if torch.any(n == 0):
        raise ValueError("An unseen species cannot define a prototype")
    vectors = positives.T @ F.normalize(support - center, dim=1) / n[:, None]
    return F.normalize(queries - center, dim=1) @ F.normalize(vectors, dim=1).T


def top(scores, classes, k):
    if scores.shape[1] != len(classes) or not 1 <= k <= len(classes) or not torch.isfinite(scores).all():
        raise ValueError("Invalid ranking")
    return classes[torch.argsort(scores, descending=True, stable=True)[:, :k].cpu().numpy()]


def decode_prototypes(base, similarities, vocab, counts, divisor):
    seen = vocab["expanded"]
    tail = np.setdiff1d(seen, vocab["baseline"])
    k = base.shape[1]
    slots = max(1, k // divisor)
    # Break prototype ties with adaptation frequency and then species index.
    order = np.argsort(-counts[seen], kind="stable")
    all_rank = top(similarities[:, order], seen[order], k)
    by_count = tail[np.argsort(-counts[tail], kind="stable")]
    supplement = top(similarities[:, np.searchsorted(seen, by_count)], by_count, slots)
    keep = base[:, :k - slots]
    return {
        "prototype": all_rank,
        "hybrid": np.column_stack((keep, supplement)),
        "hybrid_frequency": np.column_stack((keep, np.tile(by_count[:slots], (len(base), 1)))),
    }


def predict_split(images, truth, plan, seed, weights, fit, config):
    fitting, held, vocab, k, _ = plan
    ranked, training = {}, {}
    size = fit["batch_size"]
    for arm in FITS:
        model, training[arm] = adapt(images, truth, fitting, vocab, arm, seed, weights, fit)
        classes = vocab[arm]
        with torch.inference_mode():
            logits = infer_blocks(model, images, held, size)
            ranked[arm] = top(logits, classes, k)
            if arm == "baseline":
                support = infer_blocks(model.features, images, fitting, size)
                queries = infer_blocks(model.features, images, held, size)
                labels = truth[fitting]
                similarities = prototypes(support, labels[:, vocab["expanded"]], queries)
                ranked.update(decode_prototypes(ranked[arm], similarities, vocab, labels.sum(0),
                                                config["hybrid_divisor"]))
            if arm == "expanded":
                core = vocab["baseline"]
                ranked["expanded_restricted"] = top(logits[:, np.searchsorted(classes, core)], core, k)
        del model
    for key in FITS:
        if len({item["initial_head_hashes"][key] for item in training.values()
                if key in item["initial_head_hashes"]}) != 1:
            raise ValueError("Mismatched overlapping head initializations")
    return ranked, training


def summarize(truth, predictions, strata, groups, config, policy):
    # Each geographic fold contributes each plot once per seed. Include every
    # confirmed occurrence, including labels that no fitting arm can predict.
    scores, result = {}, {}
    reference = predictions["baseline"]
    total = truth.sum(1)
    for arm, pred in predictions.items():
        hits = pred & truth
        f1 = 2 * hits.sum(2) / (pred.sum(2) + total)
        macro = (2 * hits.sum(1) / np.maximum(1, pred.sum(1) + truth.sum(0))).mean(1)
        scores[arm] = f1
        counts = {}
        for code, name in enumerate(BINS):
            which = strata == code
            observed = int((truth & which).sum())
            correct = float((hits & which).sum((1, 2)).mean())
            selected = float((pred & which).sum((1, 2)).mean())
            counts[name] = {"observed": observed, "mean_hits": correct, "mean_predictions": selected,
                            "recall": correct / observed if observed else None}
        result[arm] = {
            "sample_f1": float(f1.mean()), "macro_f1": float(macro.mean()),
            "sample_f1_by_seed": f1.mean(1).tolist(), "strata": counts,
            "mean_new_hits": float((hits & ~reference).sum((1, 2)).mean()),
            "mean_lost_hits": float((reference & truth & ~pred).sum((1, 2)).mean()),
        }
    tail = .05 / (len(config["primary_candidates"]) * len(policy["cohorts"]))
    for arm in config["primary_candidates"]:
        delta = (scores[arm] - scores["baseline"]).mean(0)
        result[arm]["paired_vs_baseline"] = paired(
            delta, groups, dict(policy["bootstrap"], per_cohort_lower_tail=tail))
    return result


def run_cohort(name, path, digest, checkpoint, config, policy, device):
    raw, truth, _, folds, groups, _ = arrays(path, digest, config["folds"])
    images = torch.from_numpy(sentinel_channels(raw, checkpoint["mean"].numpy(),
                                                checkpoint["std"].numpy())).to(device)
    weights = checkpoint["encoders"][config["source_encoder"]]
    preds = {arm: np.zeros((len(config["seeds"]), *truth.shape), dtype=bool) for arm in ARMS}
    strata = np.full(truth.shape, -1, dtype=np.int8)
    records, output = [], {}
    for number in range(config["folds"]):
        plan = design(truth, folds, groups, number, config, policy)
        fitting, held, vocab, k, bins = plan
        strata[held] = bins
        record = {"fold": number, "training": len(fitting), "evaluation": len(held), "k": k,
                  "vocabularies": {arm: len(classes) for arm, classes in vocab.items()}, "seeds": []}
        for j, seed in enumerate(config["seeds"]):
            ranked, training = predict_split(images, truth, plan, seed, weights, policy["fit"], config)
            for arm in ARMS:
                matrix = ranked[arm]
                if matrix.shape != (len(held), k) or np.any(np.diff(np.sort(matrix, axis=1), axis=1) == 0):
                    raise ValueError("Duplicate or missing predictions")
                preds[arm][j, held[:, None], matrix] = True
                output[f"{name}_{number}_{seed}_{arm}"] = matrix.astype(np.int16)
            record["seeds"].append({"seed": seed, "training": training})
            print(json.dumps({"cohort": name, "fold": number, "seed": seed, "fits": len(FITS)}), flush=True)
        records.append(record)
    if (strata < 0).any() or not truth.any(0).all():
        raise ValueError("The sampled plot or species universe has changed")
    return {"plots": len(truth), "groups": len(np.unique(groups)), "folds": records,
            "metrics": summarize(truth, preds, strata, groups, config, policy)}, output


def fewshot_run(config, config_sha):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if not torch.cuda.is_available():
        raise RuntimeError("A private Kaggle GPU is required")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    start = time.monotonic()

    def expire(*_):
        raise TimeoutError("Fixed GPU wall time exceeded")

    signal.signal(signal.SIGALRM, expire)
    signal.alarm(config["maximum_minutes"] * 60)
    root = Path("/kaggle/input")
    work = Path("/kaggle/working")
    policy_path = unique_file(root, "target_transfer_policy.json")
    package = unique_file(root, "target_transfer_inputs_v1.json")
    weights = unique_file(root, "source_distillation_encoders.pt")
    if (file_digest(package) != config["inputs_sha256"]
            or file_digest(policy_path) != config["target_policy_sha256"]
            or file_digest(weights) != config["checkpoint_sha256"]):
        raise ValueError("Unexpected data, policy or source weights")
    inputs = json.loads(package.read_text())
    policy = json.loads(policy_path.read_text())
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    if inputs["role"] != "assessment" or checkpoint["width"] != WIDTH:
        raise ValueError("Incorrect previous cohort or checkpoint")
    device = torch.device("cuda")
    gpu = torch.cuda.get_device_name()
    print(json.dumps({"study": config["study"], "gpu": gpu, "torch": torch.__version__}), flush=True)
    cohorts, all_ranks = {}, {}
    for name in policy["cohorts"]:
        cohorts[name], ranks = run_cohort(name, package.parent / f"{name}.npz",
                                          inputs["cohorts"][name]["array_sha256"], checkpoint,
                                          config, policy, device)
        all_ranks.update(ranks)
    output = work / "fewshot_ranks.npz"
    np.savez_compressed(output, **all_ranks)
    report = {"config": config, "config_sha256": config_sha, "status": "passed",
              "gpu": gpu, "torch": torch.__version__, "ranks_sha256": file_digest(output),
              "elapsed_seconds": time.monotonic() - start, "cohorts": cohorts,
              "finished_utc": datetime.now(timezone.utc).isoformat(),
              "fresh_assessment": False, "competition_submission": False}
    (work / "fewshot_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    signal.alarm(0)
    print(json.dumps({name: {arm: row["sample_f1"] for arm, row in data["metrics"].items()}
                      for name, data in cohorts.items()}), flush=True)
