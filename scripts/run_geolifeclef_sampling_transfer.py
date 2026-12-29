"""Experiment 2B. Train the six paired field fits and decode a one-example alternative."""

import hashlib
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch
from geolifeclef_target_diagnostics import fit_frozen
from run_geolifeclef_fewshot import (
    WIDTH,
    adapt,
    arrays,
    file_digest,
    infer_blocks,
    prototypes,
    supported_classes,
    top,
    unique_file,
)
from run_geolifeclef_sampling import layouts, require

from geolifeclef.transfer_sentinel import sentinel_channels


def prepare_allocation(y, groups, folds, number, plan, seed, method, policy):
    pool = np.flatnonzero(folds != number)
    held = np.flatnonzero(folds == number)
    train = layouts(pool, groups, seed + number, plan["priority_stream"])[method]
    digest = hashlib.sha256(train.astype("<i8").tobytes()).hexdigest()
    require(not np.intersect1d(groups[train], groups[held]).size, "Spatial overlap")
    counts = y[train].sum(0)
    core = supported_classes(y[train], groups[train], policy["inventory"])
    seen = np.flatnonzero(counts)
    return train, held, digest, counts, core, seen


def allocation_key(name, number, seed, method):
    return f"{name}_{number}_{seed}_{method}"


def planned_splits(name, y, groups, folds, plan, policy):
    result = []
    for seed in plan["base_seeds"]:
        for number, k in enumerate(plan["k"][name]):
            for method in plan["policies"]:
                data = prepare_allocation(y, groups, folds, number, plan, seed, method, policy)
                require(len(data[4]) >= k, "Not enough supported species")
                result.append((allocation_key(name, number, seed, method), k, data))
    return result


def selection_hash(splits):
    return hashlib.sha256(
        json.dumps([(key, k, data[2]) for key, k, data in splits], separators=(",", ":")).encode()
    ).hexdigest()


def fit_allocation(images, y, data, k, encoders, fit, seed):
    train, held, digest, counts, core, seen = data
    size = fit["batch_size"]
    vocab = {"baseline": core, "expanded": seen}
    init, updates = set(), set()
    rankings = {}
    for name, state in encoders.items():
        frozen, head, steps = fit_frozen(
            images, y, train, held, core, k, seed, state, fit, images.device
        )
        init.add(head)
        updates.add(steps)
        rankings[name + "_frozen"] = frozen
        model, details = adapt(images, y, train, vocab, "baseline", seed, state, fit)
        init.add(details["initial_head_hashes"]["baseline"])
        updates.add(details["updates"])
        with torch.inference_mode():
            rankings[name + "_tuned"] = top(infer_blocks(model, images, held, size), core, k)
            if name == "labels":
                features = infer_blocks(model.features, images, train, size)
                query = infer_blocks(model.features, images, held, size)
                sim = prototypes(features, y[train][:, seen], query)
                order = np.argsort(-counts[seen], kind="stable")
                rankings["prototype"] = top(sim[:, order], seen[order], k)
        del model
    expected = fit["epochs"] * math.ceil(len(train) / size)
    require(len(init) == 1 and updates == {expected}, "Unmatched initialization or step count")
    return rankings, {
        "initial_head_sha256": init.pop(),
        "updates_per_fit": expected,
        "selection_sha256": digest,
        "core": len(core),
        "seen": len(seen),
        "k": k,
    }


def transfer_run(plan, config_sha):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    require(torch.cuda.is_available(), "GPU required")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)

    def expire(*_):
        raise TimeoutError("Experiment 2B exceeded the fixed time budget")

    signal.signal(signal.SIGALRM, expire)
    signal.alarm(plan["maximum_minutes"] * 60)
    start = time.monotonic()
    root = Path("/kaggle/input")
    work = Path("/kaggle/working")
    src = unique_file(root, "source_distillation_encoders.pt")
    meta = unique_file(root, "target_transfer_inputs_v1.json")
    policy_path = unique_file(root, "target_transfer_policy.json")
    for path, key in (
        (src, "checkpoint_sha256"),
        (meta, "inputs_sha256"),
        (policy_path, "target_policy_sha256"),
    ):
        require(file_digest(path) == plan[key], "Input mismatch")
    state = torch.load(src, map_location="cpu", weights_only=True)
    require(
        state["width"] == WIDTH and set(state["encoders"]) == set(plan["encoders"]),
        "Wrong encoders",
    )
    encoders = {name: state["encoders"][name] for name in plan["encoders"]}
    inputs = json.loads(meta.read_text())
    policy = json.loads(policy_path.read_text())
    require(inputs["role"] == "assessment", "Incorrect development inputs")
    report = {
        "config_sha256": config_sha,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "study": plan["study"],
        "fits": 0,
        "updates": 0,
        "splits": {},
    }
    print(json.dumps({"gpu": report["gpu"], "study": plan["study"]}), flush=True)
    cohorts = {}
    for name in plan["k"]:
        x, y, _, folds, groups, _ = arrays(
            meta.parent / f"{name}.npz",
            inputs["cohorts"][name]["array_sha256"],
            len(plan["k"][name]),
        )
        splits = planned_splits(name, y, groups, folds, plan, policy)
        require(selection_hash(splits) == plan["selections"][name], "Different 2A design")
        cohorts[name] = (x, y, splits)
    ranks = {}
    for name, (raw, truth, splits) in cohorts.items():
        images = torch.from_numpy(
            sentinel_channels(raw, state["mean"].numpy(), state["std"].numpy())
        ).cuda()
        for i, (key, k, data) in enumerate(splits, 1):
            values, receipt = fit_allocation(
                images, truth, data, k, encoders, policy["fit"], plan["optimizer_seed"]
            )
            require(len(values) == 7, "Missing ranking")
            for arm, rank in values.items():
                ranks[key + "_" + arm] = rank.astype(np.int16)
            report["splits"][key] = receipt
            report["fits"] += 6
            report["updates"] += 6 * receipt["updates_per_fit"]
            if i == 1 or i % 10 == 0:
                print(
                    json.dumps(
                        {
                            "cohort": name,
                            "subsets": i,
                            "fits": report["fits"],
                            "seconds": round(time.monotonic() - start, 1),
                        }
                    ),
                    flush=True,
                )
        del images
    require(
        len(ranks) == 2800 and report["fits"] == 2400 and report["updates"] == 336000,
        "Incomplete study",
    )
    out = work / "sampling_transfer_ranks.npz"
    np.savez_compressed(out, **ranks)
    report["ranks_sha256"] = file_digest(out)
    report["elapsed_seconds"] = time.monotonic() - start
    (work / "sampling_transfer_report.json").write_text(json.dumps(report, indent=2) + "\n")
    signal.alarm(0)
    print(json.dumps({key: value for key, value in report.items() if key != "splits"}), flush=True)
