"""Paired NEON allocations and the 2B supervised Sentinel-2 training reference."""

import hashlib
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch
from run_geolifeclef_fewshot import (
    WIDTH,
    adapt,
    arrays,
    file_digest,
    infer_blocks,
    supported_classes,
    top,
    unique_file,
)
from run_geolifeclef_sampling import require

from geolifeclef.transfer_sentinel import sentinel_channels


def pairs_for_fold(group, fold, f, seed, plan):
    """Shuffle locations within groups, then take disjoint pairs in rounds across groups."""
    rng = np.random.default_rng([plan["allocation_stream"], seed, f])
    pool = np.flatnonzero(fold != f)
    units = []
    for g in rng.permutation(np.unique(group[pool])):
        order = rng.permutation(pool[group[pool] == g])
        units.append(order[: 2 * (len(order) // 2)].reshape(-1, 2))
    n = plan["pairs"]
    pairs = np.array([s[j] for j in range(max(map(len, units))) for s in units if j < len(s)][:n])
    require(pairs.shape == (n, 2) and len(np.unique(pairs)) == 2 * n, "Insufficient disjoint pairs")
    require((group[pairs[:, 0]] == group[pairs[:, 1]]).all(), "Cross-group pair")
    require(not np.intersect1d(group[pairs], group[fold == f]).size, "Geographic leakage")
    wide = pairs.ravel()
    # Bits 1 and 8 have a single nested unit per scale. Bits 2 and 4 have two.
    mask = rng.choice([1, 8], size=2 * n) | rng.choice([2, 4], size=2 * n)
    dense = pairs[np.arange(n), rng.integers(0, 2, size=n)]
    return {"wide": (wide, mask), "dense": (dense, np.full(n, 15))}


def check_design(group, allocations, n):
    wide, chosen = allocations["wide"]
    dense, all_four = allocations["dense"]
    require(
        len(wide) == len(np.unique(wide)) == 2 * n
        and len(dense) == n
        and (wide.reshape(n, 2) == dense[:, None]).any(axis=1).all(),
        "Bad pair counts",
    )
    require(
        np.isin(chosen, [3, 5, 10, 12]).all() and (all_four == 15).all(), "Unmatched nested scales"
    )
    for g in np.unique(group[wide]):
        require((group[wide] == g).sum() == 2 * (group[dense] == g).sum(), "Group area differs")


def masked_inventory(bits, rows, masks):
    order = np.argsort(rows)
    train = rows[order]
    selection = masks[order].astype(np.uint8)
    labels = (bits[train] & selection[:, None]) != 0
    require(labels.any(1).all(), "Empty selected inventory")
    digest = hashlib.sha256(train.astype("<i8").tobytes() + selection.tobytes()).hexdigest()
    return train, selection, labels, digest


def designs(bits, group, fold, plan, policy):
    for seed in plan["base_seeds"]:
        for f, k in enumerate(plan["k"]):
            allocations = pairs_for_fold(group, fold, f, seed, plan)
            check_design(group, allocations, plan["pairs"])
            held = np.flatnonzero(fold == f)
            for kind, (idx, masks) in allocations.items():
                train, mask, y, digest = masked_inventory(bits, idx, masks)
                core = supported_classes(y, group[train], policy["inventory"])
                require(
                    len(core) >= k, "Fewer eligible species than the fixed 2B prediction budget"
                )
                yield f"{f}_{seed}_{kind}", k, (train, held, y, core, mask, digest)


def design_hash(splits):
    return hashlib.sha256(
        json.dumps([(key, k, v[-1]) for key, k, v in splits], separators=(",", ":")).encode()
    ).hexdigest()


def check_bits(bits, truth, plan):
    require(
        bits.shape == truth.shape
        and bits.dtype == np.uint8
        and bits.max() <= 15
        and hashlib.sha256(bits.tobytes()).hexdigest() == plan["membership_sha256"]
        and np.array_equal(bits != 0, truth),
        "Parent array or reference mismatch",
    )


def fit_area(images, data, k, state, fit, seed, repeats):
    train, held, y, core, _, digest = data
    require(repeats in (1, 2), "Unknown presentation budget")
    # Repeat only after computing eligibility on distinct locations. No test labels here.
    labels = np.zeros((len(images), y.shape[1]), bool)
    labels[train] = y
    fitting = np.repeat(train, repeats)
    vocab = {"baseline": core, "expanded": np.flatnonzero(y.any(0))}
    model, meta = adapt(images, labels, fitting, vocab, "baseline", seed, state, fit)
    size = fit["batch_size"]
    with torch.inference_mode():
        ranks = top(infer_blocks(model, images, held, size), core, k)
    steps = math.ceil(len(fitting) / size) * fit["epochs"]
    require(steps == meta["updates"], "Incorrect update count")
    return ranks, {
        "subset": digest,
        "classes": len(core),
        "k": k,
        "updates": steps,
        "presentations": len(fitting) * fit["epochs"],
        "initial_head": meta["initial_head_hashes"]["baseline"],
    }


def area_run(plan):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    require(torch.cuda.is_available(), "GPU required")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)

    def expire(*_):
        raise TimeoutError("NEON study exceeded its execution limit")

    signal.signal(signal.SIGALRM, expire)
    signal.alarm(60 * plan["maximum_minutes"])
    start = time.monotonic()
    root = Path("/kaggle/input")
    work = Path("/kaggle/working")
    src = unique_file(root, "source_distillation_encoders.pt")
    ip = unique_file(root, "target_transfer_inputs_v1.json")
    pp = unique_file(root, "target_transfer_policy.json")
    bp = unique_file(root, "neon_parent_v1.npy")
    for path, key in [
        (src, "checkpoint_sha256"),
        (ip, "inputs_sha256"),
        (pp, "target_policy_sha256"),
        (bp, "membership_file_sha256"),
    ]:
        require(file_digest(path) == plan[key], "Input digest mismatch")
    state = torch.load(src, map_location="cpu", weights_only=True)
    require(state["width"] == WIDTH, "Source width mismatch")
    info = json.loads(ip.read_text())
    policy = json.loads(pp.read_text())
    raw, truth, _, fold, group, _ = arrays(
        ip.parent / "neon.npz", info["cohorts"]["neon"]["array_sha256"], 5
    )
    bits = np.load(bp, allow_pickle=False)
    check_bits(bits, truth, plan)
    require(
        info["role"] == "assessment"
        and file_digest(ip.parent / "neon.npz") == plan["historical_array_sha256"],
        "Inventory drift",
    )
    splits = list(designs(bits, group, fold, plan, policy))
    require(
        len(splits) == 200 and design_hash(splits) == plan["design_sha256"], "Different allocation"
    )
    images = torch.from_numpy(
        sentinel_channels(raw, state["mean"].numpy(), state["std"].numpy())
    ).cuda()
    report = {
        "study": plan["study"],
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "config_sha256": plan["config_sha256"],
        "design_sha256": design_hash(splits),
        "fits": {},
    }
    print(report["study"], report["gpu"], flush=True)
    ranks = {}
    for i, (key, k, data) in enumerate(splits, 1):
        for copies in [1] if key.endswith("_wide") else [1, 2]:
            pred, meta = fit_area(
                images,
                data,
                k,
                state["encoders"]["labels"],
                policy["fit"],
                plan["optimizer_seed"],
                copies,
            )
            arm = key + ("_equal" if copies == 2 else "_once")
            ranks[arm] = pred.astype(np.int16)
            report["fits"][arm] = meta
            if copies == 2:
                require(
                    meta["initial_head"] == report["fits"][key + "_once"]["initial_head"],
                    "Dense drift",
                )
        if i == 1 or i % 10 == 0:
            print(
                "allocations",
                i,
                "fits",
                len(ranks),
                "seconds",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    report["updates"] = sum(m["updates"] for m in report["fits"].values())
    require(
        len(ranks) == len(report["fits"]) == 300 and report["updates"] == 26000,
        "Incomplete experiment",
    )
    path = work / "neon_area_ranks.npz"
    np.savez_compressed(path, **ranks)
    report["ranks_sha256"] = file_digest(path)
    report["elapsed_seconds"] = time.monotonic() - start
    (work / "neon_area_report.json").write_text(json.dumps(report, indent=2) + "\n")
    signal.alarm(0)
    print(
        "verified",
        len(ranks),
        "fits",
        report["updates"],
        "steps",
        report["elapsed_seconds"],
        flush=True,
    )
