"""Private Experiment 5B training. Reuse the exact matched-area training functions."""

import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch

from geolifeclef.transfer_sentinel import sentinel_channels
from run_geolifeclef_fewshot import WIDTH, arrays, file_digest, unique_file
from run_geolifeclef_neon_area import check_bits, design_hash, designs, fit_area
from run_geolifeclef_nwca import allocations, read_nwca
from run_geolifeclef_sampling import require


def seed_schedule(cfg, keys):
    keys = list(keys)
    checks = cfg["replay_keys"]
    seeds = [cfg["original_seed"], *cfg["new_seeds"]]
    require(
        len(seeds) == len(set(seeds)) == 5
        and all(type(s) is int and s > 0 for s in seeds)
        and len(keys) == len(set(keys)) == cfg["fits_per_seed"] == 300
        and len(set(checks)) == len(checks) == 4
        and set(checks) <= set(keys),
        "Unexpected seed or allocation schedule",
    )
    for s in seeds:
        for key in checks if s == seeds[0] else keys:
            yield f"s{s}_{key}", s, key


def load_designs(root, plan):
    n, w = plan["NEON"], plan["NWCA"]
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
        require(
            file_digest(path) == n[key], "Unexpected source, inventory contract or parent array"
        )
    info, policy = json.loads(ip.read_text()), json.loads(pp.read_text())
    require(
        info["role"] == "assessment"
        and info["cohorts"]["neon"]["array_sha256"] == n["historical_array_sha256"]
        and w["checkpoint_sha256"] == n["checkpoint_sha256"]
        and w["fit"] == policy["fit"]
        and w["inventory"] == policy["inventory"],
        "Training inputs changed",
    )
    state = torch.load(src, map_location="cpu", weights_only=True)
    require(state["width"] == WIDTH, "Unexpected architecture")
    raw, truth, _, fold, group, _ = arrays(ip.parent / "neon.npz", n["historical_array_sha256"], 5)
    bits = np.load(bp, allow_pickle=False)
    check_bits(bits, truth, n)
    splits = list(designs(bits, group, fold, n, policy))
    require(
        len(splits) == 200 and design_hash(splits) == n["design_sha256"], "NEON allocation drift"
    )
    wet, g, a, b = read_nwca(unique_file(root, "nwca_train_v1.npz"), w)
    jobs, k, design = allocations(g, a, b, w)
    require(
        len(jobs) == 100 and k == w["fixed_k"] and design == w["design_sha256"],
        "NWCA allocation drift",
    )
    tasks = {"NEON_" + key: (j, d) for key, j, d in splits}
    tasks.update({"NWCA_" + key: (k, d) for key, d in jobs.items()})
    images = {
        tag: torch.from_numpy(sentinel_channels(x, state["mean"].numpy(), state["std"].numpy()))
        for tag, x in [("NEON", raw), ("NWCA", wet)]
    }
    return images, state["encoders"]["labels"], tasks


def train_one(images, weights, tasks, fit, seed, key):
    cohort = key.split("_", 1)[0]
    k, data = tasks[key]
    copies = 1 if key.endswith("_wide") else 2
    return fit_area(images[cohort], data, k, weights, fit, seed, copies)


def seed_run(plan):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    require(torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(), "Tesla T4 required")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)

    def expire(*_):
        raise TimeoutError("Seed sensitivity study time limit")

    signal.signal(signal.SIGALRM, expire)
    signal.alarm(60 * plan["maximum_minutes"])
    start = time.monotonic()
    work = Path("/kaggle/working")
    images, weights, tasks = load_designs(Path("/kaggle/input"), plan)
    images = {name: x.cuda() for name, x in images.items()}
    report = {
        "study": plan["study"],
        "config_sha256": plan["config_sha256"],
        "protocol_sha256": plan["protocol_sha256"],
        "designs": {name: plan[name]["design_sha256"] for name in images},
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "fits": {},
    }
    print(report["study"], report["gpu"], report["torch"], flush=True)
    ranks = {}
    for i, (tag, seed, key) in enumerate(seed_schedule(plan, tasks), 1):
        pred, meta = train_one(images, weights, tasks, plan["NWCA"]["fit"], seed, key)
        k, (_, test, _, core, _, _) = tasks[key]
        require(
            tag not in ranks
            and meta["updates"] == plan["updates_per_fit"] == 100
            and meta["presentations"] == plan["presentations_per_fit"] == 2000
            and pred.shape == (len(test), k)
            and np.isin(pred, core).all()
            and pred.min() >= 0
            and pred.max() < 32768
            and (np.diff(np.sort(pred, axis=1), axis=1) > 0).all(),
            "Invalid budget or predictions",
        )
        ranks[tag] = pred.astype(np.int16)
        report["fits"][tag] = {"seed": seed, **meta}
        if i <= 4 or i % 25 == 0:
            print(
                "fits",
                i,
                "training seed",
                seed,
                "seconds",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    report["updates"] = sum(m["updates"] for m in report["fits"].values())
    report["presentations"] = sum(m["presentations"] for m in report["fits"].values())
    require(
        len(ranks) == 1204 and report["updates"] == 120400 and report["presentations"] == 2408000,
        "Incomplete training",
    )
    path = work / "area_seeds_ranks.npz"
    np.savez_compressed(path, **ranks)
    report["ranks_sha256"] = file_digest(path)
    report["elapsed_seconds"] = time.monotonic() - start
    (work / "area_seeds_report.json").write_text(json.dumps(report, indent=2) + "\n")
    signal.alarm(0)
    print(
        "verified",
        len(ranks),
        "fits",
        report["updates"],
        "updates",
        report["elapsed_seconds"],
        flush=True,
    )
