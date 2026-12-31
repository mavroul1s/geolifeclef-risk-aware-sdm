"""One private offline T4 run for the shared-vocabulary experiment."""

import hashlib
import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch
from run_geolifeclef_area_seeds import load_designs, train_one
from run_geolifeclef_sampling import file_digest, require


def shared_tasks(tasks):
    """Replace only the eligible columns. Preserve rows, labels, masks and original digests."""
    shared = {}
    for key, (k, wide) in tasks.items():
        prefix, arm = key.rsplit("_", 1)
        if arm == "dense":
            continue
        mate = prefix + "_dense"
        require(arm == "wide" and mate in tasks, "Missing paired layout")
        other_k, dense = tasks[mate]
        require(
            k == other_k
            and k > 0
            and np.array_equal(wide[1], dense[1])
            and wide[2].shape[1] == dense[2].shape[1],
            "Unmatched evaluation or species axes",
        )
        common = np.intersect1d(wide[3], dense[3])
        require(len(common) >= k, "Too few shared eligible species")
        for label, data in [(key, wide), (mate, dense)]:
            train, test, y, core, masks, digest = data
            require(
                len(np.unique(train)) == len(train) == len(y) == len(masks)
                and not np.intersect1d(train, test).size
                and y.dtype == bool
                and np.issubdtype(core.dtype, np.integer)
                and core[0] >= 0
                and core[-1] < y.shape[1]
                and (np.diff(core) > 0).all()
                and (y[:, common].sum(0) >= 3).all(),
                "Invalid training vocabulary or split",
            )
            shared[label] = k, (train, test, y, common, masks, digest)
    require(shared and set(shared) == set(tasks), "Incomplete pair coverage")
    return shared


def vocabulary_digest(columns):
    return hashlib.sha256(columns.astype("<i8").tobytes()).hexdigest()


def common_design(tasks):
    layout = [(key, k, d[-1], vocabulary_digest(d[3])) for key, (k, d) in tasks.items()]
    return hashlib.sha256(json.dumps(layout, separators=(",", ":")).encode()).hexdigest()


def common_schedule(plan, tasks):
    seeds = plan["seeds"]
    require(
        len(seeds) == len(set(seeds)) == 5 and all(type(s) is int and s > 0 for s in seeds),
        "Wrong seed set",
    )
    require(len(tasks) == 300 and plan["pairs"] == {"NEON": 100, "NWCA": 50}, "Wrong task count")
    for cohort, n in plan["pairs"].items():
        margins = [
            len(d[3]) - k
            for key, (k, d) in tasks.items()
            if key.startswith(cohort + "_") and key.endswith("_wide")
        ]
        require(
            len(margins) == n and min(margins) == plan["minimum_surplus"][cohort],
            "Wrong common vocabulary margins",
        )
    require(common_design(tasks) == plan["common_sha256"], "Vocabulary or layout changed")
    for seed in seeds:
        for key in tasks:
            yield f"s{seed}_{key}", seed, key


def common_run(plan):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    require(torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(), "Tesla T4 required")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)

    def expire(*_):
        raise TimeoutError("Shared-vocabulary study time limit")

    signal.signal(signal.SIGALRM, expire)
    signal.alarm(60 * plan["maximum_minutes"])
    start = time.monotonic()
    work = Path("/kaggle/working")
    images, weights, original = load_designs(Path("/kaggle/input"), plan)
    tasks = shared_tasks(original)
    images = {name: x.cuda() for name, x in images.items()}
    report = {
        key: plan[key] for key in ("study", "config_sha256", "protocol_sha256", "common_sha256")
    }
    report.update(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), fits={})
    print(report["study"], report["gpu"], report["torch"], flush=True)
    ranks = {}
    for i, (tag, seed, key) in enumerate(common_schedule(plan, tasks), 1):
        pred, meta = train_one(images, weights, tasks, plan["NWCA"]["fit"], seed, key)
        k, (_, test, _, core, _, digest) = tasks[key]
        require(
            tag not in ranks
            and meta["subset"] == digest
            and meta["classes"] == len(core)
            and meta["updates"] == plan["updates_per_fit"] == 100
            and meta["presentations"] == plan["presentations_per_fit"] == 2000
            and pred.shape == (len(test), k)
            and np.isin(pred, core).all()
            and pred.min() >= 0
            and pred.max() < 32768
            and (np.diff(np.sort(pred, axis=1), axis=1) > 0).all(),
            "Invalid fit or list",
        )
        ranks[tag] = pred.astype(np.int16)
        info = {"seed": seed, "vocabulary": vocabulary_digest(core), **meta}
        if key.endswith("_dense"):
            twin = report["fits"][tag.rsplit("_", 1)[0] + "_wide"]
            require(
                all(info[x] == twin[x] for x in ("initial_head", "vocabulary", "k")),
                "Paired initialization or species order differs",
            )
        report["fits"][tag] = info
        if i <= 2 or i % 25 == 0:
            print(
                "fits", i, "seed", seed, "seconds", round(time.monotonic() - start, 1), flush=True
            )
    report["updates"] = sum(m["updates"] for m in report["fits"].values())
    report["presentations"] = sum(m["presentations"] for m in report["fits"].values())
    require(
        len(ranks) == 1500
        and report["updates"] == 150000
        and report["presentations"] == 3000000
        and sum(map(len, ranks.values())) == 202000,
        "Incomplete training",
    )
    path = work / "area_common_ranks.npz"
    np.savez_compressed(path, **ranks)
    report["ranks_sha256"] = file_digest(path)
    report["elapsed_seconds"] = time.monotonic() - start
    (work / "area_common_report.json").write_text(json.dumps(report, indent=2) + "\n")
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
