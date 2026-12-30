"""Private NWCA trainer. No species observations from the test role are an input."""

import hashlib
import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch

from geolifeclef.transfer_sentinel import sentinel_channels
from run_geolifeclef_fewshot import WIDTH, file_digest, supported_classes, unique_file
from run_geolifeclef_neon_area import check_design, fit_area, pairs_for_fold
from run_geolifeclef_sampling import require


def read_nwca(path, plan):
    require(file_digest(path) == plan["array_sha256"], "Incorrect wetland package")
    with np.load(path, allow_pickle=False) as pack:
        require(
            set(pack.files) == {"images", "group", "adapt", "training_bits"}, "Unexpected inputs"
        )
        images, group, adapt, x = [
            pack[key] for key in ["images", "group", "adapt", "training_bits"]
        ]
    n = len(images)
    require(
        group.shape == adapt.shape == (n,)
        and adapt.dtype == np.bool_
        and np.issubdtype(group.dtype, np.integer)
        and x.dtype == np.uint8
        and x.ndim == 2
        and len(x) == adapt.sum() == plan["adaptation_sites"]
        and n - len(x) == plan["test_sites"]
        and x.shape[1] < 32768
        and x.max() <= 15
        and x.any(0).all()
        and not np.intersect1d(group[adapt], group[~adapt]).size,
        "Bad roles, adaptation membership or group overlap",
    )
    require(
        images.shape == (n, 4, 64, 64)
        and images.dtype == np.float16
        and np.isfinite(images).all()
        and images.min() >= 0
        and images.max() <= 2,
        "Invalid imagery",
    )
    bits = np.zeros((n, x.shape[1]), np.uint8)
    bits[adapt] = x
    return images, group, adapt, bits


def allocations(group, adapt, bits, plan):
    require(not bits[~adapt].any(), "Test data must be absent")
    held = np.flatnonzero(~adapt)
    jobs = {}
    for i in range(plan["draw_count"]):
        seed = plan["seed_start"] + 1000 * i
        choices = pairs_for_fold(group, adapt.astype(int), 0, seed, plan)
        check_design(group, choices, plan["pairs"])
        for arm, (rows, mask) in choices.items():
            idx = np.argsort(rows)
            train = rows[idx]
            masks = mask[idx].astype(np.uint8)
            require(adapt[train].all(), "Test location in training")
            y = (bits[train] & masks[:, None]) != 0
            core = supported_classes(y, group[train], plan["inventory"])
            require(len(core) > 0, "Empty eligible vocabulary")
            key = f"{seed}_{arm}"
            signature = hashlib.sha256(
                train.astype("<i8").tobytes() + masks.tobytes() + core.astype("<i8").tobytes()
            ).hexdigest()
            jobs[key] = (train, held, y, core, masks, signature)
    k = min(plan["k"], min(len(j[3]) for j in jobs.values()))
    design = hashlib.sha256(
        json.dumps([k, [(key, j[-1]) for key, j in jobs.items()]]).encode()
    ).hexdigest()
    return jobs, k, design


def nwca_run(plan):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    require(torch.cuda.is_available(), "GPU required")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)

    def expire(*_):
        raise TimeoutError("NWCA execution limit")

    signal.signal(signal.SIGALRM, expire)
    signal.alarm(60 * plan["maximum_minutes"])
    start = time.monotonic()
    root = Path("/kaggle/input")
    work = Path("/kaggle/working")
    src = unique_file(root, "source_distillation_encoders.pt")
    require(file_digest(src) == plan["checkpoint_sha256"], "Unexpected encoder")
    state = torch.load(src, map_location="cpu", weights_only=True)
    require(state["width"] == WIDTH, "Source width mismatch")
    raw, group, adapt, bits = read_nwca(unique_file(root, "nwca_train_v1.npz"), plan)
    jobs, k, design = allocations(group, adapt, bits, plan)
    require(
        k == plan["fixed_k"] and design == plan["design_sha256"] and len(jobs) == 100,
        "Unexpected design",
    )
    images = torch.from_numpy(
        sentinel_channels(raw, state["mean"].numpy(), state["std"].numpy())
    ).cuda()
    report = {
        "study": plan["study"],
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "config_sha256": plan["config_sha256"],
        "array_sha256": plan["array_sha256"],
        "design_sha256": design,
        "fits": {},
    }
    print(report["study"], report["gpu"], len(jobs), k, flush=True)
    ranks = {}
    for i, (key, data) in enumerate(jobs.items(), 1):
        repeat = 1 if key.endswith("_wide") else 2
        pred, meta = fit_area(
            images,
            data,
            k,
            state["encoders"]["labels"],
            plan["fit"],
            plan["optimizer_seed"],
            repeat,
        )
        require(
            meta["updates"] == 100 and meta["presentations"] == 2000, "Incorrect training budget"
        )
        ranks[key] = pred.astype(np.int16)
        report["fits"][key] = meta
        if i == 1 or i % 10 == 0:
            print(i, "fits", round(time.monotonic() - start, 1), "seconds", flush=True)
    report["updates"] = sum(m["updates"] for m in report["fits"].values())
    require(
        len(ranks) == len(report["fits"]) == 100 and report["updates"] == 10000,
        "Incomplete experiment",
    )
    path = work / "nwca_ranks.npz"
    np.savez_compressed(path, **ranks)
    report["ranks_sha256"] = file_digest(path)
    report["elapsed_seconds"] = time.monotonic() - start
    (work / "nwca_report.json").write_text(json.dumps(report, indent=2) + "\n")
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
