"""Kaggle GPU rank fusion using only within-row overlap positions."""

import hashlib
import json
import signal
import time
from pathlib import Path

import numpy as np
import torch


def insist(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_overlap(x, k, n):
    insist(
        1 <= k <= 31 and n > 0 and x.shape == (n, k) and x.dtype == np.int8,
        "Invalid overlap dimensions",
    )
    insist(x.min() >= -1 and x.max() < k, "Invalid overlap rank")
    ordered = np.sort(x, axis=1)
    insist(
        not ((ordered[:, 1:] >= 0) & (ordered[:, 1:] == ordered[:, :-1])).any(),
        "Duplicate geographic match",
    )


def fuse(x):
    """Integer Borda with unique keys. A shared species uses its geographic slot."""
    n, k = x.shape
    j = torch.arange(k, device=x.device, dtype=torch.long)
    points = k - j
    # Slots [0,k) represent the geographic list. Slot k+j is only used for a novel neural species.
    slot = torch.where(x >= 0, x, k + j)
    scores = torch.zeros((n, 2 * k), device=x.device, dtype=torch.long)
    scores[:, :k] = points
    scores.scatter_(1, slot, scores.gather(1, slot) + points)
    # Within ties the earlier geographic rank wins, then the earlier neural rank.
    key = scores * (2 * k) - torch.arange(2 * k, device=x.device)
    winners = torch.topk(key, k, dim=1, sorted=False).indices
    mask = torch.zeros_like(scores)
    mask.scatter_(1, winners, 1)
    return (mask.reshape(n, 2, k) << j).sum(2).to(torch.int32)


def hybrid_run(plan):
    insist(torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(), "Tesla T4 required")
    torch.use_deterministic_algorithms(True)

    def expire(*_):
        raise TimeoutError("Hybrid run exceeded execution limit")

    signal.signal(signal.SIGALRM, expire)
    signal.alarm(60 * plan["maximum_minutes"])
    start = time.monotonic()
    work = Path("/kaggle/working")
    paths = list(Path("/kaggle/input").rglob("overlap_v1.npz"))
    insist(len(paths) == 1 and digest(paths[0]) == plan["array_sha256"], "Input mismatch")
    report = {
        k: plan[k] for k in ["study", "config_sha256", "protocol_sha256", "array_sha256", "counts"]
    }
    report.update(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda_rows=0)
    print(plan["study"], report["gpu"], flush=True)
    results = {}
    with np.load(paths[0], allow_pickle=False) as archive, torch.inference_mode():
        insist(sorted(archive.files) == sorted(plan["counts"]), "Unexpected inputs")
        for k in plan["widths"]:
            name = f"k{k}"
            x = archive[name]
            check_overlap(x, k, plan["counts"][name])
            out = np.empty((len(x), 2), dtype=np.int32)
            for i in range(0, len(x), 32768):
                batch = torch.as_tensor(x[i : i + 32768], device="cuda", dtype=torch.long)
                picks = fuse(batch)
                insist(picks.is_cuda, "CPU fallback")
                out[i : i + len(picks)] = picks.cpu().numpy()
                report["cuda_rows"] += len(picks)
            results[name] = out
            print(name, len(out), "CUDA decisions", flush=True)
    insist(report["cuda_rows"] == plan["matched_rows"] * (1 + plan["swaps"]), "Incomplete fusion")
    path = work / "hybrid_masks.npz"
    np.savez_compressed(path, **results)
    report["masks_sha256"] = digest(path)
    report["elapsed_seconds"] = time.monotonic() - start
    (work / "hybrid_report.json").write_text(json.dumps(report, indent=2) + "\n")
    signal.alarm(0)
    print("verified", report["cuda_rows"], "rows", report["elapsed_seconds"], "seconds", flush=True)
