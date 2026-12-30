"""Audit one 5C CUDA run against a separate CPU sort on the original species lists."""

import argparse
import hashlib
import json

import numpy as np
from build_geolifeclef_area_hybrid import (
    BUNDLE,
    KERNEL,
    LIMITS,
    metadata,
    program,
    validate_remote,
)
from prepare_geolifeclef_area_hybrid import (
    BASE,
    NB,
    OUT,
    file_digest,
    permutation,
    prepare,
    record,
    require,
)
from run_geolifeclef_sampling import checked


def read(path):
    return json.loads(path.read_text())


def remote_archive(plan):
    meta = metadata()
    receipt = read(BUNDLE / "contract.json")
    request = read(BASE / "requested.json")
    remote = read(BASE / "remote.json")
    directory = BASE / "field_kaggle_output"
    retrieval = read(directory / "kaggle_retrieval.json")
    source = program(plan)
    code = hashlib.sha256(source.encode()).hexdigest()
    validate_remote(remote, meta, code)
    require(
        request["kernel"] == retrieval["kernel"] == receipt["notebook"] == KERNEL
        and request["sha256"] == file_digest(NB) == file_digest(BUNDLE / meta["code_file"])
        and receipt["metadata"] == meta == read(BUNDLE / "kernel-metadata.json")
        and all(receipt[key] == plan[key] for key in ["config_sha256", "protocol_sha256"])
        and "".join(read(NB)["cells"][0]["source"]) == source
        and retrieval["notebook_code_sha256"] == receipt["notebook_code_sha256"] == code
        and retrieval["version"] == 1
        and retrieval["status"] == remote["status"] == "complete",
        "Inconsistent notebook or retrieval",
    )
    hashes = retrieval["files_sha256"]
    require(set(hashes) == set(LIMITS), "Unexpected artifact names")
    report = checked(directory / "hybrid_report.json", hashes["hybrid_report.json"])
    archive = directory / "hybrid_masks.npz"
    require(
        report["masks_sha256"] == hashes[archive.name] == file_digest(archive)
        and "T4" in report["gpu"]
        and 0 < report["elapsed_seconds"] <= 60 * plan["maximum_minutes"]
        and all(
            report[key] == plan[key]
            for key in ["study", "config_sha256", "protocol_sha256", "array_sha256", "counts"]
        )
        and report["cuda_rows"] == sum(plan["counts"].values()) == 1818000,
        "Invalid 5C GPU report",
    )
    return archive, dict(
        kernel=KERNEL,
        version=1,
        private=True,
        offline=True,
        source_sha256=code,
        files_sha256=hashes,
        **{k: report[k] for k in ("gpu", "torch", "elapsed_seconds", "cuda_rows")},
    )


def reference(block):
    """Use actual species equality and stable sorting, independent of the encoded GPU inputs."""
    geo, net = block.geo, block.neural[:, block.donors]
    k = geo.shape[1]
    matches = geo[:, :, None] == net[..., None, :]
    points = np.arange(k, 0, -1, dtype=np.int16)
    geographic = points + (matches * points).sum(-1, dtype=np.int16)
    novel = np.where(matches.any(-2), 0, points)
    scores = np.concatenate([geographic, novel], axis=-1)
    # Geographic slots precede new neural slots, in rank order within each list.
    winners = np.argsort(-scores, axis=-1, kind="stable")[..., :k]
    selected = np.zeros_like(scores, dtype=bool)
    np.put_along_axis(selected, winners, True, axis=-1)
    require(
        (selected.sum(-1) == k).all() and not (selected[..., k:] & (novel == 0)).any(),
        "Invalid CPU hybrid",
    )
    bits = 1 << np.arange(k, dtype=np.int32)
    return (selected.reshape(*net.shape[:-1], 2, k) * bits).sum(-1, dtype=np.int32)


def align(items, packed, cfg):
    require(sorted(packed.files) == sorted(cfg["counts"]), "Unexpected mask outputs")
    by_width = {}
    offsets = {}
    for k in cfg["widths"]:
        name = f"k{k}"
        masks = packed[name]
        n = cfg["counts"][name]
        require(
            masks.dtype == np.int32
            and masks.shape == (n, 2)
            and masks.min() >= 0
            and masks.max() < (1 << k),
            "Invalid position mask",
        )
        ordered = np.empty_like(masks)
        ordered[permutation(n, k, cfg)] = masks
        by_width[k] = ordered
        offsets[k] = 0
    out = []
    for block in items:
        k = block.geo.shape[1]
        expect = reference(block)
        size = expect.size // 2
        i = offsets[k]
        current = by_width[k][i : i + size].reshape(expect.shape)
        np.testing.assert_array_equal(
            current, expect, strict=True, err_msg="GPU and CPU decisions differ"
        )
        offsets[k] += size
        out.append(current)
    require(all(offsets[k] == len(v) for k, v in by_width.items()), "Incomplete GPU replay")
    return out


def validate(write=False):
    plan, items, _ = prepare()
    archive, remote = remote_archive(plan)
    with np.load(archive, allow_pickle=False) as packed:
        masks = align(items, packed, plan)
    total = sum(x.size // 2 for x in masks)
    require(
        total == remote["cuda_rows"] == plan["matched_rows"] * (1 + plan["swaps"]),
        "Unexpected total",
    )
    result = {
        "study": plan["study"],
        "protocol_sha256": plan["protocol_sha256"],
        "config_sha256": plan["config_sha256"],
        "analysis_5b_sha256": plan["analysis_5b_sha256"],
        "overlap_sha256": plan["array_sha256"],
        "remote": remote,
        "matched": plan["matched_rows"],
        "controls": total - plan["matched_rows"],
        "cpu_matches": total,
        "new_fits": 0,
    }
    record(OUT / "validation_v1.json", result, write)
    print("All", total, "CUDA decisions matched the CPU species sort", flush=True)
    return plan, items, masks


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    validate(p.parse_args().write)
