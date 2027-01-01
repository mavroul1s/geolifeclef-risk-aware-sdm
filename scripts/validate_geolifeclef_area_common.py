"""Validate the exact notebook, training columns, classifier starts and every 5D list."""

import argparse
import hashlib

import numpy as np
from build_geolifeclef_area_common import (
    BASE,
    BUNDLE,
    CONFIG,
    KERNEL,
    LIMITS,
    NB,
    OUT,
    PROTOCOL,
    REF,
    file_digest,
    prepare,
    program,
    record,
    seeds,
    validate_remote,
)
from run_geolifeclef_area_common import common_design, common_schedule, vocabulary_digest
from run_geolifeclef_sampling import as_csv, checked, require
from validate_geolifeclef_area_seeds import read, verify_fit


def group_eligible(data, groups):
    """Count distinct training locations and groups without any replicated rows."""
    train, test, y, _, masks, _ = data
    require(
        len(train) == len(set(train))
        and len(masks) == len(train)
        and sum(int(m).bit_count() for m in masks) == 200
        and not set(groups[train]).intersection(groups[test]),
        "Area, row or group leakage",
    )
    g = groups[train]
    return {i for i in np.flatnonzero(y.sum(axis=0) >= 3) if len(set(g[y[:, i]])) >= 2}


def audit_pairs(plan, tasks):
    """Reconstruct each intersection from unfiltered training labels, independent of the fit."""
    rows = []
    neon = seeds.neon_prepare()
    wet = seeds.wet_prepare()
    groups = {"NEON": neon[6], "NWCA": wet[4]}
    for key, (k, w) in tasks.items():
        if not key.endswith("_wide"):
            continue
        name, *fold, draw, _ = key.split("_")
        j, d = tasks[key[:-4] + "dense"]
        a, b = [group_eligible(data, groups[name]) for data in (w, d)]
        expected = sorted(a & b)
        require(
            k == j and len(expected) >= k and len(w[0]) == 100 and len(d[0]) == 50,
            "Invalid list length or site counts",
        )
        np.testing.assert_array_equal(w[1], d[1])
        np.testing.assert_array_equal(w[3], expected)
        np.testing.assert_array_equal(d[3], expected)
        require(set(d[0]).issubset(w[0]), "Not the same pairs")
        for group in np.unique(groups[name][w[0]]):
            require(
                (groups[name][w[0]] == group).sum() == 2 * (groups[name][d[0]] == group).sum(),
                "Area within groups differs",
            )
        rows.append(
            dict(
                cohort=name,
                allocation_seed=int(draw),
                fold=int(fold[0]) if fold else -1,
                k=k,
                original_wide=len(a),
                original_dense=len(b),
                common=len(expected),
                zero_positive_wide=int((~w[2][:, expected].any(1)).sum()),
                zero_positive_dense=int((~d[2][:, expected].any(1)).sum()),
            )
        )
    require(
        len(rows) == 150 and common_design(tasks) == plan["common_sha256"],
        "Pair count or digest drift",
    )
    return rows


def verify_code(plan, meta):
    contract = read(BUNDLE / "contract.json")
    remote = read(BASE / "remote.json")
    request = read(BASE / "requested.json")
    code = program(plan)
    digest = hashlib.sha256(code.encode()).hexdigest()
    validate_remote(remote, meta, digest)
    cells = read(NB)["cells"]
    require(
        request["kernel"] == contract["notebook"] == KERNEL
        and request["sha256"] == file_digest(NB) == file_digest(BUNDLE / meta["code_file"])
        and contract["metadata"] == meta == read(BUNDLE / "kernel-metadata.json")
        and contract["config_sha256"] == plan["config_sha256"] == file_digest(CONFIG)
        and contract["protocol_sha256"] == plan["protocol_sha256"] == file_digest(PROTOCOL)
        and len(cells) == 1
        and "".join(cells[0]["source"]) == code
        and contract["notebook_code_sha256"] == digest
        and file_digest(REF) == plan["analysis_5b_sha256"],
        "Notebook, input or reference drift",
    )
    return remote, digest


def gpu(plan, meta):
    remote, digest = verify_code(plan, meta)
    folder = BASE / "field_kaggle_output"
    retrieval = read(folder / "kaggle_retrieval.json")
    hashes = retrieval["files_sha256"]
    require(
        retrieval["kernel"] == KERNEL
        and retrieval["notebook_code_sha256"] == digest
        and retrieval["version"] == 1
        and retrieval["status"] == remote["status"] == "complete"
        and set(hashes) == set(LIMITS),
        "Incomplete or different remote execution",
    )
    report = checked(folder / "area_common_report.json", hashes["area_common_report.json"])
    archive = folder / "area_common_ranks.npz"
    require(
        report["ranks_sha256"] == hashes[archive.name] == file_digest(archive)
        and "T4" in report["gpu"]
        and 0 < report["elapsed_seconds"] <= 60 * plan["maximum_minutes"]
        and all(
            report[key] == plan[key]
            for key in ("study", "config_sha256", "protocol_sha256", "common_sha256")
        )
        and report["updates"] == 150000
        and report["presentations"] == 3000000,
        "Incorrect GPU training record",
    )
    receipt = dict(
        kernel=KERNEL,
        version=1,
        private=True,
        offline=True,
        source_sha256=digest,
        files_sha256=hashes,
        **{k: report[k] for k in ("gpu", "torch", "elapsed_seconds", "updates", "presentations")},
    )
    return archive, report["fits"], receipt


def verify_predictions(plan, tasks, arrays, fits):
    schedule = list(common_schedule(plan, tasks))
    require(
        len(arrays.files) == len(schedule) == len(fits) == 1500
        and set(arrays.files) == set(fits) == {tag for tag, _, _ in schedule},
        "Unexpected ranking matrices",
    )
    predictions = {s: {} for s in plan["seeds"]}
    for tag, seed, key in schedule:
        rank = arrays[tag]
        info = dict(fits[tag])
        require(
            info.pop("seed") == seed
            and info.pop("vocabulary") == vocabulary_digest(tasks[key][1][3]),
            "Wrong training seed or eligibility columns",
        )
        verify_fit(seed, key, tasks[key], rank, info, plan["NWCA"]["fit"])
        if key.endswith("_dense"):
            twin = fits[tag.rsplit("_", 1)[0] + "_wide"]
            require(
                all(twin[k] == fits[tag][k] for k in ("initial_head", "vocabulary", "k")),
                "Paired classifier drift",
            )
        predictions[seed][key] = rank
    require(
        all(
            set(v) == set(tasks) and sum(map(len, v.values())) == 40400
            for v in predictions.values()
        ),
        "Missing evaluation lists",
    )
    return predictions


def validate(write=False):
    plan, meta, tasks = prepare()
    pairs = audit_pairs(plan, tasks)
    path, fits, remote = gpu(plan, meta)
    with np.load(path, allow_pickle=False) as arrays:
        predictions = verify_predictions(plan, tasks, arrays, fits)
    table = OUT / "vocabulary_v1.csv"
    seeds.save(table, as_csv(pairs), write)
    receipt = {
        k: plan[k]
        for k in (
            "study",
            "config_sha256",
            "protocol_sha256",
            "analysis_5b_sha256",
            "seeds",
            "common_sha256",
            "pairs",
            "minimum_surplus",
        )
    }
    receipt.update(
        remote=remote,
        fits=len(fits),
        paired_initializations=len(fits) // 2,
        site_lists=sum(sum(map(len, v.values())) for v in predictions.values()),
        vocabulary_sha256=file_digest(table),
    )
    record(OUT / "validation_v1.json", receipt, write)
    print("Verified 1,500 fits, 750 paired initializations and 202,000 lists on shared species.")
    return plan, tasks, predictions


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    if args.preflight:
        cfg, meta, tasks = prepare()
        remote, code = verify_code(cfg, meta)
        rows = audit_pairs(cfg, tasks)
        for name in cfg["pairs"]:
            items = [r for r in rows if r["cohort"] == name]
            print(
                name,
                len(items),
                "pairs",
                {
                    key: float(np.mean([r[key] for r in items]))
                    for key in (
                        "common",
                        "original_wide",
                        "original_dense",
                        "zero_positive_wide",
                        "zero_positive_dense",
                    )
                },
            )
        print("Verified notebook digest", code, "and 150 intersections using training labels only.")
    else:
        validate(args.write)
