"""Audit 5B training outputs and compare the four reference fits before scoring."""

import argparse
import hashlib
import json

import numpy as np
from build_geolifeclef_area_seeds import (
    BASE,
    BUNDLE,
    CONFIG,
    KERNEL,
    LIMITS,
    NB,
    OUT,
    PROTOCOL,
    REF,
    ROOT,
    file_digest,
    prepare,
    program,
    record,
    validate_remote,
)
from run_geolifeclef_area_seeds import seed_schedule
from run_geolifeclef_sampling import checked, require
from score_geolifeclef_sampling_transfer import check_ranking
from validate_geolifeclef_neon_area import check_fit


def read(path):
    return json.loads(path.read_text())


def verify_fit(seed, key, task, ranking, fit, config):
    k, data = task
    _, test, _, core, _, _ = data
    steps = check_fit(
        fit, {"optimizer_seed": seed}, k, data, config, 1 if key.endswith("_wide") else 2
    )
    require(steps == 100 and fit["presentations"] == 2000, "Training budget mismatch")
    require(ranking.dtype == np.int16, "Unexpected ranking type")
    check_ranking(ranking, test, core, k)


def references(plan, tasks):
    prior = checked(REF, plan["reference_5a_sha256"])
    old, logs = {}, {}
    for cohort, study in [("NEON", "neon_area"), ("NWCA", "nwca")]:
        summary = checked(
            ROOT / f"results/geolifeclef_{study}/field_v1.json",
            prior["cohorts"][cohort]["field_sha256"],
        )
        if cohort == "NWCA":
            summary = checked(
                ROOT / "results/geolifeclef_nwca/prediction_lock_v1.json",
                summary["prediction_lock_sha256"],
            )
        hashes = summary["remote"]["files_sha256"]
        folder = ROOT / f"data/geolifeclef_{study}_v1/field_kaggle_output"
        json_file = folder / f"{study}_report.json"
        report = checked(json_file, hashes[json_file.name])
        archive = folder / f"{study}_ranks.npz"
        require(
            file_digest(archive) == report["ranks_sha256"] == hashes[archive.name]
            and report["design_sha256"] == plan[cohort]["design_sha256"],
            "Unexpected reference run",
        )
        with np.load(archive, allow_pickle=False) as arrays:
            for key, task in tasks.items():
                name, item = key.split("_", 1)
                if name != cohort:
                    continue
                if name == "NEON":
                    item += "_once" if item.endswith("_wide") else "_equal"
                old[key], logs[key] = arrays[item], report["fits"][item]
                verify_fit(
                    plan["original_seed"], key, task, old[key], logs[key], plan["NWCA"]["fit"]
                )
    require(set(old) == set(tasks) and len(old) == 300, "Missing matched reference fit")
    return old, logs


def gpu(plan, meta):
    contract = read(BUNDLE / "contract.json")
    remote = read(BASE / "remote.json")
    request = read(BASE / "requested.json")
    folder = BASE / "field_kaggle_output"
    retrieval = read(folder / "kaggle_retrieval.json")
    source = program(plan)
    code = hashlib.sha256(source.encode()).hexdigest()
    validate_remote(remote, meta, code)
    require(
        request["kernel"] == retrieval["kernel"] == contract["notebook"] == KERNEL
        and request["sha256"] == file_digest(NB) == file_digest(BUNDLE / meta["code_file"])
        and contract["metadata"] == meta == read(BUNDLE / "kernel-metadata.json")
        and contract["config_sha256"] == plan["config_sha256"] == file_digest(CONFIG)
        and contract["protocol_sha256"] == plan["protocol_sha256"] == file_digest(PROTOCOL)
        and "".join(read(NB)["cells"][0]["source"]) == source
        and retrieval["notebook_code_sha256"] == contract["notebook_code_sha256"] == code
        and retrieval["version"] == 1
        and retrieval["status"] == remote["status"] == "complete",
        "Inconsistent notebook or retrieval",
    )
    hashes = retrieval["files_sha256"]
    require(set(hashes) == set(LIMITS), "Unexpected artifact names")
    report = checked(folder / "area_seeds_report.json", hashes["area_seeds_report.json"])
    archive = folder / "area_seeds_ranks.npz"
    require(
        report["ranks_sha256"] == hashes[archive.name] == file_digest(archive)
        and "T4" in report["gpu"]
        and 0 < report["elapsed_seconds"] <= 60 * plan["maximum_minutes"]
        and all(report[key] == plan[key] for key in ["study", "config_sha256", "protocol_sha256"])
        and report["designs"] == {name: plan[name]["design_sha256"] for name in ("NEON", "NWCA")}
        and report["updates"] == 120400
        and report["presentations"] == 2408000,
        "Invalid 5B GPU report",
    )
    receipt = {
        "kernel": KERNEL,
        "version": 1,
        "private": True,
        "offline": True,
        "source_sha256": code,
        "files_sha256": hashes,
        **{
            k: report[k]
            for k in ("gpu", "torch", "elapsed_seconds", "updates", "presentations", "designs")
        },
    }
    return archive, report["fits"], receipt


def match_replay(ranking, fit, ref, reference_fit):
    require(fit == reference_fit, "Original fit metadata differ")
    np.testing.assert_array_equal(ranking, ref, strict=True, err_msg="Original T4 ranking changed")


def verify_predictions(plan, tasks, old, logs, arrays, fits):
    schedule = list(seed_schedule(plan, tasks))
    require(
        len(arrays.files) == len(schedule) == len(fits) == 1204
        and set(arrays.files) == set(fits) == {tag for tag, _, _ in schedule},
        "Incomplete T4 output",
    )
    first = plan["original_seed"]
    all_ranks = {first: old, **{seed: {} for seed in plan["new_seeds"]}}
    checks = 0
    for tag, seed, key in schedule:
        pred = arrays[tag]
        fit = dict(fits[tag])
        require(fit.pop("seed") == seed, "Wrong optimization seed")
        verify_fit(seed, key, tasks[key], pred, fit, plan["NWCA"]["fit"])
        if seed == first:
            match_replay(pred, fit, old[key], logs[key])
            checks += len(pred)
        else:
            all_ranks[seed][key] = pred
    require(all(set(v) == set(tasks) for v in all_ranks.values()), "Missing final prediction")
    return all_ranks, checks


def validate(write=False):
    plan, meta, tasks = prepare()
    archive, fits, receipt = gpu(plan, meta)
    old, logs = references(plan, tasks)
    with np.load(archive, allow_pickle=False) as arrays:
        predictions, checks = verify_predictions(plan, tasks, old, logs, arrays, fits)
    n = sum(map(len, old.values()))
    require(n == 40400 and checks == 604, "Unexpected number of site lists")
    audit = {
        "study": plan["study"],
        "config_sha256": plan["config_sha256"],
        "protocol_sha256": plan["protocol_sha256"],
        "remote": receipt,
        "replayed_fits": len(plan["replay_keys"]),
        "exact_replay_lists": checks,
        "original_fits": len(tasks),
        "new_fits": len(fits) - len(plan["replay_keys"]),
        "optimizer_seeds": list(predictions),
        "matched_lists_per_seed": n,
        "matched_lists_total": n * len(predictions),
    }
    record(OUT / "validation_v1.json", audit, write)
    print(
        "Verified 1,200 new fits, four exact T4 replays and",
        audit["matched_lists_total"],
        "lists for scoring",
    )
    return plan, predictions


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    if args.preflight:
        plan, _, tasks = prepare()
        old, _ = references(plan, tasks)
        print("Verified", len(old), "reference fits and", sum(map(len, old.values())), "site lists")
    else:
        validate(args.write)
