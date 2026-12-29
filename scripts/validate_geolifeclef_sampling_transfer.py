"""Validate Experiment 2B against the private package. Public outputs contain aggregates only."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from contextlib import ExitStack

import numpy as np
import torch
from build_geolifeclef_sampling_transfer import (
    BASE,
    CONFIG,
    FIELD_PACKAGES,
    PROTOCOL,
    ROOT,
    SLUG,
    STUDY,
    arrays,
    experiment,
    field_package,
    file_digest,
    planned_splits,
    program,
    require,
)
from run_geolifeclef_sampling import as_csv, checked
from run_geolifeclef_transfer_source import make_model
from score_geolifeclef_sampling_transfer import (
    LOCAL_ARMS,
    aggregate,
    controls,
    distances,
    explain_difference,
    pool_predictions,
)

RESULTS = ROOT / "results/geolifeclef_sampling_transfer"


def learned_arms(plan):
    return [enc + "_" + mode for enc in plan["encoders"] for mode in ("frozen", "tuned")] + [
        "prototype"
    ]


def load_receipt(base, plan, dataset, kernel, version):
    snapshot = json.loads((base / "remote.json").read_text())
    output = base / "field_kaggle_output"
    retrieval = json.loads((output / "kaggle_retrieval.json").read_text())
    contract = json.loads((base / "field_kaggle/contract.json").read_text())
    digest = hashlib.sha256(program(plan).encode()).hexdigest()
    ref = dataset.split("/")[0] + "/" + SLUG
    require(
        snapshot["status"] == retrieval["status"] == "complete"
        and snapshot["currentVersionNumber"] == retrieval["version"] == version
        and snapshot["isPrivate"]
        and snapshot["enableGpu"]
        and not snapshot["enableInternet"]
        and not snapshot["competitionDataSources"]
        and snapshot["datasetDataSources"] == [dataset]
        and snapshot["kernelDataSources"] == [kernel]
        and snapshot["machineShape"] == "NvidiaTeslaT4"
        and contract["notebook"] == retrieval["kernel"] == ref,
        "Unexpected job metadata",
    )
    require(
        all(v["notebook_code_sha256"] == digest for v in (snapshot, retrieval, contract))
        and contract["protocol_sha256"] == file_digest(PROTOCOL)
        and contract["config_sha256"] == file_digest(CONFIG),
        "Kaggle source differs from the planned code",
    )
    key = "sampling_transfer_report.json"
    ranks = "sampling_transfer_ranks.npz"
    hashes = retrieval["files_sha256"]
    report = checked(output / key, hashes[key])
    require(
        report["config_sha256"] == file_digest(CONFIG)
        and report["study"] == STUDY
        and report["ranks_sha256"] == hashes[ranks] == file_digest(output / ranks)
        and "T4" in report["gpu"]
        and 0 < report["elapsed_seconds"] <= 60 * plan["maximum_minutes"],
        "Unexpected output or runtime",
    )
    return (
        report,
        output / ranks,
        {"kernel": ref, "version": version, "code_sha256": digest, "files_sha256": hashes},
    )


def head_digest(n, seed):
    torch.manual_seed(seed)
    head = make_model(n).head
    return hashlib.sha256(
        b"".join(p.detach().numpy().tobytes() for p in head.parameters())
    ).hexdigest()


def verify_split(record, k, data, fit, seed):
    train, _, digest, _, core, seen = data
    steps = math.ceil(len(train) / fit["batch_size"]) * fit["epochs"]
    require(
        record
        == {
            "initial_head_sha256": head_digest(len(core), seed),
            "selection_sha256": digest,
            "core": len(core),
            "seen": len(seen),
            "updates_per_fit": steps,
            "k": k,
        },
        "Unexpected head, label set or training budget",
    )
    return steps


def analyze(stack, base, account, version, controls_only):
    plan, dataset, kernel = experiment(account)
    pkg = FIELD_PACKAGES[account]
    inputs, policy, *_ = field_package(plan, package=pkg)
    arms = learned_arms(plan)
    info = {
        "study": STUDY,
        "role": plan["role"],
        "config_sha256": file_digest(CONFIG),
        "protocol_sha256": file_digest(PROTOCOL),
        "reference_sha256": plan["reference_sha256"],
        "controls_only": controls_only,
        "cohorts": {},
    }
    checked_keys = set()
    used_arrays = set()
    budget = 0
    if not controls_only:
        report, archive, info["remote"] = load_receipt(base, plan, dataset, kernel, version)
        info["runtime"] = {
            k: report[k] for k in ("gpu", "torch", "fits", "updates", "elapsed_seconds")
        }
        ranks = stack.enter_context(np.load(archive, allow_pickle=False))
        prior = ROOT / "data/geolifeclef_fewshot_user_v1/fewshot_ranks.npz"
        old = json.loads((ROOT / "results/geolifeclef_fewshot/field_v1.json").read_text())
        require(file_digest(prior) == old["ranks_sha256"], "Changed Experiment 1 reference")
        previous = stack.enter_context(np.load(prior, allow_pickle=False))
    combined = defaultdict(list)
    for name in plan["k"]:
        x, y, _, folds, group, _ = arrays(
            pkg / f"{name}.npz", inputs["cohorts"][name]["array_sha256"], len(plan["k"][name])
        )
        dist, minimum = distances(name, x, folds, group, plan)
        splits = planned_splits(name, y, group, folds, plan, policy)
        drift = defaultdict(int)

        def local_or_gpu(key, k, data, y=y, dist=dist, name=name, drift=drift):
            nonlocal budget
            require(key not in checked_keys, "Duplicate split")
            checked_keys.add(key)
            values = controls(y, dist, data, k, plan["geo_bandwidth_km"])
            if not controls_only:
                budget += 6 * verify_split(
                    report["splits"][key], k, data, policy["fit"], plan["optimizer_seed"]
                )
                for arm in arms:
                    token = key + "_" + arm
                    values[arm] = ranks[token]
                    used_arrays.add(token)
                _, fold, seed, method = key.split("_")
                if method == "stratified" and int(seed) == plan["base_seeds"][0]:
                    for arm, old_arm in (("labels_tuned", "baseline"), ("prototype", "prototype")):
                        prev = previous[f"{name}_{fold}_{plan['optimizer_seed']}_{old_arm}"]
                        changed = (prev != values[arm]).any(1)
                        drift[arm + "_changed_lists"] += int(changed.sum())
                        drift[arm + "_compared_lists"] += len(prev)
            return values

        predictions = pool_predictions(splits, plan, local_or_gpu)
        tables = aggregate(name, plan, y, group, predictions)
        info["cohorts"][name] = {
            "plots": len(y),
            "test_groups": len(np.unique(group)),
            "minimum_between_folds_km": minimum,
            "splits": len(splits),
            "drift": dict(drift),
        }
        for path, rows in zip(("draws", "scores", "comparisons"), tables, strict=True):
            combined[path].extend(rows)
        combined["partition"].extend(
            explain_difference(name, y, plan, splits, predictions, tables[2])
        )
    require(len(checked_keys) == 400, "Missing 2A selections")
    info["validated_splits"] = len(checked_keys)
    if not controls_only:
        require(
            set(ranks.files) == used_arrays
            and len(ranks.files) == len(used_arrays) == 2800
            and checked_keys == set(report["splits"])
            and budget == report["updates"] == 336000
            and report["fits"] == 2400,
            "Incomplete 2B exercise",
        )
        primary = [r for r in combined["comparisons"] if r["primary"]]
        require(len(primary) == 2, "Missing primary comparisons")
        info["passes_joint_target"] = all(r["passes_target"] for r in primary)
        info["validated_rank_arrays"] = len(used_arrays)
        for label in ("draws", "scores", "partition"):
            controls_rows = [r for r in combined[label] if r["arm"] in LOCAL_ARMS]
            require(
                as_csv(controls_rows) == (RESULTS / f"controls_{label}.csv").read_text(),
                "Drift in local baselines",
            )
    return info, combined


def main(args):
    with ExitStack() as stack:
        info, combined = analyze(stack, args.base, args.account, args.version, args.controls_only)
    prefix = "controls" if args.controls_only else "field"
    # Keep the original three-table receipt stable when adding the post-hoc partition.
    files = {
        f"{prefix}_{name}.csv": as_csv(rows)
        for name, rows in combined.items()
        if name != "partition"
    }
    info["tables"] = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in files.items()}
    files[f"{prefix}_v1.json"] = json.dumps(info, indent=2, allow_nan=False) + "\n"
    files[f"{prefix}_partition.csv"] = as_csv(combined["partition"])
    if args.write:
        RESULTS.mkdir(exist_ok=True, parents=True)
    for filename, content in files.items():
        path = RESULTS / filename
        if args.write and not path.exists():
            with path.open("x") as stream:
                stream.write(content)
        require(path.read_text() == content, f"Preserving different result at {path}")
    for row in combined["comparisons"]:
        if row["policy_a"] == "spread" and row["policy_b"] == "stratified":
            print(
                row["cohort"],
                row["arm_a"],
                *[round(row[k], 6) for k in ("mean", "crossed_low", "crossed_high")],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--controls-only", action="store_true")
    p.add_argument("--base", type=type(BASE), default=BASE)
    p.add_argument("--account", default="nmavros")
    p.add_argument("--version", type=int, default=1)
    p.add_argument("--write", action="store_true")
    main(p.parse_args())
