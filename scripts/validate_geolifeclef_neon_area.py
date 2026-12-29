"""Validate and score NEON Experiment 3. Location information stays on the local machine."""

import argparse
import hashlib
import json
from collections import defaultdict
from contextlib import ExitStack

import numpy as np
from build_geolifeclef_neon_area import (
    BUNDLE,
    CONFIG,
    KERNEL,
    PROTOCOL,
    prepare,
    program,
    validate_remote,
)
from prepare_geolifeclef_neon_area import BASE, OUT, ROOT, save
from run_geolifeclef_sampling import PairedResampling, as_csv, checked, file_digest, require
from score_geolifeclef_sampling_transfer import (
    BANDS,
    LOCAL_ARMS,
    check_ranking,
    controls,
    distances,
    score_batch,
)
from validate_geolifeclef_sampling_transfer import head_digest

REF2B = ROOT / "results/geolifeclef_sampling_transfer/field_v1.json"
POPCOUNT = np.array([i.bit_count() for i in range(16)])


def gpu_inputs(stack, plan, meta):
    remote = json.loads((BASE / "remote.json").read_text())
    contract = json.loads((BUNDLE / "contract.json").read_text())
    code = hashlib.sha256(program(plan).encode()).hexdigest()
    validate_remote(remote, meta, code)
    folder = BASE / "field_kaggle_output"
    retrieval = json.loads((folder / "kaggle_retrieval.json").read_text())
    require(
        remote["status"] == retrieval["status"] == "complete"
        and retrieval["version"] == 1
        and retrieval["kernel"] == contract["notebook"] == KERNEL
        and contract["metadata"] == meta
        and code == retrieval["notebook_code_sha256"] == contract["notebook_code_sha256"]
        and plan["protocol_sha256"] == contract["protocol_sha256"]
        and plan["config_sha256"] == contract["config_sha256"],
        "Job contract mismatch",
    )
    hashes = retrieval["files_sha256"]
    report = checked(folder / "neon_area_report.json", hashes["neon_area_report.json"])
    archive = folder / "neon_area_ranks.npz"
    require(
        report["ranks_sha256"] == hashes[archive.name] == file_digest(archive)
        and "T4" in report["gpu"]
        and report["config_sha256"] == plan["config_sha256"]
        and report["study"] == plan["study"]
        and report["design_sha256"] == plan["design_sha256"]
        and report["updates"] == 26000
        and 0 < report["elapsed_seconds"] <= 60 * plan["maximum_minutes"],
        "Unexpected experiment output",
    )
    ranks = stack.enter_context(np.load(archive, allow_pickle=False))
    info = {
        "kernel": KERNEL,
        "version": 1,
        "private": True,
        "offline": True,
        "source_sha256": code,
        "files_sha256": hashes,
        **{k: report[k] for k in ("torch", "gpu", "elapsed_seconds", "updates")},
    }
    return ranks, report["fits"], info


def check_fit(record, plan, k, data, fit, repeat):
    train, _, _, core, _, digest = data
    steps = fit["epochs"] * ((len(train) * repeat + fit["batch_size"] - 1) // fit["batch_size"])
    require(
        record
        == {
            "subset": digest,
            "classes": len(core),
            "k": k,
            "updates": steps,
            "presentations": len(train) * repeat * fit["epochs"],
            "initial_head": head_digest(len(core), plan["optimizer_seed"]),
        },
        "Unexpected fit or duplicate-based eligibility",
    )
    return steps


def area_summary(bits, data):
    train, _, selected, core, masks, _ = data
    parent_count = POPCOUNT[masks].sum()
    nested = int((POPCOUNT[masks & 9] + 2 * POPCOUNT[masks & 6]).sum())
    require(parent_count == 200 and nested == 300, "Unbalanced area or nested effort")
    parent_occurrences = int(POPCOUNT[bits[train] & masks[:, None]].sum())
    area_ha = parent_count * 100 / 10000
    return {
        "locations": len(train),
        "area_m2": int(parent_count * 100),
        "units_100m2": int(parent_count),
        "units_10m2": nested,
        "units_1m2": nested,
        "parent_occurrences_per_ha": parent_occurrences / area_ha,
        "location_occurrences_per_ha": selected.sum() / area_ha,
        "mean_labels_per_location": float(selected.sum(1).mean()),
        "training_taxa": int(selected.any(0).sum()),
        "eligible_taxa": len(core),
    }


def rates(values):
    out = {k: float(np.mean([v[k] for v in values])) for k in values[0]}
    for band in BANDS:
        for metric, field in (("recall", "occurrences"), ("conditional_recall", "available")):
            denom = out[f"{band}_{field}"]
            out[f"{band}_{metric}"] = out[band + "_hits"] / denom if denom else None
    return out


def contrast(boot, left, right, denom, plan, label, primary=False):
    diff = np.subtract(left, right)
    stats = boot.contrast(diff, denom)
    grouped = boot.pool(diff.mean(0))
    return {
        "contrast": label,
        "primary": primary,
        **{k: v for k, v in stats.items() if not k.startswith("family_")},
        "groups_improved": int((grouped > 1e-14).sum()),
        "groups_tied": int((np.abs(grouped) <= 1e-14).sum()),
        "groups_worse": int((grouped < -1e-14).sum()),
        "passes_target": (stats["mean"] >= plan["target_gain"] and stats["crossed_low"] > 0)
        if primary
        else None,
    }


def analyze(stack, local):
    plan, meta, policy, raw, truth, fold, group, bits, splits = prepare()
    old = checked(REF2B, plan["reference_2b_sha256"])
    config = checked(ROOT / "configs/geolifeclef_sampling_transfer_v1.json", old["config_sha256"])
    dist, minimum = distances("neon", raw, fold, group, config)
    info = {
        "study": plan["study"],
        "role": plan["role"],
        "config_sha256": file_digest(CONFIG),
        "protocol_sha256": file_digest(PROTOCOL),
        "reconstruction_sha256": plan["reconstruction_sha256"],
        "design_sha256": plan["design_sha256"],
        "allocations": len(splits),
        "test_plots": len(truth),
        "test_groups": len(np.unique(group)),
        "minimum_between_folds_km": minimum,
        "paired_draws": len(plan["base_seeds"]),
        "bootstrap_draws": plan["bootstrap_draws"],
        "controls_only": local,
    }
    if not local:
        ranks, ledger, info["remote"] = gpu_inputs(stack, plan, meta)
    used = set()
    steps = 0
    predictions = defaultdict(lambda: defaultdict(list))
    exposed = defaultdict(lambda: np.zeros(len(truth), int))
    eligible = defaultdict(lambda: np.zeros(len(truth), int))
    design = []
    for key, k, data in splits:
        f, seed, kind = key.split("_")
        seed = int(seed)
        train, test, y, core, masks, digest = data
        design.append(
            {
                "fold": int(f),
                "seed": seed,
                "allocation": kind,
                "k": k,
                "groups": len(np.unique(group[train])),
                **area_summary(bits, data),
                "subset_sha256": digest,
            }
        )
        support = y.sum(0)
        seen = np.flatnonzero(support)
        exposed[kind, seed][test] = truth[np.ix_(test, seen)].sum(1)
        eligible[kind, seed][test] = truth[np.ix_(test, core)].sum(1)
        labels = np.zeros_like(truth)
        labels[train] = y
        values = controls(
            labels, dist, (train, test, digest, support, core, seen), k, plan["geo_bandwidth_km"]
        )
        if not local:
            for repeat in [1] if kind == "wide" else [1, 2]:
                name = key + ("_equal" if repeat == 2 else "_once")
                require(name not in used, "Duplicate fit")
                used.add(name)
                steps += check_fit(ledger[name], plan, k, data, policy["fit"], repeat)
                values["supervised" if repeat == 1 else "supervised_matched"] = ranks[name]
        for arm, calls in values.items():
            check_ranking(calls, test, seen if arm.endswith("_seen") else core, k)
            predictions[arm, kind][seed].append((test, support, calls))
    if not local:
        require(
            used == set(ledger) == set(ranks.files)
            and len(used) == len(ranks.files) == 300
            and steps == 26000,
            "Incomplete GPU results",
        )
        info["verified_fits"] = len(used)
        info["presentations"] = sum(r["presentations"] for r in ledger.values())
        require(info["presentations"] == 500000, "Incorrect training budget")
    seeds = plan["base_seeds"]
    draws, scores, coverage = [], [], []
    series = defaultdict(list)
    for (arm, kind), batches in predictions.items():
        rows = []
        for seed in seeds:
            row, f1 = score_batch(truth, batches[seed])
            rows.append(row)
            draws.append({"arm": arm, "allocation": kind, "seed": seed, **row})
            series[arm, kind].append(f1)
        scores.append({"arm": arm, "allocation": kind, **rates(rows)})
    boot = PairedResampling(group, len(seeds), plan["bootstrap_draws"], plan["bootstrap_seed"])
    total = truth.sum(1)
    comparisons = []
    for metric, table in (("exposure", exposed), ("eligibility", eligible)):
        a, b = ([table[kind, s] for s in seeds] for kind in ("wide", "dense"))
        comparisons.append(contrast(boot, a, b, total, plan, metric + "_wide_minus_dense"))
        for kind, batch in (("wide", a), ("dense", b)):
            for seed, v in zip(seeds, batch, strict=True):
                coverage.append(
                    {
                        "metric": metric,
                        "allocation": kind,
                        "seed": seed,
                        "covered": int(v.sum()),
                        "total": int(total.sum()),
                        "rate": float(v.sum() / total.sum()),
                    }
                )

    def compare(a, b, label, primary=False):
        require(a in series and b in series, "Missing score series")
        comparisons.append(
            contrast(boot, series[a], series[b], np.ones(len(truth)), plan, label, primary)
        )

    for arm in LOCAL_ARMS:
        compare((arm, "wide"), (arm, "dense"), arm + "_wide_minus_dense")
    if not local:
        wide = ("supervised", "wide")
        dense = ("supervised", "dense")
        equal = ("supervised_matched", "dense")
        compare(wide, equal, "supervised_wide_minus_dense_matched", True)
        info["passes_target"] = comparisons[-1]["passes_target"]
        compare(wide, dense, "supervised_wide_minus_dense_natural")
        compare(equal, dense, "dense_matched_minus_dense_natural")
        for model in [wide, equal]:
            for base in ["distance", "frequency"]:
                compare(model, (base, model[1]), "supervised_minus_" + base + "_" + model[1])
    return info, {
        "design": design,
        "coverage": coverage,
        "draws": draws,
        "scores": scores,
        "comparisons": comparisons,
    }


def main(local, write):
    with ExitStack() as stack:
        info, tables = analyze(stack, local)
    prefix = "controls" if local else "field"
    outputs = {}
    for name, rows in tables.items():
        count = {"design": 200, "coverage": 80, "draws": 160, "scores": 8, "comparisons": 6}[name]
        require(
            len(rows)
            == count + (0 if local else {"draws": 60, "scores": 3, "comparisons": 7}.get(name, 0)),
            "Missing table rows",
        )
        if not local:
            control_rows = [r for r in rows if r.get("arm", "distance") in LOCAL_ARMS][:count]
            require(
                as_csv(control_rows) == (OUT / f"controls_{name}.csv").read_text(), "Control drift"
            )
        outputs[f"{prefix}_{name}.csv"] = as_csv(rows)
    info["tables"] = {
        name: hashlib.sha256(content.encode()).hexdigest() for name, content in outputs.items()
    }
    outputs[f"{prefix}_v1.json"] = json.dumps(info, indent=2, allow_nan=False) + "\n"
    for path, content in outputs.items():
        save(OUT / path, content, write)
    for row in tables["comparisons"]:
        print(row["contrast"], *(round(row[k], 6) for k in ("mean", "crossed_low", "crossed_high")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--controls-only", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    main(args.controls_only, args.write)
