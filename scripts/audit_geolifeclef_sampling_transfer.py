"""Recount 2B directly from ranked labels and replay the primary group by draw intervals."""

import argparse
import csv
import json
from collections import defaultdict
from contextlib import ExitStack

import numpy as np
from build_geolifeclef_sampling_transfer import BASE, experiment, file_digest, require
from replay_geolifeclef_sampling_supervised import (
    FOLDER,
    load_design,
    read_split,
    training_contract,
)
from run_geolifeclef_sampling import as_csv
from validate_geolifeclef_sampling import replay
from validate_geolifeclef_sampling_transfer import RESULTS, learned_arms


def recount(truth, tests, ranks):
    """Count the sparse hits without reconstructing the main scorer's dense prediction matrix."""
    i = np.concatenate([np.repeat(t, r.shape[1]) for t, r in zip(tests, ranks, strict=True)])
    j = np.concatenate([r.ravel() for r in ranks]).astype(int)
    n, m = truth.shape
    require(np.array_equal(np.sort(np.concatenate(tests)), np.arange(n)), "Incorrect held plots")
    require(np.all((j >= 0) & (j < m)), "Out of range")
    require(len(np.unique(i * m + j)) == len(j), "Duplicate call")
    hits = truth[i, j]
    richness = truth.sum(1)
    freq = truth.sum(0)
    f1 = 2 * np.bincount(i[hits], minlength=n) / (richness + np.bincount(i, minlength=n))
    macro = 2 * np.bincount(j[hits], minlength=m) / (freq + np.bincount(j, minlength=m))
    out = {
        "sample_f1": float(f1.mean()),
        "macro_f1": float(macro.mean()),
        "species_hit": np.count_nonzero(macro),
        "slots": len(j),
        "hits": hits.sum(),
    }
    for band, mask in (
        ("one_or_two", freq <= 2),
        ("three_to_nine", (freq >= 3) & (freq <= 9)),
        ("at_least_ten", freq >= 10),
    ):
        out[band + "_hits"] = mask[j[hits]].sum()
        out[band + "_occurrences"] = freq[mask].sum()
        out[band + "_calls"] = mask[j].sum()
    return out, f1


def check_contrast(delta, groups, draws, seed):
    """Resample the same indices with group totals formed from a membership matrix."""
    labels = np.unique(groups)
    matrix = (groups[:, None] == labels[None, :]).astype(float)
    sizes = matrix.sum(0)
    n = len(labels)
    s = len(delta)
    group_total = matrix.T @ delta.T
    generator = np.random.default_rng(seed)
    group_w = generator.multinomial(n, [1 / n] * n, size=draws)
    seed_w = generator.multinomial(s, [1 / s] * s, size=draws)
    pooled = (group_w @ group_total) / (group_w @ sizes)[:, None]
    resampled = (pooled * seed_w).sum(1) / s
    lo, hi = np.quantile(resampled, [0.025, 0.975])
    contrib = group_total.mean(1)
    omitted = (contrib.sum() - contrib) / (len(groups) - sizes)
    return {
        "mean": float(delta.mean()),
        "crossed_low": float(lo),
        "crossed_high": float(hi),
        "groups_improved": int((contrib > 1e-14).sum()),
        "groups_worse": int((contrib < -1e-14).sum()),
        "positive": int((delta.mean(1) > 1e-14).sum()),
    }, {
        "equal_group_mean": float((contrib / sizes).mean()),
        "omit_one_test_group_min": float(omitted.min()),
        "omit_one_test_group_max": float(omitted.max()),
        "omissions_below_zero": int((omitted < 0).sum()),
    }


def check_numbers(expected, row):
    for key, value in expected.items():
        np.testing.assert_allclose(value, float(row[key]), rtol=0, atol=1e-12, err_msg=key)


def rows(table, receipt):
    path = RESULTS / f"field_{table}.csv"
    require(file_digest(path) == receipt["tables"][path.name], "Changed published table")
    with path.open() as stream:
        return list(csv.DictReader(stream))


def compare_replays(name, y, splits, ranks, frozen, plan, fit, contract, comparison):
    """Use all frozen draws and the first five complete supervised CPU draws in both cohorts."""
    result = defaultdict(lambda: defaultdict(int))
    by_draw = defaultdict(list)
    frozen_arms = [m + "_frozen" for m in plan["encoders"]]
    for key, k, data in splits:
        local = {arm: frozen[key + "_" + arm] for arm in frozen_arms}
        if int(key.split("_")[2]) in plan["base_seeds"][:5]:
            path = FOLDER / f"{key}.npz"
            subset, _ = read_split(path, contract, key, k, data, fit, plan["optimizer_seed"])
            local.update(subset)
        held = data[1]
        denom = y[held].sum(1) + k
        for arm, a in local.items():
            b = ranks[key + "_" + arm]
            require(a.shape == b.shape == (len(held), k), "Mismatched hardware check")
            r = result[arm]
            r["matrices"] += 1
            r["lists"] += len(held)
            r["ordered_changed"] += int((a != b).any(1).sum())
            r["sets_changed"] += int((np.sort(a) != np.sort(b)).any(1).sum())
            change = y[held[:, None], a].sum(1) - y[held[:, None], b].sum(1)
            r["cpu_minus_gpu"] += float(np.sum(2 * change / denom))
            if arm == plan["primary"]:
                _, _, seed, policy = key.split("_")
                for device, calls in (("cpu", a), ("t4", b)):
                    by_draw[int(seed), device, policy].extend(
                        2 * y[held[:, None], calls].sum(1) / denom
                    )
    for seed in plan["base_seeds"][:5]:
        for device in ("cpu", "t4"):
            record = {"cohort": name, "draw_seed": seed, "device": device}
            for policy in plan["policies"]:
                values = by_draw[seed, device, policy]
                require(len(values) == len(y), "Incomplete supervised draw")
                record[policy] = float(np.mean(values))
            record["difference"] = record["spread"] - record["stratified"]
            comparison.append(record)
    for arm, r in result.items():
        expected = 200 if arm in frozen_arms else 50
        require(r["matrices"] == expected, f"Incomplete replay in {name}")
        r["cpu_minus_gpu"] /= r["lists"]
    return result


def audit(stack, cpu):
    plan, _, _ = experiment()
    cohorts, fit = load_design(plan)
    receipt = json.loads((RESULTS / "field_v1.json").read_text())
    path = BASE / "field_kaggle_output/sampling_transfer_ranks.npz"
    digest = file_digest(path)
    require(digest == receipt["remote"]["files_sha256"][path.name], "Rank digest mismatch")
    ranks = stack.enter_context(np.load(path, allow_pickle=False))
    arms = learned_arms(plan)
    draws = {
        (r["cohort"], r["arm"], r["policy"], int(r["seed"])): r
        for r in rows("draws", receipt)
        if r["arm"] in arms
    }
    primary = {r["cohort"]: r for r in rows("comparisons", receipt) if r["primary"] == "True"}
    out = {
        "rank_sha256": digest,
        "draws_checked": len(draws),
        "repetitions": plan["bootstrap_draws"],
        "sensitivity_without_refit": {},
    }
    contract = training_contract(plan)
    if cpu:
        path = BASE / "frozen_cpu.npz"
        ref = json.loads((RESULTS / "frozen_cpu_v1.json").read_text())
        require(file_digest(path) == ref["cpu_rank_sha256"], "Changed CPU replay")
        frozen = stack.enter_context(np.load(path, allow_pickle=False))
        out["cpu_replay"] = {"frozen_draws": 20, "complete_supervised_draws": 5}
    comparison = []
    for name, (_, y, folds, groups, splits) in cohorts.items():
        rare = y.sum(0) <= 2
        tests = [np.flatnonzero(folds == f) for f in range(5)]
        scores = defaultdict(list)
        for seed in plan["base_seeds"]:
            for policy in plan["policies"]:
                keys = [f"{name}_{f}_{seed}_{policy}" for f in range(5)]
                counts = []
                for f in range(5):
                    train = replay(
                        np.flatnonzero(folds != f).tolist(),
                        groups,
                        seed + f,
                        plan["priority_stream"],
                    )[policy]
                    counts.append(y[train].sum(0))
                few = [(c > 0) & (c <= 2) for c in counts]
                few_n = sum(y[t][:, m].sum() for t, m in zip(tests, few, strict=True))
                exposed = sum(
                    y[t][:, rare & (c > 0)].sum() for t, c in zip(tests, counts, strict=True)
                )
                for arm in arms:
                    pred = [ranks[key + "_" + arm] for key in keys]
                    summary, f1 = recount(y, tests, pred)
                    summary["one_or_two_available"] = exposed
                    summary["training_one_or_two_occurrences"] = few_n
                    summary["training_one_or_two_hits"] = sum(
                        (m[r] & y[t[:, None], r]).sum()
                        for t, m, r in zip(tests, few, pred, strict=True)
                    )
                    check_numbers(summary, draws.pop((name, arm, policy, seed)))
                    if arm == plan["primary"]:
                        scores[policy].append(f1)
        diff = np.subtract(scores["spread"], scores["stratified"])
        check, sensitivity = check_contrast(
            diff, groups, plan["bootstrap_draws"], plan["bootstrap_seeds"][name]
        )
        check_numbers(check, primary[name])
        out["sensitivity_without_refit"][name] = sensitivity
        if cpu:
            out["cpu_replay"][name] = compare_replays(
                name, y, splits, ranks, frozen, plan, fit, contract, comparison
            )
    require(not draws and out["draws_checked"] == 560, "Incomplete audit")
    return out, comparison


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu", action="store_true", help="Include the private CPU comparison")
    p.add_argument("--write", action="store_true", help="Create the aggregate audit with --cpu")
    args = p.parse_args()
    if args.write and not args.cpu:
        p.error("--write requires --cpu")
    with ExitStack() as stack:
        result, paired = audit(stack, args.cpu)
    if args.cpu:
        table = RESULTS / "field_cpu_check.csv"
        if args.write and not table.exists():
            with table.open("x") as stream:
                stream.write(as_csv(paired))
        require(as_csv(paired) == table.read_text(), "Changed CPU comparisons")
    dest = RESULTS / "field_audit_v1.json"
    if args.write and not dest.exists():
        with dest.open("x") as stream:
            stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if dest.exists():
        saved = json.loads(dest.read_text())
        if not args.cpu:
            saved.pop("cpu_replay")
        require(result == saved, "Unexpected replay result")
    print(json.dumps(result, indent=2))
