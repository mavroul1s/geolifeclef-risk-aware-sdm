"""Replay all 2A draws with sets. Audit held-out eligibility gains and losses."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict

import numpy as np
from run_geolifeclef_sampling import (
    CONFIG,
    CONFIG_HASH,
    FIELD_PACKAGES,
    OUTPUT,
    PREV,
    as_csv,
    checked,
    field_package,
    file_digest,
    require,
)


def replay(pool, groups, seed, stream):
    """Traverse plots directly instead of calculating allocation quotas."""
    parts = defaultdict(list)
    for i in pool:
        parts[int(groups[i])].append(i)
    keys = sorted(parts)
    n = len(pool) // 2
    rng = np.random.default_rng(seed)
    odd = [g for g in keys if len(parts[g]) % 2]
    bonus = set(rng.permutation(odd)[: len(odd) // 2])
    for g in keys:
        rng.shuffle(parts[g])
    order = np.random.default_rng([seed, stream]).permutation(keys)
    spread = [
        parts[g][i]
        for i in range(max(map(len, parts.values())))
        for g in order
        if i < len(parts[g])
    ]
    dense = [i for g in order for i in parts[g]]
    stratified = [i for g in keys for i in parts[g][: len(parts[g]) // 2 + int(g in bonus)]]
    return {"spread": spread[:n], "concentrated": dense[:n], "stratified": stratified}


def vocabularies(plots, groups, rows):
    counts, ids = Counter(), defaultdict(set)
    for i in rows:
        counts.update(plots[i])
        for species in plots[i]:
            ids[species].add(groups[i])
    return set(counts), {s for s, n in counts.items() if n >= 3 and len(ids[s]) >= 2}


def validate(name, cfg, ref, path, design, expected):
    with np.load(path, allow_pickle=False) as ds:
        plots = [set(np.flatnonzero(row).tolist()) for row in ds["confirmed"]]
        groups, folds = ds["group"], ds["fold"]
    counts = Counter(s for row in plots for s in row)
    bands = {
        "all": set(counts),
        "one_or_two": {s for s, n in counts.items() if n < 3},
        "3_to_9": {s for s, n in counts.items() if 3 <= n <= 9},
        "ge10": {s for s, n in counts.items() if n >= 10},
    }
    denominator = {k: sum(counts[s] for s in b) for k, b in bands.items()}
    turns = {k: np.zeros((2, len(plots)), int) for k in bands}
    measurements = defaultdict(Counter)
    n_checks = 0
    for fold in range(cfg["folds"]):
        train, test = np.flatnonzero(folds != fold).tolist(), np.flatnonzero(folds == fold).tolist()
        k = ref["folds"][fold]["k"]
        for seed in cfg["base_seeds"]:
            selections = replay(train, groups, seed + fold, cfg["priority_stream"])
            if seed == cfg["base_seeds"][0]:
                selections["full"] = train
            vocab = {}
            for method, rows in selections.items():
                sid = "" if method == "full" else str(seed)
                saved = design[(name, str(fold), method, sid)]
                digest = hashlib.sha256(np.asarray(sorted(rows), dtype="<i8").tobytes()).hexdigest()
                require(digest == saved["selection_sha256"], "Selection replay failed")
                require(set(groups[rows]).isdisjoint(groups[test]), "Spatial overlap")
                require(
                    len(set(rows)) == (len(train) if method == "full" else len(train) // 2),
                    "Budget",
                )
                seen, core = vocabularies(plots, groups, rows)
                vocab[method] = seen
                assert_counts = {
                    "training_plots": len(rows),
                    "groups": len(set(groups[rows])),
                    "training_records": sum(len(plots[i]) for i in rows),
                    "seen_taxa": len(seen),
                    "core_taxa": len(core),
                    "k": k,
                    "test_plots": len(test),
                    "plots_shared_stratified": len(set(rows) & set(selections["stratified"])),
                    "groups_shared_stratified": len(
                        set(groups[rows]) & set(groups[selections["stratified"]])
                    ),
                }
                require(
                    all(int(saved[key]) == val for key, val in assert_counts.items()),
                    "Design mismatch",
                )
                n_checks += 1
                totals = measurements[name, method, sid]
                for i in test:
                    avail = plots[i] & seen
                    eligible = len(plots[i] & core)
                    for b, subset in bands.items():
                        totals["exposure_" + b] += len(avail & subset)
                    totals["core_all"] += eligible
                    totals["ceiling_seen"] += 2 * min(k, len(avail)) / (k + len(plots[i]))
                    totals["ceiling_core"] += 2 * min(k, eligible) / (k + len(plots[i]))
            for ix, (a, b) in enumerate([("spread", "stratified"), ("stratified", "spread")]):
                change = vocab[a] - vocab[b]
                for i in test:
                    affected = change & plots[i]
                    for band, subset in bands.items():
                        turns[band][ix, i] += len(affected & subset)
    for key, nums in measurements.items():
        bases = {"exposure_" + b: n for b, n in denominator.items()}
        bases.update(core_all=denominator["all"], ceiling_seen=len(plots), ceiling_core=len(plots))
        for metric, scale in bases.items():
            np.testing.assert_allclose(
                nums[metric] / scale, float(expected[key][metric]), rtol=0, atol=1e-12
            )

    rows = []
    for band, (gain, loss) in turns.items():
        n = len(cfg["base_seeds"])
        net = gain - loss
        totals = np.array([net[groups == g].sum() for g in np.unique(groups)])
        delta = (net.sum() / n) / denominator[band]
        replayed = np.mean(
            [
                float(expected[name, "spread", str(seed)]["exposure_" + band])
                - float(expected[name, "stratified", str(seed)]["exposure_" + band])
                for seed in cfg["base_seeds"]
            ]
        )
        np.testing.assert_allclose(delta, replayed, rtol=0, atol=1e-12)
        rows.append(
            {
                "cohort": name,
                "cohort_frequency": band,
                "records": denominator[band],
                "mean_newly_exposed": float(gain.sum() / n),
                "mean_no_longer_exposed": float(loss.sum() / n),
                "mean_net": float(net.sum() / n),
                "mean_exposure_delta": float(delta),
                "groups_net_positive": int((totals > 0).sum()),
                "groups_net_zero": int((totals == 0).sum()),
                "groups_net_negative": int((totals < 0).sum()),
                "plots_net_positive": int((net > 0).sum()),
                "plots_net_zero": int((net == 0).sum()),
                "plots_net_negative": int((net < 0).sum()),
            }
        )
    return rows, n_checks, len(measurements)


def csv_index(filename, keys):
    with (OUTPUT / filename).open() as stream:
        values = list(csv.DictReader(stream))
    data = {tuple(r[k] for k in keys): r for r in values}
    require(len(data) == len(values), "Duplicate rows")
    return data


def main(write=False):
    cfg = checked(CONFIG, CONFIG_HASH)
    ref = checked(PREV / "field_v1.json", cfg["reference_sha256"])
    receipt = json.loads((OUTPUT / "field_v1.json").read_text())
    require(receipt["config"] == cfg, "Changed settings")
    for filename, info in receipt["tables"].items():
        require(file_digest(OUTPUT / filename) == info["sha256"], "Changed result table")
    package = FIELD_PACKAGES["nmavros"]
    inputs, _, *_ = field_package(ref["config"], package=package)
    design = csv_index("design.csv", ["cohort", "fold", "policy", "base_seed"])
    expected = csv_index("by_seed.csv", ["cohort", "policy", "base_seed"])
    output, plans, runs = [], 0, 0
    for name in cfg["cohorts"]:
        path = package / f"{name}.npz"
        require(
            file_digest(path) == inputs["cohorts"][name]["array_sha256"], "Changed field arrays"
        )
        rows, n1, n2 = validate(name, cfg, ref["cohorts"][name], path, design, expected)
        output.extend(rows)
        plans += n1
        runs += n2
    require(plans == len(design) and runs == len(expected), "Incomplete audit")
    path = OUTPUT / "turnover.csv"
    if write and not path.exists():
        with path.open("x") as stream:
            stream.write(as_csv(output))
    require(path.read_text() == as_csv(output), "Changed turnover")
    print("Independently verified", plans, "fold selections and", runs, "pooled evaluations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    main(parser.parse_args().write)
