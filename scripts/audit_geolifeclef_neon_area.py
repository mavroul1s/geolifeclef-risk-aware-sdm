"""Audit 3 from individual parent sets, independently reproduced draws and sparse scores."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from contextlib import ExitStack

import numpy as np
from audit_geolifeclef_sampling_controls import geographic_kernel
from audit_geolifeclef_sampling_transfer import check_numbers, recount
from build_geolifeclef_neon_area import prepare
from prepare_geolifeclef_neon_area import BASE, OUT, ROOT, save
from run_geolifeclef_sampling import file_digest, require
from scipy.sparse import csr_matrix
from score_geolifeclef_sampling_transfer import distances


def cutoff_gaps(a, b, scores, alternate):
    """Measure gaps in each calculation at any discordant list boundary."""
    for i in np.flatnonzero((np.sort(a) != np.sort(b)).any(1)):
        changed = list(set(a[i]) ^ set(b[i]))
        relative = max(
            float(np.ptp(s[i, changed]) / s[i, changed].max()) for s in (scores, alternate)
        )
        require(relative <= 4 * np.finfo(float).eps, "Distance discrepancy exceeds rounding")
        yield relative


def replay(groups, folds, f, seed, stream):
    """Traverse each group's own stack in cyclic order up to the 50th pair."""
    rng = np.random.default_rng([stream, seed, f])
    groups_to_rows = defaultdict(list)
    for i, (g, fold) in enumerate(zip(groups, folds, strict=True)):
        if fold != f:
            groups_to_rows[int(g)].append(i)
    order = rng.permutation(sorted(groups_to_rows))
    stacks = [list(reversed(rng.permutation(groups_to_rows[g]))) for g in order]
    locations = []
    while len(locations) < 100:
        require(any(len(stack) >= 2 for stack in stacks), "Not enough locations")
        for stack in stacks:
            if len(stack) >= 2:
                locations.extend([stack.pop(), stack.pop()])
                if len(locations) == 100:
                    break
    single = rng.integers(2, size=100)
    double = rng.integers(2, size=100)
    wide = {i: ((0, 3)[a], (1, 2)[b]) for i, a, b in zip(locations, single, double, strict=True)}
    dense = {locations[2 * j + b]: (0, 1, 2, 3) for j, b in enumerate(rng.integers(2, size=50))}
    for scale in ((1, 1, 1, 1), (1, 2, 2, 1)):
        budgets = []
        for arm in [wide, dense]:
            effort = Counter()
            for i, parents in arm.items():
                effort[groups[i]] += sum(scale[j] for j in parents)
            budgets.append(effort)
        require(
            budgets[0] == budgets[1] and sum(budgets[0].values()) == 50 * sum(scale),
            "Unbalanced group effort",
        )
    return {"wide": wide, "dense": dense}


def contrast_check(diff, weights, group, plan, reference):
    labels = np.unique(group)
    membership = (group[None, :] == labels[:, None]).astype(float)
    g, s = len(labels), len(diff)
    by_group = membership @ diff.T
    gen = np.random.default_rng(plan["bootstrap_seed"])
    wg = gen.multinomial(g, [1 / g] * g, size=50000)
    ws = gen.multinomial(s, [1 / s] * s, size=50000)
    denominator = wg @ (membership @ weights)
    replicates = ((wg @ by_group) * ws).sum(1) / s / denominator
    lo, hi = np.quantile(replicates, [0.025, 0.975])
    check_numbers(
        {
            "mean": diff.sum(1).mean() / weights.sum(),
            "crossed_low": lo,
            "crossed_high": hi,
            "groups_improved": int((by_group.mean(1) > 1e-14).sum()),
            "groups_worse": int((by_group.mean(1) < -1e-14).sum()),
        },
        reference,
    )


def verify(stack, local):
    plan, _, _, raw, y, folds, group, bits, _ = prepare()
    prefix = "controls" if local else "field"
    receipt = json.loads((OUT / f"{prefix}_v1.json").read_text())

    def table(name, keys):
        path = OUT / f"{prefix}_{name}.csv"
        require(file_digest(path) == receipt["tables"][path.name], "Unexpected table digest")
        with path.open() as stream:
            return {tuple(r[k] for k in keys): r for r in csv.DictReader(stream)}

    design = table("design", ("fold", "seed", "allocation"))
    scores = table("draws", ("seed", "allocation", "arm"))
    coverage = table("coverage", ("metric", "allocation", "seed"))
    contrasts = table("comparisons", ("contrast",))
    if not local:
        path = BASE / "field_kaggle_output/neon_area_ranks.npz"
        require(
            file_digest(path) == receipt["remote"]["files_sha256"][path.name],
            "Ranking digest mismatch",
        )
        ranks = stack.enter_context(np.load(path, allow_pickle=False))
    parents = [[set(np.flatnonzero(row & (1 << p))) for p in range(4)] for row in bits]
    require(
        all(
            set.union(*pieces) == set(np.flatnonzero(truth))
            for pieces, truth in zip(parents, y, strict=True)
        ),
        "Reconstructed truth changed",
    )
    kernel = geographic_kernel("neon", raw, 100)
    config = json.loads((ROOT / "configs/geolifeclef_sampling_transfer_v1.json").read_text())
    d, _ = distances("neon", raw, folds, group, config)
    original = np.exp(-d / 100)
    np.testing.assert_allclose(original, kernel, rtol=1e-12, atol=0)
    gaps, macro_changes = [], []
    tests = [np.flatnonzero(folds == f) for f in range(5)]
    values = defaultdict(list)
    changes = defaultdict(list)
    for seed in plan["base_seeds"]:
        preds = defaultdict(list)
        alternate = defaultdict(list)
        counts = defaultdict(lambda: np.zeros(len(y), int))
        for f, test in enumerate(tests):
            choices = replay(group, folds, f, seed, plan["allocation_stream"])
            wide_sets = {}
            for kind in ("wide", "dense"):
                selection = choices[kind]
                rows = sorted(selection)
                selected = [set.union(*(parents[i][p] for p in selection[i])) for i in rows]
                occ = Counter(t for plants in selected for t in plants)
                groups = defaultdict(set)
                rr, cc = [], []
                for j, plants in enumerate(selected):
                    for t in plants:
                        groups[t].add(group[rows[j]])
                        rr.append(j)
                        cc.append(t)
                seen = sorted(occ)
                core = [t for t in seen if occ[t] >= 3 and len(groups[t]) >= 2]
                saved = design.pop((str(f), str(seed), kind))
                mask = bytes(sum(1 << p for p in selection[i]) for i in rows)
                require(
                    hashlib.sha256(np.array(rows, dtype="<i8").tobytes() + mask).hexdigest()
                    == saved["subset_sha256"],
                    "Different randomization",
                )
                check_numbers(
                    {
                        "k": plan["k"][f],
                        "training_taxa": len(seen),
                        "eligible_taxa": len(core),
                        "parent_occurrences_per_ha": sum(
                            len(parents[i][p]) for i in rows for p in selection[i]
                        )
                        / 2,
                        "location_occurrences_per_ha": len(cc) / 2,
                    },
                    saved,
                )
                for metric, vocab in [("exposure", seen), ("eligibility", core)]:
                    counts[metric, kind][test] = y[np.ix_(test, vocab)].sum(1)
                    if kind == "wide":
                        wide_sets[metric] = set(vocab)
                    else:
                        common = set(vocab) & wide_sets[metric]
                        ncommon = y[np.ix_(test, sorted(common))].sum(1)
                        for arm in ("wide", "dense"):
                            counts[metric, arm + "_only"][test] = (
                                counts[metric, arm][test] - ncommon
                            )
                matrix = csr_matrix((np.ones(len(cc)), (rr, cc)), shape=(len(rows), y.shape[1]))
                local_scores = (matrix.T @ kernel[np.ix_(rows, test)]).T
                original_scores = np.zeros_like(local_scores)
                original_scores[:, seen] = original[np.ix_(test, rows)] @ matrix[:, seen].toarray()
                frequency = np.broadcast_to(
                    np.array(matrix.sum(axis=0)).ravel(), local_scores.shape
                )
                for suffix, vocab in [("", core), ("_seen", seen)]:
                    for arm, score in (("frequency", frequency), ("distance", original_scores)):
                        order = np.argsort(-score[:, vocab], kind="stable")[:, : plan["k"][f]]
                        preds[kind, arm + suffix].append(np.array(vocab)[order])
                    alt_order = np.argsort(-local_scores[:, vocab], kind="stable")[
                        :, : plan["k"][f]
                    ]
                    other = np.array(vocab)[alt_order]
                    alternate[kind, "distance" + suffix].append(other)
                    gaps.extend(
                        cutoff_gaps(
                            preds[kind, "distance" + suffix][-1],
                            other,
                            original_scores,
                            local_scores,
                        )
                    )
                if not local:
                    key = f"{f}_{seed}_{kind}"
                    preds[kind, "supervised"].append(ranks[key + "_once"])
                    if kind == "dense":
                        preds[kind, "supervised_matched"].append(ranks[key + "_equal"])
        for metric in ("exposure", "eligibility"):
            for arm in ("wide", "dense"):
                v = counts[metric, arm]
                check_numbers(
                    {"covered": int(v.sum()), "total": int(y.sum())},
                    coverage.pop((metric, arm, str(seed))),
                )
                values[metric, arm].append(v)
                changes[metric + "_" + arm + "_only"].append(
                    int(counts[metric, arm + "_only"].sum())
                )
        for (arm, model), pred in preds.items():
            summary, f1 = recount(y, tests, pred)
            check_numbers(summary, scores.pop((str(seed), arm, model)))
            if (arm, model) in alternate:
                alternative, f1_check = recount(y, tests, alternate[arm, model])
                np.testing.assert_array_equal(f1_check, f1)
                macro_changes.append(abs(alternative["macro_f1"] - summary["macro_f1"]))
            values[model, arm].append(f1)
    require(not design and not scores and not coverage, "Incomplete independent replay")
    for metric in (
        "exposure",
        "eligibility",
        "frequency",
        "distance",
        "frequency_seen",
        "distance_seen",
    ):
        weights = y.sum(1) if metric in ("exposure", "eligibility") else np.ones(len(y))
        delta = np.subtract(values[metric, "wide"], values[metric, "dense"])
        contrast_check(delta, weights, group, plan, contrasts.pop((metric + "_wide_minus_dense",)))
    if not local:
        wide = ("supervised", "wide")
        dense = ("supervised", "dense")
        equal = ("supervised_matched", "dense")
        checks = {
            "supervised_wide_minus_dense_matched": (wide, equal),
            "supervised_wide_minus_dense_natural": (wide, dense),
            "dense_matched_minus_dense_natural": (equal, dense),
        }
        for a in [wide, equal]:
            for base in ["distance", "frequency"]:
                checks["supervised_minus_" + base + "_" + a[1]] = (a, (base, a[1]))
        for label, (a, b) in checks.items():
            contrast_check(
                np.subtract(values[a], values[b]),
                np.ones(len(y)),
                group,
                plan,
                contrasts.pop((label,)),
            )
    require(not contrasts, "Unverified comparison")
    return {
        "study": plan["study"],
        "receipt_sha256": file_digest(OUT / f"{prefix}_v1.json"),
        "checked_allocations": 200,
        "checked_scores": 160 if local else 220,
        "checked_intervals": 6 if local else 13,
        "distance_sensitivity": {
            "lists_compared": 4 * len(y) * len(plan["base_seeds"]),
            "sets_changed": len(gaps),
            "maximum_relative_cutoff_gap": max(gaps, default=0),
            "plots_with_changed_f1": 0,
            "max_draw_macro_f1_change": max(macro_changes),
        },
        "bootstrap_draws": 50000,
        "mean_records_exclusive_to_one_arm": {k: float(np.mean(v)) for k, v in changes.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--controls-only", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    with ExitStack() as stack:
        result = verify(stack, args.controls_only)
    prefix = "controls" if args.controls_only else "field"
    save(OUT / f"{prefix}_audit_v1.json", json.dumps(result, indent=2) + "\n", args.write)
    print(result)
