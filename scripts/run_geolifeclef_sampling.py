"""Experiment 2A. Compare geographic sampling policies locally without fitting models."""

import argparse
import csv
import hashlib
import io
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np
from build_geolifeclef_fewshot import FIELD_PACKAGES, field_package
from geolifeclef_target_diagnostics import stratified_half
from run_geolifeclef_distillation_field import field_plans
from run_geolifeclef_target_transfer import arrays, file_digest, supported_classes

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/geolifeclef_sampling_v1.json"
PROTOCOL = ROOT / "docs/geolifeclef_sampling_v1.md"
PREV = ROOT / "results/geolifeclef_fewshot"
OUTPUT = ROOT / "results/geolifeclef_sampling"
CONFIG_HASH = "58d4d6818f0d8a92f44c557ed4095bdc64435328e44fdbfa40a229236e781963"
PROTOCOL_HASH = "88c8c4153b59069467d921a41c1269ed21038d3df8c64d56e4c072ce83ecaecf"
PAIRS = (("spread", "concentrated"), ("spread", "stratified"), ("concentrated", "stratified"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked(path, expected):
    require(file_digest(path) == expected, f"Changed input {path.name}")
    return json.loads(path.read_text())


def rounds(sizes, budget):
    """Integer complete rounds and number left for a uniform partial round."""
    low, high = 0, int(sizes.max()) + 1
    while low + 1 < high:
        mid = (low + high) // 2
        if np.minimum(sizes, mid).sum() <= budget:
            low = mid
        else:
            high = mid
    return low, int(budget - np.minimum(sizes, low).sum())


def layouts(pool, groups, seed, stream):
    """Use only the training pool and its groups, sharing within-group plot order."""
    require(len(pool) >= 2 and len(np.unique(pool)) == len(pool), "Invalid training pool")
    keys, sizes = np.unique(groups[pool], return_counts=True)
    budget = len(pool) // 2
    rng = np.random.default_rng(seed)
    quotas = sizes // 2
    odd = rng.permutation(np.flatnonzero(sizes % 2))
    quotas[odd[: budget - quotas.sum()]] += 1
    ordered = [rng.permutation(pool[groups[pool] == key]) for key in keys]
    order = np.random.default_rng([seed, stream]).permutation(len(keys))
    complete, remainder = rounds(sizes, budget)
    balanced = np.minimum(sizes, complete)
    balanced[order[sizes[order] > complete][:remainder]] += 1
    left = budget - np.cumsum(sizes[order]) + sizes[order]
    dense = np.zeros_like(quotas)
    dense[order] = np.clip(left, 0, sizes[order])
    result = {}
    for method, counts in (("stratified", quotas), ("spread", balanced), ("concentrated", dense)):
        rows = np.sort(np.concatenate([g[:k] for g, k in zip(ordered, counts, strict=True)]))
        require(len(np.unique(rows)) == budget and np.isin(rows, pool).all(), "Budget mismatch")
        result[method] = rows
    np.testing.assert_array_equal(result["stratified"], stratified_half(pool, groups, seed))
    require(
        len(np.unique(groups[result["spread"]])) == min(budget, len(keys)), "Spread missed a group"
    )
    require(np.sum((dense > 0) & (dense < sizes)) <= 1, "Multiple partial concentrated groups")
    return result


def selection_probabilities(sizes):
    """Marginal inclusion of one plot in each group, independent of plant labels."""
    sizes = np.asarray(sizes, dtype=int)
    require(sizes.ndim == 1 and len(sizes) > 0 and np.all(sizes > 0), "Invalid group sizes")
    g = len(sizes)
    budget = int(sizes.sum() // 2)
    require(budget > 0, "Empty half")
    half = sizes // 2
    extra = (budget - half.sum()) / max(1, (sizes % 2).sum())
    level, left = rounds(sizes, budget)
    balanced = np.minimum(sizes, level) + (sizes > level) * left / max(1, (sizes > level).sum())
    # In a random group order there are k predecessors with probability 1/G.
    # Conditional on k their set is uniform. Count subsets by size and total
    # plot capacity below the budget. Larger sums leave no room for this group.
    dense = np.empty(g)
    weights = np.array([1 / (g * math.comb(g - 1, k)) for k in range(g)])
    for size in np.unique(sizes):
        ways = np.zeros((g, budget))
        ways[0, 0] = 1
        for n in np.delete(sizes, np.flatnonzero(sizes == size)[0]):
            if n < budget:
                ways[1:, n:] += ways[:-1, :-n].copy()
        room = np.minimum(size, budget - np.arange(budget))
        dense[sizes == size] = weights @ ways @ room
    prob = {
        "stratified": (half + (sizes % 2) * extra) / sizes,
        "spread": balanced / sizes,
        "concentrated": dense / sizes,
    }
    for p in prob.values():
        np.testing.assert_allclose(sizes @ p, budget, atol=1e-10, rtol=0)
        require(np.all((p >= -1e-12) & (p <= 1 + 1e-12)), "Invalid probability")
    return prob


def rare_expectation(y, groups, pool, test, rare):
    """A positive with <=2 cohort records has at most one possible training example."""
    _, inverse, sizes = np.unique(groups[pool], return_inverse=True, return_counts=True)
    weights = selection_probabilities(sizes)
    train = y[np.ix_(pool, rare)]
    held = y[np.ix_(test, rare)].sum(0)
    require(np.all(train.sum(0) + held <= 2), "Frequency cutoff violated")
    partners = train @ held
    return {key: float(p[inverse] @ partners) for key, p in weights.items()}


def bands(y):
    f = y.sum(0)
    return {
        "all": f > 0,
        "one_or_two": (f > 0) & (f <= 2),
        "3_to_9": (f >= 3) & (f <= 9),
        "ge10": f >= 10,
    }


def score_subset(train, train_groups, test, k, strata, inventory):
    """All scores are availability diagnostics. Test inventories never enter selection."""
    freq = train.sum(0)
    seen = freq > 0
    core = np.zeros_like(seen)
    core[supported_classes(train, train_groups, inventory)] = True
    require(k > 0 and core.sum() >= k, "A supported prediction list is infeasible")
    hits = {f"exposure_{name}": test[:, mask & seen].sum(1) for name, mask in strata.items()}
    eligible = test[:, core].sum(1)
    weights = 2.0 / (test.sum(1) + k)
    hits["core_all"] = eligible
    hits["ceiling_seen"] = weights * np.minimum(k, hits["exposure_all"])
    hits["ceiling_core"] = weights * np.minimum(k, eligible)
    np.testing.assert_array_equal(
        hits["exposure_all"], sum(hits[f"exposure_{b}"] for b in strata if b != "all")
    )
    require(np.all(eligible <= hits["exposure_all"]), "Inconsistent eligibility")
    return hits, int(seen.sum()), int(core.sum())


def describe(rows, group, ref):
    ids, counts = np.unique(group[rows], return_counts=True)
    return {
        "training_plots": len(rows),
        "groups": len(ids),
        "effective_groups": float(len(rows) ** 2 / (counts @ counts)),
        "plots_shared_stratified": len(np.intersect1d(rows, ref)),
        "groups_shared_stratified": len(np.intersect1d(ids, group[ref])),
        "selection_sha256": hashlib.sha256(np.asarray(rows, dtype="<i8").tobytes()).hexdigest(),
    }


def denominators(y, strata):
    denom = {f"exposure_{b}": y[:, mask].sum(1) for b, mask in strata.items()}
    denom["core_all"] = denom["exposure_all"]
    denom["ceiling_seen"] = denom["ceiling_core"] = np.ones(len(y))
    return denom


def interval(z, tail=0.025):
    return [float(x) for x in np.quantile(z, [tail, 1 - tail])]


class PairedResampling:
    """Resample evaluation groups and the shared subset realizations as crossed factors."""

    def __init__(self, groups, n_seeds, draws, seed):
        keys, self.g = np.unique(groups, return_inverse=True)
        self.G = len(keys)
        require(self.G > 1 and n_seeds > 1, "Too few groups or seeds")
        rng = np.random.default_rng(seed)
        self.wg = rng.multinomial(self.G, np.full(self.G, 1 / self.G), size=draws).astype(float)
        self.ws = rng.multinomial(n_seeds, np.full(n_seeds, 1 / n_seeds), size=draws) / n_seeds

    def pool(self, row):
        return np.bincount(self.g, weights=row, minlength=self.G)

    def contrast(self, differences, denom, primary=False):
        totals = np.stack([self.pool(row) for row in differences])
        z = self.wg @ self.pool(denom)
        require(np.all(z > 0), "Empty denominator in a bootstrap draw")
        by_seed = totals.sum(1) / denom.sum()
        conditional = (self.wg @ totals.mean(0)) / z
        crossed = np.einsum("ij,ij->i", self.ws @ totals, self.wg) / z
        lo, hi = interval(crossed)
        gl, gh = interval(conditional)
        fl, fh = interval(crossed, 0.0125) if primary else (None, None)
        return {
            "mean": float(by_seed.mean()),
            "group_low": gl,
            "group_high": gh,
            "crossed_low": lo,
            "crossed_high": hi,
            "family_low": fl,
            "family_high": fh,
            "mc_se": float(by_seed.std(ddof=1) / np.sqrt(len(by_seed))),
            "seed_min": float(by_seed.min()),
            "seed_max": float(by_seed.max()),
            "positive": int((by_seed > 1e-14).sum()),
            "ties": int((np.abs(by_seed) <= 1e-14).sum()),
            "negative": int((by_seed < -1e-14).sum()),
        }


def collect_cohort(name, y, fold, groups, cfg, old, anchor, policy, expected, diagnostics):
    seeds, methods = cfg["base_seeds"], cfg["policies"]
    strata = bands(y)
    require(list(strata) == cfg["frequency_bands"], "Different strata")
    denom = denominators(y, strata)
    samples = [(m, i) for i in range(len(seeds)) for m in methods] + [("full", 0)]
    metrics = {
        m: {k: np.full((1 if m == "full" else len(seeds), len(y)), np.nan) for k in denom}
        for m in [*methods, "full"]
    }
    exact = dict.fromkeys(methods, 0.0)
    design = []
    overlap = {f"{a}_vs_{b}": [] for a, b in combinations(methods, 2)}
    plans = field_plans(y, fold, groups, old, policy)
    for f, (test, choices) in enumerate(plans):
        pool = np.flatnonzero(fold != f)
        original, original_vocab, k = choices["half"]
        previous = anchor["folds"][f]
        np.testing.assert_array_equal(test, np.flatnonzero(fold == f))
        np.testing.assert_array_equal(choices["full"][0], pool)
        require(not np.intersect1d(groups[pool], groups[test]).size, "A geographic group leaked")
        require(
            (k, len(original), len(test))
            == (previous["k"], previous["training"], previous["evaluation"]),
            "Historical K or fold mismatch",
        )
        selections = [layouts(pool, groups, seed + f, cfg["priority_stream"]) for seed in seeds]
        np.testing.assert_array_equal(selections[0]["stratified"], original)
        for key, val in rare_expectation(y, groups, pool, test, strata["one_or_two"]).items():
            exact[key] += val
        for s in selections:
            for a, b in combinations(methods, 2):
                common = len(np.intersect1d(s[a], s[b]))
                shared = len(np.intersect1d(groups[s[a]], groups[s[b]]))
                overlap[f"{a}_vs_{b}"].append((common / len(original), shared))
        for method, i in samples:
            rows = pool if method == "full" else selections[i][method]
            outcome, seen, core = score_subset(
                y[rows], groups[rows], y[test], k, strata, policy["inventory"]
            )
            if (method, i) == ("stratified", 0):
                require(
                    core == len(original_vocab) == previous["vocabularies"]["baseline"]
                    and seen == previous["vocabularies"]["expanded"],
                    "Changed historical vocabularies",
                )
            for key, vals in outcome.items():
                metrics[method][key][i, test] = vals
            design.append(
                {
                    "cohort": name,
                    "fold": f,
                    "policy": method,
                    "base_seed": seeds[i] if method != "full" else None,
                    "available_groups": len(np.unique(groups[pool])),
                    "test_plots": len(test),
                    "k": k,
                    **describe(rows, groups, selections[i]["stratified"]),
                    "training_records": int(y[rows].sum()),
                    "seen_taxa": seen,
                    "core_taxa": core,
                }
            )

    for band, row in expected.items():
        key = "exposure_" + band
        require(int(denom[key].sum()) == row["occurrences"], "Inventory records changed")
        for method, kind in [("stratified", "half"), ("full", "full")]:
            require(int(metrics[method][key][0].sum()) == row["exposed_" + kind], "Exposure drift")
    for key, arm in [("core", "baseline"), ("seen", "expanded")]:
        prior = diagnostics["coverage"][arm]
        np.testing.assert_allclose(
            metrics["stratified"]["ceiling_" + key][0].mean(),
            prior["oracle_sample_f1"],
            atol=1e-12,
            rtol=0,
        )
        if key == "core":
            require(
                metrics["stratified"]["core_all"][0].sum() == prior["confirmed_in_vocabulary"],
                "Changed original eligibility",
            )
    runs, summary, contrasts = [], [], []
    for method, arms in metrics.items():
        for key, data in arms.items():
            require(
                np.isfinite(data).all()
                and (data >= 0).all()
                and (data <= metrics["full"][key] + 1e-12).all(),
                "Non-nested eligible sets or missing fold",
            )
        for i in range(len(arms["exposure_all"])):
            seed = seeds[i] if method != "full" else None
            runs.append(
                {
                    "cohort": name,
                    "policy": method,
                    "base_seed": seed,
                    **{key: float(v[i].sum() / denom[key].sum()) for key, v in arms.items()},
                }
            )
        records = [r for r in design if r["policy"] == method]
        rates = {k: float(v.mean(0).sum() / denom[k].sum()) for k, v in arms.items()}
        full = metrics["full"]
        summary.append(
            {
                "cohort": name,
                "policy": method,
                "repeats": len(arms["exposure_all"]),
                **{
                    f"mean_{key}": float(np.mean([r[key] for r in records]))
                    for key in [
                        "training_plots",
                        "groups",
                        "effective_groups",
                        "training_records",
                        "seen_taxa",
                        "core_taxa",
                    ]
                },
                **rates,
                "unseen_all": 1 - rates["exposure_all"],
                "outside_core_all": 1 - rates["core_all"],
                "retained_full_all": float(
                    arms["exposure_all"].mean(0).sum() / full["exposure_all"].sum()
                ),
                "retained_full_one_or_two": float(
                    arms["exposure_one_or_two"].mean(0).sum() / full["exposure_one_or_two"].sum()
                ),
                "expected_one_or_two": float(
                    exact.get(method, full["exposure_one_or_two"].sum())
                    / denom["exposure_one_or_two"].sum()
                ),
            }
        )
    boot = PairedResampling(groups, len(seeds), cfg["draws"], cfg["bootstrap_seeds"][name])
    for a, b in PAIRS:
        contrast = f"{a}_minus_{b}"
        for key, bottom in denom.items():
            diff = metrics[a][key] - metrics[b][key]
            primary = contrast == cfg["primary"] and key == cfg["primary_metric"]
            contrasts.append(
                {
                    "cohort": name,
                    "comparison": contrast,
                    "metric": key,
                    "primary": primary,
                    **boot.contrast(diff, bottom, primary),
                }
            )
    details = {
        "plots": len(y),
        "groups": len(np.unique(groups)),
        "records": int(y.sum()),
        "records_by_band": {k: int(y[:, v].sum()) for k, v in strata.items()},
        "k_by_fold": [v["k"] for v in anchor["folds"]],
        "half_budget_by_fold": [v["training"] for v in anchor["folds"]],
        "experiment_1_observed_baseline_sample_f1": anchor["metrics"]["baseline"]["sample_f1"],
        "overlap_mean_per_fold_seed": {
            k: {
                "fraction_shared_plots": float(np.mean(v, axis=0)[0]),
                "number_shared_groups": float(np.mean(v, axis=0)[1]),
            }
            for k, v in overlap.items()
        },
        "all_reference_checks_passed": True,
    }
    return details, design, runs, summary, contrasts


def as_csv(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def analyze():
    cfg = checked(CONFIG, CONFIG_HASH)
    require(file_digest(PROTOCOL) == PROTOCOL_HASH, "Changed protocol")
    ref = checked(PREV / "field_v1.json", cfg["reference_sha256"])
    opportunity = checked(PREV / "field_v1_opportunities.json", cfg["opportunities_sha256"])
    checks = checked(PREV / "field_v1_diagnostics.json", cfg["diagnostics_sha256"])
    require(
        ref["config"]["subset_seed"] == cfg["base_seeds"][0]
        and ref["config"]["folds"] == cfg["folds"],
        "Inconsistent historical split",
    )
    package = FIELD_PACKAGES["nmavros"]
    inputs, policy, *_ = field_package(ref["config"], package=package)
    tables = {"design.csv": [], "by_seed.csv": [], "summary.csv": [], "contrasts.csv": []}
    report = {
        "config": cfg,
        "config_sha256": CONFIG_HASH,
        "protocol_sha256": PROTOCOL_HASH,
        "field_inputs_sha256": ref["config"]["inputs_sha256"],
        "policy_sha256": ref["config"]["target_policy_sha256"],
        "model_fits": 0,
        "cohorts": {},
    }
    for name in cfg["cohorts"]:
        _, y, _, fold, groups, _ = arrays(
            package / f"{name}.npz", inputs["cohorts"][name]["array_sha256"], cfg["folds"]
        )
        detail, *rows = collect_cohort(
            name,
            y,
            fold,
            groups,
            cfg,
            ref["config"],
            ref["cohorts"][name],
            policy,
            opportunity["cohorts"][name],
            checks["cohorts"][name],
        )
        report["cohorts"][name] = detail
        for t, rs in zip(tables.values(), rows, strict=True):
            t.extend(rs)
    files = {key: as_csv(rows) for key, rows in tables.items()}
    report["tables"] = {
        k: {"rows": len(tables[k]), "sha256": hashlib.sha256(v.encode()).hexdigest()}
        for k, v in files.items()
    }
    files["field_v1.json"] = json.dumps(report, indent=2, allow_nan=False) + "\n"
    return files


def main(write=False):
    files = analyze()
    if write:
        OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        path = OUTPUT / name
        if path.exists():
            require(path.read_text() == data, f"Mismatch, preserving {path}")
        elif write:
            with path.open("x") as stream:
                stream.write(data)
        else:
            raise FileNotFoundError(f"Missing {path}, use --write for first creation")
    print("Verified", OUTPUT)
    for row in csv.DictReader(io.StringIO(files["contrasts.csv"])):
        if row["primary"] == "True":
            print(
                row["cohort"],
                row["comparison"],
                "exposure",
                row["mean"],
                row["family_low"],
                row["family_high"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    main(parser.parse_args().write)
