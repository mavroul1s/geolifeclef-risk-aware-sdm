"""Post hoc turnover in correct 5B and 5D neural records. No fitting or reranking."""

import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
from report_geolifeclef_area_common import OUT, verify

RESULT = OUT / "turnover_v1.csv"
COLUMNS = ["retained", "gained", "lost"]
KEYS = ["cohort", "eligibility", "training_seed"]


def partition(truth, dense, wide):
    """Count correct species in both lists, only Wide, or only Dense, within each site."""
    if truth.ndim != 2 or truth.dtype != bool or dense.shape != wide.shape:
        raise ValueError("Unpaired predictions")
    masks = []
    for ranks in (dense, wide):
        if (
            ranks.ndim != 2
            or len(ranks) != len(truth)
            or not ranks.size
            or not np.issubdtype(ranks.dtype, np.integer)
            or ranks.min() < 0
            or ranks.max() >= truth.shape[1]
            or (np.diff(np.sort(ranks, axis=1).astype(int)) == 0).any()
        ):
            raise ValueError("Invalid lists")
        mask = np.zeros_like(truth)
        np.put_along_axis(mask, ranks, True, axis=1)
        masks.append(mask & truth)
    d, w = masks
    return np.column_stack([(d & w).sum(1), (w & ~d).sum(1), (d & ~w).sum(1)])


def check_table(table, draws):
    """Verify every seed against the public hit counts and the initial map analysis."""
    index = table.set_index(KEYS, verify_integrity=True).sort_index()
    atlas = pd.read_csv(OUT.parent / "geolifeclef_inventory_maps/cohorts_v1.csv")
    if len(index) != 20 or not np.isfinite(index.values).all() or (index.values < 0).any():
        raise ValueError("Invalid turnover table")
    for (name, seed), group in draws.groupby(["cohort", "training_seed"]):
        for policy in ("original", "common"):
            r = index.loc[name, policy, seed]
            prefix = f"{policy}_supervised_"
            np.testing.assert_allclose(
                [r.draws, r.retained + r.lost, r.retained + r.gained],
                [
                    len(group),
                    group[prefix + "dense_hits"].mean(),
                    group[prefix + "wide_hits"].mean(),
                ],
                rtol=0,
                atol=1e-10,
            )
            counts = r[COLUMNS].to_numpy() * len(group)
            np.testing.assert_allclose(counts, np.rint(counts), rtol=0, atol=1e-8)
            if policy == "original" and seed == 20261129:
                initial = atlas[
                    (atlas.cohort == name)
                    & (atlas.method == "supervised")
                    & (atlas.layout == "wide")
                ]
                np.testing.assert_allclose(
                    [r.gained, r.lost],
                    initial[["gained_per_draw", "lost_per_draw"]].to_numpy().ravel(),
                )
    return table.groupby(["cohort", "eligibility"])[COLUMNS].mean()


def replay(write=False):
    """Read private predictions, verify both full inventories, and emit only seed means."""
    from prepare_geolifeclef_area_hybrid import sources
    from prepare_geolifeclef_neon_area import save
    from run_geolifeclef_sampling import as_csv
    from score_geolifeclef_area_common import field
    from validate_geolifeclef_area_common import validate

    plan, tasks, common = validate()
    prior, original = sources(plan)
    draws = pd.read_csv(OUT / "draws_v1.csv")
    ref = draws.set_index(["cohort", "training_seed", "allocation_seed"], verify_integrity=True)
    records = []
    lists = 0
    for name in plan["primary_family"]:
        truth, _, sites, ids, _, design, _ = field(name, prior["cohorts"][name], plan)
        for policy, archive in (("original", original), ("common", common)):
            for seed, ranks in archive.items():
                values = defaultdict(lambda: np.full((len(truth), 3), -1, dtype=np.int16))
                for key in design:
                    if not key.endswith("_dense"):
                        continue
                    twin = key.removesuffix("dense") + "wide"
                    draw = int(key.split("_")[-2])
                    held = design[key][1][1]
                    np.testing.assert_array_equal(design[twin][1][1], held)
                    for tag in (key, twin):
                        np.testing.assert_array_equal(tasks[tag][1][1], held)
                    rows = np.searchsorted(sites, held)
                    np.testing.assert_array_equal(sites[rows], held)
                    if len(set(rows)) != len(rows) or (values[draw][rows] >= 0).any():
                        raise ValueError("Duplicate test site")
                    d, w = ids[ranks[key]], ids[ranks[twin]]
                    pair = partition(truth[rows], d, w)
                    # Independent check using sets of recorded species for each site.
                    for record, a, b, counts in zip(truth[rows], d, w, pair, strict=True):
                        observed = set(np.flatnonzero(record))
                        left, right = observed.intersection(a), observed.intersection(b)
                        if tuple(counts) != (
                            len(left & right),
                            len(right - left),
                            len(left - right),
                        ):
                            raise ValueError("Incorrect species overlap")
                    values[draw][rows] = pair
                    lists += 2 * len(rows)
                for draw, counts in values.items():
                    if (counts < 0).any():
                        raise ValueError("Missing test site")
                    keep, plus, minus = counts.sum(0)
                    r = ref.loc[name, seed, draw]
                    prefix = f"{policy}_supervised_"
                    np.testing.assert_array_equal(
                        [keep + minus, keep + plus],
                        [r[prefix + "dense_hits"], r[prefix + "wide_hits"]],
                    )
                totals = np.stack(list(values.values())).sum(1).mean(0)
                records.append(
                    dict(
                        cohort=name,
                        eligibility=policy,
                        training_seed=seed,
                        draws=len(values),
                        **dict(zip(COLUMNS, totals, strict=True)),
                    )
                )
    if lists != 404000:
        raise ValueError("Missing lists")
    check_table(pd.DataFrame(records), draws)
    save(RESULT, as_csv(records), write)
    print("Verified", lists, "neural lists by site and species.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay", action="store_true", help="Recount archived private predictions."
    )
    parser.add_argument(
        "--write", action="store_true", help="Create missing aggregate file during replay."
    )
    args = parser.parse_args()
    if args.write and not args.replay:
        parser.error("--write requires --replay")
    verify()
    if args.replay:
        replay(args.write)
    print(check_table(pd.read_csv(RESULT), pd.read_csv(OUT / "draws_v1.csv")))
