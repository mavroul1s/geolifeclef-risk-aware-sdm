"""Reconstruct plot-list errors in memory. Emit only cohort and coarse-cell averages.

Run with the original 2B, 3 and 4 private archives. No refitting or spatial interpolation.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from analyze_geolifeclef_area_interaction import (
    reference_draws,
    replay_neon,
    replay_nwca,
)
from prepare_geolifeclef_nwca import roles
from run_geolifeclef_sampling import checked, file_digest, require
from score_geolifeclef_sampling_transfer import check_ranking, controls, distances
from validate_geolifeclef_sampling_transfer import (
    BASE,
    FIELD_PACKAGES,
    arrays,
    experiment,
    field_package,
    load_receipt,
    planned_splits,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/geolifeclef_inventory_maps"
MIN_SITES = 5
GRID = 5
MODELS = ("distance", "supervised")
METRICS = ("tp", "fp", "fn", "ineligible_fn", "eligible_fn", "f1")


def counts(truth, rank, core):
    """False positives are relative to the recorded inventory, not verified absences."""
    check_ranking(rank, np.arange(len(truth)), core, rank.shape[1])
    require(truth.dtype == bool and rank.shape[1] > 0, "Invalid target or list")
    observed = truth.sum(1)
    eligible = truth[:, core].sum(1)
    hit = np.take_along_axis(truth, rank, axis=1)
    tp = hit.sum(1)
    k = rank.shape[1]
    result = np.column_stack(
        [tp, k - tp, observed - tp, observed - eligible, eligible - tp, 2 * tp / (k + observed)]
    )
    require((result >= 0).all(), "Negative error count")
    return result, np.where(hit, rank, -1)


def changes(before, after):
    """Inputs contain identities of true positives, padded by -1."""
    require(before.shape == after.shape, "Different prediction budgets")
    retained = ((after >= 0) & (after[:, :, None] == before[:, None, :]).any(2)).sum(1)
    added = (after >= 0).sum(1) - retained
    removed = (before >= 0).sum(1) - retained
    # A net-hit check would miss an equal error in both gross counts.
    for i, (a, b) in enumerate(zip(before, after, strict=True)):
        old = set(a.tolist()) - {-1}
        new = set(b.tolist()) - {-1}
        require(added[i] == len(new - old) and removed[i] == len(old - new), "Unpaired turnover")
    return added, removed


def coarse_cells(ll, values):
    require(ll.shape == (len(values), 2) and np.isfinite(ll).all(), "Invalid coordinates")
    require((np.abs(ll) <= [90, 180]).all() and np.isfinite(values).all(), "Invalid data")
    # Integer WGS84 grid indices, never plot coordinates or centroids.
    index, inverse = np.unique(np.floor(ll / GRID).astype(int), axis=0, return_inverse=True)
    for i, (row, column) in enumerate(index):
        take = inverse == i
        if take.sum() >= MIN_SITES:
            yield dict(row=row, column=column, sites=take.sum()), values[take].mean(axis=0)


def coordinates(name, plan, x, fold, groups):
    folder = ROOT / "data/geolifeclef_transfer/target_v1/assessment_input"
    manifest = checked(folder / "manifest.json", plan["geo_manifest_sha256"])
    source = folder / f"{name}.csv"
    require(
        file_digest(source) == manifest["cohorts"][name]["private_input_manifest_sha256"],
        "Unexpected manifest",
    )
    frame = pd.read_csv(source, dtype=str, keep_default_na=False)
    keys = {}
    for i, item in enumerate(frame.itertuples(index=False)):
        image = ROOT / item.image_file
        require(file_digest(image) == item.image_sha256, "Chip digest mismatch")
        keys[hashlib.sha256(np.load(image, allow_pickle=False).tobytes()).digest()] = i
    ids = [keys[hashlib.sha256(chip.tobytes()).digest()] for chip in x]
    require(len(keys) == len(frame) and (np.diff(ids) > 0).all(), "Nonunique or reordered chips")
    rows = frame.iloc[ids]
    np.testing.assert_array_equal(rows.fold.astype(int).to_numpy(), fold)
    np.testing.assert_array_equal(pd.factorize(rows.spatial_group, sort=True)[0], groups)
    return rows[["lat", "lon"]].to_numpy(float)


def original(sub):
    folder = ROOT / f"results/geolifeclef_{sub}"
    receipt = json.loads((folder / "field_v1.json").read_text())
    path = folder / "field_draws.csv"
    require(file_digest(path) == receipt["tables"][path.name], "Draw table drift")
    return receipt, pd.read_csv(path)


def sampling_blocks(plan, policy, rank, name, x, y, fold, groups):
    km, _ = distances(name, x, fold, groups, plan)
    for key, k, data in planned_splits(name, y, groups, fold, plan, policy):
        _, _, seed, arm = key.split("_")
        geo = controls(y, km, data, k, plan["geo_bandwidth_km"])["distance"]
        yield int(seed), arm, data[1], k, data[4], geo, rank[key + "_labels_tuned"]


def evaluate(stage, name, ll, truth, blocks, ref, layouts):
    """Pair on allocation, method, evaluation row and layout. Reproduce every original draw."""
    draws = np.unique(ref.index.get_level_values("seed"))
    order = {k: i for i, k in enumerate(draws)}
    n = len(truth)
    shape = (len(draws), n, len(METRICS))
    data = {(m, a): np.full(shape, np.nan) for m in MODELS for a in layouts}
    pending = {}
    turnover = {m: np.full((len(draws), n, 2), np.nan) for m in MODELS}
    for seed, arm, test, k, core, geo, neural in blocks:
        idx = order[seed]
        require(
            len(np.unique(test)) == len(test) and ((test >= 0) & (test < n)).all(),
            "Repeated or unknown site",
        )
        for model, rank in zip(MODELS, (geo, neural), strict=True):
            target = data[model, arm]
            require(
                rank.shape == (len(test), k) and np.isnan(target[idx, test]).all(),
                "Duplicate predictions or unexpected budget",
            )
            target[idx, test], hits = counts(truth[test], rank, core)
            key = (idx, model, tuple(test))
            if key in pending:
                other, previous = pending.pop(key)
                require(arm != other, "Duplicate layout")
                pair = (hits, previous) if arm == layouts[0] else (previous, hits)
                turnover[model][idx, test] = np.column_stack(changes(*pair))
            else:
                pending[key] = arm, hits
    require(not pending, "Missing comparison")
    summary, cells = [], []
    for model in MODELS:
        left, right = [data[model, a] for a in layouts]
        swap = turnover[model]
        require(np.isfinite(swap).all(), "Unmatched prediction")
        np.testing.assert_array_equal(right[:, :, 0] - left[:, :, 0], swap[:, :, 0] - swap[:, :, 1])
        for arm in layouts:
            a = data[model, arm]
            require(np.isfinite(a).all(), "Incomplete prediction")
            b = ref.xs((model, arm), level=("method", "arm")).loc[draws]
            np.testing.assert_array_equal(a[:, :, 0].sum(1), b.hits)
            np.testing.assert_allclose(a[:, :, -1].mean(1), b.sample_f1, atol=1e-12, rtol=0)
            means = a.mean(0)
            meta = dict(stage=stage, cohort=name, method=model, layout=arm)
            summary.append(
                dict(
                    **meta,
                    sites=n,
                    draws=len(draws),
                    **dict(zip(METRICS, means.mean(0), strict=True)),
                    gained_per_draw=swap[:, :, 0].sum(1).mean() if arm == layouts[1] else 0,
                    lost_per_draw=swap[:, :, 1].sum(1).mean() if arm == layouts[1] else 0,
                )
            )
            for cell, averages in coarse_cells(ll, means):
                cells.append(dict(**meta, **cell, **dict(zip(METRICS, averages, strict=True))))
    return summary, cells


def main():
    summary, cells = [], []
    prior, previous = original("sampling_transfer")
    plan, dataset, kernel = experiment("nmavros")
    pkg = FIELD_PACKAGES["nmavros"]
    inputs, policy, *_ = field_package(plan, package=pkg)
    _, archive, remote = load_receipt(BASE, plan, dataset, kernel, 1)
    require(remote == prior["remote"], "2B provenance mismatch")
    with np.load(archive, allow_pickle=False) as ranks:
        for name, label in [("ausplots", "AusPlots"), ("neon", "NEON")]:
            x, y, _, fold, groups, _ = arrays(
                pkg / f"{name}.npz", inputs["cohorts"][name]["array_sha256"], 5
            )
            ll = coordinates(name, plan, x, fold, groups)
            orig = previous[previous.cohort == name].rename(
                columns={"arm": "method", "policy": "arm"}
            )
            orig.loc[orig.method == "labels_tuned", "method"] = "supervised"
            ref = orig[orig.method.isin(MODELS)].set_index(
                ["seed", "method", "arm"], verify_integrity=True
            )
            blocks = sampling_blocks(plan, policy, ranks, name, x, y, fold, groups)
            s, c = evaluate("2B", label, ll, y, blocks, ref, ("stratified", "spread"))
            summary.extend(s)
            cells.extend(c)
            if name == "neon":
                receipt, table = original("neon_area")
                _, truth, g, blocks = replay_neon(receipt)
                np.testing.assert_array_equal(y, truth)
                np.testing.assert_array_equal(groups, g)
                s, c = evaluate(
                    "3", label, ll, truth, blocks, reference_draws(table, label), ("dense", "wide")
                )
                summary.extend(s)
                cells.extend(c)
    receipt, table = original("nwca")
    _, truth, g, blocks = replay_nwca(receipt)
    rows, _ = roles()
    test = rows[rows.role == "test"]
    np.testing.assert_array_equal(test.group.to_numpy(), g)
    ll = test[["lat", "lon"]].to_numpy(float)
    s, c = evaluate(
        "4", "NWCA", ll, truth, blocks, reference_draws(table, "NWCA"), ("dense", "wide")
    )
    summary.extend(s)
    cells.extend(c)
    OUT.mkdir(exist_ok=True)
    for fname, records in [("cohorts", summary), ("cells", cells)]:
        frame = pd.DataFrame(records)
        print(fname, len(frame))
        frame.to_csv(OUT / f"{fname}_v1.csv", index=False, float_format="%.12f")


if __name__ == "__main__":
    main()
