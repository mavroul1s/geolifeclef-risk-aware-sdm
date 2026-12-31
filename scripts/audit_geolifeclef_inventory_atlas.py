"""Reconstruct the encoder's training footprint and audit existing paired field lists.

This is descriptive accounting on the archived fits, with no refitting, masking or re-ranking.
Only coarse counts and averages across entire cohorts leave the private workspace.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from aggregate_geolifeclef_inventory_maps import OUT, ROOT, original
from analyze_geolifeclef_area_interaction import replay_neon, replay_nwca
from prepare_geolifeclef_area_hybrid import OUT_5B, config, neon_prepare, sources, wet_prepare
from run_geolifeclef_distillation_source import source_design, source_identity
from run_geolifeclef_sampling import checked, file_digest, require
from score_geolifeclef_sampling_transfer import check_ranking


def source_training_sites():
    """Reconstruct the exact source fit. Keep survey metadata in memory only."""
    receipt = json.loads(
        (ROOT / "results/geolifeclef_distillation/source_scale_v1.json").read_text()
    )
    source = checked(
        ROOT / "configs/geolifeclef_distillation_scale_v1.json", receipt["config_sha256"]
    )["source"]
    first = json.loads((ROOT / "configs/geolifeclef_fewshot_v1.json").read_text())
    path = ROOT / "data/raw/GLC25_PA_metadata_train.csv"
    require(
        receipt["status"] == "passed"
        and receipt["checkpoint_sha256"] == first["checkpoint_sha256"]
        and receipt["metadata_sha256"] == file_digest(path) == source["metadata_sha256"],
        "Source identity changed",
    )
    raw = pd.read_csv(path, usecols=["lon", "lat", "year", "surveyId", "speciesId", "country"])
    roles, species, *_ = source_design(raw.drop(columns="country"), source)
    require(source_identity(roles) == receipt["source_roles"] and len(species) == 512, "Wrong fit")
    unique = (
        raw.drop(columns="speciesId").drop_duplicates().set_index("surveyId", verify_integrity=True)
    )
    ids = roles["train"].surveyId
    require(
        len(ids) == 20000 and ids.is_unique and not ids.isin(roles["development"].surveyId).any(),
        "Wrong assignment",
    )
    countries = unique.loc[ids, "country"].value_counts().head(3).to_dict()
    require(
        countries == {"Denmark": 10540, "Netherlands": 3701, "France": 3238}, "Source mix changed"
    )
    return unique.loc[ids]


def source_grid():
    points = source_training_sites()[["lat", "lon"]].to_numpy()
    cells, nums = np.unique(np.floor(points).astype(int), axis=0, return_counts=True)
    mask = nums >= 5
    bins = pd.DataFrame(cells[mask], columns=["row", "column"]).assign(surveys=nums[mask])
    # Independently check the location of negative longitudes and the suppression rule.
    pairs = np.stack([np.digitize(x, np.arange(-180, 181)) - 181 for x in points.T], axis=1)
    counts = pd.DataFrame(pairs, columns=["row", "column"]).value_counts().sort_index()
    pd.testing.assert_series_equal(
        counts[counts >= 5], bins.set_index(["row", "column"]).surveys, check_names=False
    )
    require(len(bins) == 176 and bins.surveys.sum() == 19928, "Unexpected coverage")
    return bins


def split_credit(truth, calls, own, other):
    """For each fixed list split F1 between taxa eligible in both layouts and just this one."""
    n, k = calls.shape
    require(
        truth.dtype == bool
        and truth.shape[0] == n
        and k > 0
        and (calls >= 0).all()
        and (calls < truth.shape[1]).all()
        and np.isin(calls, own).all()
        and (np.diff(np.sort(calls, axis=1), axis=1) > 0).all(),
        "Invalid list",
    )
    correct = np.take_along_axis(truth, calls, axis=1)
    shared = correct & np.isin(calls, other)
    hits = np.column_stack((shared.sum(1), (correct & ~shared).sum(1)))
    # An independent check counts sets of species rather than rank positions.
    common = set(own).intersection(other)
    for i, labels in enumerate(truth):
        found = set(np.flatnonzero(labels)).intersection(calls[i])
        require(
            tuple(hits[i]) == (len(found & common), len(found - common)), "Eligibility mismatch"
        )
    return hits * (2 / (k + truth.sum(1)))[:, None]


def paired_audit(name, prior, pred, draws):
    neon = name == "NEON"
    sub = "neon_area" if neon else "nwca"
    receipt, _ = original(sub)
    require(
        file_digest(OUT.parent / f"geolifeclef_{sub}/field_v1.json")
        == prior["cohorts"][name]["field_sha256"],
        "Unexpected study",
    )
    _, y, _, blocks = (replay_neon if neon else replay_nwca)(receipt)
    if neon:
        fold = neon_prepare()[5]
    else:
        ids = wet_prepare()[7]
    allocations = {}
    for draw, layout, rows, k, core, geo, old in blocks:
        unit = (draw, tuple(rows))
        entry = allocations.setdefault(unit, {})
        require(layout not in entry and layout in ("wide", "dense"), "Unpaired arm")
        prefix = f"NEON_{int(fold[rows[0]])}" if neon else "NWCA"
        key = f"{prefix}_{draw}_{layout}"
        calls = [archive[key] if neon else ids[archive[key]] for archive in pred.values()]
        np.testing.assert_array_equal(calls[0], old)
        for rank in [geo, *calls]:
            check_ranking(rank, rows, core, k)
        entry[layout] = core, [geo, *calls]
    layout_order = ("dense", "wide")
    draw_order = sorted(set(draws.allocation_seed))
    values = np.full((1 + len(pred), len(draw_order), len(y), 2, 2), np.nan)
    margins = []
    for (draw, indices), pair in allocations.items():
        idx = draw_order.index(draw)
        rows = np.array(indices)
        require(
            len(pair) == 2
            and len(set(indices)) == len(indices)
            and np.isnan(values[:, idx, rows]).all(),
            "Duplicate or missing layout",
        )
        k = pair["dense"][1][0].shape[1]
        margins.append(len(np.intersect1d(pair["dense"][0], pair["wide"][0])) - k)
        for j, layout in enumerate(layout_order):
            own, ranks = pair[layout]
            other = pair[layout_order[1 - j]][0]
            for t, rank in enumerate(ranks):
                require(rank.shape == pair[layout_order[1 - j]][1][t].shape, "Unequal list budgets")
                values[t, idx, rows, j] = split_credit(y[rows], rank, own, other)
    require(
        np.isfinite(values).all() and len(draws) == len(pred) * len(draw_order),
        "Incomplete paired data",
    )
    print(
        name, len(margins), "fold × allocation pairs, minimum common support minus K", min(margins)
    )
    means = values.mean(axis=2)
    result = []
    for t, seed in enumerate([0, *pred]):
        method = "supervised" if t else "distance"
        for j, layout in enumerate(layout_order):
            scores = draws.pivot(
                index="allocation_seed", columns="training_seed", values=f"{method}_{layout}"
            ).loc[draw_order, list(pred)]
            target = scores.to_numpy() if t == 0 else scores[[seed]].to_numpy()
            np.testing.assert_allclose(
                means[t, :, j].sum(1)[:, None] - target, 0, rtol=0, atol=1e-12
            )
        shared, single = (means[t, :, 1] - means[t, :, 0]).mean(0)
        result.append(
            {
                "cohort": name,
                "method": method,
                "training_seed": seed,
                "shared": shared,
                "one_layout": single,
                "gain": shared + single,
            }
        )
    return result


def accounting():
    cfg = config()
    prior, pred = sources(cfg)
    audit = checked(OUT_5B / "analysis_v1.json", cfg["analysis_5b_sha256"])
    path = OUT_5B / "draws_v1.csv"
    require(file_digest(path) == audit["tables"][path.name], "Reference draws changed")
    ref = pd.read_csv(path)
    require(len(ref) == 350 and list(pred) == audit["seeds"], "Incomplete 5B")
    return pd.DataFrame(
        [
            r
            for name in ("NEON", "NWCA")
            for r in paired_audit(name, prior, pred, ref[ref.cohort == name])
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = source_grid()
    audit = accounting()
    for name, frame in [("source_cells", source), ("eligibility_credit", audit)]:
        frame.to_csv(args.out / f"{name}_v2.csv", index=False, float_format="%.12f")
    print("Verified 20,000 training surveys, 202,000 neural and 40,400 distance lists.")
    print(audit.groupby(["cohort", "method"])[["shared", "one_layout", "gain"]].mean())


if __name__ == "__main__":
    main()
