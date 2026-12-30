"""Local paired 5C evaluation. Run only after verification of every decision."""

import argparse
import hashlib

import numpy as np
import pandas as pd

from prepare_geolifeclef_area_hybrid import (
    CONFIG_5B,
    OUT,
    OUT_5B,
    REF,
    checked,
    file_digest,
    neon_prepare,
    record,
    require,
    wet_prepare,
)
from prepare_geolifeclef_neon_area import save
from prepare_geolifeclef_nwca import read_role
from run_geolifeclef_sampling import as_csv
from score_geolifeclef_area_seeds import bounds, paired_bootstrap, same, seed_weights
from score_geolifeclef_nwca import per_site
from validate_geolifeclef_area_hybrid import validate

METRICS = ("hybrid", "distance", "supervised", "swapped", "replacements", "added_hits", "lost_hits")
LAYOUTS = ("wide", "dense")


def block_scores(truth, block, masks):
    """Compute F1 using the selected positions and independently check the matched species sets."""
    y = truth[block.rows]
    geo = block.geo
    net = block.neural[:, block.donors]
    n, k = geo.shape
    require(masks.shape == (*net.shape[:-1], 2) and len(y) == n, "Wrong query count")
    keep_geo, add_net = np.moveaxis((masks[..., None] & (1 << np.arange(k))) != 0, -2, 0)
    require((keep_geo.sum(-1) + add_net.sum(-1) == k).all(), "List length changed")
    g = np.take_along_axis(y, geo, axis=1)
    h = y[np.arange(n)[:, None], net]
    added = (h & add_net).sum(-1)
    lost = (g & ~keep_geo).sum(-1)
    scale = 2 / (k + y.sum(-1))
    hits = g.sum(-1)
    f1 = (hits + added - lost) * scale
    for t in range(len(net)):
        chosen = np.concatenate([geo, net[t, 0]], axis=-1)[
            np.concatenate([keep_geo[t, 0], add_net[t, 0]], axis=-1)
        ].reshape(n, k)
        same(per_site(y, chosen)[0], f1[t, 0])
    require((f1 >= 0).all() and (f1 <= 1 + 1e-14).all(), "Out-of-bounds F1")
    return dict(
        hybrid=f1[:, 0],
        distance=np.broadcast_to(hits * scale, f1[:, 0].shape),
        supervised=h[:, 0].sum(-1) * scale,
        swapped=f1[:, 1:].mean(1),
        replacements=add_net[:, 0].sum(-1),
        added_hits=added[:, 0],
        lost_hits=lost[:, 0],
    )


def study_outcomes(name, prior):
    if name == "NEON":
        p, _, _, _, y, _, g, *_ = neon_prepare()
        return y, g, p["bootstrap_seed"]
    p, _, _, _, g, adapt, *_ = wet_prepare()
    receipt = checked(
        OUT_5B.parent / "geolifeclef_nwca/field_v1.json", prior["cohorts"][name]["field_sha256"]
    )
    bits, counts = read_role("test")
    require(counts == receipt["test_inventory"], "Wetland outcomes changed")
    return bits > 0, g[~adapt], p["bootstrap_seed"]


def matched_data(name, prior, draw_table, items, masks, seeds):
    truth, groups, stream = study_outcomes(name, prior)
    original = draw_table.loc[name]
    draws = sorted(set(original.index.get_level_values("allocation_seed")))
    info = prior["cohorts"][name]
    require(
        len(draws) == info["draws"]
        and len(groups) == len(truth) == info["sites"]
        and len(np.unique(groups)) == info["groups"],
        "Cohort mismatch",
    )
    shape = (len(seeds), len(draws), len(truth))
    scores = {layout: {m: np.full(shape, np.nan) for m in METRICS} for layout in LAYOUTS}
    for b, choice in zip(items, masks, strict=True):
        if b.cohort != name:
            continue
        i = draws.index(b.draw)
        dest = scores[b.layout]
        require(np.isnan(dest["hybrid"][:, i, b.rows]).all(), "Duplicate held-out site")
        values = block_scores(truth, b, choice)
        for metric in METRICS:
            dest[metric][:, i, b.rows] = values[metric]
    rows = []
    for arm, data in scores.items():
        require(all(np.isfinite(v).all() for v in data.values()), "Incomplete scoring")
        for t, seed in enumerate(seeds):
            for i, draw in enumerate(draws):
                old = original.loc[(seed, draw)]
                row = {m: float(v[t, i].mean()) for m, v in data.items()}
                for key in ["distance", "supervised"]:
                    same(row[key], old[key + "_" + arm])
                rows.append(
                    dict(cohort=name, layout=arm, training_seed=seed, allocation_seed=draw, **row)
                )
    return groups, stream, scores, rows


def contrasts(scores):
    for layout in LAYOUTS:
        v = scores[layout]
        h = v["hybrid"]
        yield "primary", layout, "hybrid_minus_distance", h - v["distance"]
        yield "secondary", layout, "hybrid_minus_supervised", h - v["supervised"]
        yield "secondary", layout, "matched_minus_swapped", h - v["swapped"]
    yield (
        "secondary",
        "both",
        "hybrid_wide_minus_dense",
        scores["wide"]["hybrid"] - scores["dense"]["hybrid"],
    )


def summarize(plan, seeds, weights, groups, stream, name, family, layout, contrast, delta):
    values, samples = paired_bootstrap(groups, delta, plan["bootstrap_draws"], stream)
    keys = dict(family=family, cohort=name, layout=layout, contrast=contrast)
    require(
        contrast in plan["comparisons"][family] and weights.T.shape == samples.shape,
        "Design mismatch",
    )
    rows = [
        dict(**keys, training_seed=s, mean=float(v)) for s, v in zip(seeds, values, strict=True)
    ]
    m = plan["family_sizes"][family]
    limits = bounds(samples.mean(0), plan["alpha"], m)
    sensitivity = bounds(np.einsum("ij,ji->i", weights, samples), plan["alpha"], m)
    avg = delta.mean((0, 1))
    by_group = np.array([avg[groups == g].mean() for g in np.unique(groups)])
    result = dict(
        **keys,
        mean=float(values.mean()),
        positive_seeds=int((values > 0).sum()),
        negative_seeds=int((values < 0).sum()),
        groups_positive=int((by_group > 1e-14).sum()),
        groups_negative=int((by_group < -1e-14).sum()),
        groups_total=len(by_group),
        **limits,
        **{"resampled_" + k: v for k, v in sensitivity.items()},
    )
    return rows, result


def score(write=False):
    plan, items, masks = validate(write)
    old = checked(OUT_5B / "analysis_v1.json", plan["analysis_5b_sha256"])
    cfg = checked(CONFIG_5B, old["config_sha256"])
    prior = checked(REF, old["reference_5a_sha256"])
    seeds = old["seeds"]
    weights = seed_weights(cfg)
    path = OUT_5B / "draws_v1.csv"
    require(file_digest(path) == old["tables"][path.name], "Reference table drift")
    original = (
        pd.read_csv(path)
        .set_index(["cohort", "training_seed", "allocation_seed"], verify_integrity=True)
        .sort_index()
    )
    require(len(original) == 350, "Missing 5B summaries")
    draws, per_seed, effects = [], [], []
    for name in ["NEON", "NWCA"]:
        groups, stream, data, rows = matched_data(name, prior, original, items, masks, seeds)
        draws.extend(rows)
        for args in contrasts(data):
            rows, r = summarize(plan, seeds, weights, groups, stream, name, *args)
            per_seed.extend(rows)
            effects.append(r)
    require(
        len(draws) == 700
        and len(per_seed) == 70
        and len(effects) == 14
        and all(
            sum(r["family"] == f for r in effects) == n for f, n in plan["family_sizes"].items()
        ),
        "Missing planned comparisons",
    )
    receipt = {
        "study": plan["study"],
        "role": plan["role"],
        "protocol_sha256": plan["protocol_sha256"],
        "config_sha256": plan["config_sha256"],
        "analysis_5b_sha256": plan["analysis_5b_sha256"],
        "validation_sha256": file_digest(OUT / "validation_v1.json"),
        "replicates_per_study": plan["bootstrap_draws"],
        "verified_reference_draws": len(original),
        "training_seeds": seeds,
        "consistent_improvement": all(
            r["adjusted_low"] > 0 for r in effects if r["family"] == "primary"
        ),
        "tables": {},
    }
    for key, rows in [("draws", draws), ("by_seed", per_seed), ("effects", effects)]:
        path = OUT / f"{key}_v1.csv"
        text = as_csv(rows)
        save(path, text, write)
        receipt["tables"][path.name] = hashlib.sha256(text.encode()).hexdigest()
    record(OUT / "analysis_v1.json", receipt, write)
    print(
        pd.DataFrame(effects)[
            [
                "cohort",
                "layout",
                "contrast",
                "mean",
                "adjusted_low",
                "adjusted_high",
                "resampled_adjusted_low",
                "resampled_adjusted_high",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    score(p.parse_args().write)
