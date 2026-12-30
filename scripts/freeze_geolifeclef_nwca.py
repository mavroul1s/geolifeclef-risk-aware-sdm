"""Lock geographic roles, image hashes and a development-only planning calculation."""

import argparse
import json
from collections import Counter
from datetime import date, datetime
from statistics import NormalDist

import numpy as np
from rasterio.warp import transform
from scipy.sparse.csgraph import connected_components
from sklearn.metrics.pairwise import haversine_distances

from build_geolifeclef_neon_area import prepare as neon
from cache_geolifeclef_nwca import CACHE, cache_key, read_cache
from prepare_geolifeclef_neon_area import BASE as NDIR, OUT as NOUT, save
from run_geolifeclef_sampling import checked, file_digest, require
from screen_geolifeclef_nwca import BASE, CFG, OUT, ROOT, record, screen, sha

PROTOCOL = ROOT / "docs/geolifeclef_nwca_v1.md"
LOCK = OUT / "cohort_v1.json"


def assign(points, config):
    ll = points[["lat", "lon"]].to_numpy(float)
    xy = np.array(transform("EPSG:4326", "EPSG:5070", ll[:, 1], ll[:, 0])).T
    cell = np.floor(xy / config["grid_m"])
    d = haversine_distances(np.deg2rad(ll)) * 6371.0088
    edges = (cell[:, None] == cell[None, :]).all(2) | (d <= config["spatial_buffer_km"])
    n, g = connected_components(edges, directed=False)
    sizes = np.bincount(g)
    capacity = sizes // 2
    # Reserve singletons for scoring. Randomize all pair-capable groups as units.
    order = np.random.default_rng(config["split_seed"]).permutation(np.flatnonzero(capacity))
    stop = np.searchsorted(np.cumsum(capacity[order]), config["adaptation_pairs"])
    require(stop < len(order), "Not enough disjoint pairs")
    train = np.isin(g, order[: stop + 1])
    require(train.any() and (~train).any(), "Missing geographic role")
    gap = float(d[np.ix_(train, ~train)].min())
    require(gap > config["spatial_buffer_km"], "Spatial leakage")
    return (
        g,
        train,
        dict(
            total_groups=n,
            adaptation_groups=int(stop + 1),
            minimum_role_gap_km=gap,
            available_pairs=int(capacity[order[: stop + 1]].sum()),
            singleton_test_groups=int((sizes == 1).sum()),
        ),
    )


def reference_dispersion():
    receipt = checked(NOUT / "field_v1.json", CFG["neon_reference"])
    path = NDIR / "field_kaggle_output/neon_area_ranks.npz"
    require(
        file_digest(path) == receipt["remote"]["files_sha256"][path.name],
        "Reference output changed",
    )
    plan, _, _, _, y, f, g, _, _ = neon()
    delta = np.zeros((20, len(y)))
    with np.load(path, allow_pickle=False) as archive:
        for i, seed in enumerate(plan["base_seeds"]):
            for j, k in enumerate(plan["k"]):
                t = y[f == j]
                diff = np.zeros(len(t))
                for arm, sign in [("wide_once", 1), ("dense_equal", -1)]:
                    a = archive[f"{j}_{seed}_{arm}"]
                    diff += sign * np.take_along_axis(t, a, axis=1).sum(1)
                delta[i, f == j] = 2 * diff / (k + t.sum(1))
    require(abs(delta.mean() - 0.01910152312888157) < 1e-12, "Incorrect stage 3 replay")
    mean = delta.mean(0)
    pieces = [mean[g == i] for i in np.unique(g)]
    within = sum(np.square(a - a.mean()).sum() for a in pieces) / (len(y) - len(pieces))
    folds = [delta[:, f == j].mean(1).var(ddof=1) for j in np.unique(f)]
    return dict(
        reference_gain=float(mean.mean()),
        group_sd=float(np.std([a.mean() for a in pieces], ddof=1)),
        within_sd=float(np.sqrt(within)),
        single_fold_draw_sd=float(np.sqrt(np.mean(folds))),
    )


def planning(sizes, ref, cfg):
    # Conservative planning proxy. Group means also contain some within-group noise.
    n = int(sum(sizes))
    geff = n * n / float(np.square(sizes).sum())
    se = (
        ref["group_sd"] ** 2 / geff
        + ref["within_sd"] ** 2 / n
        + ref["single_fold_draw_sd"] ** 2 / cfg["draw_count"]
    ) ** 0.5
    normal = NormalDist()
    margin = normal.inv_cdf(0.975) * se
    threshold = max(margin, cfg["minimum_gain"])

    def power(gain):
        return normal.cdf((gain - threshold) / se)

    prob = power(ref["reference_gain"])
    return {
        **ref,
        "effective_test_groups": geff,
        "sites": n,
        "groups": len(sizes),
        "projected_se": se,
        "projected_95_half_width": margin,
        "approx_pass_probability_at_reference": prob,
        "approx_pass_probability_at_minimum": power(cfg["minimum_gain"]),
        "approx_gain_for_target_power": threshold + normal.inv_cdf(cfg["target_power"]) * se,
        "admitted": bool(
            n >= cfg["min_test_sites"]
            and len(sizes) >= cfg["min_test_groups"]
            and geff >= cfg["min_effective_groups"]
            and prob >= cfg["target_power"]
        ),
    }


def check_chip(row, info, key):
    a = info["attempts"][0]
    require(
        info["visit_date"] == row.visit_date
        and a["id"] == a["visit"] == str(row.UID)
        and info["status"] == a["status"] == "ready"
        and len(info["attempts"]) == 1,
        "Image identity",
    )
    ages = []
    for item in a["used"]:
        label = item["item"].split("_")
        require(label[0] in ("S2A", "S2B") and label[1] == "MSIL2A", "Scene source")
        days = (
            date.fromisoformat(row.visit_date) - datetime.strptime(label[2][:8], "%Y%m%d").date()
        ).days
        require(
            0 <= days <= 30 and days == item["age_days"] and item["pixels"] > 0,
            "Invalid acquisition date",
        )
        ages.append(days)
    require(sum(s["pixels"] for s in a["used"]) == 4096, "Nonexhaustive pixel record")
    x = np.load(CACHE / (key + ".npy"), allow_pickle=False)
    require(
        x.shape == (4, 64, 64)
        and x.dtype == np.float16
        and np.isfinite(x).all()
        and x.min() >= 0
        and x.max() <= 2
        and x.max() > 0,
        "Bad reflectance chip",
    )
    return max(ages)


def freeze(write):
    frame, receipt = screen()
    status = Counter()
    chips = []
    for i, row in enumerate(frame.itertuples(index=False)):
        key = cache_key(row)
        info = read_cache(CACHE, key)
        require(info is not None, "Image acquisition incomplete")
        status[info["status"]] += 1
        if info["status"] == "ready":
            age = check_chip(row, info, key)
            chips.append(
                (
                    i,
                    key,
                    info["image_sha256"],
                    age,
                    sha(json.dumps(info["attempts"][0]["used"], sort_keys=True)),
                )
            )
    require(
        set(status) <= {"ready", "no_catalog_scenes", "incomplete_pixels"},
        "Retry archive read failures first",
    )
    idx, keys, hashes, ages, scenes = zip(*chips, strict=True)
    require(len(set(hashes)) == len(chips), "Duplicate image")
    d = frame.iloc[list(idx)].copy().reset_index(drop=True)
    d["cache_key"] = keys
    d["image_sha256"] = hashes
    d["oldest_days"] = ages
    d["scenes_sha256"] = scenes
    g, train, split = assign(d, CFG)
    d["group"] = g
    d["role"] = np.where(train, "adaptation", "test")
    sizes = np.unique(g[~train], return_counts=True)[1]
    planning_result = planning(sizes, reference_dispersion(), CFG)
    table = d.to_csv(index=False)
    result = {
        "study": CFG["study"],
        "config_sha256": receipt["config_sha256"],
        "protocol_sha256": file_digest(PROTOCOL),
        "screen_sha256": file_digest(OUT / "screen_v1.json"),
        "species_records_opened": False,
        "status": dict(status),
        "oldest_pixel_age_days": max(ages),
        "median_oldest_days": float(np.median(ages)),
        **split,
        "adaptation_sites": int(train.sum()),
        "test_sites": int((~train).sum()),
        "test_groups": len(sizes),
        "test_group_sizes": sorted(map(int, sizes)),
        "planning": planning_result,
        "manifest_sha256": sha(table),
    }
    record(LOCK, result, write)
    require(planning_result["admitted"], "Inadequate replication design")
    save(BASE / "roles.csv", table, write)
    return d, result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    print(json.dumps(freeze(p.parse_args().write)[1], indent=2))
