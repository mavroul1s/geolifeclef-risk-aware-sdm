"""Reconstruct the original ranked lists locally and encode only per-query rank overlaps."""

import json
from typing import NamedTuple

import numpy as np
from analyze_geolifeclef_area_interaction import replay_neon
from build_geolifeclef_area_seeds import (
    CONFIG as CONFIG_5B,
    OUT as OUT_5B,
    REF,
    ROOT,
    neon_prepare,
    wet_prepare,
)
from prepare_geolifeclef_nwca import BASE as WET, SEAL, record, store_npz
from run_geolifeclef_sampling import checked, file_digest, require
from score_geolifeclef_sampling_transfer import check_ranking
from validate_geolifeclef_area_seeds import validate

STUDY = "geolifeclef_area_hybrid_v1"
BASE = ROOT / "data" / STUDY
CONFIG = ROOT / f"configs/{STUDY}.json"
PROTOCOL = ROOT / f"docs/{STUDY}.md"
NB = ROOT / f"notebooks/{STUDY}.ipynb"
OUT = ROOT / "results/geolifeclef_area_hybrid"
FOLDER = BASE / "input"
ARRAY = FOLDER / "overlap_v1.npz"
MANIFEST = BASE / "manifest.json"


class Block(NamedTuple):
    cohort: str
    draw: int
    layout: str
    rows: np.ndarray
    geo: np.ndarray
    neural: np.ndarray
    donors: np.ndarray


def config():
    cfg = json.loads(CONFIG.read_text())
    require(
        cfg["study"] == STUDY
        and cfg["rule"] == "equal_truncated_borda"
        and cfg["ties"] == "geographic_then_neural"
        and cfg["swaps"] == 8
        and cfg["matched_rows"] == 202000
        and cfg["maximum_minutes"] == 10
        and cfg["widths"] == [22, 25, 26, 27],
        "Unexpected hybrid settings",
    )
    return cfg


def donor_indices(n, fold, cfg):
    count = cfg["swaps"]
    require(0 < count < n, "Not enough distinct donors")
    rng = np.random.default_rng([cfg["donor_seed"], fold])
    order = rng.permutation(n)
    index = np.arange(n)
    result = np.stack([np.roll(order, -j)[np.argsort(order)] for j in range(count + 1)])
    require(
        np.array_equal(result[0], index)
        and (np.sort(result, axis=1) == index).all()
        and (np.diff(np.sort(result, axis=0), axis=0) > 0).all(),
        "Donor pairing failed",
    )
    return result


def sources(cfg):
    summary = checked(OUT_5B / "analysis_v1.json", cfg["analysis_5b_sha256"])
    old = checked(CONFIG_5B, summary["config_sha256"])
    previous = checked(REF, summary["reference_5a_sha256"])
    _, predictions = validate()
    check = checked(OUT_5B / "validation_v1.json", summary["validation_sha256"])
    require(
        list(predictions) == summary["seeds"] == check["optimizer_seeds"], "Optimizer seed drift"
    )
    require(
        old["bootstrap_draws"] == cfg["bootstrap_draws"] and old["alpha"] == cfg["alpha"],
        "Sampling settings drift",
    )
    return previous, predictions


def blocks(cfg):
    prior, pred = sources(cfg)
    # The rows remain in ascending test-site order within each fold.
    receipt = checked(
        ROOT / "results/geolifeclef_neon_area/field_v1.json",
        prior["cohorts"]["NEON"]["field_sha256"],
    )
    _, _, _, iterator = replay_neon(receipt)
    folds = neon_prepare()[5]
    for draw, layout, test, k, core, geo, original in iterator:
        f = int(folds[test[0]])
        np.testing.assert_array_equal(np.flatnonzero(folds == f), test)
        key = f"NEON_{f}_{draw}_{layout}"
        neural = np.stack([archive[key] for archive in pred.values()])
        np.testing.assert_array_equal(original, neural[0])
        check_ranking(geo, test, core, k)
        yield Block("NEON", draw, layout, test, geo, neural, donor_indices(len(test), f, cfg))
    receipt = checked(
        ROOT / "results/geolifeclef_nwca/field_v1.json", prior["cohorts"]["NWCA"]["field_sha256"]
    )
    seal = checked(SEAL, receipt["prediction_lock_sha256"])
    path = WET / "locked_predictions.npz"
    plan, _, _, _, _, adapt, _, ids, jobs = wet_prepare()
    require(
        plan["design_sha256"] == seal["design_sha256"]
        and file_digest(path) == seal["predictions_sha256"],
        "NWCA prediction lock mismatch",
    )
    with np.load(path, allow_pickle=False) as archive:
        for key, (_, test, _, core, _, _) in jobs.items():
            np.testing.assert_array_equal(test, np.flatnonzero(~adapt))
            geo = archive[key + "_distance"]
            check_ranking(geo, test, ids[core], plan["fixed_k"])
            neural = np.stack([ids[a["NWCA_" + key]] for a in pred.values()])
            np.testing.assert_array_equal(neural[0], archive[key + "_supervised"])
            draw, layout = key.split("_")
            yield Block(
                "NWCA",
                int(draw),
                layout,
                np.arange(len(test)),
                geo,
                neural,
                donor_indices(len(test), 5, cfg),
            )


def encode(block):
    """For neural rank j, store its geographic rank or -1. No cross-query identifiers."""
    geo, net, donors = block.geo, block.neural, block.donors
    n, k = geo.shape
    require(k <= 31 and net.shape == (5, n, k) and donors.shape[1] == n, "Inconsistent rank arrays")
    index = np.full((n, int(max(geo.max(), net.max())) + 1), -1, dtype=np.int8)
    index[np.arange(n)[:, None], geo] = np.arange(k)
    overlaps = index[np.arange(n)[:, None], net[:, donors]]
    return overlaps.reshape(-1, k)


def permutation(n, k, cfg):
    return np.random.default_rng([cfg["shuffle_seed"], k]).permutation(n)


def pack(cfg, items):
    by_k = {k: [] for k in cfg["widths"]}
    counts = {"NEON": 0, "NWCA": 0}
    seen = set()
    for b in items:
        identity = (b.cohort, b.draw, b.layout, int(b.rows[0]))
        require(identity not in seen and b.layout in ("wide", "dense"), "Duplicate allocation")
        seen.add(identity)
        k = b.geo.shape[1]
        by_k[k].append(encode(b))
        counts[b.cohort] += len(b.rows) * 5
    require(
        counts == {"NEON": 100000, "NWCA": 102000} and len(seen) == 300, "Allocation count drift"
    )
    arrays = {}
    for k, parts in by_k.items():
        data = np.vstack(parts)
        arrays[f"k{k}"] = data[permutation(len(data), k, cfg)]
    require(
        sum(len(x) for x in arrays.values()) == cfg["matched_rows"] * (1 + cfg["swaps"]),
        "Wrong hybrid count",
    )
    return arrays


def prepare(write=False):
    cfg = config()
    items = list(blocks(cfg))
    data = pack(cfg, items)
    store_npz(ARRAY, data, write)
    plan = {
        **cfg,
        "config_sha256": file_digest(CONFIG),
        "protocol_sha256": file_digest(PROTOCOL),
        "array_sha256": file_digest(ARRAY),
        "counts": {k: len(v) for k, v in data.items()},
    }
    record(MANIFEST, plan, write)
    print("Verified anonymous rank overlaps", plan["counts"], flush=True)
    return plan, items, data


if __name__ == "__main__":
    prepare(True)
