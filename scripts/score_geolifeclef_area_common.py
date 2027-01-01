"""Score 5D and the archived 5B lists in identical spatial, draw and seed order."""

import argparse
import hashlib

import numpy as np
import pandas as pd
from analyze_geolifeclef_area_interaction import limits
from build_geolifeclef_area_common import OUT, REF, file_digest, record, seeds
from prepare_geolifeclef_area_hybrid import sources
from prepare_geolifeclef_neon_area import ROOT, save
from prepare_geolifeclef_nwca import BASE as WET, SEAL, read_role
from run_geolifeclef_sampling import as_csv, checked, require
from score_geolifeclef_area_seeds import bounds, paired_bootstrap, same, seed_weights
from score_geolifeclef_nwca import per_site
from score_geolifeclef_sampling_transfer import check_ranking, controls, distances
from sklearn.metrics.pairwise import haversine_distances
from validate_geolifeclef_area_common import validate
from validate_geolifeclef_neon_area import REF2B

ARMS = ("dense", "wide")
POLICIES = ("original", "common")
METHODS = ("supervised", "distance")


def field(name, prior, plan):
    """Align the training-only columns to the full evaluation inventory."""
    neon = name == "NEON"
    sub = "neon_area" if neon else "nwca"
    receipt = checked(ROOT / f"results/geolifeclef_{sub}/field_v1.json", prior["field_sha256"])
    if neon:
        cfg, _, _, raw, truth, fold, groups, _, splits = seeds.neon_prepare()
        old = checked(REF2B, cfg["reference_2b_sha256"])
        protocol = checked(
            ROOT / "configs/geolifeclef_sampling_transfer_v1.json", old["config_sha256"]
        )
        km, _ = distances("neon", raw, fold, groups, protocol)
        original = {"NEON_" + key: (k, data) for key, k, data in splits}
        ids = np.arange(truth.shape[1])
        evaluation = np.arange(len(truth))
        locked = {}
    else:
        cfg, _, table, _, g, a, _, ids, jobs = seeds.wet_prepare()
        original = {"NWCA_" + key: (cfg["fixed_k"], data) for key, data in jobs.items()}
        km = 6371.0088 * haversine_distances(np.radians(table[["lat", "lon"]].values))
        require(km[np.ix_(a, ~a)].min() > cfg["spatial_buffer_km"], "Wetland geography drift")
        seal = checked(SEAL, receipt["prediction_lock_sha256"])
        path = WET / "locked_predictions.npz"
        require(
            file_digest(path) == seal["predictions_sha256"], "Archived geographic lists changed"
        )
        with np.load(path, allow_pickle=False) as z:
            locked = {"NWCA_" + key: z[key + "_distance"] for key in jobs}
        bits, counts = read_role("test")
        require(counts == receipt["test_inventory"], "Wetland target changed")
        truth = bits > 0
        evaluation = np.flatnonzero(~a)
        groups = g[evaluation]
    require(
        cfg == plan[name]
        and len(truth) == prior["sites"]
        and len(np.unique(groups)) == prior["groups"]
        and (np.diff(ids) > 0).all()
        and ids[0] >= 0
        and ids[-1] < truth.shape[1],
        "Unexpected site population or species translation",
    )
    return truth, groups, evaluation, ids, km, original, locked


def geographic(km, data, k, scale):
    """Recompute scores over training sites, then rank within the requested vocabulary."""
    train, test, y, core, _, digest = data
    seen = np.flatnonzero(y.any(0))
    require(
        np.isin(core, seen).all() and (np.diff(core) > 0).all(),
        "Not an ordered subset of training species",
    )
    labels = np.zeros((len(km), y.shape[1]), bool)
    labels[train] = y
    rule = controls(labels, km, (train, test, digest, y.sum(0), core, seen), k, scale)
    rank = rule["distance"]
    # Independent check on the full score matrix, including names outside the old top K.
    weights = np.exp(-km[np.ix_(test, train)] / scale)
    scores = weights @ y[:, core]
    direct = core[np.argsort(-scores, axis=1, kind="stable")[:, :k]]
    np.testing.assert_array_equal(rank, direct)
    return rank


def populate(name, plan, prior, tasks, reference, predictions, draws):
    truth, groups, evaluation, ids, km, original, locked = field(name, prior, plan)
    order = {int(v): i for i, v in enumerate(draws)}
    require(
        len(order) == len(draws) == prior["draws"] and len(original) == 2 * plan["pairs"][name],
        "Unexpected allocation count",
    )
    require(list(predictions) == list(reference) == plan["seeds"], "Seed mismatch")
    scores = {}
    hits = {}
    for policy in POLICIES:
        for arm in ARMS:
            for method, n in (("supervised", len(plan["seeds"])), ("distance", 1)):
                shape = (n, len(draws), len(truth))
                scores[policy, arm, method] = np.full(shape, np.nan)
                hits[policy, arm, method] = np.full(shape, -1, np.int16)
    for key, (k, old) in original.items():
        draw, arm = key.split("_")[-2:]
        i = order[int(draw)]
        j, common = tasks[key]
        require(j == k and common[-1] == old[-1], "Mismatched study pairing")
        for idx in (0, 1, 2, 4):
            np.testing.assert_array_equal(common[idx], old[idx])
        rows = np.searchsorted(evaluation, old[1])
        np.testing.assert_array_equal(evaluation[rows], old[1])
        require(len(set(rows)) == len(rows), "Repeated evaluation site")
        for policy, data, network in [
            ("original", old, reference),
            ("common", common, predictions),
        ]:
            geo = geographic(km, data, k, plan[name]["geo_bandwidth_km"])
            if locked and policy == "original":
                np.testing.assert_array_equal(ids[geo], locked[key])
            for method, calls in (
                ("distance", [geo]),
                ("supervised", [z[key] for z in network.values()]),
            ):
                cell = policy, arm, method
                for t, rank in enumerate(calls):
                    check_ranking(rank, rows, data[3], k)
                    require(np.isnan(scores[cell][t, i, rows]).all(), "Duplicate site in draw")
                    f1, correct = per_site(truth[rows], ids[rank])
                    scores[cell][t, i, rows] = f1
                    hits[cell][t, i, rows] = correct.sum(1)
    require(
        all(np.isfinite(v).all() for v in scores.values())
        and all((v >= 0).all() for v in hits.values()),
        "Missing sites, scores or hit counts",
    )
    return groups, scores, hits


def contrasts(dense, wide):
    require(
        dense.shape == wide.shape and dense.ndim == 4 and dense.shape[0] == 2,
        "Unpaired comparisons",
    )
    original, common = wide - dense
    change = common - original
    same(change, (wide[1] - wide[0]) - (dense[1] - dense[0]))
    return {"original": original, "common": common, "change": change}


def bootstrap_effect(groups, delta, stream, plan, method):
    """One weight per spatial group, allocation and seed, shared across paired conditions."""
    values, samples = paired_bootstrap(groups, delta, plan["bootstrap_draws"], stream)
    fixed = samples.mean(0)
    if method == "supervised":
        require(len(values) == len(plan["seeds"]), "Mismatched training seeds")
        weights = seed_weights({**plan, "new_seeds": plan["seeds"][1:]})
        mixed = np.einsum("ij,ji->i", weights, samples)
        family = len(plan["primary_family"])
    else:
        require(method == "distance" and len(values) == 1, "Expected a single distance rule")
        mixed = fixed
        family = 1
    alpha = plan["alpha"]
    summary = dict(
        mean=float(values.mean()),
        family_size=family,
        **bounds(mixed, alpha, family),
        **{"fixed_" + k: v for k, v in bounds(fixed, alpha, family).items()},
    )
    return summary, values, samples


def draw_table(name, draws, plan, scores, hits, ref):
    rows = []
    for seed_index, seed in enumerate(plan["seeds"]):
        for i, draw in enumerate(draws):
            row = dict(cohort=name, training_seed=seed, allocation_seed=int(draw))
            for method in METHODS:
                t = seed_index if method == "supervised" else 0
                for arm in ARMS:
                    for policy in POLICIES:
                        label = f"{policy}_{method}_{arm}"
                        row[label] = float(scores[policy, arm, method][t, i].mean())
                        row[label + "_hits"] = int(hits[policy, arm, method][t, i].sum())
                        if policy == "original":
                            same(row[label], ref.at[(name, seed, draw), method + "_" + arm])
            rows.append(row)
    return rows


def analyze(plan, tasks, predictions):
    prior, reference = sources(plan)
    old = checked(REF, plan["analysis_5b_sha256"])

    def previous(name):
        path = REF.parent / name
        require(file_digest(path) == old["tables"][name], "5B table changed")
        return pd.read_csv(path)

    ref = previous("draws_v1.csv").set_index(
        ["cohort", "training_seed", "allocation_seed"], verify_integrity=True
    )
    effects = previous("effects_v1.csv").set_index(["metric", "contrast"], verify_integrity=True)
    all_rows, by_seed, pooled = [], [], []
    for name in plan["primary_family"]:
        study = prior["cohorts"][name]
        stream = plan[name]["bootstrap_seed"]
        draws = np.unique(ref.loc[name].index.get_level_values("allocation_seed"))
        groups, scores, hits = populate(name, plan, study, tasks, reference, predictions, draws)
        all_rows.extend(draw_table(name, draws, plan, scores, hits, ref))
        for method in METHODS:
            comparisons = contrasts(
                *(np.stack([scores[p, a, method] for p in POLICIES]) for a in ARMS)
            )
            resamples = {}
            for contrast, delta in comparisons.items():
                estimates, values, samples = bootstrap_effect(groups, delta, stream, plan, method)
                resamples[contrast] = samples
                if contrast == "original":
                    if method == "supervised":
                        target = effects.loc[method, name]
                        same(
                            [
                                estimates[k]
                                for k in ("mean", "low", "high", "adjusted_low", "adjusted_high")
                            ],
                            [
                                target["mean"],
                                target.resampled_low,
                                target.resampled_high,
                                target.resampled_adjusted_low,
                                target.resampled_adjusted_high,
                            ],
                        )
                        for k in ("low", "high", "adjusted_low", "adjusted_high"):
                            same(estimates["fixed_" + k], target[k])
                    else:
                        target = study["components"]["distance_gain"]
                        for k in ("mean", "low", "high"):
                            same(estimates[k], target[k])
                if method == "supervised":
                    for seed, mean, boot in zip(plan["seeds"], values, samples, strict=True):
                        lo, hi = limits(boot, plan["alpha"])
                        by_seed.append(
                            dict(
                                cohort=name,
                                training_seed=seed,
                                contrast=contrast,
                                mean=float(mean),
                                low=lo,
                                high=hi,
                            )
                        )
                pooled.append(dict(cohort=name, method=method, contrast=contrast, **estimates))
                print(
                    name,
                    method,
                    contrast,
                    estimates["mean"],
                    estimates["adjusted_low"],
                    estimates["adjusted_high"],
                    flush=True,
                )
            same(resamples["change"], resamples["common"] - resamples["original"])
    require(
        len(all_rows) == len(ref) == 350 and len(by_seed) == 30 and len(pooled) == 12,
        "Missing summaries",
    )
    return {"draws_v1.csv": all_rows, "by_seed_v1.csv": by_seed, "effects_v1.csv": pooled}


def score(write=False):
    plan, tasks, predictions = validate(write)
    tables = analyze(plan, tasks, predictions)
    info = {
        k: plan[k]
        for k in (
            "study",
            "role",
            "config_sha256",
            "protocol_sha256",
            "analysis_5b_sha256",
            "bootstrap_draws",
            "seed_bootstrap_stream",
            "primary_family",
            "change_family",
            "seeds",
        )
    }
    info.update(
        validation_sha256=file_digest(OUT / "validation_v1.json"),
        original_draws_checked=350,
        neural_lists_per_condition=202000,
        distance_lists_per_condition=40400,
        tables={},
    )
    for filename, rows in tables.items():
        data = as_csv(rows)
        save(OUT / filename, data, write)
        info["tables"][filename] = hashlib.sha256(data.encode()).hexdigest()
    record(OUT / "analysis_v1.json", info, write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    score(p.parse_args().write)
