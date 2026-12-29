"""Local-only geographic controls and per-plot scoring for field experiment 2B."""

import hashlib
from collections import defaultdict

import numpy as np
import pandas as pd
from build_geolifeclef_sampling_transfer import ROOT
from check_geolifeclef_transfer_geography import EARTH_RADIUS_KM
from run_geolifeclef_sampling import PairedResampling, checked, require
from run_geolifeclef_target_transfer import file_digest
from sklearn.metrics.pairwise import haversine_distances

LOCAL_ARMS = ("frequency", "distance", "frequency_seen", "distance_seen")
BANDS = ("one_or_two", "three_to_nine", "at_least_ten", "training_one_or_two")


def distances(name, images, folds, groups, plan):
    """Match private image bytes to coordinates, without sending locations anywhere."""
    folder = ROOT / "data/geolifeclef_transfer/target_v1/assessment_input"
    manifest = checked(folder / "manifest.json", plan["geo_manifest_sha256"])
    source = folder / f"{name}.csv"
    require(
        file_digest(source) == manifest["cohorts"][name]["private_input_manifest_sha256"],
        "Geographic manifest changed",
    )
    frame = pd.read_csv(source, dtype=str, keep_default_na=False)
    mapping = {}
    for i, rec in enumerate(frame.itertuples(index=False)):
        image = ROOT / rec.image_file
        require(file_digest(image) == rec.image_sha256, "Unexpected chip digest")
        pixels = np.load(image, allow_pickle=False)
        require(
            pixels.shape == images.shape[1:] and pixels.dtype == images.dtype,
            "Unexpected image format",
        )
        mapping[hashlib.sha256(pixels.tobytes()).digest()] = i
    require(len(mapping) == len(frame), "Ambiguous local image match")
    keys = [mapping[hashlib.sha256(x.tobytes()).digest()] for x in images]
    require(np.all(np.diff(keys) > 0), "Changed plot order")
    active = frame.iloc[keys]
    np.testing.assert_array_equal(active.fold.astype(int).to_numpy(), folds)
    np.testing.assert_array_equal(pd.factorize(active.spatial_group, sort=True)[0], groups)
    ll = active[["lat", "lon"]].to_numpy(dtype=float)
    require(np.isfinite(ll).all() and (np.abs(ll) <= [90, 180]).all(), "Invalid coordinates")
    dist = EARTH_RADIUS_KM * haversine_distances(np.radians(ll))
    minimum = float(dist[folds[:, None] != folds].min())
    require(minimum >= manifest["geographic_buffer_km"], "Fold buffer violated")
    return dist, minimum


def controls(y, dist, data, k, scale):
    train, test, _, _, core, seen = data
    require(scale > 0, "Expected a positive bandwidth")
    weights = np.exp(-dist[np.ix_(test, train)] / scale)
    train_y = y[np.ix_(train, seen)]
    count = train_y.sum(0)
    local = weights @ train_y
    out = {}
    for suffix, vocab in [("", core), ("_seen", seen)]:
        ix = np.searchsorted(seen, vocab)
        popular = vocab[np.argsort(-count[ix], kind="stable")[:k]]
        out["frequency" + suffix] = np.tile(popular, (len(test), 1))
        out["distance" + suffix] = vocab[np.argsort(-local[:, ix], axis=1, kind="stable")[:, :k]]
    return out


def check_ranking(rank, test, vocab, k):
    require(
        rank.shape == (len(test), k) and np.issubdtype(rank.dtype, np.integer), "Rank shape or type"
    )
    require(np.isin(rank, vocab).all(), "Prediction outside training vocabulary")
    require((np.diff(np.sort(rank, axis=1), axis=1) > 0).all(), "Repeated label")


def partition_hits(y, spread, original, spread_vocab, original_vocab):
    """Split hits by membership in the other policy's vocabulary at the same plot."""
    require(spread.shape == original.shape, "Different prediction budgets")
    terms = []
    for ranks, own, other in [
        (spread, spread_vocab, original_vocab),
        (original, original_vocab, spread_vocab),
    ]:
        require(np.isin(ranks, own).all(), "Out-of-vocabulary prediction")
        observed = np.take_along_axis(y, ranks, axis=1)
        shared = np.isin(ranks, other)
        terms.extend([(observed & ~shared).sum(1), (observed & shared).sum(1)])
    return np.stack(terms, axis=1)


def explain_difference(name, y, plan, splits, predictions, comparisons):
    """A descriptive accounting identity for the Spread minus Stratified difference."""
    reference = {r["arm_a"]: r["mean"] for r in comparisons if r["policy_a"] != r["policy_b"]}
    lookup = {key: data for key, _, data in splits}
    out = []
    for arm, expected in reference.items():
        counts = np.zeros(4)
        weighted = np.zeros(4)
        vocab = 5 if arm.endswith("_seen") or arm == "prototype" else 4
        for seed in plan["base_seeds"]:
            a, b = (predictions[arm, p][seed] for p in ("spread", "stratified"))
            for f, ((test, _, ra), (held, _, rb)) in enumerate(zip(a, b, strict=True)):
                key = f"{name}_{f}_{seed}_"
                np.testing.assert_array_equal(test, held)
                np.testing.assert_array_equal(test, lookup[key + "spread"][1])
                truth = y[test]
                parts = partition_hits(
                    truth, ra, rb, lookup[key + "spread"][vocab], lookup[key + "stratified"][vocab]
                )
                counts += parts.sum(0)
                weighted += (2 / (truth.sum(1) + ra.shape[1])) @ parts
        counts /= len(plan["base_seeds"])
        weighted /= len(y) * len(plan["base_seeds"])
        unique = weighted[0] - weighted[2]
        shared = weighted[1] - weighted[3]
        np.testing.assert_allclose(unique + shared, expected, rtol=0, atol=1e-12)
        out.append(
            {
                "cohort": name,
                "arm": arm,
                "spread_only_hits": counts[0],
                "stratified_only_hits": counts[2],
                "shared_spread_hits": counts[1],
                "shared_stratified_hits": counts[3],
                "exclusive_delta_f1": unique,
                "shared_delta_f1": shared,
                "total_delta_f1": expected,
            }
        )
    return out


def score_batch(y, rows):
    """Score one full set of out-of-fold predictions for a single method and draw."""
    n, _m = y.shape
    support = np.zeros_like(y, dtype=np.int16)
    pred = np.zeros_like(y, dtype=bool)
    used = np.zeros(n, int)
    for held, freq, rank in rows:
        np.add.at(used, held, 1)
        support[held] = freq
        pred[held[:, None], rank] = True
    require((used == 1).all(), "Each test plot must occur exactly once")
    require(not (pred & (support == 0)).any(), "Unexposed prediction")
    matches = pred & y
    cohort = y.sum(0)
    require(np.all(cohort > 0), "Empty recorded species")
    f1 = 2 * matches.sum(1) / (pred.sum(1) + y.sum(1))
    by_species = 2 * matches.sum(0) / (pred.sum(0) + cohort)
    freq_masks = (
        cohort <= 2,
        (cohort > 2) & (cohort < 10),
        cohort >= 10,
        (support > 0) & (support <= 2),
    )
    report = {
        "sample_f1": float(f1.mean()),
        "macro_f1": float(by_species.mean()),
        "hits": int(matches.sum()),
        "slots": int(pred.sum()),
        "species_hit": int(matches.any(0).sum()),
    }
    for key, mask in zip(BANDS, freq_masks, strict=True):
        records = y & mask
        report[key + "_hits"] = int((matches & mask).sum())
        report[key + "_occurrences"] = int(records.sum())
        report[key + "_available"] = int((records & (support > 0)).sum())
        report[key + "_calls"] = int((pred & mask).sum())
    require(
        sum(report[k + "_hits"] for k in BANDS[:3]) == report["hits"], "Frequency bands must add up"
    )
    return report, f1


def aggregate(name, plan, truth, groups, predictions):
    """Use only the contrasts fixed by the design and explicitly marked exploratory contrasts."""
    records, summary, stats = [], [], []
    scores = {}
    for (arm, policy), batches in predictions.items():
        draws = []
        for seed in plan["base_seeds"]:
            row, series = score_batch(truth, batches[seed])
            records.append({"cohort": name, "arm": arm, "policy": policy, "seed": seed, **row})
            draws.append(row)
            scores.setdefault((arm, policy), []).append(series)
        avg = {key: float(np.mean([r[key] for r in draws])) for key in draws[0]}
        overall = {"cohort": name, "arm": arm, "policy": policy, **avg}
        for band in BANDS:
            hits = avg[band + "_hits"]
            for field, denom in [
                ("recall", "occurrences"),
                ("conditional_recall", "available"),
                ("precision", "calls"),
            ]:
                total = avg[band + "_" + denom]
                overall[f"{band}_{field}"] = hits / total if total else None
        summary.append(overall)
    boot = PairedResampling(
        groups, len(plan["base_seeds"]), plan["bootstrap_draws"], plan["bootstrap_seeds"][name]
    )

    def compare(left, right):
        diff = np.array(scores[left]) - np.array(scores[right])
        vals = boot.contrast(diff, np.ones(len(groups)))
        primary = left == (plan["primary"], "spread") and right == (plan["primary"], "stratified")
        means = boot.pool(diff.mean(0))
        # The lower endpoint at .025 equals the one-sided .05/2 simultaneous bound.
        bound = vals["crossed_low"] if primary else None
        stats.append(
            {
                "cohort": name,
                "arm_a": left[0],
                "policy_a": left[1],
                "arm_b": right[0],
                "policy_b": right[1],
                "primary": primary,
                **{k: v for k, v in vals.items() if not k.startswith("family_")},
                "simultaneous_lower": bound,
                "passes_target": (vals["mean"] >= plan["target_gain"] and bound > 0)
                if primary
                else None,
                "groups_improved": int((means > 1e-14).sum()),
                "groups_tied": int((np.abs(means) <= 1e-14).sum()),
                "groups_worse": int((means < -1e-14).sum()),
            }
        )

    for arm in sorted({k[0] for k in scores}):
        compare((arm, "spread"), (arm, "stratified"))
    for policy in plan["policies"]:
        if ("frequency", policy) not in scores:
            for enc in plan["encoders"][1:]:
                compare((enc + "_frozen", policy), ("labels_frozen", policy))
            compare(("environment_teacher_frozen", policy), ("image_teacher_frozen", policy))
            continue
        for suffix in ("", "_seen"):
            compare(("distance" + suffix, policy), ("frequency" + suffix, policy))
        if (plan["primary"], policy) in scores:
            for enc in plan["encoders"]:
                compare((enc + "_tuned", policy), (enc + "_frozen", policy))
            for mode in ("_tuned", "_frozen"):
                for enc in plan["encoders"][1:]:
                    compare((enc + mode, policy), ("labels" + mode, policy))
                compare(("environment_teacher" + mode, policy), ("image_teacher" + mode, policy))
            for base in ("distance", "frequency"):
                compare((plan["primary"], policy), (base, policy))
                compare(("prototype", policy), (base + "_seen", policy))
    return records, summary, stats


def pool_predictions(splits, plan, make_rankings):
    """Use the declared split order, checking shape, exposure and exact fold coverage."""
    predictions = defaultdict(lambda: defaultdict(list))
    for key, k, data in splits:
        _, held, _, counts, core, seen = data
        _, _, seed, method = key.split("_")
        require(int(seed) in plan["base_seeds"] and method in plan["policies"], "Unknown split")
        for arm, rank in make_rankings(key, k, data).items():
            allowed = seen if arm.endswith("_seen") or arm == "prototype" else core
            check_ranking(rank, held, allowed, k)
            predictions[arm, method][int(seed)].append((held, counts, rank))
    return predictions
