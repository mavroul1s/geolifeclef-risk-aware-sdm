"""Paired, conditional field diagnostics for the verified user run. No model fitting."""

import argparse

import numpy as np
from build_geolifeclef_fewshot import FIELD_PACKAGES, field_package
from run_geolifeclef_distillation_field import field_plans
from run_geolifeclef_fewshot import ARMS, BINS, arrays, file_digest
from scipy.stats import t as student_t
from verify_geolifeclef_fewshot_user import BASE, RECEIPT, persist, verify

OUT = RECEIPT.with_name("field_v1_diagnostics.json")
RARITY = RECEIPT.with_name("field_v1_rarity.json")
THRESHOLDS = RECEIPT.with_name("field_v1_thresholds.json")
SEEDS = {"ausplots": 20261229, "neon": 20261230}
DRAWS = 100_000
PRIMARY = ("expanded", "prototype", "hybrid")
PAIRS = {arm: (arm, "baseline") for arm in ARMS if arm != "baseline"}
PAIRS.update(
    hybrid_vs_frequency=("hybrid", "hybrid_frequency"),
    expanded_vs_restricted=("expanded", "expanded_restricted"),
)


def interval(values, tail=0.025):
    return np.quantile(values, [tail, 1 - tail]).tolist()


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    corrected = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    return np.minimum(1, corrected[np.argsort(order)])


class Cluster:
    """Resample whole groups, pooling all included plots with multiplicity."""

    def __init__(self, groups, seed, draws=DRAWS):
        ids, self.g, self.n = np.unique(groups, return_inverse=True, return_counts=True)
        self.G = len(ids)
        if self.G < 2:
            raise ValueError("Multiple geographic groups required")
        self.boot = (
            np.random.default_rng(seed)
            .multinomial(self.G, np.full(self.G, 1 / self.G), size=draws)
            .astype(float)
        )
        self.size = self.boot @ self.n

    def pool(self, values):
        return np.bincount(self.g, weights=values, minlength=self.G)

    def estimate(self, values):
        return self.boot @ self.pool(values) / self.size

    def ratio(self, top, bottom):
        if not bottom.sum():
            return {"point": None, "ci95": None, "undefined_draws": len(self.boot)}
        denominator = self.boot @ self.pool(bottom)
        valid = denominator > 0
        samples = (self.boot @ self.pool(top))[valid] / denominator[valid]
        return {
            "point": float(top.sum() / bottom.sum()),
            "ci95": interval(samples),
            "undefined_draws": int((~valid).sum()),
        }

    def contrast(self, delta, folds, primary):
        # Rows are seeds. Paired average within each plot before any resampling.
        value = delta.mean(0)
        mean = float(value.mean())
        total = self.pool(value)
        delete = (total.sum() - total) / (self.n.sum() - self.n)
        samples = (self.boot @ total) / self.size
        stats = {
            "mean": mean,
            "ci95": interval(samples),
            "equal_group_mean": float((total / self.n).mean()),
            "leave_group_out_range": [float(delete.min()), float(delete.max())],
            "seed_means": delta.mean(1).tolist(),
            "fold_means": [float(value[folds == f].mean()) for f in np.unique(folds)],
            "seed_by_fold": [delta[:, folds == f].mean(1).tolist() for f in np.unique(folds)],
            "plots_win_tie_loss": [
                int((value > 1e-14).sum()),
                int((np.abs(value) <= 1e-14).sum()),
                int((value < -1e-14).sum()),
            ],
        }
        if primary:
            # Added sensitivity only. The original decision uses the notebook's one-sided bounds.
            stats["bonferroni_two_sided_ci95"] = interval(samples, 0.05 / 12)
            se = np.sqrt(self.G / (self.G - 1) * np.sum((total - self.n * mean) ** 2)) / len(value)
            if se <= 0:
                raise ValueError("Degenerate variance for primary comparison")
            stats.update(
                cluster_se=float(se),
                approx_two_sided_p=float(2 * student_t.sf(abs(mean / se), self.G - 1)),
            )
        return stats, samples


def strata(count, spread):
    """These mutually exclusive strata depend on training plots within each fold."""
    coarse = np.select([count == 0, count <= 2, spread == 1, count < 10], [0, 1, 2, 3], 4)
    masks = {key: coarse == k for k, key in enumerate(BINS)}
    masks.update(
        singleton=count == 1,
        double_one_group=(count == 2) & (spread == 1),
        double_two_groups=(count == 2) & (spread == 2),
        one_group_3_to_9=(count >= 3) & (count < 10) & (spread == 1),
        one_group_ge10=(count >= 10) & (spread == 1),
        excluded_seen=(count > 0) & (coarse < 3),
    )
    return masks


def data_for(name, bundle, receipt, policy, inputs, package):
    config = receipt["config"]
    _, y, unknown, folds, groups, provider = arrays(
        package / f"{name}.npz", inputs["cohorts"][name]["array_sha256"], config["folds"]
    )
    if any(len(np.unique(folds[groups == g])) != 1 for g in np.unique(groups)):
        raise ValueError("A geographic group crosses folds")
    if np.any(y & unknown):
        raise ValueError("Confirmed and unresolved masks overlap")
    counts, spreads = np.zeros_like(y, dtype=int), np.zeros_like(y, dtype=int)
    k = np.zeros(len(y), dtype=int)
    pred = {a: np.zeros((len(config["seeds"]), *y.shape), dtype=bool) for a in ARMS}
    profiles = []
    for f, (test, choices) in enumerate(field_plans(y, folds, groups, config, policy)):
        train, core, size = choices["half"]
        support = y[train]
        region = groups[train]
        if len(train) != (len(y) - len(test)) // 2 or np.intersect1d(region, groups[test]).size:
            raise ValueError("Adaptation subset violates the spatial or half-budget contract")
        freq = support.sum(0)
        geo = np.sum([support[region == g].any(0) for g in np.unique(region)], axis=0)
        np.testing.assert_array_equal(core, np.flatnonzero((freq >= 3) & (geo >= 2)))
        counts[test], spreads[test], k[test] = freq, geo, size
        profiles.append((test, support))
        for j, seed in enumerate(config["seeds"]):
            for a in ARMS:
                matrix = bundle[f"{name}_{f}_{seed}_{a}"]
                pred[a][j, test[:, None], matrix] = True
    for p in pred.values():
        np.testing.assert_array_equal(p.sum(2), np.broadcast_to(k, p.shape[:2]))
    return y, unknown, groups, folds, provider, k, pred, strata(counts, spreads), profiles


def aligned_expectation(y, groups):
    """Expected confirmed matches per selected entry under within-block list reassignment."""
    expected = np.empty_like(y, dtype=float)
    for group in np.unique(groups):
        block = groups == group
        expected[block] = y[block].mean(0)
    return expected


def profile_check(y, profiles, pred):
    # A singleton prototype equals its one supporting plot's direction. Species sharing
    # that plot have identical scores, so an index tie-break may affect recovery.
    result = {}
    for a in ("prototype", "hybrid"):
        opportunities = shared = slots = tied_slots = split_slots = hits = randomized = 0.0
        for test, support in profiles:
            single = np.flatnonzero(support.sum(0) == 1)
            key = support[:, single].argmax(0)
            for i in np.unique(key):
                cols = single[key == i]
                selected = pred[a][:, test][:, :, cols]
                truth = y[np.ix_(test, cols)]
                opportunities += truth.sum()
                shared += truth.sum() if len(cols) > 1 else 0
                taken = selected.sum(2)
                slots += taken.sum()
                hits += (selected & truth).sum()
                randomized += (taken * truth.mean(1)).sum()
                if len(cols) > 1:
                    tied_slots += taken.sum()
                    split_slots += taken[taken < len(cols)].sum()
                    if np.any(selected[:, :, 1:] & ~selected[:, :, :-1]):
                        raise ValueError("The reported ordering breaks a shared singleton profile")
        result[a] = {
            "confirmed_singleton_occurrences": int(opportunities),
            "confirmed_with_shared_profile": int(shared),
            "mean_slots": slots / len(pred[a]),
            "mean_slots_in_shared_profiles": tied_slots / len(pred[a]),
            "mean_slots_in_partly_selected_profiles": split_slots / len(pred[a]),
            "mean_hits": hits / len(pred[a]),
            "uniform_tie_expected_hits": randomized / len(pred[a]),
        }
    return result


def support_summary(truth, selected, matched, cluster):
    # selected and matched are per-plot totals, already averaged across training seeds.
    observed = truth.sum(1)
    group_hits = cluster.pool(matched)
    return {
        "observed": int(observed.sum()),
        "distinct_confirmed_taxa": int(truth.any(0).sum()),
        "mean_hits": float(matched.sum()),
        "mean_predictions": float(selected.sum()),
        "recall": cluster.ratio(matched, observed),
        "precision": cluster.ratio(matched, selected),
        "groups_observed": int(np.count_nonzero(cluster.pool(observed))),
        "groups_with_hits_in_either_seed": int(np.count_nonzero(group_hits)),
        "top_group_fraction_of_hits": float(group_hits.max() / group_hits.sum())
        if group_hits.sum()
        else None,
    }


def alignment(y, selected, expected_group, expected_fold, cluster):
    """Compare local matches to two exact expectations, without a causal test."""
    real = (selected * y).sum(1)
    local = (selected * expected_group).sum(1)
    regional = (selected * expected_fold).sum(1)
    multiple = cluster.n[cluster.g] >= 2
    excess = real - local
    return {
        "mean_hits": float(real.sum()),
        "within_fold_expected": float(regional.sum()),
        "within_group_expected": float(local.sum()),
        "within_group_excess_per_100_plots": float(100 * excess.mean()),
        "within_group_excess_ci95_per_100_plots": interval(cluster.estimate(excess * 100)),
        "non_singleton_plots": int(multiple.sum()),
        "non_singleton_hits": float(real[multiple].sum()),
        "non_singleton_expected": float(local[multiple].sum()),
    }


def rarity_summary(y, groups, masks, pred, cl):
    """Retrospective rarity on the entire cohort. Never passed to training or ranking."""
    prevalence = y.sum(0)
    if not np.all(prevalence):
        raise ValueError("The fixed vocabulary contains unrecorded taxa")
    spread = np.sum([y[groups == g].any(0) for g in np.unique(groups)], axis=0)
    rare = masks["one_or_two"]
    eligible = masks["supported_lt10"] | masks["common_ge10"]
    result = {}
    for band, choose in (
        ("one", prevalence == 1),
        ("two", prevalence == 2),
        ("3_to_9", (prevalence >= 3) & (prevalence < 10)),
        ("ge10", prevalence >= 10),
    ):
        truth = y & choose
        if not truth.any():
            continue
        seen = truth & ~masks["unseen"]
        limited = truth & rare
        counts = {
            "taxa": int(choose.sum()),
            "occurrences": int(truth.sum()),
            "taxa_in_one_geographic_group": int((choose & (spread == 1)).sum()),
            "taxa_seen_in_training_at_least_once_at_a_positive_test_plot": int(seen.any(0).sum()),
            "occurrences_in_baseline_vocabulary": int((truth & eligible).sum()),
            "occurrences_seen_in_training": int(seen.sum()),
            "occurrences_with_1_to_2": int(limited.sum()),
        }
        if (spread[choose] == 1).any() and seen[:, spread == 1].any():
            raise ValueError("Geographically confined taxa cannot be recovered across groups")
        for a, p in pred.items():
            hits = p & truth
            counts[a] = {
                "mean_hits": float(hits.sum() / len(p)),
                "hits_by_seed": hits.sum((1, 2)).tolist(),
                "distinct_taxa_hit_by_seed": hits.any(1).sum(1).tolist(),
                "recall": float(hits.sum() / len(p) / truth.sum()),
                "mean_hits_from_1_to_2": float((hits & rare).sum() / len(p)),
                "mean_predictions": float(p[:, :, choose].sum() / len(p)),
                "macro_f1_by_seed": (
                    2 * hits.sum(1)[:, choose] / (p.sum(1)[:, choose] + prevalence[choose])
                )
                .mean(1)
                .tolist(),
            }
        result[band] = counts
    contrasts = {}
    for left, right in (("prototype", "expanded"), ("hybrid", "expanded"), ("prototype", "hybrid")):
        contrast = {}
        for key in ("one_or_two", "one_group_ge3", "supported_lt10", "common_ge10"):
            truth = y & masks[key]
            diff = (pred[left] & truth).sum(2) - (pred[right] & truth).sum(2)
            contrast[key] = cl.ratio(diff.mean(0), truth.sum(1))
        contrasts[left + "_vs_" + right] = contrast
    for a, p in pred.items():
        np.testing.assert_equal(
            sum(r[a]["mean_hits_from_1_to_2"] for r in result.values()),
            float((p & y & rare).sum() / len(p)),
        )
        np.testing.assert_allclose(
            sum(r["taxa"] * np.asarray(r[a]["macro_f1_by_seed"]) for r in result.values())
            / y.shape[1],
            (2 * (p & y).sum(1) / (p.sum(1) + prevalence)).mean(1),
            atol=1e-12,
            rtol=0,
        )
    return {
        "by_full_cohort_frequency": result,
        "paired_recall_differences_by_training_support": contrasts,
    }


def threshold_sensitivity(y, masks, pred, cl):
    """Keep the original sample's frequency labels fixed during group resampling."""
    counts = y.sum(0)
    limited = y & masks["one_or_two"]
    out = {}
    for limit in (2, 5, 9):
        subset = counts <= limit
        positive = y & subset
        observed = positive.sum(1)
        exposed = (positive & ~masks["unseen"]).sum(1)
        low_support = (limited & subset).sum(1)
        row = {
            "taxa": int(subset.sum()),
            "occurrences": int(observed.sum()),
            "exposed_occurrences": int(exposed.sum()),
            "low_support_occurrences": int(low_support.sum()),
            "exposed_share": cl.ratio(exposed, observed),
            "share_of_all_low_support_occurrences": cl.ratio(low_support, limited.sum(1)),
        }
        for a, p in pred.items():
            hits = (p & positive).sum(2).mean(0)
            low_hits = (p & limited).sum(2).mean(0)
            low_sub = (p & limited & subset).sum(2).mean(0)
            if np.any(hits > exposed):
                raise ValueError("Hit outside the expandable vocabulary")
            row[a] = {
                "mean_hits": float(hits.sum()),
                "recall": cl.ratio(hits, observed),
                "recall_when_exposed": cl.ratio(hits, exposed),
                "mean_hits_with_low_support": float(low_sub.sum()),
                "share_of_all_low_support_hits": cl.ratio(low_sub, low_hits),
                "groups_with_hits": int(np.count_nonzero(cl.pool(hits))),
            }
        out[str(limit)] = row
    return out


def cohort(name, archive, receipt, package, inputs, policy):
    y, unknown, groups, folds, providers, k, pred, masks, profiles = data_for(
        name, archive, receipt, policy, inputs, package
    )
    cl = Cluster(groups, SEEDS[name])
    expected_group = aligned_expectation(y, groups)
    expected_fold = aligned_expectation(y, folds)
    confirmed = y.sum(1)
    weights = 2 / (confirmed + k)
    base = pred["baseline"]
    arms, scores, masked = {}, {}, {}
    total = int(confirmed.sum())
    full = receipt["cohorts"][name]["metrics"]
    for a, p in pred.items():
        matches = p & y
        scores[a] = weights * matches.sum(2)
        masked[a] = 2 * matches.sum(2) / (confirmed + k - (p & unknown).sum(2))
        np.testing.assert_allclose(
            scores[a].mean(1), full[a]["sample_f1_by_seed"], atol=1e-12, rtol=0
        )
        info = {}
        for band, mask in masks.items():
            truth = y & mask
            hits = matches & mask
            selected = p & mask
            count = hits.sum(2).mean(0)
            n = selected.sum(2).mean(0)
            s = support_summary(truth, n, count, cl)
            by_species = truth.sum(0)
            positive = by_species > 0
            s["macro_recall_observed_taxa"] = (
                float((hits.sum(1)[:, positive] / by_species[positive]).mean())
                if positive.any()
                else None
            )
            s["distinct_taxa_hit_by_seed"] = hits.any(1).sum(1).tolist()
            s["hits_by_seed"] = hits.sum((1, 2)).tolist()
            s["mean_additions"] = float((hits & ~base).sum() / len(p))
            s["mean_removals"] = float((base & truth & ~p).sum() / len(p))
            prior = (base & truth).sum(2).mean(0)
            diff = count - prior
            s["delta_f1_contribution"] = float((weights * diff).mean())
            s["recall_difference"] = cl.ratio(diff, truth.sum(1))
            s["mean_unresolved_predictions"] = float((selected & unknown).sum() / len(p))
            if band in BINS:
                ref = full[a]["strata"][band]
                for field in ("observed", "mean_hits", "mean_predictions"):
                    if ref[field] != s[field]:
                        raise ValueError(f"{name}/{a}/{band} disagrees with primary export")
                np.testing.assert_allclose(s["recall"]["point"], ref["recall"], atol=1e-12)
            if band in ("one_or_two", "one_group_ge3", "excluded_seen") and n.sum():
                s["list_reassignment"] = alignment(
                    y, selected.mean(0), expected_group, expected_fold, cl
                )
            info[band] = s
        if sum(info[b]["observed"] for b in BINS) != total:
            raise ValueError("Coverage partition is incomplete")
        for key, target in [
            ("mean_additions", "mean_new_hits"),
            ("mean_removals", "mean_lost_hits"),
        ]:
            np.testing.assert_equal(sum(info[b][key] for b in BINS), full[a][target])
        np.testing.assert_allclose(
            sum(info[b]["delta_f1_contribution"] for b in BINS),
            (scores[a] - scores["baseline"]).mean(),
            atol=1e-12,
            rtol=0,
        )
        macro = 2 * matches.sum(1) / (y.sum(0) + p.sum(1))
        np.testing.assert_allclose(macro.mean(), full[a]["macro_f1"], rtol=0, atol=1e-12)
        arms[a] = {
            "sample_f1": full[a]["sample_f1"],
            "sample_f1_ci95": interval(cl.estimate(scores[a].mean(0))),
            "macro_f1_by_seed": macro.mean(1).tolist(),
            "macro_f1": float(macro.mean()),
            "species_hit_by_seed": matches.any(1).sum(1).tolist(),
            "bands": info,
            "masked_precision_sample_f1": float(masked[a].mean()),
            "mean_predictions": int(k.sum()),
            "mean_hits": float(matches.sum() / len(p)),
            "unresolved_fraction_of_unmatched": float((p & unknown).sum() / (p & ~y).sum()),
        }
    comparisons, three_draws = {}, None
    for key, (a, b) in PAIRS.items():
        delta = scores[a] - scores[b]
        s, draws = cl.contrast(delta, folds, key in PRIMARY)
        if key == "three_plots":
            three_draws = draws
        if key in PRIMARY:
            np.testing.assert_allclose(
                s["mean"], full[a]["paired_vs_baseline"]["mean_gain"], atol=1e-12
            )
            s["planned_lower"] = full[a]["paired_vs_baseline"]["simultaneous_lower_bound"]
        s["masked_precision_delta"] = float((masked[a] - masked[b]).mean())
        s["by_provider_code"] = {
            str(code): {
                "plots": int((providers == code).sum()),
                "delta": float(delta[:, providers == code].mean()),
            }
            for code in np.unique(providers)
        }
        comparisons[key] = s

    # For equal-length lists, each gained hit contributes exactly 2/(K + recorded richness).
    # Holding the expanded classifier fixed isolates the last decoding change.
    trades = {}
    for key, a, b in [
        ("hybrid", "hybrid", "baseline"),
        ("hybrid_frequency", "hybrid_frequency", "baseline"),
        ("expanded_vs_restricted", "expanded", "expanded_restricted"),
    ]:
        added, removed = pred[a] & ~pred[b], pred[b] & ~pred[a]
        np.testing.assert_array_equal(added.sum(2), removed.sum(2))
        np.testing.assert_array_equal(added, pred[a] & masks["excluded_seen"])
        added_hits = (added & y).sum(2).mean(0)
        removed_hits = (removed & y).sum(2).mean(0)
        slots = added.sum(2).mean(0)
        trades[key] = {
            "mean_slots": float(slots.sum()),
            "mean_added_hits": float(added_hits.sum()),
            "mean_removed_hits": float(removed_hits.sum()),
            "added_precision": cl.ratio(added_hits, slots),
            "removed_precision": cl.ratio(removed_hits, slots),
            "difference_in_precision": cl.ratio(added_hits - removed_hits, slots),
            "delta_from_added": float((added_hits * weights).mean()),
            "delta_from_removed": -float((removed_hits * weights).mean()),
        }
        np.testing.assert_allclose(
            (added_hits - removed_hits) * weights,
            (scores[a] - scores[b]).mean(0),
            rtol=0,
            atol=1e-12,
        )
    coverage = {}
    for a, mask in (
        ("baseline", masks["supported_lt10"] | masks["common_ge10"]),
        ("three_plots", ~(masks["unseen"] | masks["one_or_two"])),
        ("expanded", ~masks["unseen"]),
    ):
        available = (y & mask).sum(1)
        coverage[a] = {
            "confirmed_in_vocabulary": int(available.sum()),
            "occurrence_share": float(available.sum() / total),
            "oracle_sample_f1": float((np.minimum(available, k) * weights).mean()),
        }
    singleton = profile_check(y, profiles, pred)
    for a, r in singleton.items():
        np.testing.assert_equal(r["mean_hits"], arms[a]["bands"]["singleton"]["mean_hits"])
    out = {
        "plots": len(y),
        "species": y.shape[1],
        "occurrences": total,
        "groups": cl.G,
        "effective_group_count_by_size": float(len(y) ** 2 / (cl.n @ cl.n)),
        "largest_group": int(cl.n.max()),
        "singleton_groups": int((cl.n == 1).sum()),
        "coverage": coverage,
        "arms": arms,
        "comparisons": comparisons,
        "exchanges": trades,
        "singleton_profile_check": singleton,
    }
    return (
        out,
        three_draws,
        rarity_summary(y, groups, masks, pred, cl),
        threshold_sensitivity(y, masks, pred, cl),
    )


def analyze():
    receipt = verify()
    persist(RECEIPT, receipt, False)
    if tuple(receipt["config"]["primary_candidates"]) != PRIMARY:
        raise ValueError("Unexpected comparison family")
    package = FIELD_PACKAGES["nmavros"]
    inputs, policy, *_ = field_package(receipt["config"], package=package)
    results, three, rarity, limits = {}, {}, {}, {}
    with np.load(BASE / "fewshot_ranks.npz", allow_pickle=False) as archive:
        for name in SEEDS:
            results[name], three[name], rarity[name], limits[name] = cohort(
                name, archive, receipt, package, inputs, policy
            )
    primary = [value["comparisons"][arm] for value in results.values() for arm in PRIMARY]
    for row, p in zip(primary, holm([row["approx_two_sided_p"] for row in primary]), strict=True):
        row["holm_six_p"] = float(p)
    difference = (
        results["ausplots"]["comparisons"]["three_plots"]["mean"]
        - results["neon"]["comparisons"]["three_plots"]["mean"]
    )
    diagnostics = {
        "role": "exploratory_conditional_on_fitted_models",
        "receipt_sha256": file_digest(RECEIPT),
        "additional_group_bootstrap_draws": DRAWS,
        "seeds": SEEDS,
        "cohorts": results,
        "three_plots_difference_ausplots_minus_neon": {
            "mean": difference,
            "ci95": interval(three["ausplots"] - three["neon"]),
        },
    }
    extra = {"role": "posthoc_scoring_only", "receipt_sha256": file_digest(RECEIPT)}
    return diagnostics, dict(extra, cohorts=rarity), dict(extra, cohorts=limits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result, rarity, limits = analyze()
    persist(OUT, result, args.write)
    persist(RARITY, rarity, args.write)
    persist(THRESHOLDS, limits, args.write)
    print("Verified", OUT, RARITY, THRESHOLDS)
