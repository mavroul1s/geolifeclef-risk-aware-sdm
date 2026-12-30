"""Experiment 5A. Replay paired model-by-allocation contrasts on CPU without refitting."""

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from audit_geolifeclef_sampling_transfer import check_numbers
from build_geolifeclef_neon_area import prepare as prepare_neon
from prepare_geolifeclef_neon_area import BASE as NEON, ROOT, save
from prepare_geolifeclef_nwca import BASE as NWCA, SEAL, prepare as prepare_nwca, read_role
from run_geolifeclef_sampling import PairedResampling, as_csv, checked, file_digest, require
from score_geolifeclef_nwca import per_site
from score_geolifeclef_sampling_transfer import check_ranking, controls, distances
from validate_geolifeclef_neon_area import REF2B

STUDY = "geolifeclef_area_interaction_v1"
CONFIG = ROOT / f"configs/{STUDY}.json"
PROTOCOL = ROOT / f"docs/{STUDY}.md"
OUT = ROOT / "results/geolifeclef_area_interaction"
CELLS = ("distance_wide", "distance_dense", "supervised_wide", "supervised_dense")


def replay_neon(receipt):
    plan, _, _, images, truth, fold, groups, _, splits = prepare_neon()
    require(plan["design_sha256"] == receipt["design_sha256"], "NEON design mismatch")
    old = checked(REF2B, plan["reference_2b_sha256"])
    config = checked(ROOT / "configs/geolifeclef_sampling_transfer_v1.json", old["config_sha256"])
    km, _ = distances("neon", images, fold, groups, config)
    path = NEON / "field_kaggle_output/neon_area_ranks.npz"
    require(
        file_digest(path) == receipt["remote"]["files_sha256"][path.name],
        "Unexpected NEON rankings",
    )

    def blocks():
        with np.load(path, allow_pickle=False) as archive:
            for key, k, (train, test, y, core, _, digest) in splits:
                f, seed, arm = key.split("_")
                np.testing.assert_array_equal(test, np.flatnonzero(fold == int(f)))
                labels = np.zeros_like(truth)
                labels[train] = y
                support = y.sum(0)
                data = (train, test, digest, support, core, np.flatnonzero(support))
                geo = controls(labels, km, data, k, plan["geo_bandwidth_km"])["distance"]
                neural = archive[key + ("_equal" if arm == "dense" else "_once")]
                yield int(seed), arm, test, k, core, geo, neural

    return plan, truth, groups, blocks()


def replay_nwca(receipt):
    seal = checked(SEAL, receipt["prediction_lock_sha256"])
    plan, _, _, _, groups, adapt, _, ids, jobs = prepare_nwca()
    require(
        plan["design_sha256"] == seal["design_sha256"] and plan["fixed_k"] == seal["fixed_k"],
        "NWCA design mismatch",
    )
    path = NWCA / "locked_predictions.npz"
    require(file_digest(path) == seal["predictions_sha256"], "Unexpected NWCA predictions")
    bits, counts = read_role("test")
    require(counts == receipt["test_inventory"], "NWCA target mismatch")
    held = np.flatnonzero(~adapt)

    def blocks():
        with np.load(path, allow_pickle=False) as archive:
            for key, (_, test, _, core, _, _) in jobs.items():
                np.testing.assert_array_equal(test, held)
                seed, arm = key.split("_")
                yield (
                    int(seed),
                    arm,
                    np.arange(len(test)),
                    plan["fixed_k"],
                    ids[core],
                    archive[key + "_distance"],
                    archive[key + "_supervised"],
                )

    return plan, bits > 0, groups[held], blocks()


def reference_draws(table, name):
    """Align the same four conditions by allocation seed, never by file order."""
    if name == "NEON":
        table = table.rename(columns={"arm": "method", "allocation": "arm"})
        table = table.loc[~((table.method == "supervised") & (table.arm == "dense"))].copy()
        table.loc[table.method == "supervised_matched", "method"] = "supervised"
    picked = table[table.method.isin(["distance", "supervised"])]
    return picked.set_index(["seed", "method", "arm"], verify_integrity=True).sort_index()


def paired_scores(truth, blocks, ref):
    seeds = np.unique(ref.index.get_level_values("seed"))
    order = {s: i for i, s in enumerate(seeds)}
    require(len(ref) == 4 * len(seeds), "Missing reference cell")
    shape = (len(seeds), len(truth))
    scores = {c: np.full(shape, np.nan) for c in CELLS}
    hits = {c: np.zeros(len(seeds), int) for c in CELLS}
    budget = np.zeros(shape, int)
    for seed, arm, test, k, core, geo, neural in blocks:
        i = order[seed]
        require(
            arm in ("wide", "dense")
            and len(np.unique(test)) == len(test)
            and np.all((test >= 0) & (test < len(truth))),
            "Invalid site index",
        )
        require(
            ((budget[i, test] == 0) | (budget[i, test] == k)).all(), "Unmatched prediction length"
        )
        budget[i, test] = k
        for method, rank in [("distance", geo), ("supervised", neural)]:
            check_ranking(rank, test, core, k)
            name = method + "_" + arm
            require(np.isnan(scores[name][i, test]).all(), "Duplicate site in draw")
            v, correct = per_site(truth[test], rank)
            scores[name][i, test] = v
            hits[name][i] += correct.sum()
    for c, values in scores.items():
        require(np.isfinite(values).all(), "Incomplete paired site scores")
        method, arm = c.split("_")
        rows = ref.xs((method, arm), level=("method", "arm")).loc[seeds]
        np.testing.assert_allclose(values.mean(1), rows.sample_f1, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(hits[c], rows.hits)
    return seeds, scores


def contrasts(scores):
    """Positive interaction favors the increase in distance F1."""
    dw, dd, sw, sd = [scores[c] for c in CELLS]
    require(
        dw.ndim == 2 and all(x.shape == dw.shape for x in (dd, sw, sd)), "Mismatched paired cells"
    )
    out = {
        "distance_gain": dw - dd,
        "supervised_gain": sw - sd,
        "wide_gap": dw - sw,
        "dense_gap": dd - sd,
    }
    out["interaction"] = out["distance_gain"] - out["supervised_gain"]
    np.testing.assert_allclose(
        out["interaction"], out["wide_gap"] - out["dense_gap"], rtol=0, atol=1e-14
    )
    return out


def crossed(boot, delta):
    # Reuse exactly the same group and draw counts across all matched cells.
    totals = np.stack([boot.pool(row) for row in delta])
    counts = boot.pool(np.ones(delta.shape[1]))
    return np.einsum("ij,ij->i", boot.ws @ totals, boot.wg) / (boot.wg @ counts)


def independent_replay(groups, delta, draws, seed):
    """Second calculation, aggregating geographic groups first and then draws."""
    membership = (groups[:, None] == np.unique(groups)[None, :]).astype(float)
    g = membership.shape[1]
    s = len(delta)
    gen = np.random.default_rng(seed)
    wg = gen.multinomial(g, [1 / g] * g, size=draws)
    ws = gen.multinomial(s, [1 / s] * s, size=draws)
    group_site_totals = membership.T @ delta.T
    pooled = (wg @ group_site_totals) / (wg @ membership.sum(0))[:, None]
    return (pooled * ws).sum(1) / s


def limits(reps, alpha):
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def effect(name, mean, reps, config):
    alpha = config["alpha"]
    lo, hi = limits(reps, alpha)
    low, high = limits(reps, alpha / len(config["family"]))
    return {
        "contrast": name,
        "mean": float(mean),
        "low": lo,
        "high": hi,
        "family_low": low,
        "family_high": high,
    }


def sensitivity(delta, groups):
    per_site_mean = delta.mean(0)
    _, idx = np.unique(groups, return_inverse=True)
    totals = np.bincount(idx, weights=per_site_mean)
    sizes = np.bincount(idx)
    require(len(totals) > 1 and len(delta) > 1, "Insufficient independent units")
    group_out = (totals.sum() - totals) / (len(groups) - sizes)
    by_draw = delta.mean(1)
    draw_out = (by_draw.sum() - by_draw) / (len(by_draw) - 1)

    def signs(x):
        return {
            "positive": int((x > 1e-14).sum()),
            "negative": int((x < -1e-14).sum()),
            "ties": int((abs(x) <= 1e-14).sum()),
        }

    return {
        "group_signs": signs(totals / sizes),
        "draw_signs": signs(by_draw),
        "equal_group_mean": float(np.mean(totals / sizes)),
        "omit_one_group_range": [float(group_out.min()), float(group_out.max())],
        "omit_one_draw_range": [float(draw_out.min()), float(draw_out.max())],
    }


def cohort(name, config):
    spec = config["cohorts"][name]
    folder = ROOT / "results" / spec["directory"]
    receipt = checked(folder / "field_v1.json", spec["receipt_sha256"])
    require(receipt["study"] == spec["directory"] + "_v1", "Wrong source study")

    def table(filename):
        path = folder / filename
        require(file_digest(path) == receipt["tables"][filename], "Changed published table")
        return pd.read_csv(path)

    ref = reference_draws(table("field_draws.csv"), name)
    previous = table("field_comparisons.csv").set_index("contrast", verify_integrity=True)
    plan, truth, groups, blocks = (replay_neon if name == "NEON" else replay_nwca)(receipt)
    draws, seed = config["bootstrap_draws"], spec["bootstrap_seed"]
    require(
        plan["config_sha256"] == receipt["config_sha256"]
        and plan["protocol_sha256"] == receipt["protocol_sha256"]
        and plan["bootstrap_seed"] == seed
        and plan["bootstrap_draws"] == receipt["bootstrap_draws"] == draws
        and len(truth) == len(groups) == spec["sites"]
        and len(np.unique(groups)) == spec["groups"]
        and plan["geo_bandwidth_km"] == 100,
        "Cohort or sampling contract changed",
    )
    seeds, scores = paired_scores(truth, blocks, ref)
    require(len(seeds) == spec["draws"] == receipt["paired_draws"], "Draw count mismatch")
    values = contrasts(scores)
    boot = PairedResampling(groups, len(seeds), draws, seed)
    summary = {}
    reps = {}
    for metric, delta in values.items():
        reps[metric] = crossed(boot, delta)
        lo, hi = limits(reps[metric], config["alpha"])
        summary[metric] = {"mean": float(delta.mean()), "low": lo, "high": hi}
        if metric.endswith("_gain"):
            key = metric.split("_")[0] + "_wide_minus_dense"
            if name == "NEON" and metric == "supervised_gain":
                key += "_matched"
            check_numbers(
                {"mean": delta.mean(), "crossed_low": lo, "crossed_high": hi}, previous.loc[key]
            )
    independent = independent_replay(groups, values["wide_gap"] - values["dense_gap"], draws, seed)
    for difference in [
        independent,
        reps["distance_gain"] - reps["supervised_gain"],
        reps["wide_gap"] - reps["dense_gap"],
    ]:
        np.testing.assert_allclose(reps["interaction"], difference, atol=1e-12, rtol=0)
    rows = [
        {
            "cohort": name,
            "seed": int(s),
            **{key: float(v[i].mean()) for key, v in {**scores, **values}.items()},
        }
        for i, s in enumerate(seeds)
    ]
    detail = {
        "field_sha256": spec["receipt_sha256"],
        "sites": len(groups),
        "groups": boot.G,
        "draws": len(seeds),
        "scored_lists": 4 * len(groups) * len(seeds),
        "matched_published_rows": len(ref),
        "reference_gain_intervals_checked": 2,
        "crossed_replicates_replayed": draws,
        "components": {k: v for k, v in summary.items() if k != "interaction"},
        "sensitivity": sensitivity(values["interaction"], groups),
    }
    return rows, detail, summary["interaction"]["mean"], reps["interaction"]


def analyze(write):
    cfg = json.loads(CONFIG.read_text())
    require(
        cfg["family"] == ["NEON", "NWCA", "NWCA_minus_NEON"]
        and cfg["adjustment"] == "bonferroni"
        and cfg["method_order"] == ["distance", "supervised"]
        and cfg["allocation_order"] == ["wide", "dense"]
        and cfg["alpha"] == 0.05
        and cfg["bootstrap_draws"] == 50000,
        "Unexpected contrast plan",
    )
    require(
        cfg["cohorts"]["NEON"]["bootstrap_seed"] != cfg["cohorts"]["NWCA"]["bootstrap_seed"],
        "Cross-study samples must be independent",
    )
    details, means, replicates = {}, {}, {}
    paired = []
    for name in ("NEON", "NWCA"):
        rows, details[name], means[name], replicates[name] = cohort(name, cfg)
        paired.extend(rows)
    for stats in (means, replicates):
        stats["NWCA_minus_NEON"] = stats["NWCA"] - stats["NEON"]
    effects = [effect(name, means[name], replicates[name], cfg) for name in cfg["family"]]
    result = {
        "study": STUDY,
        "role": cfg["role"],
        "config_sha256": file_digest(CONFIG),
        "protocol_sha256": file_digest(PROTOCOL),
        "new_fits": 0,
        "cohorts": details,
        "tables": {},
    }
    for path, table in [("paired_draws_v1.csv", paired), ("effects_v1.csv", effects)]:
        text = as_csv(table)
        save(OUT / path, text, write)
        result["tables"][path] = hashlib.sha256(text.encode()).hexdigest()
    save(OUT / "analysis_v1.json", json.dumps(result, indent=2, allow_nan=False) + "\n", write)
    print(as_csv(effects))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    analyze(p.parse_args().write)
