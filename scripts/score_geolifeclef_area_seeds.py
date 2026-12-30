"""Score all five training seeds on aligned sites. The unit of analysis remains a site."""

import argparse
import hashlib

import numpy as np
import pandas as pd
from analyze_geolifeclef_area_interaction import (
    crossed,
    independent_replay,
    limits,
    paired_scores,
    reference_draws,
    replay_neon,
    replay_nwca,
)
from build_geolifeclef_area_seeds import (
    CONFIG,
    OUT,
    REF,
    ROOT,
    checked,
    file_digest,
    neon_prepare,
    record,
    save,
    wet_prepare,
)
from run_geolifeclef_sampling import PairedResampling, as_csv, require
from score_geolifeclef_nwca import per_site
from validate_geolifeclef_area_seeds import validate


def same(x, y):
    np.testing.assert_allclose(x, y, atol=1e-12, rtol=0)


def indexed_scores(truth, draws, blocks, predictions, identify, translate):
    # Keep label and site mappings separate. NWCA rankings use adaptation-only columns.
    rows = {int(draw): i for i, draw in enumerate(draws)}
    matrices = {
        a: np.full((len(predictions), len(rows), len(truth)), np.nan) for a in ["wide", "dense"]
    }
    keys = set()
    for draw, arm, test, _, core, _, original in blocks:
        key = identify(draw, arm, test)
        i = rows[draw]
        require(
            key not in keys and np.isnan(matrices[arm][:, i, test]).all(), "Duplicate site block"
        )
        keys.add(key)
        for t, archive in enumerate(predictions.values()):
            calls = translate(archive[key])
            if t == 0:
                np.testing.assert_array_equal(calls, original)
            require(np.isin(calls, core).all(), "Prediction mapping outside study vocabulary")
            matrices[arm][t, i, test] = per_site(truth[test], calls)[0]
    require(all(np.isfinite(v).all() for v in matrices.values()), "Unpaired seed scores")
    return matrices["wide"], matrices["dense"]


def load_scores(cohort, prior, predictions):
    neon = cohort == "NEON"
    sub = "neon_area" if neon else "nwca"
    folder = ROOT / f"results/geolifeclef_{sub}"
    receipt = checked(folder / "field_v1.json", prior["cohorts"][cohort]["field_sha256"])
    path = folder / "field_draws.csv"
    require(file_digest(path) == receipt["tables"][path.name], "Original table drift")
    ref = reference_draws(pd.read_csv(path), cohort)
    plan, truth, groups, iterator = (replay_neon if neon else replay_nwca)(receipt)
    blocks = list(iterator)
    draws, previous = paired_scores(truth, blocks, ref)
    if neon:
        fold = neon_prepare()[5]

        def identify(draw, arm, test):
            f = int(fold[test[0]])
            np.testing.assert_array_equal(np.flatnonzero(fold == f), test)
            return f"NEON_{f}_{draw}_{arm}"

        def translate(calls):
            return calls
    else:
        _, _, _, _, g, adapt, _, ids, _ = wet_prepare()
        np.testing.assert_array_equal(g[~adapt], groups)

        def identify(draw, arm, test):
            np.testing.assert_array_equal(test, np.arange(len(groups)))
            return f"NWCA_{draw}_{arm}"

        def translate(calls):
            return ids[calls]

    wide, dense = indexed_scores(truth, draws, blocks, predictions, identify, translate)
    same(wide[0], previous["supervised_wide"])
    same(dense[0], previous["supervised_dense"])
    return (
        groups,
        draws,
        wide,
        dense,
        previous["distance_wide"],
        previous["distance_dense"],
        plan["bootstrap_seed"],
    )


def seed_weights(config):
    n = len(config["new_seeds"]) + 1
    generator = np.random.default_rng(config["seed_bootstrap_stream"])
    return generator.multinomial(n, [1 / n] * n, size=config["bootstrap_draws"]) / n


def paired_bootstrap(groups, per_seed, reps, stream):
    """Reuse identical site and allocation weights across optimizer seeds."""
    require(
        per_seed.ndim == 3 and per_seed.shape[-1] == len(groups),
        "Expected seed, draw and site axes",
    )
    boot = PairedResampling(groups, per_seed.shape[1], reps, stream)
    samples = np.stack([crossed(boot, delta) for delta in per_seed])
    conditional = crossed(boot, per_seed.mean(0))
    same(conditional, samples.mean(0))
    same(conditional, independent_replay(groups, per_seed.mean(0), reps, stream))
    return per_seed.mean((1, 2)), samples


def bounds(samples, alpha, m):
    low, high = limits(samples, alpha)
    left, right = limits(samples, alpha / m)
    return dict(low=low, high=high, adjusted_low=left, adjusted_high=right)


def summarize(config, metric, name, values, samples, weights):
    ordered = [config["original_seed"], *config["new_seeds"]]
    require(
        samples.shape == weights.T.shape == (len(ordered), config["bootstrap_draws"])
        and values.shape == (len(ordered),),
        "Training seed mismatch",
    )
    same(weights.sum(1), 1)
    alpha = config["alpha"]
    family = len(config[metric + "_family"])
    target = config["practical_gain"]
    rows = []
    for seed, estimate, reps in zip(ordered, values, samples, strict=True):
        low, high = limits(reps, alpha)
        rows.append(
            dict(
                metric=metric,
                contrast=name,
                training_seed=seed,
                mean=float(estimate),
                low=low,
                high=high,
                meets_original_rule=bool(estimate >= target and low > 0)
                if metric == "supervised"
                else None,
            )
        )
    # One common seed draw per replicate applies to both layouts and both studies.
    fixed = samples.mean(0)
    varied = np.einsum("ij,ji->i", weights, samples)
    row = dict(
        metric=metric,
        contrast=name,
        mean=float(values.mean()),
        new_seeds_mean=float(values[1:].mean()),
        seed_sd=float(values.std(ddof=1)),
        minimum=float(values.min()),
        maximum=float(values.max()),
        positive=int((values > 0).sum()),
        negative=int((values < 0).sum()),
        consistent_direction=bool((values > 0).all() or (values < 0).all()),
        reaches_margin=int((values >= target).sum()) if metric == "supervised" else None,
        meets_original_rule=sum(r["meets_original_rule"] for r in rows)
        if metric == "supervised"
        else None,
        **bounds(fixed, alpha, family),
        **{"resampled_" + k: v for k, v in bounds(varied, alpha, family).items()},
    )
    return rows, row


def analyze(config, prior, predictions):
    seeds = [config["original_seed"], *config["new_seeds"]]
    require(list(predictions) == seeds and len(seeds) == 5, "Seed order drift")
    weights = seed_weights(config)
    effects = REF.parent / "effects_v1.csv"
    require(file_digest(effects) == prior["tables"][effects.name], "5A contrast drift")
    original = pd.read_csv(effects).set_index("contrast", verify_integrity=True)
    stats = {}
    paired = []
    for name in config["supervised_family"]:
        groups, draws, wide, dense, dw, dd, stream = load_scores(name, prior, predictions)
        info = prior["cohorts"][name]
        require(
            wide.shape == dense.shape == (5, info["draws"], info["sites"])
            and dw.shape == dd.shape == wide.shape[1:]
            and len(np.unique(groups)) == info["groups"],
            "Unexpected study population",
        )
        gain = wide - dense
        interaction = (dw - dd)[None] - gain
        same(interaction, (dw - wide) - (dd - dense))
        for metric, delta in [("supervised", gain), ("interaction", interaction)]:
            stats[metric, name] = paired_bootstrap(groups, delta, config["bootstrap_draws"], stream)
        old = info["components"]["supervised_gain"]
        means, reps = stats["supervised", name]
        same(
            [means[0], *limits(reps[0], config["alpha"])], [old[k] for k in ("mean", "low", "high")]
        )
        distance = info["components"]["distance_gain"]
        gm, gr = stats["interaction", name]
        same(means + gm, distance["mean"])
        same(gr + reps, np.broadcast_to((gr + reps)[0], reps.shape))
        same(limits((gr + reps)[0], config["alpha"]), [distance["low"], distance["high"]])
        for t, seed in enumerate(seeds):
            for i, draw in enumerate(draws):
                paired.append(
                    dict(
                        cohort=name,
                        training_seed=seed,
                        allocation_seed=int(draw),
                        supervised_wide=float(wide[t, i].mean()),
                        supervised_dense=float(dense[t, i].mean()),
                        distance_wide=float(dw[i].mean()),
                        distance_dense=float(dd[i].mean()),
                        supervised_gain=float(gain[t, i].mean()),
                        interaction=float(interaction[t, i].mean()),
                    )
                )
    stats["interaction", "NWCA_minus_NEON"] = tuple(
        a - b
        for a, b in zip(stats["interaction", "NWCA"], stats["interaction", "NEON"], strict=True)
    )
    by_seed, pooled = [], []
    for metric in ("supervised", "interaction"):
        names = config[metric + "_family"]
        for name in names:
            values, reps = stats[metric, name]
            if metric == "interaction":
                ci = bounds(reps[0], config["alpha"], len(names))
                same(
                    [values[0], *ci.values()],
                    original.loc[
                        name, ["mean", "low", "high", "family_low", "family_high"]
                    ].to_numpy(),
                )
            rows, row = summarize(config, metric, name, values, reps, weights)
            by_seed.extend(rows)
            pooled.append(row)
    require((len(paired), len(by_seed), len(pooled)) == (350, 25, 5), "Incomplete analysis")
    return {"draws_v1.csv": paired, "by_seed_v1.csv": by_seed, "effects_v1.csv": pooled}


def score(write=False):
    plan, predictions = validate(write)
    config = checked(CONFIG, plan["config_sha256"])
    prior = checked(REF, config["reference_5a_sha256"])
    tables = analyze(config, prior, predictions)
    info = {
        "study": plan["study"],
        "role": config["role"],
        "config_sha256": plan["config_sha256"],
        "protocol_sha256": plan["protocol_sha256"],
        "validation_sha256": file_digest(OUT / "validation_v1.json"),
        "reference_5a_sha256": config["reference_5a_sha256"],
        "seeds": list(predictions),
        "replicates_per_study": config["bootstrap_draws"],
        "original_effects_verified": 5,
        "tables": {},
    }
    for path, rows in tables.items():
        data = as_csv(rows)
        save(OUT / path, data, write)
        info["tables"][path] = hashlib.sha256(data.encode()).hexdigest()
    record(OUT / "analysis_v1.json", info, write)
    print(as_csv(tables["effects_v1.csv"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    score(p.parse_args().write)
