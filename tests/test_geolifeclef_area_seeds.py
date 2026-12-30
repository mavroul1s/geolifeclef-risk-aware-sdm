"""Experiment 5B invariants without access to the private field archives."""

import ast
import json
from itertools import product

import nbformat
import numpy as np
import pytest

import run_geolifeclef_area_seeds as train
from build_geolifeclef_area_seeds import (
    CONFIG,
    NB,
    PROTOCOL,
    REF,
    file_digest,
    metadata,
    program,
)


def notebook():
    nb = nbformat.read(NB, as_version=4)
    nbformat.validate(nb)
    assert len(nb.cells) == 1 and not nb.cells[0].outputs and nb.cells[0].execution_count is None
    code = nb.cells[0].source
    entry = ast.parse(code).body[-1].value
    assert entry.func.id == "seed_run"
    return code, ast.literal_eval(entry.args[0])


def keys():
    return [
        f"{prefix}_{821971+i*1000}_{arm}"
        for prefix, n in [(f"NEON_{j}", 20) for j in range(5)] + [("NWCA", 50)]
        for i, arm in product(range(n), ["wide", "dense"])
    ]


def test_published_code_matches_frozen_seed_design():
    code, plan = notebook()
    config = json.loads(CONFIG.read_text())
    assert code == program(plan)
    assert all(plan[key] == v for key, v in config.items())
    assert plan["config_sha256"] == file_digest(CONFIG)
    assert plan["protocol_sha256"] == file_digest(PROTOCOL)
    assert plan["reference_5a_sha256"] == file_digest(REF)
    assert plan["NEON"]["optimizer_seed"] == plan["NWCA"]["optimizer_seed"] == plan["original_seed"]
    assert plan["NEON"]["checkpoint_sha256"] == plan["NWCA"]["checkpoint_sha256"]
    assert plan["maximum_minutes"] == 75
    assert all(
        word not in code
        for word in ["/home/", "kaggle.json", "requests.", "read_role(", "https://"]
    )


def test_one_private_gpu_job_no_new_inputs():
    from build_geolifeclef_neon_area import DATASET
    from build_geolifeclef_nwca import DATASET as wet

    base = dict(
        kernel_sources=["supervised"],
        dataset_sources=["assessment", DATASET],
        is_private=True,
        enable_internet=False,
        enable_gpu=True,
        competition_sources=[],
    )
    meta = metadata(base)
    assert meta["is_private"] and meta["enable_gpu"] and not meta["enable_internet"]
    assert (
        meta["dataset_sources"] == ["assessment", DATASET, wet] and not meta["competition_sources"]
    )
    assert meta["kernel_sources"] == ["supervised"] and len(base["dataset_sources"]) == 2


def test_schedule_crosses_all_splits_and_separates_replays():
    _, p = notebook()
    jobs = list(train.seed_schedule(p, keys()))
    assert len({name for name, _, _ in jobs}) == 1204
    assert [(s, k) for _, s, k in jobs[:4]] == [(20261129, k) for k in p["replay_keys"]]
    assert [(s, k) for _, s, k in jobs[4:]] == list(product(p["new_seeds"], keys()))
    assert sum(1 for _, _, k in jobs[4:] if k.endswith("_dense")) == 600
    assert len(jobs) * p["updates_per_fit"] == 120400
    assert len(jobs) * p["presentations_per_fit"] == 2408000


def test_repeated_seed_incomplete_draw_and_bad_replay_fail():
    _, p = notebook()
    for changes, allocations in [
        ({"new_seeds": [20261129, 23, 24, 25]}, keys()),
        ({"replay_keys": ["invalid", *p["replay_keys"][1:]]}, keys()),
        ({}, keys()[:-1]),
        ({}, keys()[:-1] + keys()[:1]),
    ]:
        with pytest.raises(ValueError, match="schedule"):
            list(train.seed_schedule({**p, **changes}, allocations))


def test_training_seed_does_not_change_allocations_or_budgets(monkeypatch):
    collected = []

    def audit(x, data, k, state, fit, seed, copies):
        collected.append((x, data, k, seed, copies))

    monkeypatch.setattr(train, "fit_area", audit)
    images = {"NEON": "a", "NWCA": "b"}
    sample = {"NWCA_821971_dense": (25, "wetland"), "NEON_0_821971_wide": (25, "plot")}
    for s in [21, 33]:
        for tag in sample:
            train.train_one(images, {}, sample, {}, s, tag)
    assert collected == [
        (x, data, 25, s, n)
        for s in [21, 33]
        for x, data, n in [("b", "wetland", 2), ("a", "plot", 1)]
    ]


def test_training_fails_closed_without_gpu(monkeypatch):
    monkeypatch.setattr(train.torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="T4"):
        train.seed_run({})


def test_reference_runs_cannot_be_substituted():
    from validate_geolifeclef_area_seeds import match_replay

    rank = np.array([[5, 2], [8, 1]], dtype=np.int16)
    match_replay(rank, {"x": 1}, rank.copy(), {"x": 1})
    with pytest.raises(AssertionError, match="ranking changed"):
        match_replay(rank[::-1], {}, rank, {})
    with pytest.raises(ValueError, match="metadata differ"):
        match_replay(rank, {"x": 1}, rank, {"x": 2})


def test_replay_maps_partial_adaptation_vocabulary_and_site_order():
    from score_geolifeclef_area_seeds import indexed_scores

    truth = np.eye(4, dtype=bool)[[3, 1]]
    ids = np.array([1, 3])
    original = np.array([[0], [1]])
    predictions = {
        11: {"wide": original, "dense": original[::-1]},
        12: {"wide": original[::-1], "dense": original},
    }

    def locate(draw, arm, test):
        return arm

    def remap(a):
        return ids[a]

    blocks = [
        (7, arm, np.array([1, 0]), 1, ids, None, ids[calls])
        for arm, calls in predictions[11].items()
    ]
    wide, dense = indexed_scores(truth, [7], blocks, predictions, locate, remap)
    np.testing.assert_array_equal(wide[:, 0], [[1, 1], [0, 0]])
    np.testing.assert_array_equal(dense[:, 0], [[0, 0], [1, 1]])
    with pytest.raises(ValueError, match="Unpaired"):
        indexed_scores(truth, [7], blocks[:1], predictions, locate, remap)
    with pytest.raises(ValueError, match="Duplicate"):
        indexed_scores(truth, [7], blocks + blocks[:1], predictions, locate, remap)


def test_matching_optimizer_indices_across_studies_and_layouts():
    from score_geolifeclef_area_seeds import paired_bootstrap, seed_weights, summarize, limits

    _, p = notebook()
    config = {**p, "bootstrap_draws": 401}
    rng = np.random.default_rng(42)
    groups = np.array([0, 1, 1, 2])
    gain = rng.normal(size=(5, 3, 4))
    a = paired_bootstrap(groups, gain, 401, 12)
    b = paired_bootstrap(groups, 2 * gain + 0.2, 401, 12)
    w = seed_weights(config)
    deltas = [j - i for i, j in zip(a, b, strict=True)]
    np.testing.assert_allclose(deltas[0], gain.mean((1, 2)) + 0.2)
    per, pooled = summarize(config, "interaction", "NWCA_minus_NEON", *deltas, w)
    assert len(per) == 5 and all(x["meets_original_rule"] is None for x in per)
    second = []
    for i, probabilities in enumerate(w):
        seeds = np.repeat(np.arange(5), np.rint(probabilities * 5).astype(int))
        second.append(np.mean(b[1][seeds, i] - a[1][seeds, i]))
    np.testing.assert_allclose(
        [pooled["resampled_adjusted_low"], pooled["resampled_adjusted_high"]],
        limits(second, 0.05 / 3),
    )


def test_direction_rule_and_practical_target_separated():
    from score_geolifeclef_area_seeds import seed_weights, summarize

    _, p = notebook()
    cfg = {**p, "bootstrap_draws": 100}
    v = np.array([0.02, 0.01, 0.009, -0.001, 0.03])
    samples = np.repeat(v[:, None], 100, axis=1)
    samples[0, :20] = -0.001
    detail, summary = summarize(cfg, "supervised", "NEON", v, samples, seed_weights(cfg))
    assert summary["reaches_margin"] == 3 and summary["positive"] == 4
    assert summary["meets_original_rule"] == 2 and not summary["consistent_direction"]
    assert summary["new_seeds_mean"] == pytest.approx(v[1:].mean())
    assert summary["seed_sd"] == pytest.approx(v.std(ddof=1))
    assert detail[0]["meets_original_rule"] is False
    assert detail[1]["meets_original_rule"] is True


def test_repeated_optimizer_scores_leave_bootstrap_unchanged():
    from score_geolifeclef_area_seeds import paired_bootstrap, seed_weights, summarize

    _, p = notebook()
    cfg = {**p, "bootstrap_draws": 100}
    groups = np.array([4, 8, 8, 9, 10])
    scores = np.arange(20).reshape(4, 5) / 100
    values, samples = paired_bootstrap(groups, np.stack([scores] * 5), 100, 17)
    _, summary = summarize(cfg, "supervised", "NWCA", values, samples, seed_weights(cfg))
    assert summary["consistent_direction"]
    assert summary["seed_sd"] == pytest.approx(0)
    for k in ("low", "high", "adjusted_low", "adjusted_high"):
        assert summary[k] == pytest.approx(summary["resampled_" + k])


def test_public_report_validates_pairing_and_point_estimates(tmp_path, monkeypatch):
    """Reuse only 5A values as a software fixture, never as new observations."""
    from io import StringIO
    import pandas as pd
    import report_geolifeclef_area_seeds as report
    from run_geolifeclef_sampling import as_csv
    from score_geolifeclef_area_seeds import summarize, seed_weights

    cfg = json.loads(CONFIG.read_text())
    prior = pd.read_csv(REF.parent / "paired_draws_v1.csv")
    prior = prior.rename(columns={"seed": "allocation_seed"})
    draws = pd.concat(
        [prior.assign(training_seed=s) for s in [cfg["original_seed"], *cfg["new_seeds"]]]
    )
    prior = prior.rename(columns={"allocation_seed": "seed"})
    summary = json.loads(REF.read_text())
    inter = pd.read_csv(REF.parent / "effects_v1.csv").set_index("contrast")
    weights = seed_weights(cfg)
    rows, pooled = [], []
    for metric in ("supervised", "interaction"):
        for k in cfg[metric + "_family"]:
            old = (
                summary["cohorts"][k]["components"]["supervised_gain"]
                if metric == "supervised"
                else inter.loc[k]
            )
            rep = np.broadcast_to(
                np.linspace(old["low"], old["high"], len(weights)), (5, len(weights))
            )
            one, two = summarize(cfg, metric, k, np.full(5, old["mean"]), rep, weights)
            rows.extend(one)
            pooled.append(two)
    raw, effects = report.check_summaries(
        draws,
        pd.read_csv(StringIO(as_csv(rows))),
        pd.read_csv(StringIO(as_csv(pooled))),
        prior,
        cfg,
    )
    monkeypatch.setattr(report, "OUT", tmp_path)
    report.plot(raw, effects)
    assert (tmp_path / "seeds_v1.png").read_bytes().startswith(b"\x89PNG")
    by_seed = pd.read_csv(StringIO(as_csv(rows)))
    summary = pd.read_csv(StringIO(as_csv(pooled)))
    broken = draws.copy()
    broken.loc[broken.training_seed == cfg["new_seeds"][0], "distance_dense"] += 0.01
    with pytest.raises(AssertionError):
        report.check_summaries(broken, by_seed, summary, prior, cfg)
    summary.loc[0, "seed_sd"] = 0.2
    with pytest.raises(AssertionError):
        report.check_summaries(draws, by_seed, summary, prior, cfg)


def test_published_seed_summary_preserves_both_original_decisions():
    from report_geolifeclef_area_seeds import verify

    raw, effects = verify()
    assert len(raw) == 25
    neon, wet = [effects.loc["supervised", name] for name in ("NEON", "NWCA")]
    assert neon.meets_original_rule == 5 and wet.meets_original_rule == 0
    assert neon.minimum > 0.01 > wet.maximum > wet.minimum > 0
    assert neon.resampled_adjusted_low > 0
    assert wet.adjusted_low > 0 > wet.resampled_adjusted_low
    assert effects.loc[("interaction", "NWCA"), "resampled_adjusted_low"] > 0
    for key in ["NEON", "NWCA_minus_NEON"]:
        r = effects.loc["interaction", key]
        assert r.adjusted_low < 0 < r.adjusted_high
        assert r.resampled_adjusted_low < 0 < r.resampled_adjusted_high
