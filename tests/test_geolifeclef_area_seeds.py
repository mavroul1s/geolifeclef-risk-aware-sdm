"""Experiment 5B invariants without access to the private field archives."""

import ast
import json
from itertools import product

import nbformat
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
