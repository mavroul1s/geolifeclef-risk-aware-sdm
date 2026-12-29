"""Offline smoke tests for the exact Experiment 2B notebook code."""

import ast
import json
import re

import nbformat
import numpy as np
import pytest
import torch
from build_geolifeclef_sampling_transfer import CONFIG, NB, program
from replay_geolifeclef_sampling_supervised import fit_supervised
from run_geolifeclef_sampling_transfer import planned_splits, selection_hash


def executable():
    notebook = nbformat.read(NB, as_version=4)
    nbformat.validate(notebook)
    assert len(notebook.cells) == 1 and not notebook.cells[0].outputs
    code = notebook.cells[0].source
    body, entry = code.rsplit("\ntransfer_run(", 1)
    assert body == program({}).rsplit("\ntransfer_run(", 1)[0]
    assert all(t not in code for t in ("/home/", "KAGGLE_KEY", "http://", "https://"))
    assert not re.search(r"\blocation_key\b", code)

    plan, digest = ast.literal_eval("(" + entry.strip())
    assert code == program(plan) and len(digest) == 64
    for key, value in json.loads(CONFIG.read_text()).items():
        assert plan[key] == value
    ns = {}
    exec(compile(body, "<2B>", "exec"), ns)  # noqa: S102 - matched to the local builder above
    return ns, plan


def example():
    groups = np.repeat(np.arange(8), 4)
    folds = groups // 4
    truth = np.ones((32, 6), bool)
    truth[:, 4:] = False
    truth[::2, 4] = True
    truth[1::4, 5] = True
    policy = {
        "inventory": {
            "minimum_adaptation_plot_occurrences_per_class": 3,
            "minimum_adaptation_groups_per_class": 2,
        }
    }
    return truth, folds, groups, policy


def test_source_and_budget():
    _, plan = executable()
    assert len(plan["base_seeds"]) == 20 and plan["optimizer_seed"] == 20261129
    assert len(plan["k"]) == 2 and all(len(v) == 5 for v in plan["k"].values())
    assert plan["policies"] == ["stratified", "spread"]
    assert plan["encoders"] == ["labels", "image_teacher", "environment_teacher"]
    assert plan["maximum_minutes"] == 150


def test_heldout_labels_have_no_effect_on_selection_or_vocabulary():
    ns, plan = executable()
    truth, folds, groups, policy = example()
    plan.update(k={"x": [2, 2]}, base_seeds=[15, 29])
    a = planned_splits("x", truth, groups, folds, plan, policy)
    b = ns["planned_splits"]("x", truth, groups, folds, plan, policy)
    assert selection_hash(a) == selection_hash(b)
    truth[folds == 0, 4:] = False
    c = planned_splits("x", truth, groups, folds, plan, policy)
    for (key, k, reference), (_, _, changed) in zip(a, c, strict=True):
        if key.startswith("x_0_"):
            assert k == 2 and len(reference[0]) == 8
            for x, y in zip(reference, changed, strict=True):
                np.testing.assert_array_equal(x, y)
    plan["k"]["x"][0] = 100
    with pytest.raises(ValueError, match="supported"):
        planned_splits("x", truth, groups, folds, plan, policy)


def test_seven_outputs_and_matched_initialization_on_cpu():
    ns, plan = executable()
    y, folds, g, policy = example()
    plan.update(k={"x": [2, 2]}, base_seeds=[11])
    _, k, data = planned_splits("x", y, g, folds, plan, policy)[0]
    weights = {
        name: {
            key: value
            for key, value in ns["make_model"](3).state_dict().items()
            if not key.startswith("head.")
        }
        for name in plan["encoders"]
    }
    fit = {
        "batch_size": 8,
        "learning_rate": 0.0003,
        "weight_decay": 0.02,
        "gradient_norm_limit": 2.0,
        "epochs": 1,
    }
    images = torch.randn((len(y), 6, 64, 64))
    predictions, record = ns["fit_allocation"](images, y, data, k, weights, fit, 20261129)
    assert len(predictions) == 7 and record["updates_per_fit"] == 1
    for name, p in predictions.items():
        assert p.shape == (16, 2)
        assert np.isin(p, data[5] if name == "prototype" else data[4]).all()
        assert (p[:, 0] != p[:, 1]).all()
    y[data[1]] = ~y[data[1]]
    local, receipt = fit_supervised(images, y, data, k, weights["labels"], fit, 20261129)
    assert receipt == record
    for arm in ("labels_tuned", "prototype"):
        np.testing.assert_array_equal(local[arm], predictions[arm])
