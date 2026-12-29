import json

import numpy as np
import pytest
import torch

from build_geolifeclef_fewshot import CONFIG, ROOT, source
from run_geolifeclef_fewshot import (
    ARMS, design, file_digest, make_model, predict_split, prototypes, summarize,
)
from run_geolifeclef_target_transfer import train_arm
from validate_geolifeclef_fewshot import check_lists, rescore


def test_distributed_notebook_matches_checked_program():
    notebook = json.loads((ROOT / "notebooks/geolifeclef_fewshot_v1.ipynb").read_text())
    cell, = notebook["cells"]
    program = "".join(cell["source"])
    assert program == source(json.loads(CONFIG.read_text()), file_digest(CONFIG))
    assert not cell["outputs"] and cell["execution_count"] is None
    assert all(term not in program for term in ("/home/", "KAGGLE_KEY", "KAGGLE_USERNAME", "https://"))
    compile(program, "geolifeclef_fewshot_v1.ipynb", "exec")


def fixture():
    folds = np.repeat([0, 1], 12)
    groups = np.repeat(np.arange(4), 6)
    y = np.zeros((24, 8), dtype=bool)
    y[:, :3] = True
    y[:6, 3] = True
    y[12:18, 3] = True
    y[::2, 4], y[1::2, 5] = True, True
    y[6:12, 6] = True
    y[18:24, 7] = True
    config = json.loads(CONFIG.read_text())
    config.update(folds=2, seeds=[12])
    policy = {"cohorts": ["fixture"], "fit": {"epochs": 1, "batch_size": 4,
              "learning_rate": .0003, "weight_decay": .02, "gradient_norm_limit": 2},
              "inventory": {"minimum_adaptation_plot_occurrences_per_class": 3,
                            "minimum_adaptation_groups_per_class": 2},
              "bootstrap": {"seed": 123, "repetitions": 100}}
    return y, folds, groups, config, policy


def test_heldout_and_unused_labels_do_not_choose_vocabulary_or_k():
    y, folds, groups, config, policy = fixture()
    fit, test, vocab, k, bins = design(y, folds, groups, 0, config, policy)
    changed = ~y
    changed[fit] = y[fit]
    other = design(changed, folds, groups, 0, config, policy)
    assert np.array_equal(fit, other[0]) and np.array_equal(test, other[1])
    assert k == other[3] and np.array_equal(bins, other[4])
    for key in vocab:
        np.testing.assert_array_equal(vocab[key], other[2][key])
    assert 6 not in vocab["expanded"] and 7 in vocab["three_plots"]
    assert 7 not in vocab["baseline"] and bins[7] == 2


def test_prototype_direction_and_no_query_pooling():
    x = torch.tensor([[2., 0.], [0., 2.], [-2., 0.], [0., -2.]])
    members = torch.eye(4)
    actual = prototypes(x, members, x)
    torch.testing.assert_close(actual, x @ x.T / 4)
    torch.testing.assert_close(actual[:1], prototypes(x, members, x[:1]))
    with pytest.raises(ValueError):
        prototypes(x, torch.zeros_like(members), x)


def test_matching_original_training_and_heldout_label_independence():
    torch.set_num_threads(1)
    y, folds, groups, config, policy = fixture()
    plan = design(y, folds, groups, 0, config, policy)
    fitting, test, vocab, k, _ = plan
    images = torch.randn((len(y), 6, 64, 64), generator=torch.Generator().manual_seed(7))
    weights = {k: v for k, v in make_model(4).state_dict().items() if not k.startswith("head.")}
    expected, head, steps = train_arm(images, y, fitting, test, vocab["baseline"], k, 19,
                                       weights, policy["fit"], torch.device("cpu"))
    ranks, report = predict_split(images, y, plan, 19, weights, policy["fit"], config)
    np.testing.assert_array_equal(ranks["baseline"], expected)
    for info in report.values():
        assert info["initial_head_hashes"]["baseline"] == head
        assert info["updates"] == steps
    changed = y.copy()
    changed[test] = ~changed[test]
    replay, _ = predict_split(images, changed, plan, 19, weights, policy["fit"], config)
    assert set(ranks) == set(ARMS)
    for arm, values in ranks.items():
        np.testing.assert_array_equal(replay[arm], values)
        assert np.isin(values, vocab["expanded"]).all()
        assert values.shape == expected.shape and np.all(np.diff(np.sort(values, axis=1), axis=1))
    for arm in ("hybrid", "hybrid_frequency"):
        np.testing.assert_array_equal(ranks[arm][:, :-1], expected[:, :-1])
        assert not np.isin(ranks[arm][:, -1], vocab["baseline"]).any()


def test_metrics_include_unsupported_positives_and_pool_across_folds():
    _, _, _, config, policy = fixture()
    y = np.array([[1, 0, 1], [1, 1, 0]], dtype=bool)
    base = np.array([[[1, 0, 0], [1, 0, 0]]], dtype=bool)
    preds = {arm: base.copy() for arm in ARMS}
    preds["expanded"][0, 0] = [False, True, False]
    summary = summarize(y, preds, np.array([[4, 1, 0], [4, 1, 0]]), np.arange(2), config, policy)
    assert summary["baseline"]["sample_f1"] == pytest.approx(2/3)
    assert summary["baseline"]["macro_f1"] == pytest.approx(1/3)
    assert summary["expanded"]["mean_lost_hits"] == 1
    assert summary["expanded"]["paired_vs_baseline"]["mean_gain"] == pytest.approx(-1/3)
    assert summary["baseline"]["strata"]["unseen"]["observed"] == 1


def test_standalone_notebook_runs_full_synthetic_cohort(tmp_path):
    torch.set_num_threads(1)
    y, folds, groups, config, policy = fixture()
    program, main = source(config, file_digest(CONFIG)).rstrip().rsplit("\n", 1)
    assert main.startswith("fewshot_run(") and "/home/" not in program
    scope = {}
    exec(compile(program, "fewshot.ipynb", "exec"), scope)
    path = tmp_path / "synthetic.npz"
    np.savez(path, imagery=np.random.default_rng(42).random((len(y), 4, 64, 64)).astype(np.float16),
             confirmed=y, unresolved_compatible=np.zeros_like(y), fold=folds, group=groups,
             provider=np.zeros_like(groups))
    state = {k: v for k, v in make_model(4).state_dict().items() if not k.startswith("head.")}
    checkpoint = {"encoders": {"labels": state}, "mean": torch.zeros(4), "std": torch.ones(4)}
    result, ranks = scope["run_cohort"]("fixture", path, file_digest(path), checkpoint,
                                         config, policy, torch.device("cpu"))
    assert len(ranks) == len(ARMS) * 2 and result["plots"] == len(y)
    assert set(result["metrics"]) == set(ARMS)
    json.dumps(result, allow_nan=False)
    rows = {arm: [[None] * len(y)] for arm in ARMS}
    classes = np.empty_like(y, dtype=np.int8)
    for i in range(2):
        train, held, vocab, k, bins = design(y, folds, groups, i, config, policy)
        classes[held] = bins
        matrices = {arm: ranks[f"fixture_{i}_12_{arm}"] for arm in ARMS}
        check_lists(matrices, vocab, y[train].sum(0), len(held), k, config["hybrid_divisor"])
        for arm, matrix in matrices.items():
            for idx, row in zip(held, matrix, strict=True):
                rows[arm][0][idx] = row
    expected = rescore(y, groups, rows, classes, config, policy)
    for arm, metrics in expected.items():
        for key in ("sample_f1", "macro_f1", "mean_new_hits", "mean_lost_hits"):
            assert metrics[key] == pytest.approx(result["metrics"][arm][key])
        assert metrics["strata"] == result["metrics"][arm]["strata"]
        if arm in config["primary_candidates"]:
            assert metrics["paired_vs_baseline"] == pytest.approx(result["metrics"][arm]["paired_vs_baseline"])


def test_reject_inconsistent_filtered_predictions_and_hybrid_slots():
    vocab = {"baseline": np.arange(3), "three_plots": np.arange(4), "expanded": np.arange(5)}
    counts = np.array([4, 10, 5, 3, 1])
    ranks = {arm: np.array([[1, 0]], dtype=np.int16) for arm in ARMS}
    ranks["prototype"] = ranks["hybrid"] = np.array([[1, 4]], dtype=np.int16)
    ranks["hybrid_frequency"] = np.array([[1, 3]], dtype=np.int16)
    check_lists(ranks, vocab, counts, 1, 2, 10)
    for arm, bad in [("expanded_restricted", [0, 1]), ("hybrid", [1, 3]),
                     ("hybrid_frequency", [1, 4]), ("expanded", [0, 0]), ("baseline", [1, 4])]:
        with pytest.raises((AssertionError, ValueError)):
            check_lists({**ranks, arm: np.array([bad], dtype=np.int16)}, vocab, counts, 1, 2, 10)
