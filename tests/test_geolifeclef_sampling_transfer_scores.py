"""Artificial controls, paired contrasts and scoring checks for the 2B analysis."""

import numpy as np
import pytest
import torch
from audit_geolifeclef_sampling_transfer import check_contrast, recount
from check_geolifeclef_sampling_frozen import features, fit_cached
from geolifeclef_target_diagnostics import fit_frozen
from run_geolifeclef_transfer_source import make_model
from score_geolifeclef_sampling_transfer import (
    LOCAL_ARMS,
    aggregate,
    check_ranking,
    controls,
    partition_hits,
    score_batch,
)
from validate_geolifeclef_sampling_transfer import head_digest, verify_split


def test_frozen_2b_cache_matches_direct_inference_without_test_labels():
    torch.manual_seed(19)
    images = torch.randn(24, 6, 64, 64)
    state = {k: v for k, v in make_model(3).state_dict().items() if not k.startswith("head.")}
    x = features(images, state, 8)
    assert not x.requires_grad
    train, held = np.arange(16), np.arange(16, 24)
    y = np.eye(4, dtype=bool)[np.arange(24) % 4]
    fit = {
        "batch_size": 8,
        "learning_rate": 0.0003,
        "weight_decay": 0.02,
        "gradient_norm_limit": 2.0,
        "epochs": 2,
    }
    classes = np.arange(4)
    ref, head, steps = fit_frozen(
        images, y, train, held, classes, 2, 11, state, fit, torch.device("cpu")
    )
    y[held] = ~y[held]
    actual, init, n = fit_cached(x, y, train, held, classes, 2, 11, fit)
    np.testing.assert_array_equal(ref, actual)
    assert steps == n == 4 and head == init


def test_exclusive_and_shared_hits_follow_both_vocabularies():
    y = np.array([[1, 0, 1, 1], [1, 1, 0, 0]], dtype=bool)
    a = np.array([[0, 2], [1, 2]])
    b = np.array([[1, 3], [0, 3]])
    counts = partition_hits(y, a, b, [0, 1, 2], [0, 1, 3])
    np.testing.assert_array_equal(counts, [[1, 1, 1, 0], [0, 1, 0, 1]])
    with pytest.raises(ValueError, match="budgets"):
        partition_hits(y, a, b[:, :1], [0, 1, 2], [0, 1, 3])


def test_controls_use_only_selected_occurrences_ties_and_query_distances():
    train, test = np.array([0, 1, 2]), np.array([3, 4])
    y = np.array([[0, 1, 1, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 1]], bool)
    d = np.ones((5, 5)) * 500
    d[3, 0] = 1
    d[4, 2] = 1
    data = train, test, "", None, np.array([0, 1]), np.array([0, 1, 2])
    ranks = controls(y, d, data, 2, 100)
    np.testing.assert_equal(ranks["frequency"], [[0, 1], [0, 1]])
    np.testing.assert_equal(ranks["distance_seen"], [[1, 2], [0, 1]])
    np.testing.assert_equal(ranks["distance"], [[1, 0], [0, 1]])
    y[test] = True
    d[np.ix_(test, test)] = 0
    for name, p in controls(y, d, data, 2, 100).items():
        np.testing.assert_array_equal(p, ranks[name])


def test_macro_and_low_support_differ_from_per_plot_score():
    y = np.array([[1, 0, 1], [1, 0, 0], [1, 1, 0]], bool)
    rows = [
        (np.array([0, 1]), np.array([1, 1, 0]), np.array([[0], [1]])),
        (np.array([2]), np.array([2, 0, 1]), np.array([[0]])),
    ]
    result, scores = score_batch(y, rows)
    np.testing.assert_allclose(scores, [2 / 3, 0, 2 / 3])
    assert result["macro_f1"] == pytest.approx(0.8 / 3)
    assert result["sample_f1"] == pytest.approx(4 / 9)
    assert result["one_or_two_occurrences"] == 2
    assert result["one_or_two_available"] == 0 and result["one_or_two_hits"] == 0
    assert result["training_one_or_two_hits"] == 2
    with pytest.raises(ValueError, match="exactly once"):
        score_batch(y, rows[:1])
    with pytest.raises(ValueError, match="Unexposed"):
        score_batch(y, [(np.arange(3), np.zeros(3), np.array([[1], [0], [1]]))])


def test_rank_integrity_and_steps():
    rows = np.arange(4)
    for wrong in [np.array([[0, 0]]), np.array([[0, 2]]), np.array([[0.5, 1.0]])]:
        with pytest.raises(ValueError):
            check_ranking(wrong, rows[:1], rows[:2], 2)
    data = rows, [], "split", None, rows, rows
    record = {
        "initial_head_sha256": head_digest(4, 4),
        "selection_sha256": "split",
        "core": 4,
        "seen": 4,
        "updates_per_fit": 6,
        "k": 2,
    }
    assert verify_split(record, 2, data, {"epochs": 3, "batch_size": 3}, 4) == 6
    with pytest.raises(ValueError):
        verify_split(record, 2, data, {"epochs": 2, "batch_size": 3}, 4)


def test_locked_primary_is_crossed_over_plots_and_subsets():
    y = np.eye(4, dtype=bool)
    g = np.array([0, 0, 1, 1])
    plan = {
        "base_seeds": [11, 12],
        "bootstrap_draws": 250,
        "bootstrap_seeds": {"toy": 7},
        "primary": "labels_tuned",
        "encoders": ["labels", "image_teacher", "environment_teacher"],
        "target_gain": 0.01,
        "policies": ["stratified", "spread"],
    }
    arms = (
        list(LOCAL_ARMS)
        + ["prototype"]
        + [s + "_" + x for s in plan["encoders"] for x in ["frozen", "tuned"]]
    )
    preds = {}
    for arm in arms:
        for policy in plan["policies"]:
            ranks = np.arange(4) if policy == "spread" else np.array([0, 1, 3, 2])
            preds[arm, policy] = {
                s: [(np.arange(4), np.ones(4), ranks[:, None])] for s in plan["base_seeds"]
            }
    _, _, stats = aggregate("toy", plan, y, g, preds)
    primary = [r for r in stats if r["primary"]]
    assert len(primary) == 1 and primary[0]["mean"] == 0.5
    assert primary[0]["simultaneous_lower"] == 0 and not primary[0]["passes_target"]
    assert primary[0]["groups_improved"] == primary[0]["groups_tied"] == 1


def test_sparse_recount_handles_different_list_lengths_and_missing_labels():
    truth = np.array([[1, 0, 0], [1, 1, 0], [1, 0, 1]], bool)
    tests = [np.array([2]), np.array([0, 1])]
    ranks = [np.array([[0, 1]]), np.array([[0], [1]])]
    stats, f1 = recount(truth, tests, ranks)
    np.testing.assert_allclose(f1, [1, 2 / 3, 0.5])
    assert stats["macro_f1"] == pytest.approx((4 / 5 + 2 / 3) / 3)
    assert stats["one_or_two_hits"] == 1 and stats["three_to_nine_hits"] == 2
    assert stats["one_or_two_calls"] == 2 and stats["slots"] == 4
    ranks[0][0, 1] = 0
    with pytest.raises(ValueError, match="Duplicate"):
        recount(truth, tests, ranks)


def test_distinguish_plot_weighting_from_equal_groups_and_leave_one_out():
    delta = np.array([[0.5, 0.5, 0.5, -1.0], [0.5, 0.5, 0.5, -1.0]])
    primary, sensitivity = check_contrast(delta, np.array([2, 2, 2, 7]), 500, 33)
    assert primary["mean"] == pytest.approx(0.125)
    assert primary["positive"] == 2 and primary["groups_improved"] == 1
    assert sensitivity["equal_group_mean"] == pytest.approx(-0.25)
    assert sensitivity["omissions_below_zero"] == 1
    assert sensitivity["omit_one_test_group_min"] == -1
    assert sensitivity["omit_one_test_group_max"] == 0.5
