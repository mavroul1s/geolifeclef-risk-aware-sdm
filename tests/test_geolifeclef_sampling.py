"""Numerical checks of the local Experiment 2A design without private inputs."""

from itertools import permutations

import numpy as np
import pytest
from geolifeclef_target_diagnostics import stratified_half
from run_geolifeclef_sampling import (
    PairedResampling,
    bands,
    layouts,
    rare_expectation,
    score_subset,
    selection_probabilities,
)


@pytest.mark.parametrize(
    "sizes", [[1, 1, 1, 1, 1], [9, 1, 4, 3, 1], [8, 7, 5, 6], [1, 1], [5], [2, 2, 2]]
)
def test_policies_meet_budget_share_order_and_preserve_original(sizes):
    g = np.repeat(np.arange(len(sizes)), sizes)
    groups = np.r_[g, 999, 999]
    pool = np.arange(len(g))
    b = len(g) // 2
    for seed in range(10):
        draws = layouts(pool, groups, seed, 271828)
        np.testing.assert_array_equal(draws["stratified"], stratified_half(pool, groups, seed))
        for rows in draws.values():
            assert np.all(np.diff(rows) > 0) and len(rows) == b and max(rows) < len(g)
        spread = np.bincount(g[draws["spread"]], minlength=len(sizes))
        assert np.count_nonzero(spread) == min(len(sizes), b)
        assert spread.max() <= spread[spread < sizes].min() + 1
        dense = np.bincount(g[draws["concentrated"]], minlength=len(sizes))
        assert np.sum((dense > 0) & (dense < sizes)) <= 1
        for key in range(len(sizes)):
            subsets = [set(r[g[r] == key]) for r in draws.values()]
            assert all(a <= c or c <= a for a in subsets for c in subsets)


@pytest.mark.parametrize("sizes", [[1, 2, 2], [4, 2, 3, 1], [1, 1, 1, 1, 3], [2], [5, 1, 2, 1]])
def test_selection_probabilities_against_exhaustive_group_orders(sizes):
    sizes = np.asarray(sizes)
    b = sizes.sum() // 2
    rows = {k: [] for k in ("stratified", "spread", "concentrated")}
    for order in permutations(range(len(sizes))):
        strat = sizes // 2
        for g in order:
            if sizes[g] % 2 and strat.sum() < b:
                strat[g] += 1
        spread = [g for j in range(max(sizes)) for g in order if j < sizes[g]]
        dense = [g for g in order for _ in range(sizes[g])]
        rows["stratified"].append(strat)
        for k, r in [("spread", spread), ("concentrated", dense)]:
            rows[k].append(np.bincount(r[:b], minlength=len(sizes)))
    for k, prob in selection_probabilities(sizes).items():
        np.testing.assert_allclose(prob, np.mean(rows[k], axis=0) / sizes, atol=1e-14)


def test_cohort_pairs_only_count_partners_outside_evaluation():
    g = np.array([0, 1, 1, 1, 2, 2])
    y = np.zeros((6, 4), dtype=bool)
    y[0, 0] = y[4, 0] = y[1, 1] = y[5, 1] = y[4, 2] = y[4, 3] = y[5, 3] = True
    a = rare_expectation(y, g, np.arange(4), np.array([4, 5]), bands(y)["one_or_two"])
    assert a["spread"] == pytest.approx(1 + 1 / 3)
    assert a["stratified"] == pytest.approx(1)
    assert a["concentrated"] == pytest.approx(1)
    y[0, 3] = True
    with pytest.raises(ValueError, match="cutoff"):
        rare_expectation(y, g, np.arange(4), np.array([4, 5]), np.ones(4, dtype=bool))


def test_fixed_k_ceiling_uses_all_confirmed_labels_and_saturates():
    # 0 and 1 satisfy the core. Species 2 has three records in one group only.
    train = np.array([[1, 1, 1, 0], [1, 1, 1, 0], [0, 0, 1, 0], [1, 1, 0, 0]], bool)
    test = np.array([[1, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1]], bool)
    inv = {
        "minimum_adaptation_plot_occurrences_per_class": 3,
        "minimum_adaptation_groups_per_class": 2,
    }
    hits, seen, core = score_subset(
        train, np.array([0, 0, 0, 1]), test, 2, bands(np.vstack([train, test])), inv
    )
    assert (seen, core) == (3, 2)
    np.testing.assert_equal(hits["exposure_all"], [3, 1, 0])
    np.testing.assert_equal(hits["core_all"], [2, 0, 0])
    np.testing.assert_allclose(hits["ceiling_seen"], [4 / 6, 2 / 4, 0])
    np.testing.assert_allclose(hits["ceiling_core"], [4 / 6, 0, 0])
    with pytest.raises(ValueError, match="infeasible"):
        score_subset(train, np.array([0, 0, 0, 1]), test, 3, bands(np.vstack([train, test])), inv)


def test_crossed_intervals_agree_with_explicit_plot_multiplicities():
    groups = np.array([4, 5, 5, 5])
    denom = np.array([8, 1, 1, 2])
    delta = np.array([[2, -1, -1, 0], [4, 1, 1, 1], [1, -1, 0, -1]])
    boot = PairedResampling(groups, 3, 501, 76)
    result = boot.contrast(delta, denom, True)
    estimates = []
    for group_weights, seed_weights in zip(boot.wg, boot.ws, strict=True):
        plots = np.repeat(np.arange(4), group_weights[[0, 1, 1, 1]].astype(int))
        seeds = np.repeat(np.arange(3), np.rint(seed_weights * 3).astype(int))
        estimates.append(delta[np.ix_(seeds, plots)].sum() / len(seeds) / denom[plots].sum())
    np.testing.assert_allclose(
        [result["family_low"], result["family_high"]],
        np.quantile(estimates, [0.0125, 0.9875]),
        atol=1e-14,
    )
    assert result["mean"] == pytest.approx(delta.sum() / 3 / denom.sum())
    assert result["positive"] == 1 and result["ties"] == 1 and result["negative"] == 1
    reverse = boot.contrast(-delta, denom, True)
    assert reverse["crossed_high"] == pytest.approx(-result["crossed_low"])
