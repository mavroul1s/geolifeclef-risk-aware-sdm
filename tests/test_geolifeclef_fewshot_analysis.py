"""Synthetic tests for the follow-up field analyses, independent of private inputs."""

from itertools import permutations

import numpy as np
import pytest
from analyze_geolifeclef_fewshot import (
    BINS,
    Cluster,
    aligned_expectation,
    holm,
    profile_check,
    strata,
    threshold_sensitivity,
)
from report_geolifeclef_fewshot import coverage_partition, macro_contributions


def test_holm_monotonic_and_reordered():
    np.testing.assert_allclose(holm([0.041, 0.005, 0.04, 0.8]), [0.12, 0.02, 0.12, 0.8])


def test_paired_average_first_and_whole_cluster_bootstrap():
    groups = np.array([3, 5, 5, 5])
    delta = np.array([[1.0, -0.3, -0.3, -0.3], [0.5, -0.2, -0.2, -0.2]])
    cl = Cluster(groups, 141, 1000)
    stats, boot = cl.contrast(delta, groups, True)
    np.testing.assert_allclose(stats["mean"], 0.0, atol=1e-14)
    assert stats["equal_group_mean"] == pytest.approx(0.25)
    assert stats["leave_group_out_range"] == pytest.approx([-0.25, 0.75])
    np.testing.assert_allclose(np.unique(boot), [-0.25, 0, 0.75], atol=1e-14)
    assert stats["approx_two_sided_p"] == pytest.approx(1.0)
    ratio = cl.ratio(np.array([1.0, 0, 0, 0]), np.array([2.0, 0, 0, 0]))
    assert ratio["ci95"] == [0.5, 0.5] and 0 < ratio["undefined_draws"] < 1000
    assert cl.ratio(np.zeros(4), np.zeros(4))["point"] is None


def test_reassignment_agrees_with_exhaustive_within_group_permutations():
    truth = np.array([[1, 0], [1, 0], [0, 1], [1, 1]], bool)
    selected = np.array([[1, 0], [0, 1], [0, 1], [1, 0]], bool)
    expected = aligned_expectation(truth, np.array([1, 1, 1, 2]))
    values = [(truth & selected[[*perm, 3]]).sum() for perm in permutations(range(3))]
    assert (expected * selected).sum() == pytest.approx(np.mean(values))


def test_training_bands_are_disjoint_and_frequency_is_retrospective():
    count = np.array([[0, 1, 2, 2, 3, 9, 10, 10]])
    spread = np.array([[0, 1, 1, 2, 1, 2, 1, 3]])
    masks = strata(count, spread)
    np.testing.assert_array_equal(sum(masks[b].astype(int) for b in BINS), np.ones_like(count))
    assert np.flatnonzero(masks["one_group_ge3"]).tolist() == [4, 6]
    assert np.flatnonzero(masks["common_ge10"]).tolist() == [7]
    assert np.flatnonzero(masks["excluded_seen"]).tolist() == [1, 2, 3, 4, 6]
    y = np.array([[1, 1, 1], [0, 1, 1], [0, 0, 1]], bool)
    counts = np.array([[0, 1, 1], [0, 0, 1], [0, 1, 1]])
    choices = {"test": np.array([[[0, 1, 1], [0, 0, 1], [0, 0, 1]]], bool)}
    z = threshold_sensitivity(y, strata(counts, counts), choices, Cluster(np.arange(3), 9, 100))
    assert z["2"]["occurrences"] == 3 and z["2"]["exposed_occurrences"] == 1
    assert z["2"]["test"]["recall"]["point"] == pytest.approx(1 / 3)
    assert z["2"]["test"]["share_of_all_low_support_hits"]["point"] == 0.25
    assert z["5"]["test"]["share_of_all_low_support_hits"]["point"] == 1.0


def test_shared_singleton_direction_sensitivity_and_ordering():
    truth = np.array([[1, 0, 0], [0, 1, 0]], bool)
    support = np.array([[1, 1, 0], [0, 0, 1]], bool)
    profiles = [(np.arange(2), support)]
    chosen = np.array([[[1, 0, 0], [0, 0, 1]]], bool)
    r = profile_check(truth, profiles, {"hybrid": chosen, "prototype": chosen})["hybrid"]
    assert r["mean_hits"] == 1 and r["uniform_tie_expected_hits"] == 0.5
    assert r["mean_slots_in_partly_selected_profiles"] == 1
    with pytest.raises(ValueError):
        profile_check(truth, profiles, {"prototype": chosen[:, :, [1, 0, 2]]})


def test_exposure_partition_distinguishes_fold_from_subsampling():
    folds = np.array([0, 0, 0, 1, 1, 1])
    groups = np.array([0, 0, 1, 2, 3, 3])
    y = np.zeros((6, 4), dtype=bool)
    y[0] = True
    y[1, 1] = y[2, 2] = y[3, 3] = True
    plans = [
        (
            np.flatnonzero(folds == i),
            {
                "half": (np.array([4 if i == 0 else 0]), None, None),
                "full": (np.flatnonzero(folds != i), None, None),
            },
        )
        for i in (0, 1)
    ]
    row = coverage_partition(y, groups, folds, plans)["one_or_two"]
    assert row == {
        "occurrences": 7,
        "single_record": 1,
        "multiple_records_same_group": 2,
        "other_group_same_fold_only": 2,
        "outside_fold_missed_by_half": 1,
        "exposed_half": 1,
        "exposed_full": 2,
        # Both records of taxa 2 and 3 span groups. Only taxon 3 spans folds.
        "observed_outside_group": 4,
    }


def test_macro_partition_weights_taxa_including_zero_hit_species():
    arms = {
        "baseline": {"macro_f1_by_seed": [0.25, 0.125]},
        "prototype": {"macro_f1_by_seed": [0.375, 0.25]},
    }
    stats = {"sample": {"species": 4, "arms": arms}}
    bands = {
        "one": {
            "taxa": 3,
            "occurrences": 3,
            "baseline": {"macro_f1_by_seed": [0, 0], "mean_hits": 0},
            "prototype": {"macro_f1_by_seed": [1 / 3, 1 / 3], "mean_hits": 1},
        },
        "ge10": {
            "taxa": 1,
            "occurrences": 12,
            "baseline": {"macro_f1_by_seed": [1, 0.5], "mean_hits": 9},
            "prototype": {"macro_f1_by_seed": [0.5, 0], "mean_hits": 3},
        },
    }
    rare = {"sample": {"by_full_cohort_frequency": bands}}
    rows = macro_contributions(stats, rare)
    assert [r["contribution_to_delta_vs_baseline"] for r in rows] == [0, 0, 0.25, -0.125]
    stats["sample"]["species"] = 3
    with pytest.raises(ValueError):
        macro_contributions(stats, rare)
