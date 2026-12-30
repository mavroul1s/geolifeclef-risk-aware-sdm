"""Regression and pairing checks for the CPU-only allocation interaction."""

import numpy as np
import pandas as pd
import pytest
from analyze_geolifeclef_area_interaction import (
    CELLS,
    PairedResampling,
    contrasts,
    crossed,
    effect,
    independent_replay,
    paired_scores,
    reference_draws,
    sensitivity,
)
from report_geolifeclef_area_interaction import verify


def test_gain_comparison_is_paired_and_cancels_site_effects():
    offsets = np.array([[0.2, 0.3], [0.4, 0.15]])
    x = {key: offsets + gap for key, gap in zip(CELLS, [0.33, 0.24, 0.14, 0.12], strict=True)}
    v = contrasts(x)
    np.testing.assert_allclose(v["interaction"], 0.07)
    np.testing.assert_allclose(v["wide_gap"], 0.19)
    for k in ("supervised_wide", "supervised_dense"):
        x[k] += 0.1
    np.testing.assert_allclose(contrasts(x)["interaction"], 0.07)
    x["supervised_dense"] = x["supervised_dense"][0]
    with pytest.raises(ValueError, match="Mismatched"):
        contrasts(x)


def test_neon_matched_budget_and_original_vocabulary_only():
    rows = [
        (11, "distance", "wide", 1),
        (11, "distance", "dense", 2),
        (11, "supervised", "wide", 3),
        (11, "supervised_matched", "dense", 4),
        (11, "supervised", "dense", 5),
        (11, "distance_seen", "wide", 6),
    ]
    raw = pd.DataFrame(rows[::-1], columns=["seed", "arm", "allocation", "hits"])
    x = reference_draws(raw, "NEON")
    assert len(x) == 4
    assert x.loc[(11, "supervised", "dense"), "hits"] == 4
    assert x.loc[(11, "distance", "wide"), "hits"] == 1
    with pytest.raises(ValueError):
        reference_draws(pd.concat([raw, raw]), "NEON")


def sample_pairs():
    y = np.eye(2, dtype=bool)
    ref = pd.DataFrame(
        [(1, m, a, 1.0, 2) for m in ("distance", "supervised") for a in ("wide", "dense")],
        columns=["seed", "method", "arm", "sample_f1", "hits"],
    )
    seq = np.arange(2)
    blocks = [
        (1, kind, t, 1, seq, t[:, None], t[:, None])
        for kind, t in [("wide", seq), ("dense", seq[::-1])]
    ]
    return y, reference_draws(ref, "NWCA"), blocks


def test_pair_by_site_independent_of_input_order():
    y, ref, blocks = sample_pairs()
    seeds, v = paired_scores(y, blocks, ref)
    np.testing.assert_array_equal(seeds, [1])
    np.testing.assert_array_equal(contrasts(v)["interaction"], np.zeros((1, 2)))
    with pytest.raises(ValueError, match="Duplicate site"):
        paired_scores(y, blocks + [blocks[-1]], ref)
    with pytest.raises(ValueError, match="Incomplete paired"):
        paired_scores(y, blocks[:1], ref)


def test_unmatched_budget_and_misindexed_hits_rejected():
    y, ref, blocks = sample_pairs()
    with pytest.raises(ValueError, match="Unmatched prediction length"):
        paired_scores(y, [blocks[0], (*blocks[1][:3], 2, *blocks[1][4:])], ref)
    ref.loc[(1, "supervised", "wide"), "hits"] = 0
    with pytest.raises(AssertionError):
        paired_scores(y, blocks, ref)


def test_crossed_replicates_use_site_weights_and_common_draw_indices():
    groups = np.array([5, 8, 8, 8])
    a = np.array([[0.1, 0.2, -0.4, 0.5], [0.6, 0.6, 0.1, 0.3], [0.2, 0.3, 0.1, -0.3]])
    b = a[::-1]
    boot = PairedResampling(groups, 3, 200, 9)
    manual = []
    for group_weights, draw_weights in zip(boot.wg, boot.ws, strict=True):
        sites = np.repeat(np.arange(4), group_weights[[0, 1, 1, 1]].astype(int))
        draws = np.repeat(np.arange(3), np.rint(draw_weights * 3).astype(int))
        manual.append((a - b)[np.ix_(draws, sites)].mean())
    np.testing.assert_allclose(crossed(boot, a - b), manual, atol=1e-14)
    np.testing.assert_allclose(crossed(boot, a) - crossed(boot, b), manual, atol=1e-14)
    np.testing.assert_allclose(independent_replay(groups, a - b, 200, 9), manual, atol=1e-14)


def test_weighting_and_omissions_keep_groups_intact():
    x = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    out = sensitivity(x, np.array([3, 5, 5, 5]))
    assert out["equal_group_mean"] == 0.5
    assert out["omit_one_group_range"] == [0.0, 1.0]
    assert out["omit_one_draw_range"] == [0.25, 0.25]
    assert out["group_signs"] == dict(positive=1, negative=0, ties=1)


def test_family_adjustment_uses_two_tails_for_all_three_estimates():
    config = {"family": ["a", "b", "b-a"], "alpha": 0.05}
    out = effect("a", 0, np.linspace(-1, 1, 601), config)
    np.testing.assert_allclose([out["low"], out["high"]], [-0.95, 0.95])
    np.testing.assert_allclose([out["family_low"], out["family_high"]], [-59 / 60, 59 / 60])


def test_summary_from_public_draw_tables():
    means, effects = verify()
    assert effects.loc["NEON", "mean"] == pytest.approx(-0.0075001127)
    assert effects.loc["NEON", "family_low"] < 0 < effects.loc["NEON", "family_high"]
    assert effects.loc["NWCA", "family_low"] > 0
    assert effects.loc["NWCA_minus_NEON", "family_low"] > 0
    assert means.loc["NWCA", "interaction"] == pytest.approx(0.01356184083)
