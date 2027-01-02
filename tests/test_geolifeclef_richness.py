"""Validate the post hoc, paired inventory-size partitions."""

import audit_geolifeclef_richness as audit
import numpy as np
import pandas as pd
import pytest


def test_length_is_site_specific_and_equality_fits():
    masks = audit.partition([25, 25, 25], [25, 22, 27])
    assert masks["fits"].tolist() == [True, False, True]
    assert np.array_equal(~masks["fits"], masks["exceeds"])
    with pytest.raises(ValueError, match="Empty"):
        audit.partition([25, 21], [25, 25])


def test_crossed_interaction_matches_literal_paired_repeats():
    groups = np.array([5, 5, 7, 7, 7])
    masks = audit.partition([1, 5, 1, 1, 3], [2] * 5)
    gen = np.random.default_rng(205)
    x = {key: gen.normal(size=(3, 4, 5)) for key in audit.POLICIES}
    res = audit.paired_samples(x, groups, masks, 100, 200, n=50)
    gen = np.random.default_rng(100)
    wg = gen.multinomial(2, [0.5] * 2, size=50)
    wd = gen.multinomial(4, [0.25] * 4, size=50)
    ws = np.random.default_rng(200).multinomial(3, [1 / 3] * 3, size=50)
    for j in range(50):
        sites = np.repeat(np.arange(5), wg[j, [0, 0, 1, 1, 1]])
        take = x["common"] - x["original"]
        take = take.repeat(ws[j], axis=0).repeat(wd[j], axis=1)
        difference = [take[:, :, sites[m[sites]]].mean() for m in masks.values()]
        np.testing.assert_allclose(res["gap_change"][j], difference[0] - difference[1])


def test_empty_resample_is_not_imputed():
    with pytest.raises(ValueError, match="no sites"):
        audit.paired_samples(
            {key: np.ones((2, 3, 2)) for key in audit.POLICIES},
            [0, 1],
            audit.partition([1, 5], [2, 2]),
            100,
            200,
            n=50,
        )


def test_recombination_and_corruption():
    f = pd.read_csv(audit.OUT / "paired_draws.csv")
    effects = pd.read_csv(audit.OUT / "effects.csv")
    ref = pd.read_csv(audit.ROOT / "geolifeclef_area_common/draws_v1.csv")
    audit.verify(f, effects, ref)
    invalid = f.copy()
    invalid.loc[0, "net_hits"] += 1
    with pytest.raises(AssertionError):
        audit.verify(invalid, effects, ref)
    with pytest.raises(ValueError, match="Duplicate"):
        audit.verify(pd.concat([f.iloc[1:], f.iloc[1:2]]), effects, ref)


@pytest.mark.parametrize("sizes", [[1, 1, 3], [2, 4], [2, 2, 2]])
def test_group_size_moments_match_every_possible_small_resample(sizes):
    import itertools

    from geolifeclef_bootstrap_moments import crossed_moments

    g = len(sizes)
    x = np.random.default_rng(5).normal(size=(g, 3))
    n = np.array(sizes)
    rows = []
    for size in np.unique(n):
        z = x[n == size]
        for a, col in enumerate(z.T):
            rows.append((size, len(z), a, col.sum(), (col**2).sum(), (z.mean(1) ** 2).sum()))
    t = pd.DataFrame(
        rows,
        columns=[
            "size",
            "groups",
            "allocation",
            "sum_delta",
            "sum_square",
            "sum_square_group_means",
        ],
    )
    all_means = []
    for groups in itertools.product(range(g), repeat=g):
        for draws in itertools.product(range(3), repeat=3):
            all_means.append(x[np.ix_(groups, draws)].sum() / (3 * n[list(groups)].sum()))
    np.testing.assert_allclose(
        crossed_moments(t),
        [x.sum() / (3 * n.sum()), np.mean(all_means), np.std(all_means)],
        rtol=0,
        atol=1e-13,
    )
