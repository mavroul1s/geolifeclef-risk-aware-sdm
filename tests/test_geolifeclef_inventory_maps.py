"""Small controlled examples and full public aggregate reconciliation."""

import numpy as np
import pandas as pd
import pytest
from aggregate_geolifeclef_inventory_maps import changes, coarse_cells, counts
from plot_geolifeclef_inventory_maps import OUT, validate


def test_plot_list_counts_preserve_ineligible_species():
    truth = np.array([[1, 0, 1, 1], [1, 1, 0, 0]], dtype=bool)
    rank = np.array([[1, 2], [1, 0]])
    results, matched = counts(truth, rank, np.arange(3))
    np.testing.assert_allclose(results, [[1, 1, 2, 1, 1, 0.4], [2, 0, 0, 0, 0, 1]])
    np.testing.assert_array_equal(matched, [[-1, 2], [1, 0]])


@pytest.mark.parametrize("bad_rank", [[1, 1], [1, 3], [-1, 0]])
def test_invalid_list_rejected(bad_rank):
    with pytest.raises(ValueError):
        counts(np.ones((1, 4), bool), np.array([bad_rank]), np.arange(3))


def test_turnover_pairs_identities_even_when_counts_match():
    added, lost = changes(np.array([[0, 1, -1], [0, -1, -1]]), np.array([[2, -1, 0], [1, 0, 2]]))
    np.testing.assert_array_equal(added, [1, 2])
    np.testing.assert_array_equal(lost, [1, 0])


def test_negative_latitudes_five_site_minimum_and_cell_means():
    points = np.array([[-0.1, 10.1], [-1, 11], [-2, 11], [-3, 12], [-5, 13]] + [[0.1, 13]] * 4)
    [(meta, means)] = list(coarse_cells(points, np.arange(18).reshape(9, 2)))
    assert meta == {"row": -1, "column": 2, "sites": 5}
    np.testing.assert_array_equal(means, [4, 5])


def load_frames():
    return [pd.read_csv(OUT / (name + "_v1.csv")) for name in ("cohorts", "cells")]


def test_public_summary_matches_all_draws():
    a, b, c = validate(*load_frames())
    assert len(a) == 16 and len(b) == 320 and len(c) == 8


@pytest.mark.parametrize("mistake", ["site", "drift", "extra", "missing", "turnover"])
def test_public_check_rejects_mistakes(mistake):
    cohorts, cells = load_frames()
    if mistake == "site":
        cells.loc[0, "sites"] = 1
    elif mistake == "drift":
        cohorts.loc[1, "tp"] += 0.01
    elif mistake == "extra":
        cells["identity"] = 1
    elif mistake == "missing":
        cells = cells.iloc[1:]
    else:
        cohorts.loc[1, "lost_per_draw"] += 1
    with pytest.raises((AssertionError, ValueError)):
        validate(cohorts, cells)


def test_heatmap_pairs_all_seed_draws():
    from plot_geolifeclef_inventory_maps import heat_values, table

    draws = table("area_seeds", "draws_v1")
    per_seed = table("area_seeds", "by_seed_v1")
    for name, positive, negative in [("NEON", 17, 0), ("NWCA", 15, 3)]:
        matrix = heat_values(draws, per_seed, name)
        assert sum(matrix.min(0) > 0) == positive
        assert sum(matrix.max(0) < 0) == negative
    with pytest.raises(ValueError):
        heat_values(pd.concat([draws, draws.iloc[:1]]), per_seed, "NEON")


def test_architecture_diagram_dimensions():
    import torch
    from run_geolifeclef_transfer_source import make_model
    from geolifeclef.transfer_sentinel import sentinel_channels

    inputs = sentinel_channels(np.ones((1, 4, 64, 64)), np.zeros(4), np.ones(4))
    assert inputs.shape == (1, 6, 64, 64)
    model = make_model(512).eval()
    strides = [
        (m.in_channels, m.out_channels)
        for m in model.image.modules()
        if isinstance(m, torch.nn.Conv2d) and m.stride == (2, 2)
    ]
    assert strides == [(6, 32), (32, 64), (64, 192)]
    assert len(model.encoder.layers) == 3
    assert {layer.self_attn.num_heads for layer in model.encoder.layers} == {4}
    assert model.position.shape == (1, 65, 192)
    with torch.inference_mode():
        x = torch.from_numpy(inputs)
        assert model.image(x).shape == (1, 192, 8, 8)
        assert model.features(x).shape == (1, 384)
        assert model(x).shape == (1, 512)
