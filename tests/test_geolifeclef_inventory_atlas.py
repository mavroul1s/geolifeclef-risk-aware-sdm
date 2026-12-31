"""Transfer architecture, public geography and descriptive hit accounting."""

import numpy as np
import pytest
import torch
from audit_geolifeclef_inventory_atlas import split_credit
from plot_geolifeclef_inventory_atlas import (
    map_summary,
    site_counts,
    table,
    validate,
    verify_credits,
)
from run_geolifeclef_fewshot import paired_model
from run_geolifeclef_transfer_source import make_model


@pytest.fixture(scope="module")
def summaries():
    return validate(table("inventory_maps", "cohorts_v1"), table("inventory_maps", "cells_v1"))[:2]


def test_cohort_coverage_and_neon_reuse(summaries):
    short, cells = summaries
    counts = site_counts(cells, table("inventory_maps", "source_cells_v2"))
    assert {name: (len(vals), int(vals.sum())) for name, vals in counts.items()} == {
        "Europe": (176, 19928),
        "AusPlots": (25, 278),
        "NEON": (17, 500),
        "NWCA": (21, 162),
    }
    summary = map_summary(short, cells)
    mask = summary.withheld > 0
    d = summary[mask]
    np.testing.assert_allclose(
        d.shown * d.shown_gain + d.withheld * d.withheld_gain, (d.shown + d.withheld) * d.all_gain
    )
    assert summary[~mask].withheld_gain.isna().all()
    assert d[(d.stage == "4") & (d.method == "supervised")].withheld_gain.item() == pytest.approx(
        0.001921, abs=5e-7
    )


@pytest.mark.parametrize("change", ["duplicate", "missing", "small", "longitude", "identifier"])
def test_source_count_suppression(summaries, change):
    source = table("inventory_maps", "source_cells_v2")
    if change == "duplicate":
        source.loc[1, ["row", "column"]] = source.loc[0, ["row", "column"]]
    elif change == "missing":
        source = source.iloc[1:]
    elif change == "small":
        source.loc[0, "surveys"] += source.loc[1, "surveys"] - 4
        source.loc[1, "surveys"] = 4
    elif change == "longitude":
        source.loc[0, "column"] = 120
    else:
        source["surveyId"] = 0
    with pytest.raises(ValueError):
        site_counts(summaries[1], source)


def test_species_credit_follows_eligibility_and_whole_site_denominator():
    y = np.array([[1, 1, 1, 0, 1], [0, 1, 0, 1, 0]], bool)
    own = np.array([0, 1, 2, 3])
    other = np.array([1, 2, 4])
    pred = np.array([[0, 1], [1, 2]])
    f1 = split_credit(y, pred, own, other)
    np.testing.assert_allclose(f1, [[1 / 3, 1 / 3], [1 / 2, 0]])
    # Swapping rank order leaves eligible membership and F1 unchanged.
    np.testing.assert_allclose(split_credit(y, pred[:, ::-1], own, other), f1)


@pytest.mark.parametrize("pred", [[0, 0], [1, 4], [1, -1]])
def test_credit_rejects_bad_lists(pred):
    with pytest.raises(ValueError):
        split_credit(np.ones((1, 5), bool), np.array([pred]), np.arange(4), np.arange(5))


def test_decomposition_matches_archive():
    data = table("inventory_maps", "eligibility_credit_v2")
    draws = table("area_seeds", "draws_v1")
    means = verify_credits(data, draws)
    np.testing.assert_allclose(
        means.loc["NWCA", "supervised"].values, [-0.009427, 0.013368, 0.003941], atol=5e-7
    )
    assert (data[(data.cohort == "NWCA") & (data.method == "supervised")].shared < 0).all()
    data.loc[1, "one_layout"] += 0.01
    with pytest.raises(AssertionError):
        verify_credits(data, draws)


def test_diagram_matches_convolutions_attention_pooling_and_new_head():
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(701)
        model = make_model(512).eval()
        assert model.head.weight.shape == (512, 384)
        x = torch.randn(1, 6, 64, 64)
        z = x
        shapes = []
        residuals = []
        for layer in model.image:
            if isinstance(layer, torch.nn.Conv2d):
                assert layer.stride == (2, 2) and layer.kernel_size == (3, 3)
            if hasattr(layer, "network"):
                residuals.append(z.shape[1])
                assert sum(isinstance(l, torch.nn.Conv2d) for l in layer.network) == 2
                torch.testing.assert_close(layer(z), z + layer.network(z))
            z = layer(z)
            if isinstance(layer, torch.nn.Conv2d):
                shapes.append(tuple(z.shape[1:]))
        assert shapes == [(32, 32, 32), (64, 16, 16), (192, 8, 8)]
        assert residuals == [32, 64]
        tokens = torch.cat([model.cls, z.flatten(2).transpose(1, 2)], dim=1) + model.position
        assert tokens.shape == (1, 65, 192) and len(model.encoder.layers) == 3
        for layer in model.encoder.layers:
            assert (
                layer.norm_first
                and layer.self_attn.num_heads == 4
                and layer.self_attn.head_dim == 48
            )
            assert layer.linear1.weight.shape == (576, 192)
            assert layer.linear2.weight.shape == (192, 576)
        encoded = model.encoder(tokens)
        feature = model.norm(torch.cat([encoded[:, 0], encoded[:, 1:].mean(1)], dim=1))
        torch.testing.assert_close(feature, model.features(x))
        state = {k: v for k, v in model.state_dict().items() if not k.startswith("head.")}
        v = np.arange(100)
        target = paired_model(state, 3, v, v, v).eval()
        torch.testing.assert_close(target.features(x), feature)
        assert target(x).shape == (1, 100)
