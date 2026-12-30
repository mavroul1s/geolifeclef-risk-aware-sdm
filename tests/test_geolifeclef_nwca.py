"""Outcome-blind checks for Experiment 4."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from freeze_geolifeclef_nwca import CFG, assign, check_chip, planning
from screen_geolifeclef_nwca import EFFORT, geometry


def test_effort_projection_excludes_taxa_and_measurements():
    assert set(EFFORT) == {
        "UID",
        "SITE_ID",
        "UNIQUE_ID",
        "VISIT_NO",
        "PSTL_CODE",
        "PLOT",
        "PLOT_NOT_SAMPLED",
        "DATE_COL",
    }


def test_alternate_coordinates_required_and_bounded(monkeypatch):
    x = pd.DataFrame(
        {
            "UID": list("abcd"),
            "SITE_ID": "s",
            "UNIQUE_ID": "u",
            "VISIT_NO": "1",
            "PSTL_CODE": "p",
            "lat": 40.0,
            "lon": -77.0,
            "PLOT_LAYOUT": ["STANDARD", "OTHER", "OTHER", "OTHER"],
        }
    )
    alt = x.iloc[[1] * 5 + [2] * 5 + [3] * 4].copy()
    alt["PLOT"] = list("12345123451234")
    alt["VEG_PLOT_LAT"] = [40.0] * 5 + [41.0] * 5 + [40.0] * 4
    alt["VEG_PLOT_LON"] = -77.0
    monkeypatch.setattr("screen_geolifeclef_nwca.read", lambda name, cols: alt[cols])
    assert geometry(x).tolist() == [True, True, False, False]


def test_transitive_spatial_roles():
    points = pd.DataFrame(
        {"lat": [40.0] * 7, "lon": [-109.0, -108.8, -108.6, -95.0, -94.98, -72.0, -121.0]}
    )
    g, train, a = assign(points, {**CFG, "grid_m": 5000, "adaptation_pairs": 1})
    assert g[0] == g[1] == g[2] and g[3] == g[4] and g[2] != g[3]
    assert not set(g[train]) & set(g[~train]) and not train[-2:].any()
    assert a["minimum_role_gap_km"] > 20.5
    with pytest.raises(ValueError, match="pairs"):
        assign(points, CFG)


def test_precision_counts_independent_groups_and_size_imbalance():
    ref = dict(reference_gain=0.0191, group_sd=0.0166, within_sd=0.0195, single_fold_draw_sd=0.0222)
    a = planning([5] * 30, ref, CFG)
    b = planning([121] + [1] * 29, ref, CFG)
    assert a["admitted"] and a["effective_test_groups"] == 30
    assert a["approx_pass_probability_at_minimum"] <= 0.5
    assert not b["admitted"] and b["projected_se"] > a["projected_se"]
    assert not planning([1000] * 29, ref, CFG)["admitted"]
    assert not planning([5] * 60, {**ref, "reference_gain": 0.01}, CFG)["admitted"]


def test_future_or_partial_image_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr("freeze_geolifeclef_nwca.CACHE", tmp_path)
    row = SimpleNamespace(UID="1", visit_date="2021-08-03")
    scene = dict(item="S2A_MSIL2A_20210801T040000_R016", pixels=4096, age_days=2)
    a = dict(visit="1", id="1", status="ready", used=[scene])
    info = dict(visit_date=row.visit_date, status="ready", attempts=[a])
    np.save(tmp_path / "x.npy", np.ones((4, 64, 64), np.float16))
    assert check_chip(row, info, "x") == 2
    scene["pixels"] = 4000
    with pytest.raises(ValueError, match="pixel"):
        check_chip(row, info, "x")
    scene.update(item="S2A_MSIL2A_20210804T040000_R016", age_days=-1)
    with pytest.raises(ValueError, match="acquisition"):
        check_chip(row, info, "x")
