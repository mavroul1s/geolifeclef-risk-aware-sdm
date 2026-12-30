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


def test_project_rows_before_decoding_test_fields(tmp_path):
    from prepare_geolifeclef_nwca import selected_rows

    path = tmp_path / "example.csv"
    # The unrequested record would fail strict CSV parsing.
    path.write_text('UID,PLOT,PLOT_NOT_SAMPLED,SPECIES_NAME_ID,COVER\n10,"broken\n1,2,,3,25\n')
    assert list(selected_rows(path, ["1"])) == [("1", "2", "", "3", "25")]


def test_presence_is_positive_cover_and_binomials_collapsed():
    from prepare_geolifeclef_nwca import inventories, cover

    rows = [("site", str(i), "", "sp", c) for i, c in enumerate(["0", "0.1", "0", "0", "0"], 1)]
    rows.extend(
        [
            ("site", "2", "", "ssp", "1"),
            ("site", "4", "", "genus", "T"),
            ("site", "1", "", "sp", ""),
        ]
    )
    args = ({"sp", "ssp", "genus"}, {"sp": 0, "ssp": 0}, 1)
    bits, a = inventories(["site"], rows, *args)
    assert (
        bits.tolist() == [[2]]
        and a["resolved_positive_rows"] == 2
        and a["distinct_plot_species"] == 1
    )
    assert (
        a["zero_cover"] == 4
        and a["unresolved_or_excluded_positive"] == 1
        and a["missing_cover"] == 1
    )
    with pytest.raises(ValueError, match="five sampled"):
        inventories(["site"], rows[:3], *args)
    with pytest.raises(ValueError):
        cover("105")


def test_four_distinct_plots_per_site():
    from prepare_geolifeclef_nwca import four_plots

    bits = np.broadcast_to(np.array([1, 2, 4, 8, 16, 31], np.uint8), (100, 6))
    result = four_plots(bits, 7)
    assert np.all(np.sort(result[:, :5], axis=1) == [0, 1, 2, 4, 8])
    assert np.all(result[:, 5] == 15)
    np.testing.assert_array_equal(result, four_plots(bits, 7))


def test_training_only_package_and_common_k(tmp_path):
    from run_geolifeclef_nwca import allocations, read_nwca
    from prepare_geolifeclef_nwca import file_digest

    group = np.repeat(np.arange(5), 6)
    train = group < 4
    x = np.full((24, 3), 15, dtype=np.uint8)
    x[:, 2] = 0
    x[:2, 2] = 15
    pack = dict(
        adapt=train, group=group, images=np.zeros((30, 4, 64, 64), np.float16), training_bits=x
    )
    path = tmp_path / "pack.npz"
    np.savez(path, **pack)
    plan = {
        **CFG,
        "adaptation_sites": 24,
        "test_sites": 6,
        "array_sha256": file_digest(path),
        "pairs": 10,
        "draw_count": 3,
        "inventory": {
            "minimum_adaptation_plot_occurrences_per_class": 3,
            "minimum_adaptation_groups_per_class": 2,
        },
    }
    _, g, a, b = read_nwca(path, plan)
    jobs, k, _ = allocations(g, a, b, plan)
    assert k == 2 and len(jobs) == 6
    for name, (idx, t, y, core, masks, _) in jobs.items():
        assert train[idx].all() and not train[t].any() and len(set(idx)) == len(idx)
        assert len(idx) == (20 if name.endswith("_wide") else 10)
        assert sum(int(m).bit_count() for m in masks) == 40
        np.testing.assert_array_equal(core, [0, 1])
    b[~a, 0] = 1
    with pytest.raises(ValueError, match="must be absent"):
        allocations(g, a, b, plan)
    np.savez(path, **pack, test_labels=np.array([1]))
    with pytest.raises(ValueError, match="Unexpected inputs"):
        read_nwca(path, {**plan, "array_sha256": file_digest(path)})


def test_notebook_offline_single_input():
    from build_geolifeclef_nwca import program, metadata, DATASET

    source = program({"fake": True})
    compile(source, "offline", "exec")
    assert (
        "nwca_train_v1.npz" in source and "plant_wide" not in source and "read_role(" not in source
    )
    meta = metadata("sample/encoder")
    assert meta["is_private"] and meta["enable_gpu"] and not meta["enable_internet"]
    assert meta["dataset_sources"] == [DATASET] and not meta["competition_sources"]


def test_empty_targets_and_invalid_prediction_lists():
    from score_geolifeclef_nwca import per_site

    y = np.array([[False, False, False], [True, True, False]])
    calls = np.array([[0, 1], [0, 2]])
    f1, _ = per_site(y, calls)
    np.testing.assert_array_equal(f1, [0.0, 0.5])
    calls[0, 0] = 1
    with pytest.raises(ValueError):
        per_site(y, calls)


def test_locked_scoring_crossed_interval_and_partition(monkeypatch):
    from score_geolifeclef_nwca import METHODS, summarize
    from audit_geolifeclef_sampling_transfer import check_contrast

    monkeypatch.setattr(
        "score_geolifeclef_nwca.CFG", {**CFG, "draw_count": 4, "bootstrap_draws": 800}
    )
    y = np.eye(3, dtype=bool)[[0, 0, 0, 1, 1, 2]]
    groups = np.array([0, 0, 1, 2, 2, 3])
    jobs = {}
    ranks = {}
    for i in range(4):
        for arm in ["wide", "dense"]:
            key = f"{i}_{arm}"
            jobs[key] = (None, None, y, np.arange(3), None, None)
            for m in METHODS:
                ranks[key + "_" + m] = np.full((6, 1), int(arm == "dense"), dtype=int)
    tables, _ = summarize(y, groups, jobs, np.arange(3), ranks)
    (main,) = [r for r in tables["comparisons"] if r["primary"]]
    assert len(tables["draws"]) == 24 and len(tables["scores"]) == 10
    assert main["mean"] == pytest.approx(1 / 6) and main["groups_worse"] == 1
    assert not main["passes_target"]
    expected, _ = check_contrast(
        np.tile([1, 1, 1, -1, -1, 0], (4, 1)), groups, 800, CFG["bootstrap_seed"]
    )
    assert main["crossed_low"] == pytest.approx(expected["crossed_low"])


def test_reading_test_without_prediction_lock_fails(monkeypatch, tmp_path):
    import prepare_geolifeclef_nwca as source

    monkeypatch.setattr(source, "roles", lambda: (None, None))
    monkeypatch.setattr(source, "SEAL", tmp_path / "absent.json")
    with pytest.raises(FileNotFoundError):
        source.read_role("test")


def test_public_draw_receipts_reproduce_decision():
    from report_geolifeclef_nwca import verify

    development, external = verify()
    assert len(development[development.primary]) == 1
    primary = external.loc["supervised_wide_minus_dense"]
    assert primary["mean"] == pytest.approx(0.00256696177694)
    assert primary.crossed_low < 0 < primary.crossed_high < 0.01
    assert not primary.passes_target
    assert primary.positive + primary.negative == 50
    assert primary.groups_improved + primary.groups_worse + primary.groups_tied == 104
