"""Tests for the NEON matched-area study."""

import ast
import json

import nbformat
import numpy as np
import pytest
from build_geolifeclef_neon_area import CONFIG, DESIGN_SHA, NB, program, validate_remote
from prepare_geolifeclef_neon_area import Inventory, membership, parent_of
from run_geolifeclef_neon_area import check_design, masked_inventory, pairs_for_fold


def test_parent_nesting_and_scale():
    for parent, suffixes in enumerate((("31", "1"), ("32", "24"), ("40", "13"), ("41", "4"))):
        prefix, corners = suffixes
        assert parent_of("div_10m2Data100m2Data", prefix + "_100") == parent
        for corner in corners:
            assert parent_of("div_1m2Data", f"{prefix}_1_{corner}") == parent
            assert parent_of("div_10m2Data100m2Data", f"{prefix}_10_{corner}") == parent
    with pytest.raises(ValueError):
        parent_of("div_1m2Data", "31_100")
    with pytest.raises(ValueError):
        parent_of("div_1m2Data", "41_1_1")


def test_parent_membership_removes_duplicates_preserves_shared_species():
    records = [Inventory({"a"}), Inventory({"a", "b"}), Inventory({"c"}), Inventory({"c", "a"})]
    prior = {"plot": Inventory({"a", "b", "c"})}
    bits = membership(["plot"], prior, {"plot": records})
    np.testing.assert_array_equal(bits, np.array([[11, 2, 12]], np.uint8))
    records[0].add(None, None)
    with pytest.raises(ValueError, match="Unresolved"):
        membership(["plot"], prior, {"plot": records})
    records[1].positive.clear()
    with pytest.raises(ValueError, match="union"):
        membership(["plot"], prior, {"plot": records})


def test_pairs_keep_area_and_nested_effort_by_group():
    group = np.repeat([0, 1, 2, 3], [9, 8, 7, 5])
    fold = group % 2
    plan = {"allocation_stream": 34, "pairs": 5}
    out = pairs_for_fold(group, fold, 0, 7, plan)
    check_design(group, out, 5)
    for rows, masks in out.values():
        assert np.all(fold[rows] == 1)
        assert sum(int(x).bit_count() for x in masks) == 20
        assert sum(int(x & 6).bit_count() for x in masks) == 10
    out["wide"][1][0] = 9
    with pytest.raises(ValueError, match="nested"):
        check_design(group, out, 5)
    with pytest.raises(ValueError, match="Insufficient"):
        pairs_for_fold(group, fold, 0, 7, dict(plan, pairs=7))


def test_ignore_unselected_parents_and_test_rows():
    bits = np.array([[1, 2, 8], [4, 2, 8], [1, 1, 8]], np.uint8)
    idx = np.array([1, 0])
    masks = np.array([5, 10])
    train, sel, y, digest = masked_inventory(bits, idx, masks)
    np.testing.assert_array_equal(train, [0, 1])
    np.testing.assert_array_equal(sel, [10, 5])
    np.testing.assert_array_equal(y, [[0, 1, 1], [1, 0, 0]])
    bits[2] = 15
    bits[0] ^= 5
    bits[1] ^= 10
    repeat = masked_inventory(bits, idx, masks)
    np.testing.assert_array_equal(y, repeat[2])
    assert digest == repeat[3]


def test_area_program_matches_build_and_requires_private_gpu():
    nb = nbformat.read(NB, as_version=4)
    nbformat.validate(nb)
    assert len(nb.cells) == 1 and not nb.cells[0].outputs
    code = nb.cells[0].source
    plan = ast.literal_eval(code.rsplit("\narea_run(", 1)[1].strip()[:-1])
    assert all(plan[k] == v for k, v in json.loads(CONFIG.read_text()).items())
    assert plan["design_sha256"] == DESIGN_SHA and program(plan) == code
    assert all(
        word not in code for word in ("/home/", "KAGGLE_KEY", "http://", "https://", "location_key")
    )
    meta = {"kernel_sources": ["a"], "dataset_sources": ["b", "c"]}
    record = dict(
        isPrivate=True,
        enableGpu=True,
        enableInternet=False,
        machineShape="NvidiaTeslaT4",
        currentVersionNumber=1,
        competitionDataSources=[],
        kernelDataSources=["a"],
        datasetDataSources=["c", "b"],
        notebook_code_sha256="hash",
    )
    validate_remote(record, meta, "hash")
    for change in (
        {"enableInternet": True},
        {"isPrivate": False},
        {"datasetDataSources": ["b"]},
        {"competitionDataSources": ["d"]},
        {"enableGpu": False},
        {"currentVersionNumber": 2},
    ):
        with pytest.raises(ValueError):
            validate_remote(record | change, meta, "hash")
