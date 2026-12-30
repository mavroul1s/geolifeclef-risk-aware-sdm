"""Invariant checks for 5C. No real inventories or ranked outputs are test fixtures."""

import ast

import nbformat
import numpy as np
import pytest
import torch

from build_geolifeclef_area_hybrid import DATASET, literal, metadata, program
from prepare_geolifeclef_area_hybrid import (
    Block,
    CONFIG,
    NB,
    PROTOCOL,
    OUT_5B,
    config,
    donor_indices,
    encode,
    file_digest,
    permutation,
)
from run_geolifeclef_area_hybrid import check_overlap, fuse, hybrid_run


def test_private_gpu_notebook_matches_protocol():
    nb = nbformat.read(NB, as_version=4)
    nbformat.validate(nb)
    assert len(nb.cells) == 1 and not nb.cells[0].outputs and nb.cells[0].execution_count is None
    code = nb.cells[0].source
    entry = ast.parse(code).body[-1].value
    plan = ast.literal_eval(entry.args[0])
    assert entry.func.id == "hybrid_run" and code == program(plan)
    assert all(plan[key] == v for key, v in config().items())
    assert plan["config_sha256"] == file_digest(CONFIG)
    assert plan["protocol_sha256"] == file_digest(PROTOCOL)
    assert plan["analysis_5b_sha256"] == file_digest(OUT_5B / "analysis_v1.json")
    assert sum(plan["counts"].values()) == 1818000
    assert not any(s in code for s in ["https://", "/home/", "kaggle.json", "read_role(", ".csv"])
    m = metadata()
    assert m["is_private"] and m["enable_gpu"] and not m["enable_internet"]
    assert (
        m["dataset_sources"] == [DATASET] and m["kernel_sources"] == m["competition_sources"] == []
    )


def test_no_gpu_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="T4"):
        hybrid_run({})


@pytest.mark.parametrize("k", [1, 2, 22, 25, 26, 27])
def test_anonymous_encoding_recovers_literal_rank_fusion(k):
    rng = np.random.default_rng(k)
    n = 11
    geo = np.stack([rng.choice(2 * k, k, replace=False) for _ in range(n)])
    neural = np.stack([rng.choice(2 * k, k, replace=False) for _ in range(5 * n)]).reshape(5, n, k)
    donors = donor_indices(n, 0, config())
    data = Block("NEON", 7, "wide", np.arange(n), geo, neural, donors)
    x = encode(data)
    check_overlap(x, k, 5 * 9 * n)
    expected = [
        literal(geo[i], net[donor[i]]) for net in neural for donor in donors for i in range(n)
    ]
    np.testing.assert_array_equal(fuse(torch.tensor(x, dtype=torch.long)).numpy(), expected)
    remap = rng.permutation(np.arange(2 * k) + 500)
    np.testing.assert_array_equal(encode(data._replace(geo=remap[geo], neural=remap[neural])), x)
    order = permutation(len(x), k, config())
    np.testing.assert_array_equal(x[order][np.argsort(order)], x)


def test_ties_prefer_geography_and_shared_species_use_one_slot():
    # Identical lists, no overlap, then partial overlap with a tie for the last slot.
    x = torch.tensor([[0, 1, 2], [-1, -1, -1], [0, -1, -1]])
    np.testing.assert_array_equal(fuse(x).numpy(), [[7, 0], [3, 1], [3, 2]])
    for g, n in fuse(x).tolist():
        assert g.bit_count() + n.bit_count() == 3


def test_duplicate_overlap_and_unknown_index_rejected():
    for row in [[0, 0], [1, 2], [-2, 1]]:
        with pytest.raises(ValueError):
            check_overlap(np.array([row], np.int8), 2, 1)
    with pytest.raises(ValueError):
        check_overlap(np.zeros((1, 2), np.int64), 2, 1)


def test_control_permutations_preserve_membership_and_exclude_self():
    cfg = config()
    x = donor_indices(14, 2, cfg)
    np.testing.assert_array_equal(x[0], np.arange(14))
    for j in range(14):
        assert len(set(x[:, j])) == 9
    for row in x:
        np.testing.assert_array_equal(np.sort(row), x[0])
    np.testing.assert_array_equal(x, donor_indices(14, 2, cfg))
    assert not np.array_equal(x, donor_indices(14, 3, cfg))
    with pytest.raises(ValueError, match="distinct"):
        donor_indices(8, 3, cfg)
