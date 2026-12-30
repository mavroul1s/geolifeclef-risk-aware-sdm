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


def paired_block():
    cfg = config()
    n, k = 12, 5
    rng = np.random.default_rng(38)
    geo = np.stack([rng.choice(21, k, replace=False) for _ in range(n)])
    net = np.stack([rng.choice(21, k, replace=False) for _ in range(n * 5)]).reshape(5, n, k)
    return Block("NEON", 4, "wide", np.arange(n), geo, net, donor_indices(n, 0, cfg))


def test_cpu_species_sort_matches_gpu_method_and_survives_shuffle():
    from validate_geolifeclef_area_hybrid import align, reference

    b = paired_block()
    x = encode(b)
    masks = fuse(torch.tensor(x, dtype=torch.long)).numpy()
    np.testing.assert_array_equal(reference(b).reshape(-1, 2), masks)
    cfg = {**config(), "counts": {"k5": len(x)}, "widths": [5]}

    class Archive(dict):
        files = ["k5"]

    archive = Archive(k5=masks[permutation(len(x), 5, cfg)])
    np.testing.assert_array_equal(align([b], archive, cfg)[0], reference(b))
    archive["k5"][3, 0] ^= 1
    with pytest.raises(AssertionError, match="decisions differ"):
        align([b], archive, cfg)


def test_added_and_removed_true_species_reconcile_with_literal_lists():
    from validate_geolifeclef_area_hybrid import reference
    from score_geolifeclef_area_hybrid import block_scores

    b = paired_block()
    truth = np.random.default_rng(257).random((len(b.rows), 21)) < 0.24
    masks = reference(b)
    values = block_scores(truth, b, masks)
    for s, i in [(1, 4), (2, 8), (3, 2), (4, 7)]:
        g = b.geo[i]
        y = set(np.flatnonzero(truth[i]))
        fs = []
        for j in range(len(b.donors)):
            n = b.neural[s, b.donors[j, i]]
            a, d = literal(g, n)
            chosen = {v for t, v in enumerate(g) if a & (1 << t)} | {
                v for t, v in enumerate(n) if d & (1 << t)
            }
            fs.append(2 * len(chosen & y) / (len(g) + len(y)))
            if j == 0:
                assert values["replacements"][s, i] == len(set(g) - chosen)
                assert values["lost_hits"][s, i] == len((set(g) - chosen) & y)
                assert values["added_hits"][s, i] == len((chosen - set(g)) & y)
        assert values["hybrid"][s, i] == pytest.approx(fs[0])
        assert values["swapped"][s, i] == pytest.approx(np.mean(fs[1:]))
    with pytest.raises(ValueError, match="length changed"):
        block_scores(truth, b, np.zeros_like(masks))


def test_fixed_comparison_families_and_seed_resampling():
    from score_geolifeclef_area_hybrid import contrasts, summarize

    p = {**config(), "bootstrap_draws": 401}
    rng = np.random.default_rng(98)
    weights = rng.multinomial(5, [0.2] * 5, size=401) / 5
    data = {
        layout: {k: rng.random((5, 3, 7)) for k in ["hybrid", "supervised", "distance", "swapped"]}
        for layout in ("wide", "dense")
    }
    groups = np.array([0, 2, 2, 4, 5, 5, 5])
    effects = []
    for args in contrasts(data):
        rows, r = summarize(p, list(range(5)), weights, groups, 78, "NEON", *args)
        assert len(rows) == 5 and r["mean"] == pytest.approx(args[-1].mean())
        assert r["adjusted_low"] <= r["low"] and r["high"] <= r["adjusted_high"]
        assert r["resampled_adjusted_low"] <= r["resampled_low"]
        effects.append(r)
    for f, m in p["family_sizes"].items():
        assert sum(r["family"] == f for r in effects) * 2 == m
    assert effects[-1]["mean"] == pytest.approx(
        data["wide"]["hybrid"].mean() - data["dense"]["hybrid"].mean()
    )


def test_public_5c_estimates_and_intervals():
    from report_geolifeclef_area_hybrid import ORDER, verify

    means, effects = verify()
    assert len(effects) == 14
    for name, layout in ORDER:
        v = means.loc[name, layout]
        assert v.distance > v.hybrid > v.supervised
        assert v.lost_hits > v.added_hits
        primary = effects.loc[name, layout, "hybrid_minus_distance"]
        assert primary.negative_seeds == 5
        assert primary.adjusted_low < 0 and primary.resampled_adjusted_low < 0
        assert (primary.adjusted_high < 0) == (name == "NWCA")
        assert (primary.resampled_adjusted_high < 0) == (name == "NWCA")
        shifted = effects.loc[name, layout, "matched_minus_swapped"]
        assert shifted.positive_seeds == 5 and shifted.adjusted_low > 0
        assert shifted.resampled_adjusted_low > 0


def test_public_5c_detects_inconsistent_controls_and_draws():
    import pandas as pd
    from report_geolifeclef_area_hybrid import OUT, check_summaries

    old = pd.read_csv(OUT.parent / "geolifeclef_area_seeds/draws_v1.csv")
    seeds = sorted(old.training_seed.unique())
    draws = pd.read_csv(OUT / "draws_v1.csv")
    by_seed = pd.read_csv(OUT / "by_seed_v1.csv")
    effects = pd.read_csv(OUT / "effects_v1.csv")
    for col in ("distance", "supervised", "hybrid", "swapped"):
        bad = draws.copy()
        bad.loc[0, col] += 0.01
        with pytest.raises(AssertionError):
            check_summaries(bad, by_seed, effects, old, seeds)
    bad = draws.copy()
    bad.loc[0, "added_hits"] = 100
    with pytest.raises(ValueError, match="hit counts"):
        check_summaries(bad, by_seed, effects, old, seeds)
