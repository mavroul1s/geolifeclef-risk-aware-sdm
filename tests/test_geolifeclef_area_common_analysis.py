"""Small independent checks on 5D scoring. No private inputs required."""

import json

import numpy as np
import pytest
from build_geolifeclef_area_common import CONFIG
from score_geolifeclef_area_common import bootstrap_effect, contrasts, geographic
from score_geolifeclef_nwca import per_site
from validate_geolifeclef_area_common import group_eligible


def test_rebuild_ignores_repetition_and_counts_groups():
    groups = np.repeat([10, 20, 30], [25, 25, 4])
    train = np.arange(50)
    y = np.zeros((50, 4), bool)
    y[[0, 1, 25], 0] = True
    y[:24, 1] = True
    y[[0, 25], 2] = True
    y[:, 3] = True
    mask = np.full(50, 15)
    data = (train, np.arange(50, 54), y, None, mask, None)
    assert group_eligible(data, groups) == {0, 3}
    groups[-1] = 10
    with pytest.raises(ValueError):
        group_eligible(data, groups)
    groups[-1] = 30
    mask[0] = 1
    with pytest.raises(ValueError):
        group_eligible(data, groups)


def test_fixed_vocabulary_distance_reranks_all_scores_and_ties():
    train = np.arange(3)
    test = np.array([3])
    y = np.array([[1, 1, 1, 0], [1, 0, 0, 0], [1, 0, 0, 1]], bool)
    km = np.zeros((4, 4))
    km[3, :3] = [10, 20, 90]

    def rank(allowed):
        return geographic(km, (train, test, y, np.array(allowed), None, ""), 2, 100)

    np.testing.assert_array_equal(rank([0, 1, 2, 3]), [[0, 1]])
    np.testing.assert_array_equal(rank([1, 2, 3]), [[1, 2]])
    with pytest.raises(ValueError):
        rank([2, 1])


def test_test_denominator_includes_species_outside_shared_columns():
    truth = np.array([[1, 0, 1, 1, 1], [0, 0, 0, 0, 0]], bool)
    scores, hits = per_site(truth, np.array([[0, 1], [0, 1]]))
    np.testing.assert_array_equal(scores, [2 / 6, 0])
    np.testing.assert_array_equal(hits.sum(1), [1, 0])


def test_change_uses_within_site_pairing():
    rng = np.random.default_rng(42)
    dense = rng.random((2, 5, 7, 9))
    wide = rng.random(dense.shape)
    z = contrasts(dense, wide)
    np.testing.assert_allclose(z["change"], wide[1] - dense[1] - wide[0] + dense[0])
    np.testing.assert_allclose(contrasts(wide, dense)["change"], -z["change"])
    with pytest.raises(ValueError):
        contrasts(dense, wide[0])


def test_three_factor_resampling_against_literal_rows():
    cfg = json.loads(CONFIG.read_text())
    n = 123
    cfg["bootstrap_draws"] = n
    groups = np.array([1, 1, 2, 3, 3, 3])
    delta = np.random.default_rng(9).normal(0, 0.01, (5, 4, len(groups)))
    summary, values, samples = bootstrap_effect(groups, delta, 81, cfg, "supervised")
    rng = np.random.default_rng(81)
    gc = rng.multinomial(3, [1 / 3] * 3, n)
    dc = rng.multinomial(4, [1 / 4] * 4, n)
    sc = np.random.default_rng(cfg["seed_bootstrap_stream"]).multinomial(5, [1 / 5] * 5, n)
    brute = []
    for i in range(n):
        sites = np.repeat(np.arange(len(groups)), gc[i, groups - 1])
        draws = np.repeat(np.arange(4), dc[i])
        seeds = np.repeat(np.arange(5), sc[i])
        used = delta[:, draws, :][:, :, sites]
        np.testing.assert_allclose(used.mean((1, 2)), samples[:, i], atol=1e-14)
        brute.append(used[seeds].mean())
    np.testing.assert_allclose(values, delta.mean((1, 2)))
    np.testing.assert_allclose(
        [summary["adjusted_low"], summary["adjusted_high"]],
        np.quantile(brute, [0.0125, 0.9875]),
        atol=1e-14,
    )
    geo, _, _ = bootstrap_effect(groups, delta[:1], 81, cfg, "distance")
    assert geo["family_size"] == 1 and geo["low"] == geo["adjusted_low"] == geo["fixed_low"]
    with pytest.raises(ValueError):
        bootstrap_effect(groups, delta[:2], 81, cfg, "supervised")


def test_public_comparison_and_figure(tmp_path):
    import report_geolifeclef_area_common as report

    raw, pooled, margin = report.verify()
    for cohort in ("NEON", "NWCA"):
        means = raw.loc[cohort, "common"]["mean"]
        assert (means > 0).all() and (means < margin).all()
        assert pooled.loc[cohort, "supervised", "common"].adjusted_low > 0
    assert pooled.loc["NEON", "supervised", "change"].adjusted_high < 0
    wet = pooled.loc["NWCA", "supervised", "change"]
    assert wet.adjusted_low < 0 < wet.adjusted_high
    path = tmp_path / "common.png"
    report.plot(pooled, margin, path)
    assert path.read_bytes().startswith(b"\x89PNG")


def test_public_checks_reject_inconsistent_vocabulary_and_pairing():
    import pandas as pd
    import report_geolifeclef_area_common as report

    cfg = json.loads(CONFIG.read_text())
    reference = pd.read_csv(report.PREVIOUS / "draws_v1.csv")
    v = pd.read_csv(report.OUT / "vocabulary_v1.csv")
    v.loc[0, "common"] = v.loc[0, "original_wide"] + 1
    with pytest.raises(ValueError, match="eligible"):
        report.check_vocabulary(v, reference.set_index(report.KEYS).index, cfg)
    draws = pd.read_csv(report.OUT / "draws_v1.csv")
    seeds = pd.read_csv(report.OUT / "by_seed_v1.csv")
    effects = pd.read_csv(report.OUT / "effects_v1.csv")
    draws.loc[0, "common_supervised_dense"] += 0.01
    with pytest.raises(AssertionError):
        report.check_summaries(draws, seeds, effects, reference, cfg)
    draws.loc[0, "common_distance_dense_hits"] += 1
    draws.loc[0, "common_supervised_dense"] -= 0.01
    with pytest.raises(ValueError, match="Distance"):
        report.check_summaries(draws, seeds, effects, reference, cfg)


def test_paper_scores_keep_locked_and_exploratory_hits_separate():
    from report_geolifeclef_area_common import allocation_summary, verify

    _, pooled, _ = verify()
    summary = allocation_summary()
    assert len(summary) == 10
    for row in summary.itertuples():
        assert row.draws == (20 if row.cohort == "NEON" else 50)
        assert 0 <= row.positive_draws <= row.draws
        assert row.net_hits == pytest.approx(row.wide_hits - row.dense_hits)
        assert row.gain == pytest.approx(row.wide_f1 - row.dense_f1)
        if row.training_seeds != 1:
            expected = pooled.loc[row.cohort, row.method, row.eligibility]
            assert row.gain == pytest.approx(expected["mean"])
    neural = summary[summary.method == "supervised"].set_index(
        ["cohort", "eligibility", "training_seeds"], verify_integrity=True
    )
    assert neural.at[("NWCA", "original", 1), "net_hits"] == pytest.approx(7.10)
    assert neural.at[("NWCA", "original", 5), "net_hits"] == pytest.approx(14.128)
    for name, net, wins in [("NEON", 97.66, 19), ("NWCA", 43.012, 45)]:
        row = neural.loc[name, "common", 5]
        assert row.net_hits == pytest.approx(net)
        assert row.positive_draws == wins
