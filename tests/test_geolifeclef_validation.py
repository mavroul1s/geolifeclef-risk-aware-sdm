import json

import numpy as np
import pandas as pd
import pytest
from audit_geolifeclef_validation import OTHER, RESULTS, ablations, pool, summarize


def summaries():
    table = pd.read_csv(RESULTS / "geolifeclef_validation/country_effects.csv")
    registry = json.loads((RESULTS / "experiment_registry.json").read_text())
    return table, {x["version"]: x["private_score"] for x in registry["official_submissions"]}


def test_pooling_before_country_weighting():
    rows = pd.DataFrame(dict(country=["A"] * 30 + ["B", "B", "C"], v30=[0] * 30 + [1, 1, -1]))
    result = pool(rows).set_index("country")
    assert set(result.index) == {"A", OTHER}
    assert result.loc[OTHER, "v30"] == pytest.approx(1 / 3)


def test_weighting_reversal_and_noop():
    table, scores = summaries()
    result = summarize(table, scores).set_index("version")
    assert result.loc[30, "pooled"] > 0 > result.loc[30, "outside_core"]
    assert result.loc[30, "country_mean"] < 0
    assert result.loc[32, "countries_up"] == 11
    assert not result.loc[33, "changed"]
    changed = result[result.changed]
    assert (np.sign(changed.pooled) == np.sign(changed.private_delta)).sum() == 2


def test_reject_incomplete_or_corrupt():
    table, scores = summaries()
    with pytest.raises(ValueError):
        summarize(table.iloc[1:], scores)
    table.loc[0, "v33"] = 0.00001
    with pytest.raises(ValueError):
        summarize(table, scores)


def test_orientation_of_paired_removals():
    a = ablations().set_index(["version", "component"])
    assert len(a) == 12
    np.testing.assert_allclose(a.full_gain - a.reduced_gain, a.full_minus_reduced, atol=1e-14)
    assert a.loc[(25, "adaptive_count"), "reduced_gain"] == pytest.approx(0)
    assert a.loc[(27, "candidate_ranking"), "full_minus_reduced"] == pytest.approx(0.01042235)
    assert a.loc[(32, "specialist"), "full_minus_reduced"] > 0.0015
