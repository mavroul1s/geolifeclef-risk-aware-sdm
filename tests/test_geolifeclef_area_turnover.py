"""Public checks for the post hoc turnover accounting in the shared-species study."""

import numpy as np
import pandas as pd
import pytest
from audit_geolifeclef_area_turnover import OUT, RESULT, check_table, partition


def test_identical_totals_can_hide_correct_species_turnover():
    truth = np.array([[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 0]], bool)
    dense = np.array([[0, 1], [0, 2], [0, 1]])
    wide = np.array([[1, 2], [2, 3], [2, 0]])
    counts = partition(truth, dense, wide)
    np.testing.assert_array_equal(counts, [[1, 1, 1], [0, 0, 1], [1, 1, 1]])
    np.testing.assert_array_equal(partition(truth, wide, dense), counts[:, [0, 2, 1]])
    np.testing.assert_array_equal(
        partition(truth, wide, wide[:, ::-1]), [[2, 0, 0], [0, 0, 0], [2, 0, 0]]
    )


@pytest.mark.parametrize("bad", [[[0, 0]], [[1, 3]], [[1, -1]], [[0.0, 1.0]], [[1]]])
def test_bad_calls_rejected(bad):
    with pytest.raises(ValueError):
        partition(np.ones((1, 3), bool), np.array([[1, 2]]), np.asarray(bad))


def test_turnover_reproduces_both_archived_hit_totals():
    table = pd.read_csv(RESULT)
    draws = pd.read_csv(OUT / "draws_v1.csv")
    pooled = check_table(table, draws)
    assert len(pooled) == 4
    for study, expected in [("NEON", 97.66), ("NWCA", 43.012)]:
        row = pooled.loc[study, "common"]
        assert row.gained - row.lost == pytest.approx(expected)
    table.loc[0, "gained"] += 1
    with pytest.raises(AssertionError):
        check_table(table, draws)
