"""Tests for the NEON matched-area study."""

import numpy as np
import pytest
from prepare_geolifeclef_neon_area import Inventory, membership, parent_of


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
