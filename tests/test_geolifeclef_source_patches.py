"""Public checks use generated tensors only, without survey IDs or satellite files."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import rasterio
from plot_geolifeclef_source_patches import four_views, read_example, select_examples
from rasterio.transform import Affine
from rasterio.warp import transform


def test_training_selection_is_order_independent_and_uses_upper_middle():
    rows = pd.DataFrame(
        {"country": ["France", "Denmark", "France", "Netherlands", "Denmark", "France"]},
        index=[1, 2, 3, 4, 5, 6],
    )
    for frame in (rows, rows.iloc[::-1]):
        assert select_examples(frame).index.tolist() == [5, 4, 3]
    with pytest.raises(ValueError, match="missing"):
        select_examples(rows.drop(index=4))
    with pytest.raises(ValueError, match="one row"):
        select_examples(pd.concat([rows, rows]))


def test_reflectance_stretch_and_both_indices():
    x = np.empty((4, 64, 64), np.float32)
    x[:] = np.array([0.06, 0.105, 0.015, 0.275])[:, None, None]
    x[:, 1, 1] = 0
    rgb, cir, vi, wi = four_views(x)
    np.testing.assert_allclose(rgb[0, 0], [1 / 3, 2 / 3, 0], atol=1e-6)
    np.testing.assert_allclose(cir[0, 0], [0.5, 1 / 3, 2 / 3], atol=1e-6)
    assert vi[0, 0] == pytest.approx((275 - 60) / (275 + 60))
    assert wi[0, 0] == pytest.approx((105 - 275) / (105 + 275))
    assert vi[1, 1] == wi[1, 1] == 0
    assert np.count_nonzero(rgb[:, :, 0]) == 4095
    with pytest.raises(ValueError):
        four_views(x[:, :63])


@pytest.mark.parametrize("change", ["none", "shift", "band", "resolution", "missing"])
def test_sensor_contract(tmp_path, change):
    path = tmp_path / "example.tiff"
    geo = Affine(10, 0, 499680, 0, -20 if change == "resolution" else -10, 4999680)
    lon, lat = transform("EPSG:32631", "EPSG:4326", [500000], [4999360])
    site = SimpleNamespace(lon=lon[0], lat=lat[0] + (0.001 if change == "shift" else 0))
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=64,
        width=64,
        count=4,
        dtype="int16",
        nodata=-1,
        crs="EPSG:32631",
        transform=geo,
    ) as dst:
        dst.descriptions = ("blue" if change == "band" else "red", "green", "blue", "nir")
        x = np.full((4, 64, 64), 1000, np.int16)
        x[:, 0, 1] = [-1 if change == "missing" else 500, 300, 400, 2700]
        dst.write(x)
    if change == "none":
        np.testing.assert_array_equal(read_example(path, site), (x / 10000).astype(np.float16))
    else:
        with pytest.raises(ValueError):
            read_example(path, site)
