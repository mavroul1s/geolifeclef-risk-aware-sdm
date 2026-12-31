"""Show three official GeoLifeCLEF training windows and the encoder's two indices.

Use an authorized local copy of the PA-train TIFFs. The default destination is
ignored by Git. No field arrays, survey coordinates or predictions are exported.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from audit_geolifeclef_inventory_atlas import source_training_sites
from geolifeclef.transfer_sentinel import sentinel_channels
from matplotlib.lines import Line2D
from rasterio.warp import transform
from run_geolifeclef_sampling import ROOT, require
from run_geolifeclef_transfer_source import read_patch
from v27_notebook_core import construct_patch_path

DEFAULT = ROOT / "artifacts/field_paper_v3/stage"
COUNTRIES = ("Denmark", "Netherlands", "France")
INK = "#143342"
MUTED = "#49616D"
TEAL = "#006E69"
# Reflectance limits apply to all sites. Map the NIR band into red in the second row.
RGB = (0, 1, 2)
CIR = (3, 0, 1)
LOW = np.array([0.015, 0.015, 0.015, 0.05])
HIGH = np.array([0.15, 0.15, 0.15, 0.50])
SCALES = (("YlGn", 0.0, 0.9), ("Blues", -0.9, 0.0))


def select_examples(sites):
    """Choose one deterministic central ID per country, using no pixel or outcome data."""
    require(sites.index.is_unique, "Expected one row per training survey")
    chosen = []
    for country in COUNTRIES:
        ids = sites.index[sites.country == country].sort_values()
        require(len(ids) > 0, "Training country missing")
        chosen.append(ids[len(ids) // 2])
    return sites.loc[chosen]


def read_example(path, site):
    """Validate the native grid before calling the same reader as the source fit."""
    with rasterio.open(path) as src:
        require(src.shape == (64, 64) and src.res == (10, 10), "Unexpected native resolution")
        require(src.descriptions == ("red", "green", "blue", "nir"), "Wrong optical channels")
        require(src.crs is not None and src.crs.linear_units == "metre", "Expected metric grid")
        x, y = transform("EPSG:4326", src.crs, [site.lon], [site.lat])
        inverse = np.asarray(tuple(~src.transform)).reshape(3, 3)
        center = inverse[:2] @ [x[0], y[0], 1]
        require(np.max(np.abs(np.array(center) - 32)) <= 0.5, "Patch misses the survey centre")
        require(src.read_masks().all(), "Incomplete native coverage")
        native = src.read().astype(np.float32)
    image, spec = read_patch(path)
    require(spec[2] == RGB + (3,), "Unexpected band order in the source reader")
    np.testing.assert_array_equal(image, np.clip(native / 10000, 0, 2).astype(np.float16))
    return image


def four_views(image):
    """Plot optical bands before standardization. The two indices use the model code."""
    raw = image.astype(np.float32)
    # Mean and scale affect only the first four outputs, unused here.
    ndvi, ndwi = sentinel_channels(raw[None], np.zeros(4), np.ones(4))[0, 4:]
    red, green, _, nir = raw
    for actual, a, b in ((ndvi, nir, red), (ndwi, green, nir)):
        np.testing.assert_allclose(actual, (a - b) / np.maximum(a + b, 0.0001), atol=1e-7)
    scaled = np.clip((raw.transpose(1, 2, 0) - LOW) / (HIGH - LOW), 0, 1)
    return scaled[:, :, RGB], scaled[:, :, CIR], ndvi, ndwi


def render(patches, folder):
    """Keep the original 64-pixel grid and use the same scales within each row."""
    require(len(patches) == 3, "Expected three source surveys")
    # Use points to give every pixel the same physical width at publication size.
    w, h = 468, 518
    size, gap, left, top = 116, 5, 109, 22
    fig = plt.figure(figsize=(w / 72, h / 72), facecolor="white")

    def label(x, y, text, fontsize=9, bold=False, color=INK, align="left"):
        fig.text(
            x / w,
            1 - y / h,
            text,
            fontsize=fontsize,
            ha=align,
            va="center",
            fontweight="bold" if bold else "normal",
            color=color,
            family="DejaVu Sans",
        )

    def axis(x, y, dx, dy):
        return fig.add_axes((x / w, 1 - (y + dy) / h, dx / w, dy / h))

    for col, (country, patch) in enumerate(zip(COUNTRIES, patches)):
        x = left + col * (size + gap)
        label(x + size / 2, 9.5, country, 10.1, True, align="center")
        for row, values in enumerate(four_views(patch)):
            ax = axis(x, top + row * (size + gap), size, size)
            kw = {}
            if row > 1:
                cmap, low, high = SCALES[row - 2]
                require(low <= values.min() and values.max() <= high, "Index outside color scale")
                kw = dict(cmap=cmap, vmin=low, vmax=high)
            ax.imshow(values, origin="upper", interpolation="nearest", **kw)
            ax.set_axis_off()

    labels = [
        ("A   Visible", "Red, green, blue"),
        ("B   False color", "NIR, red, green"),
        ("C   NDVI", "(NIR − red) /\n(NIR + red)"),
        ("D   NDWI", "(green − NIR) /\n(green + NIR)"),
    ]
    for row, (title, desc) in enumerate(labels):
        y = top + row * (size + gap)
        label(1, y + 16, title, 10.1, True, TEAL)
        label(1, y + 40, desc, 9, color=MUTED)
        if row == 0:
            label(1, y + 61, "10 m per pixel", 9)
            # A 20-pixel span at the same scale as each tile.
            x0, x1 = 2, 2 + size * 20 / 64
            fig.add_artist(
                Line2D(
                    [x0 / w, x1 / w],
                    [1 - (y + 84) / h] * 2,
                    color=INK,
                    lw=2.8,
                    solid_capstyle="butt",
                )
            )
            label(x1 + 6, y + 84, "200 m", 8.6)
        elif row == 1:
            label(1, y + 74, "Brighter red shows\nstronger NIR\nreflectance.", 8.6)
        else:
            cmap, low, high = SCALES[row - 2]
            bar = axis(2, y + 69, 89, 8)
            bar.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=cmap)
            bar.set_axis_off()
            for j, v in enumerate(np.linspace(low, high, 3)):
                label(
                    2 + 89 * j / 2,
                    y + 88,
                    f"{v:.2f}".replace("-", "−"),
                    8.1,
                    align=("left", "center", "right")[j],
                )
    label(1, 511, "GeoLifeCLEF 2025   ·   Training surveys", 8.0, color=MUTED)
    label(467, 511, "Contains modified Copernicus Sentinel data", 8.0, color=MUTED, align="right")
    folder.mkdir(exist_ok=True, parents=True)
    name = folder / "sentinel_examples_v1"
    fig.savefig(name.with_suffix(".png"), dpi=360, metadata={"Software": "Matplotlib"})
    fig.savefig(name.with_suffix(".pdf"), dpi=360, metadata={"CreationDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patches", type=Path, help="PA-train tree or directory of extracted TIFFs")
    parser.add_argument("--out", type=Path, default=DEFAULT)
    args = parser.parse_args()
    sites = select_examples(source_training_sites())
    images = []
    for sid, row in sites.iterrows():
        file = construct_patch_path(args.patches, sid)
        if not file.exists():
            file = args.patches / file.name
        images.append(read_example(file, row))
    render(images, args.out)
    print("Verified three 64 × 64 RGB–NIR training patches at 10 m and both derived channels.")


if __name__ == "__main__":
    main()
