"""Reproduce the second edition of the field maps, network schematic and eligibility analysis.

Inputs are public gridded counts, cohort summaries, the 5B mean scores and Natural Earth.
Run the original plotting program separately for unchanged illustrations.
"""

import argparse
import hashlib
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapefile
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.patches import FancyArrowPatch, PathPatch, Rectangle
from matplotlib.path import Path as PlotPath
from plot_geolifeclef_inventory_maps import (
    ARMS,
    BASEMAP,
    BLUE,
    DIGEST,
    INK,
    LINE,
    MODELS,
    MUTED,
    OUT,
    ROOT,
    RUST,
    STUDIES,
    TEAL,
    URL,
    polygons,
    require,
    same,
    table,
    validate,
)
from rasterio.warp import transform
from shapely import segmentize
from shapely.geometry import box, shape
from shapely.geometry.polygon import orient
from shapely.ops import transform as project
from shapely.ops import unary_union

STATES = "ne_50m_admin_1_states_provinces_lines.zip"
STATE_HASH = "464e762020d198257a07f5f62eb7cbfc287fccbc0a6db788d8068b49844d951e"
CACHE = ROOT / "artifacts/field_paper_v2"
# Each view is an equal-area projection. The bounds only clip the background outlines.
VIEWS = {
    "EU": (3035, (-26, 24, 55, 72)),
    "AU": (3577, (111, -45, 156, -9)),
    "US": (5070, (-127, 23, -65, 51)),
    "AK": (3338, (-171, 53, -129, 73)),
}
LAND = "#E4EAEB"

EDGE = "#49616D"
GLC = "#864D18"
DARK = "#163F58"
COOL = ["#ABE0E3", "#399C9E", "#086F76", "#063653"]
WARM = ["#FDE2A3", "#F5AD59", "#D6632A", "#852810"]


def get_map(path, url, digest):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as stream:
            content = stream.read()
        require(hashlib.sha256(content).hexdigest() == digest)
        path.write_bytes(content)
    require(hashlib.sha256(path.read_bytes()).hexdigest() == digest)
    return path


def land_data(countries, states):
    get_map(countries, URL, DIGEST)
    get_map(states, URL.replace(BASEMAP, STATES), STATE_HASH)
    with shapefile.Reader(str(countries)) as data:
        raw = {
            r.record["ADM0_A3"]: shape(r.shape.__geo_interface__) for r in data.iterShapeRecords()
        }
    with shapefile.Reader(str(states)) as data:
        lines = [
            (r.record["ADM0_A3"], shape(r.shape.__geo_interface__))
            for r in data.iterShapeRecords()
            if r.record["ADM0_A3"] in {"AUS", "USA"}
        ]
    regions = {}
    for key, (epsg, bounds) in VIEWS.items():
        area = box(*bounds)
        code = "AUS" if key == "AU" else "USA"
        if key == "EU":
            pieces = [g.intersection(area) for g in raw.values() if g.intersects(area)]
            divisions = unary_union([p.boundary for g in pieces for p in polygons(g)])
            country = unary_union(pieces)
        else:
            country = raw[code].intersection(area)
            divisions = unary_union([line.intersection(area) for c, line in lines if c == code])
        regions[key] = Region(country, divisions, epsg)
    return regions


def path_for(geom):
    # Retain island outlines and holes such as the Great Lakes.
    paths = []
    for p in polygons(geom):
        if p.area < 1e5:
            continue
        p = orient(p)
        paths.extend(
            PlotPath(np.asarray(ring.coords), closed=True) for ring in [p.exterior, *p.interiors]
        )
    require(len(paths) > 0)
    return PlotPath.make_compound_path(*paths)


def lines_for(geom):
    if geom.is_empty:
        return
    if geom.geom_type in ("LineString", "LinearRing"):
        yield PlotPath(np.asarray(geom.coords))
    elif hasattr(geom, "geoms"):
        for member in geom.geoms:
            yield from lines_for(member)


class Region:
    def __init__(self, geom, divisions, epsg):
        self.geom = geom
        self.epsg = epsg
        # Identical frames across all predictors and metrics within a region.
        land = self.projected(geom)
        self.land = path_for(land)
        self.divisions = PlotPath.make_compound_path(*lines_for(self.projected(divisions)))
        self.bounds = land.bounds if epsg != 3035 else (2280000, 1200000, 6250000, 4360000)
        self.cache = {}

    def projected(self, geom):
        return project(
            lambda xs, ys: transform("EPSG:4326", f"EPSG:{self.epsg}", xs, ys),
            segmentize(geom, 0.12),
        ).simplify(2200, preserve_topology=True)

    def tile(self, r, c):
        if (r, c) not in self.cache:
            d = 1 if self.epsg == 3035 else 5
            # Europe shows whole cells. Clipping small Mediterranean islands to a
            # generalized shoreline would make at least one populated bin invisible.
            tile = box(d * c, d * r, d * c + d, d * r + d)
            geom = tile if self.epsg == 3035 else self.geom.intersection(tile)
            require(geom.area > 0)
            self.cache[r, c] = path_for(self.projected(geom))
        return self.cache[r, c]

    def render(self, ax, values, cmap, norm, small=False):
        x, y, u, v = self.bounds
        pad = (u - x) * 0.018
        ax.set(xlim=(x - pad, u + pad), ylim=(y - pad, v + pad))
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.add_patch(PathPatch(self.land, facecolor=LAND, edgecolor="none", lw=0))
        for (r, c), val in values.items():
            shape_path = self.tile(r, c)
            require(
                ax.viewLim.contains(*shape_path.get_extents().min)
                and ax.viewLim.contains(*shape_path.get_extents().max)
            )
            ax.add_patch(
                PathPatch(
                    shape_path,
                    fc=cmap(norm(val)),
                    ec="white",
                    lw=0.22 if self.epsg == 3035 else (0.48 if small else 0.7),
                )
            )
        ax.add_patch(
            PathPatch(
                self.divisions,
                fc="none",
                ec=EDGE,
                alpha=0.50,
                lw=0.34 if small or self.epsg == 3035 else 0.51,
            )
        )
        ax.add_patch(
            PathPatch(self.land, fc="none", ec=EDGE, alpha=0.96, lw=0.44 if small else 0.60)
        )


def map_axes(fig, area, key, vals, regions, cmap, norm, small=False):
    require(
        vals.index.is_unique
        and np.isfinite(vals).all()
        and vals.min() >= norm.vmin
        and vals.max() <= norm.vmax
    )
    alaska = (vals.index.get_level_values("row") >= 10) & (key == "US")
    ax = fig.add_axes(area)
    regions[key].render(ax, vals[~alaska], cmap, norm, small)
    if alaska.any():
        ak = ax.inset_axes([-0.017, -0.020, 0.284, 0.337])
        regions["AK"].render(ak, vals[alaska], cmap, norm, True)
        ak.text(
            1.0,
            0,
            "AK",
            ha="right",
            va="bottom",
            fontsize=8 if small else 9.5,
            color=MUTED,
            transform=ak.transAxes,
        )
    return ax


def text(fig, x, y, s, size=12, color=INK, bold=False, align="left", **kw):
    fig.text(
        x,
        y,
        s,
        ha=align,
        va="center",
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
        **kw,
    )


def rect(fig, x, y, w, h, color):
    fig.add_artist(Rectangle((x, y), w, h, facecolor=color, ec="none", transform=fig.transFigure))


def bar(fig, area, cmap, norm, ticks, labels):
    ax = fig.add_axes(area)
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax, orientation="horizontal", ticks=ticks
    )
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=11, pad=4)
    cb.set_ticklabels(labels)


def save(fig, out, name):
    fig.savefig(
        out / f"{name}_v2.png", dpi=360, facecolor="white", metadata={"Software": "Matplotlib"}
    )
    # Optional printer-ready vectors are kept separate from the PNG collection.
    if (out / "vector").is_dir():
        fig.savefig(
            out / "vector" / f"{name}_v2.pdf",
            facecolor="white",
            metadata={"CreationDate": None, "ModDate": None},
        )
    plt.close(fig)


def site_counts(cells, source):
    require(source.columns.tolist() == ["row", "column", "surveys"] and len(source) == 176)
    require(
        (source % 1 == 0).all().all()
        and source.surveys.min() >= 5
        and source.surveys.sum() == 19928
    )
    require(source.row.between(35, 57).all() and source.column.between(-9, 24).all())
    frames = {"Europe": source.set_index(["row", "column"], verify_integrity=True).surveys}
    for stage, name in STUDIES:
        sel = cells.loc[stage, name, "supervised", ARMS[stage][1]].reset_index()
        counts = sel.set_index(["row", "column"], verify_integrity=True).sites
        if name in frames:
            pd.testing.assert_series_equal(counts, frames[name])
        frames[name] = counts
    return frames


def locator(regions, counts, out):
    fig = plt.figure(figsize=(10.6, 8.35))
    headers = [
        (
            "Europe",
            "EU",
            "A   Europe   /   GeoLifeCLEF 2025",
            "Encoder pretraining",
            20000,
            "surveys",
        ),
        (
            "AusPlots",
            "AU",
            "B   Australia   /   AusPlots",
            "Development · five spatial folds",
            288,
            "sites",
        ),
        (
            "NEON",
            "US",
            "C   United States   /   NEON",
            "Development · five spatial folds",
            500,
            "plots",
        ),
        (
            "NWCA",
            "US",
            "D   United States   /   EPA NWCA",
            "Independent wetland test",
            204,
            "sites",
        ),
    ]
    for i, (name, key, heading, role, n, unit) in enumerate(headers):
        x = 0.014 + 0.507 * (i % 2)
        top = 0.971 - 0.498 * (i // 2)
        source = i == 0
        color = GLC if source else DARK
        text(fig, x, top, heading, 14.2, color, True)
        text(fig, x, top - 0.036, role, 12.4, color)
        values = counts[name]
        limits = [5, 20, 100, 500, 3000] if source else [5, 10, 20, 40, 65]
        cmap = ListedColormap(WARM if source else COOL)
        norm = BoundaryNorm(limits, cmap.N)
        map_axes(fig, [x, top - 0.358, 0.466, 0.293], key, values, regions, cmap, norm)
        text(fig, x, top - 0.384, f"{values.sum():,} of {n:,} {unit} shown", 12.1, INK, True)
        text(
            fig,
            x + 0.466,
            top - 0.384,
            f"{len(values)} cells at {1 if source else 5}°",
            11.8,
            MUTED,
            align="right",
        )
        labels = (
            ["5–19", "20–99", "100–499", "≥500"] if source else ["5–9", "10–19", "20–39", "≥40"]
        )
        for j, label in enumerate(labels):
            pos = x + ([0, 0.099, 0.220, 0.362] if source else [0, 0.117, 0.235, 0.355])[j]
            rect(fig, pos, top - 0.435, 0.023, 0.021, cmap(j))
            text(fig, pos + 0.029, top - 0.425, label, 11.3)
    rect(fig, 0.015, 0.511, 0.958, 0.0016, LINE)
    save(fig, out, "study_geography")


def error_maps(short, cells, regions, out):
    fig = plt.figure(figsize=(10.8, 10.05))
    columns = [
        ("tp", "TP   Correct", 10, ["#AAE1E3", "#158886", "#053B56"]),
        ("fp", "FP   Unrecorded", 35, ["#FFEDBA", "#EB9942", "#8C2811"]),
        ("fn", "FN   Missed", 80, ["#E0D4FA", "#9872B2", "#431564"]),
    ]
    for j, (metric, title, limit, palette) in enumerate(columns):
        x = 0.143 + j * 0.286
        cmap = LinearSegmentedColormap.from_list(metric, palette)
        norm = Normalize(0 if metric != "fp" else 10, limit)
        text(fig, x + 0.137, 0.972, title, 14.3, palette[-1], True, "center")
        ticks = np.linspace(norm.vmin, norm.vmax, 3)
        bar(fig, [x + 0.029, 0.939, 0.216, 0.013], cmap, norm, ticks, [f"{t:g}" for t in ticks])
        for i, (stage, name) in enumerate(STUDIES):
            arm = ARMS[stage][1]
            key = stage, name, "supervised", arm
            values = cells.loc[key][metric].droplevel("sites")
            base = 0.70 - 0.211 * i
            map_axes(
                fig,
                [x, base + 0.009, 0.275, 0.170],
                "AU" if name == "AusPlots" else "US",
                values,
                regions,
                cmap,
                norm,
                True,
            )
            text(
                fig,
                x + 0.137,
                base - 0.009,
                f"{short.loc[key, metric]:.2f}",
                13.1,
                palette[-1],
                True,
                "center",
            )
            if j == 0:
                text(
                    fig,
                    0.009,
                    base + 0.142,
                    "Australia" if name == "AusPlots" else "US",
                    11.3,
                    MUTED,
                )
                text(fig, 0.009, base + 0.113, name, 14, INK, True)
                text(fig, 0.009, base + 0.083, arm.title(), 12.3, TEAL, True)
                text(fig, 0.009, base + 0.056, f"Study {stage}", 11.4, MUTED)
                if i < 3:
                    rect(fig, 0.01, base - 0.032, 0.98, 0.0013, LINE)
    rect(fig, 0.014, 0.011, 0.021, 0.018, LAND)
    text(fig, 0.043, 0.020, "No estimate", 11.1, MUTED)
    text(
        fig,
        0.985,
        0.020,
        "Counts per site   ·   Printed means include all sites",
        11.4,
        INK,
        False,
        "right",
    )
    save(fig, out, "inventory_errors")


def map_summary(short, cells):
    result = []
    for stage, name in STUDIES:
        for model in MODELS:
            first, last = ARMS[stage]
            k = stage, name, model
            a, b = short.loc[k + (first,)], short.loc[k + (last,)]
            d = cells.loc[k + (last,)].f1 - cells.loc[k + (first,)].f1
            weights = d.index.get_level_values("sites").to_numpy()
            displayed = int(weights.sum())
            hidden = int(b.sites - displayed)
            shift = b.f1 - a.f1
            mapped = np.average(d, weights=weights)
            omitted = (b.sites * shift - d @ weights) / hidden if hidden else np.nan
            if hidden == 0:
                same(mapped, shift)
            result.append(
                {
                    "stage": stage,
                    "cohort": name,
                    "method": model,
                    "shown": displayed,
                    "withheld": hidden,
                    "all_gain": shift,
                    "shown_gain": mapped,
                    "withheld_gain": omitted,
                }
            )
    return pd.DataFrame(result)


def differences(short, cells, regions, out):
    fig = plt.figure(figsize=(10.7, 9.00))
    colors = [
        "#9B3814",
        "#D76428",
        "#ECA66B",
        "#FCE2B9",
        "#B8E5E3",
        "#68BFBE",
        "#228D96",
        "#094463",
    ]
    limits = [-0.09, -0.03, -0.015, -0.005, 0, 0.005, 0.015, 0.03, 0.09]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(limits, cmap.N)
    for i, (stage, name) in enumerate(STUDIES[2:]):
        y = 0.571 - 0.425 * i
        n = short.loc[stage, name, "distance", "wide"].sites
        title = "NEON" if name == "NEON" else "EPA NWCA"
        text(fig, 0.014, y + 0.404, f"{'AB'[i]}   United States   /   {title}", 14.3, DARK, True)
        for j, (model, title) in enumerate(
            [("supervised", "Sentinel-2 network"), ("distance", "Distance rule")]
        ):
            x = 0.011 + 0.502 * j
            key = stage, name, model
            d = cells.loc[key + ("wide",)].f1 - cells.loc[key + ("dense",)].f1
            shift = short.loc[key + ("wide",)].f1 - short.loc[key + ("dense",)].f1
            shown = d.index.get_level_values("sites").to_numpy().sum()
            if j == 0:
                text(
                    fig,
                    0.983,
                    y + 0.404,
                    f"{shown} of {int(n)} sites shown",
                    12,
                    MUTED,
                    False,
                    "right",
                )
            text(fig, x + 0.236, y + 0.357, title, 13.2, INK, True, "center")
            map_axes(
                fig, [x, y + 0.063, 0.473, 0.272], "US", d.droplevel("sites"), regions, cmap, norm
            )
            text(
                fig,
                x + 0.236,
                y + 0.039,
                f"{shift:+.4f} overall     ·     {sum(d > 0)} of {len(d)} cells gained",
                12.1,
                INK,
                False,
                "center",
            )
        if i == 0:
            rect(fig, 0.013, y + 0.008, 0.967, 0.0015, LINE)
    text(fig, 0.5, 0.137, "Change in site F1   (Wide − Dense)", 13.1, INK, True, "center")
    text(fig, 0.096, 0.111, "Dense higher", 11.8, colors[0], True)
    text(fig, 0.904, 0.111, "Wide higher", 11.8, colors[-1], True, "right")
    bar(
        fig,
        [0.092, 0.074, 0.816, 0.023],
        cmap,
        norm,
        limits,
        ["−.09", "−.03", "−.015", "−.005", "0", "+.005", "+.015", "+.03", "+.09"],
    )
    rect(fig, 0.315, 0.005, 0.023, 0.017, LAND)
    text(fig, 0.347, 0.014, "No estimate   ·   Fewer than five sites", 11.5, MUTED)
    save(fig, out, "allocation_geography")


def architecture(out):
    """Schematic of the supervised SentinelTransfer forward pass and the two training stages."""
    fig = plt.figure(figsize=(10.8, 8.48))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1080), ylim=(848, 0))
    ax.axis("off")
    mint = "#E0F2EF"
    sky = "#E4EEF6"
    gold = "#FDF0D9"

    def label(x, y, s, size=13, color=INK, bold=False, align="center"):
        ax.text(
            x,
            y,
            s,
            ha=align,
            va="center",
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
        )

    def line(points, color=MUTED, width=1.3, **kw):
        ax.plot(*zip(*points), color=color, lw=width, **kw)

    def arrow(x, y, x1, y1, color=EDGE):
        ax.add_patch(
            FancyArrowPatch(
                (x, y),
                (x1, y1),
                arrowstyle="-|>",
                mutation_scale=13,
                lw=1.4,
                color=color,
                shrinkA=0,
                shrinkB=0,
            )
        )

    def section(y, letter, name, detail):
        if y > 50:
            line([(12, y - 27), (1068, y - 27)], LINE, 1.1)
        label(12, y, letter, 16.3, TEAL, True, "left")
        label(48, y, name, 15.4, INK, True, "left")
        label(1064, y, detail, 12.5, MUTED, False, "right")

    def unit(x, y, w, h, top, bottom, fc, ec=TEAL):
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=fc, ec=ec, lw=1.15))
        label(x, y - 12, top, 12.6, ec, True)
        label(x, y + 13, bottom, 12.1, INK)

    def plus(x, y):
        ax.add_patch(plt.Circle((x, y), 13, fc="white", ec=TEAL, lw=1.35, zorder=3))
        label(x, y - 1, "+", 15, TEAL, True)

    def stack(x, y, side, colors, step):
        n = len(colors)
        for j, c in enumerate(colors):
            a = x - side / 2 + (j - 0.5 * (n - 1)) * step
            b = y - side / 2 - (j - 0.5 * (n - 1)) * step * 0.64
            ax.add_patch(Rectangle((a, b), side, side, fc=c, ec="white", lw=0.95))
        for t in np.linspace(0, side, 9)[1:-1]:
            line([(a + t, b), (a + t, b + side)], "white", 0.46, alpha=0.52)
            line([(a, b + t), (a + side, b + t)], "white", 0.46, alpha=0.52)

    section(23, "A", "From image to spatial tokens", "Tensor order   channels × height × width")
    stack(102, 119, 84, ["#AB5344", "#3E9574", "#4072A3", "#A26340", "#80B883", "#1C817D"], 8)
    stack(331, 119, 75, ["#84B4DC", "#6699CA", "#487FB6", BLUE], 7)
    stack(551, 119, 59, ["#A5DBD3", "#8ACDC5", "#6AB9B2", "#3B9E99", TEAL], 8)
    stack(756, 119, 42, ["#92BBC4", "#78ABB5", "#6494A8", "#4D7F93", "#2C657A", DARK], 8)
    for idx in range(8):
        ax.add_patch(
            Rectangle((929, 75 + idx * 11.3), 107, 8.3, fc=plt.cm.GnBu(0.41 + idx / 17), ec="none")
        )
    for left, right in [(181, 269), (399, 490), (613, 696), (813, 912)]:
        arrow(left, 119, right, 119)
    label(862, 93, "Flatten", 11.8, MUTED)
    for x, title, shape_, detail in [
        (102, "Sentinel-2", "6 × 64 × 64", "RGB, NIR, NDVI, NDWI"),
        (331, "Conv + residual", "32 × 32 × 32", "3 × 3, stride 2"),
        (551, "Conv + residual", "64 × 16 × 16", "3 × 3, stride 2"),
        (756, "Convolution", "192 × 8 × 8", "3 × 3, stride 2"),
        (982, "64 tokens", "64 × 192", "One per cell"),
    ]:
        label(x, 201, title, 13, INK, True)
        label(x, 230, shape_, 13.3, TEAL, True)
        label(x, 257, detail, 11.55, MUTED)
    section(314, "B", "Transformer encoder", "Three layers   ·   Four attention heads per layer")
    for idx in range(6):
        x = 27 + idx * 24
        ax.add_patch(Rectangle((x, 404), 18, 54, fc=GLC if idx == 0 else TEAL, ec="none"))
    label(96, 379, "CLS + 64", 13.1, DARK, True)
    label(100, 488, "Add positions", 12, MUTED)
    line([(178, 431), (232, 431)], EDGE)
    ax.add_patch(
        Rectangle((218, 354), 677, 147, fc="#F7FAFA", ec="#9FBCBF", ls="--", lw=1, zorder=0)
    )
    label(860, 374, "× 3", 12.3, TEAL, True)
    for l, end, x, w, title, details in [
        (231, 524, 377, 207, "Pre-norm attention", "4 heads × 48"),
        (540, 844, 696, 207, "Pre-norm MLP", "192 → 576 → 192"),
    ]:
        arrow(l, 431, x - w / 2 - 2, 431)
        unit(x, 431, w, 61, title, details, mint)
        arrow(x + w / 2 + 1, 431, end - 14, 431)
        line([(l + 17, 431), (l + 17, 379), (end, 379), (end, 400)], EDGE, 1.1)
        arrow(end, 399, end, 417)
        plus(end, 431)
    label(549, 482, "Residual addition after each sublayer", 11.5, MUTED)
    arrow(858, 431, 935, 431)
    for idx in range(6):
        ax.add_patch(
            Rectangle((943 + idx * 20, 404), 15, 54, fc=GLC if idx == 0 else BLUE, ec="none")
        )
    label(996, 379, "65 × 192", 12.8, DARK, True)
    label(996, 488, "Encoded", 12, MUTED)
    section(553, "C", "From tokens to a species list", "Pooling and classification at one site")
    unit(125, 623, 211, 60, "CLS token", "192 features", gold, GLC)
    unit(125, 705, 211, 60, "Mean of 64 tokens", "192 features", sky, BLUE)
    line([(231, 623), (263, 623), (263, 705), (231, 705)])
    arrow(263, 664, 302, 664)
    unit(417, 664, 222, 77, "Concatenate", "Layer norm · 384", mint)
    arrow(529, 664, 582, 664)
    unit(696, 664, 220, 77, "New linear head", "384 → C logits", sky, BLUE)
    arrow(807, 664, 861, 664)
    for i, w in enumerate([99, 87, 76, 53, 41]):
        ax.add_patch(Rectangle((865, 613 + 20 * i), w, 13, fc=TEAL if i < 3 else LINE, ec="none"))
    line([(858, 669), (969, 669)], RUST, 1.1, ls=(0, (3, 1)))
    label(1019, 644, "Top K", 13.3, TEAL, True)
    label(1019, 692, "Omit", 11.6, MUTED)
    line([(12, 757), (1068, 757)], LINE, 1)
    label(17, 787, "European pretraining", 12.8, GLC, True, "left")
    label(17, 819, "20,000 surveys · 512 logits", 12.3, INK, False, "left")
    arrow(277, 801, 330, 801)
    label(361, 787, "Transfer the encoder", 12.8, DARK, True, "left")
    label(361, 819, "Replace the source head", 12.3, INK, False, "left")
    arrow(607, 801, 662, 801)
    label(692, 787, "Fine-tune on local inventories", 12.8, TEAL, True, "left")
    label(692, 819, "C eligible species · K predictions per site", 12.3, INK, False, "left")
    save(fig, out, "architecture")


def verify_credits(credits, draws):
    require(
        credits.columns.tolist()
        == ["cohort", "method", "training_seed", "shared", "one_layout", "gain"]
    )
    require(
        len(credits) == 12
        and len(draws) == 350
        and not draws.duplicated(["cohort", "allocation_seed", "training_seed"]).any()
    )
    same(credits.shared + credits.one_layout, credits.gain)
    ref = draws.groupby(["cohort", "training_seed"]).mean(numeric_only=True)
    by_key = credits.set_index(["cohort", "method", "training_seed"], verify_integrity=True)
    for name in ("NEON", "NWCA"):
        group = ref.loc[name]
        same(by_key.loc[name, "distance", 0].gain, group.distance_wide - group.distance_dense)
        require(len(group) == 5)
        for seed, row in group.iterrows():
            same(
                by_key.loc[name, "supervised", seed].gain,
                row.supervised_wide - row.supervised_dense,
            )
    return credits.groupby(["cohort", "method"])[["shared", "one_layout", "gain"]].mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--basemap", type=Path, default=ROOT / "artifacts/field_paper_v1" / BASEMAP)
    parser.add_argument("--states", type=Path, default=CACHE / STATES)
    parser.add_argument("--vector", action="store_true", help="Also emit PDFs under OUT/vector")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.vector:
        (args.out / "vector").mkdir(exist_ok=True)
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "text.color": INK, "xtick.color": MUTED, "pdf.fonttype": 42}
    )
    short, cells, _ = validate(
        table("inventory_maps", "cohorts_v1"), table("inventory_maps", "cells_v1")
    )
    counts = site_counts(cells, table("inventory_maps", "source_cells_v2"))
    print(
        verify_credits(
            table("inventory_maps", "eligibility_credit_v2"), table("area_seeds", "draws_v1")
        )
    )
    print(map_summary(short, cells).to_string(index=False))
    areas = land_data(args.basemap, args.states)
    locator(areas, counts, args.out)
    architecture(args.out)
    error_maps(short, cells, areas, args.out)
    differences(short, cells, areas, args.out)


if __name__ == "__main__":
    main()
