"""Public-only check and figures for the field inventory paper, no plot files needed."""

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
from matplotlib.colors import LinearSegmentedColormap, Normalize, BoundaryNorm, ListedColormap
from matplotlib.patches import Rectangle
from shapely.geometry import box, shape

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/geolifeclef_inventory_maps"
BASEMAP = "ne_50m_admin_0_countries.zip"
URL = "https://naturalearth.s3.amazonaws.com/50m_cultural/" + BASEMAP
DIGEST = "5fed433373581fa648920435f937d95f2d3c0200e067409c6478dcdf1b853139"
INK, MUTED, LINE = "#172F3A", "#506572", "#CFDADD"
TEAL, BLUE, RUST, VIOLET = "#00766F", "#31598A", "#BB512D", "#764B94"
STUDIES = [("2B", "AusPlots"), ("2B", "NEON"), ("3", "NEON"), ("4", "NWCA")]
ARMS = {"2B": ("stratified", "spread"), "3": ("dense", "wide"), "4": ("dense", "wide")}
MODELS = {"supervised": "Sentinel-2", "distance": "Distance"}
METRICS = ["tp", "fp", "fn", "ineligible_fn", "eligible_fn", "f1"]
KEYS = ["stage", "cohort", "method", "layout"]
CELL = ["row", "column", "sites"]


def require(condition):
    if not condition:
        raise ValueError("Invalid public map aggregates")


def same(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-8)


def table(name, filename):
    return pd.read_csv(ROOT / f"results/geolifeclef_{name}/{filename}.csv")


def reference(stage, cohort, model, arm):
    name = {"2B": "sampling_transfer", "3": "neon_area", "4": "nwca"}[stage]
    draws = table(name, "field_draws")
    effects = table(name, "field_comparisons")
    if stage == "2B":
        m = "labels_tuned" if model == "supervised" else model
        subset = draws[(draws.cohort == cohort.lower()) & (draws.arm == m) & (draws.policy == arm)]
        mask = (
            (effects.cohort == cohort.lower())
            & (effects.arm_a == m)
            & (effects.arm_b == m)
            & (effects.policy_a == "spread")
            & (effects.policy_b == "stratified")
        )
    else:
        matched = stage == "3" and model == "supervised"
        if stage == "3":
            m = "supervised_matched" if matched and arm == "dense" else model
            subset = draws[(draws.arm == m) & (draws.allocation == arm)]
        else:
            subset = draws[(draws.method == model) & (draws.arm == arm)]
        mask = effects.contrast == model + "_wide_minus_dense" + ("_matched" if matched else "")
    require(mask.sum() == 1 and len(subset) == subset.seed.nunique())
    return subset, effects[mask].iloc[0]


def validate(cohorts, cells):
    require(list(cells) == KEYS + CELL + METRICS)
    require(
        list(cohorts) == KEYS + ["sites", "draws"] + METRICS + ["gained_per_draw", "lost_per_draw"]
    )
    require((cells.sites >= 5).all() and (cells[CELL] % 1 == 0).all().all())
    require(not cells.duplicated(KEYS + ["row", "column"]).any())
    require(len(cohorts) == 16 and len(cells) == 320 and not cohorts.duplicated(KEYS).any())
    require(set(map(tuple, cells[KEYS].values)) == set(map(tuple, cohorts[KEYS].values)))
    for frame in [cohorts, cells]:
        require(np.isfinite(frame[METRICS]).all().all() and (frame[METRICS] >= 0).all().all())
        require((frame.f1 <= 1).all())
        same(frame.fn, frame.ineligible_fn + frame.eligible_fn)
    short = cohorts.set_index(KEYS)
    intervals = {}
    mapped = cells.set_index(KEYS + CELL).sort_index()
    for stage, name in STUDIES:
        n, recorded, shown = {
            "AusPlots": (288, 10760, 278),
            "NEON": (500, 15545, 500),
            "NWCA": (204, 7184, 162),
        }[name]
        common = None
        for model in MODELS:
            first, last = ARMS[stage]
            for arm in [first, last]:
                key = (stage, name, model, arm)
                row, grid = short.loc[key], mapped.loc[key]
                if common is None:
                    common = grid
                require(common.index.equals(grid.index))
                other = mapped.loc[stage, name, "supervised", arm]
                same(grid.ineligible_fn, other.ineligible_fn)
                same(grid.tp + grid.fp, common.tp + common.fp)
                same(grid.tp + grid.fn, common.tp + common.fn)
                counts = grid.index.get_level_values("sites")
                require(counts.to_numpy().sum() == shown)
                draws, effect = reference(*key)
                require(len(draws) == row.draws and row.sites == n)
                same((row.tp + row.fn) * n, recorded)
                same(row.tp * n, draws.hits.mean())
                same((row.tp + row.fp) * n, draws.slots.mean() if stage != "4" else n * 25)
                same(row.f1, draws.sample_f1.mean())
                observed = grid[METRICS].to_numpy().T @ counts.to_numpy()
                totals = row[METRICS].to_numpy() * n
                require((observed <= totals + 1e-8).all())
                if shown == n:
                    same(observed, totals)
            before = short.loc[stage, name, model, first]
            same([before.gained_per_draw, before.lost_per_draw], [0, 0])
            require(
                0 <= row.gained_per_draw <= row.tp * n and 0 <= row.lost_per_draw <= before.tp * n
            )
            if stage != "2B":
                totals = table("neon_area" if stage == "3" else "nwca", "field_comparisons")
                shift = totals.loc[totals.contrast == "eligibility_wide_minus_dense", "mean"].item()
                same((before.ineligible_fn - row.ineligible_fn) * n / recorded, shift)
            same((row.tp - before.tp) * n, row.gained_per_draw - row.lost_per_draw)
            same(row.f1 - before.f1, effect["mean"])
            intervals[stage, name, model] = effect
    return short, mapped, intervals


def basemap(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as stream:
            content = stream.read()
        require(hashlib.sha256(content).hexdigest() == DIGEST)
        path.write_bytes(content)
    require(hashlib.sha256(path.read_bytes()).hexdigest() == DIGEST)
    with shapefile.Reader(str(path)) as dataset:
        return {
            r.record["ADM0_A3"]: shape(r.shape.__geo_interface__)
            for r in dataset.iterShapeRecords()
            if r.record["ADM0_A3"] in ("USA", "AUS")
        }


# Bounds for country outlines only. All survey information enters through coarse grid indices.
FRAMES = {"AUS": (111, -45, 156, -9), "USA": (-127, 23, -65, 51), "AK": (-169, 54, -129, 73)}


def polygons(geom):
    if geom.is_empty:
        return
    if geom.geom_type == "Polygon":
        yield geom
    elif hasattr(geom, "geoms"):
        for member in geom.geoms:
            yield from polygons(member)


def draw_land(ax, region, land, values, cmap, norm):
    x, y, east, north = FRAMES[region]
    country = land["AUS" if region == "AUS" else "USA"].intersection(box(x, y, east, north))
    for poly in polygons(country):
        ax.fill(*poly.exterior.xy, color="#E6ECEE", lw=0)
    for (r, c, _), v in values.items():
        cell = country.intersection(box(5 * c, 5 * r, 5 * c + 5, 5 * r + 5))
        require(cell.area > 0)
        for poly in polygons(cell):
            ax.fill(
                *poly.exterior.xy, facecolor=cmap(norm(v)), edgecolor="white", lw=0.65, zorder=2
            )
    for poly in polygons(country):
        if poly.area > 0.08:
            ax.plot(*poly.exterior.xy, color="#617984", lw=0.38, zorder=3)
    ax.set(xlim=(x, east), ylim=(y, north))
    ax.set_aspect({"USA": 1.22, "AUS": 1.09, "AK": 1.45}[region])
    ax.set_axis_off()


def map_axis(ax, name, values, land, cmap, norm):
    require(np.isfinite(values).all() and values.min() >= norm.vmin and values.max() <= norm.vmax)
    if name == "AusPlots":
        draw_land(ax, "AUS", land, values, cmap, norm)
        return
    alaska = values.index.get_level_values("row") >= 10
    draw_land(ax, "USA", land, values[~alaska], cmap, norm)
    if alaska.any():
        ak = ax.inset_axes([-0.02, -0.039, 0.253, 0.31])
        draw_land(ak, "AK", land, values[alaska], cmap, norm)
        ak.text(
            0.95,
            0.05,
            "AK",
            ha="right",
            va="bottom",
            fontsize=7.6,
            transform=ak.transAxes,
            color=MUTED,
        )


def save(fig, folder, name):
    fig.savefig(
        folder / (name + "_v1.png"), dpi=300, facecolor="white", metadata={"Software": "Matplotlib"}
    )
    plt.close(fig)


def colorbar(fig, where, cmap, norm, ticks, labels=None):
    ax = fig.add_axes(where)
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax, orientation="horizontal", ticks=ticks
    )
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=10, pad=4)
    if labels:
        cb.set_ticklabels(labels)


def error_maps(short, cells, land, folder):
    fig = plt.figure(figsize=(10.5, 9.3))
    cols = [
        ("tp", "TP   |   Correct", (0, 10), ["#BDECE6", "#27998C", "#00483F"]),
        ("fp", "FP   |   Unrecorded", (10, 35), ["#FFE6B8", "#EA9147", "#99391B"]),
        ("fn", "FN   |   Missed", (0, 80), ["#E1DBFA", "#9681C7", "#422365"]),
    ]
    for j, (metric, title, limits, palette) in enumerate(cols):
        left = 0.168 + 0.278 * j
        cmap = LinearSegmentedColormap.from_list(metric, palette)
        norm = Normalize(*limits)
        fig.text(
            left + 0.13, 0.962, title, ha="center", weight="bold", fontsize=13, color=palette[-1]
        )
        colorbar(fig, [left + 0.025, 0.931, 0.21, 0.012], cmap, norm, np.linspace(*limits, 3))
        for i, (stage, name) in enumerate(STUDIES):
            arm = ARMS[stage][1]
            key = (stage, name, "supervised", arm)
            subset = cells.loc[key]
            row = short.loc[key]
            y = [0.67, 0.455, 0.24, 0.025][i]
            ax = fig.add_axes([left, y + 0.02, 0.26, 0.187])
            map_axis(ax, name, subset[metric], land, cmap, norm)
            fig.text(
                left + 0.13, y + 0.002, f"{row[metric]:.2f} per site", ha="center", fontsize=11.2
            )
            if j == 0:
                shown = subset.index.get_level_values("sites").to_numpy().sum()
                fig.text(0.009, y + 0.13, name, fontsize=14, weight="bold")
                fig.text(0.009, y + 0.102, f"{arm.title()}  ·  {stage}", color=TEAL, fontsize=11.5)
                fig.text(
                    0.009,
                    y + 0.055,
                    f"{shown} of {int(row.sites)}\nsites mapped",
                    fontsize=10.4,
                    linespacing=1.3,
                    color=MUTED,
                )
                if i:
                    fig.add_artist(
                        plt.Line2D(
                            [0.01, 0.99],
                            [y + 0.21] * 2,
                            transform=fig.transFigure,
                            lw=0.65,
                            color=LINE,
                        )
                    )
    save(fig, folder, "inventory_errors")


def difference_maps(short, cells, land, folder):
    fig = plt.figure(figsize=(10.5, 6.95))
    palette = [
        "#953116",
        "#CA5728",
        "#EE9365",
        "#FFD9AC",
        "#BBE8DA",
        "#6AC8B6",
        "#249D8B",
        "#005E55",
    ]
    cmap = ListedColormap(palette)
    limits = [-0.09, -0.03, -0.015, -0.005, 0, 0.005, 0.015, 0.03, 0.09]
    norm = BoundaryNorm(limits, len(palette))
    for j, (m, title) in enumerate(MODELS.items()):
        left = 0.145 + j * 0.425
        fig.text(left + 0.20, 0.954, title, ha="center", weight="bold", fontsize=15)
        for i, (stage, name) in enumerate(STUDIES[2:]):
            key = (stage, name, m)
            delta = cells.loc[key + ("wide",)].f1 - cells.loc[key + ("dense",)].f1
            overall = short.loc[key + ("wide",)].f1 - short.loc[key + ("dense",)].f1
            y = 0.555 - i * 0.402
            if j == 0:
                n = delta.index.get_level_values("sites").to_numpy().sum()
                fig.text(0.009, y + 0.205, name, weight="bold", fontsize=14)
                fig.text(
                    0.009, y + 0.14, f"{n} sites\n{len(delta)} cells", fontsize=11, color=MUTED
                )
            ax = fig.add_axes([left, y + 0.035, 0.40, 0.344])
            map_axis(ax, name, delta, land, cmap, norm)
            fig.text(
                left + 0.20,
                y,
                f"All sites   {overall:+.4f}      |      {sum(delta>0)}/{len(delta)} cells gained",
                ha="center",
                fontsize=11.2,
            )
    colorbar(
        fig,
        [0.20, 0.072, 0.65, 0.023],
        cmap,
        norm,
        limits,
        ["−.09", "−.03", "−.015", "−.005", "0", "+.005", "+.015", "+.03", "+.09"],
    )
    fig.text(0.174, 0.075, "Dense higher", ha="right", color=RUST, weight="bold", fontsize=10.8)
    fig.text(0.87, 0.075, "Wide higher", color=TEAL, weight="bold", fontsize=10.8)
    save(fig, folder, "allocation_geography")


def design(folder):
    fig, ax = plt.subplots(figsize=(10.5, 3.8))
    fig.subplots_adjust(left=0.01, bottom=0.01, right=0.99, top=0.99)
    ax.set(xlim=(0, 30), ylim=(0, 10.9), aspect="equal")
    ax.axis("off")
    for x, label in [(0, "Allocation"), (10, "Site A"), (15, "Site B"), (19.2, "After 50 pairs")]:
        ax.text(
            x, 10, label, weight="bold", fontsize=13.2, ha="center" if x in (10, 15) else "left"
        )
    for y in [9.5, 5.25]:
        ax.plot([0, 30], [y, y], lw=0.95, color=LINE)
    for name, color, y, desc, total, masks in [
        (
            "Dense",
            BLUE,
            7.36,
            "One site per pair",
            "50 sites  ×  400 m²",
            [[1, 1, 1, 1], [0, 0, 0, 0]],
        ),
        (
            "Wide",
            TEAL,
            3.16,
            "Both sites per pair",
            "100 sites  ×  200 m²",
            [[1, 1, 0, 0], [0, 1, 0, 1]],
        ),
    ]:
        ax.text(0, y + 0.16, name, fontsize=16, weight="bold", color=color)
        ax.text(0, y - 0.78, desc, fontsize=12)
        for x, mask in zip([10, 15], masks, strict=True):
            for i, v in enumerate(mask):
                ax.add_patch(
                    Rectangle(
                        (x - 1.6 + 1.65 * (i % 2), y + 0.025 - 1.65 * (i // 2)),
                        1.54,
                        1.54,
                        fc=color if v else "#E6ECEE",
                        ec="none",
                    )
                )
        ax.text(19.2, y + 0.16, total, fontsize=14, weight="bold")
        ax.text(19.2, y - 0.78, "200 units  ·  2 hectares", fontsize=12.4, color=MUTED)
    ax.text(
        0,
        0.15,
        "One square represents 100 m². Shaded units enter training. Grey units are omitted.",
        fontsize=11.4,
        color=MUTED,
    )
    save(fig, folder, "sampling_design")


def forest(effects, folder):
    fig, ax = plt.subplots(figsize=(10.5, 4.7))
    fig.subplots_adjust(left=0.33, bottom=0.13, right=0.705, top=0.91)
    ax.set(xlim=(-0.012, 0.031), ylim=(-0.65, 8.5))
    ax.axvline(0, color=MUTED, lw=1)
    ax.axvline(0.01, color=RUST, lw=1, ls=(0, (4, 3)))
    ax.set_yticks([])
    ax.set_xticks([-0.01, 0, 0.01, 0.02, 0.03], ["−.01", "0", "+.01", "+.02", "+.03"])
    ax.tick_params(length=0, labelsize=11.5, pad=5)
    ax.spines[:].set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(LINE)
    for x, label in [
        (-0.048, "Comparison"),
        (-0.030, "Predictor"),
        (0.009, "Change in site F1"),
        (0.033, "Mean     [95% interval]"),
    ]:
        ax.text(x, 8.9, label, weight="bold", fontsize=12.4, ha="center" if x == 0.009 else "left")
    for i, (stage, name) in enumerate(STUDIES):
        y = [7.85, 5.76, 3.34, 1.23][i]
        ax.text(-0.048, y, name, va="center", weight="bold", fontsize=12)
        ax.text(
            -0.048,
            y - 0.86,
            "Spread − Strat." if stage == "2B" else "Wide − Dense",
            color=MUTED,
            va="center",
            fontsize=10.7,
        )
        if i:
            ax.plot(
                [-0.048, 0.063],
                [y + (0.76 if i == 2 else 0.6)] * 2,
                color=LINE,
                lw=0.8,
                clip_on=False,
            )
        for j, (m, title) in enumerate(MODELS.items()):
            v = effects[stage, name, m]
            mu, lo, hi = v["mean"], v.crossed_low, v.crossed_high
            yy = y - 0.86 * j
            color = [TEAL, BLUE][j]
            ax.text(-0.030, yy, title, va="center", color=color, fontsize=11.6)
            ax.plot([lo, hi], [yy, yy], color=color, lw=2.2, solid_capstyle="round")
            ax.plot(mu, yy, marker="os"[j], ms=8.2, mec="white", mew=0.8, color=color)
            ax.text(
                0.033,
                yy,
                f"{mu:+.4f}  [{lo:+.4f}, {hi:+.4f}]".replace("-", "−"),
                fontsize=11.4,
                va="center",
                color=color,
            )
    save(fig, folder, "allocation_effects")


def partition(short, folder):
    fig, ax = plt.subplots(figsize=(10.5, 3.55))
    fig.subplots_adjust(left=0.215, right=0.965, top=0.81, bottom=0.18)
    ax.set(xlim=(0, 100), ylim=(-0.54, 4))
    ax.set_yticks([])
    ax.set_xticks(np.arange(0, 101, 20), [f"{i}%" for i in range(0, 101, 20)])
    ax.tick_params(length=0, labelsize=11, pad=6)
    ax.spines[:].set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(LINE)
    for i, (stage, name) in enumerate(STUDIES[2:]):
        for j, layout in enumerate(["dense", "wide"]):
            s = short.loc[stage, name, "supervised", layout]
            y = 3.45 - 2.37 * i - j * 0.98
            ax.text(-26, y, name, va="center", weight="bold", fontsize=12.4)
            ax.text(-12.4, y, layout.title(), va="center", fontsize=12.4)
            left = 0
            for field, color, fg in [
                ("tp", TEAL, "white"),
                ("eligible_fn", "#A9DCD6", INK),
                ("ineligible_fn", "#D5DDEA", INK),
            ]:
                width = 100 * s[field] / (s.tp + s.fn)
                ax.barh(y, width, 0.78, left=left, color=color, edgecolor="white", lw=0.8)
                ax.text(
                    left + width / 2,
                    y,
                    f"{width:.1f}",
                    ha="center",
                    va="center",
                    weight="bold",
                    color=fg,
                    fontsize=11.4,
                )
                left += width
            same(left, 100)
    for x, label, col in [
        (0.012, "Correctly predicted", TEAL),
        (0.315, "Eligible but missed", "#A9DCD6"),
        (0.626, "Outside the vocabulary", "#D5DDEA"),
    ]:
        fig.add_artist(Rectangle((x, 0.91), 0.023, 0.049, transform=fig.transFigure, fc=col))
        fig.text(x + 0.034, 0.916, label, fontsize=12.2, weight="bold")
    save(fig, folder, "eligibility")


def followups(folder):
    seeds = table("area_seeds", "by_seed_v1").query("metric=='supervised'")
    pooled = table("area_seeds", "effects_v1").query("metric=='supervised'").set_index("contrast")
    hybrid = (
        table("area_hybrid", "effects_v1")
        .query("family=='primary'")
        .set_index(["cohort", "layout"])
    )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 3.68))
    fig.subplots_adjust(left=0.119, right=0.963, wspace=0.50, top=0.78, bottom=0.19)
    for a, title, subtitle, ticks in [
        (
            ax,
            "A   Wide minus Dense",
            "Sentinel-2 across five training seeds",
            [0, 0.01, 0.02, 0.03],
        ),
        (
            bx,
            "B   Hybrid minus distance",
            "Fixed combination of both rankings",
            [-0.03, -0.02, -0.01, 0, 0.01],
        ),
    ]:
        a.text(-0.27, 1.22, title, transform=a.transAxes, weight="bold", fontsize=13.4)
        a.text(-0.27, 1.085, subtitle, transform=a.transAxes, fontsize=11.4, color=MUTED)
        a.axvline(0, color=MUTED, lw=0.9)
        a.set_xticks(ticks, [f"{t:+.2f}".replace("-", "−") if t else "0" for t in ticks])
        a.set_yticks([])
        a.tick_params(length=0, labelsize=11, pad=6)
        a.set_ylim(-0.6, 3.8)
        a.spines[:].set_visible(False)
        a.spines["bottom"].set_visible(True)
        a.spines["bottom"].set_color(LINE)
    ax.set_xlim(-0.004, 0.032)
    ax.axvline(0.01, color=RUST, lw=1, ls="--")
    bx.set_xlim(-0.037, 0.013)
    for i, (_, name) in enumerate(STUDIES[2:]):
        y = 2.65 - i * 2.15
        color = [TEAL, BLUE][i]
        d = pooled.loc[name]
        ax.text(-0.014, y, name, weight="bold", color=color, fontsize=12, va="center")
        ax.plot([d.resampled_adjusted_low, d.resampled_adjusted_high], [y, y], color=color, lw=2.4)
        ax.plot(d["mean"], y, "D", color=color, ms=8, mec="white")
        s = seeds[seeds.contrast == name]
        ax.scatter(s["mean"], y + np.linspace(0.28, 0.83, len(s)), s=23, color=color, marker="o")
        ax.text(d["mean"], y - 0.53, f'{d["mean"]:+.4f}', ha="center", color=color, fontsize=11.5)
        for j, layout in enumerate(["dense", "wide"]):
            d = hybrid.loc[name, layout]
            yy = y + 0.56 - j * 0.97
            bx.text(
                -0.054,
                yy,
                f"{name}\n{layout.title()}",
                color=color,
                va="center",
                fontsize=10.7,
                linespacing=1.05,
            )
            bx.plot([d.adjusted_low, d.adjusted_high], [yy, yy], color=color, lw=2.4)
            bx.plot(d["mean"], yy, "D", color=color, ms=8, mec="white")
    save(fig, folder, "robustness")


def heat_values(draws, per_seed, name):
    subset = draws[draws.cohort == name]
    keys = ["training_seed", "allocation_seed"]
    require(not subset.duplicated(keys).any())
    same(subset.supervised_gain, subset.supervised_wide - subset.supervised_dense)
    same(subset.interaction + subset.supervised_gain, subset.distance_wide - subset.distance_dense)
    matrix = subset.pivot(index=keys[0], columns=keys[1], values="supervised_gain").sort_index()
    expected = per_seed[(per_seed.metric == "supervised") & (per_seed.contrast == name)]
    require(matrix.shape == (5, 20 if name == "NEON" else 50))
    require(matrix.index.tolist() == expected.training_seed.tolist())
    require(matrix.columns.tolist() == [821971 + 1000 * i for i in range(matrix.shape[1])])
    same(matrix.mean(axis=1), expected["mean"])
    require(np.isfinite(matrix.to_numpy()).all())
    return matrix.to_numpy()


def heatmap(folder):
    draws = table("area_seeds", "draws_v1")
    per_seed = table("area_seeds", "by_seed_v1")
    fig = plt.figure(figsize=(10.5, 5.85))
    cmap = LinearSegmentedColormap.from_list(
        "site gain", ["#AE4017", "#F5AD6E", "#FFF4DA", "#7DCCBC", "#117B76", "#00443E"]
    )
    norm = Normalize(-0.03, 0.045)
    for i, (_, name) in enumerate(STUDIES[2:]):
        matrix = heat_values(draws, per_seed, name)
        n = matrix.shape[1]
        height = 0.243
        bottom = 0.65 - i * 0.406
        ax = fig.add_axes([0.104, bottom, 0.77, height])
        ax.pcolormesh(matrix, cmap=cmap, norm=norm, edgecolors="white", linewidth=0.42)
        ax.invert_yaxis()
        ax.set_yticks(np.arange(5) + 0.5, ["Seed 1", "Seed 2", "Seed 3", "Seed 4", "Seed 5"])
        ticks = [1, *range(5, n + 1, 5)]
        ax.set_xticks(np.array(ticks) - 0.5, ticks)
        ax.tick_params(labelsize=10.4, length=0, pad=5)
        ax.spines[:].set_visible(False)
        fig.text(
            0.104,
            bottom + height + 0.028,
            f"{name}     {n} paired allocations",
            weight="bold",
            fontsize=13.6,
        )
        fig.text(
            0.992, bottom + height + 0.028, "Positive", weight="bold", ha="right", fontsize=11.3
        )
        for j, hits in enumerate((matrix > 0).sum(axis=1)):
            fig.text(
                0.986,
                bottom + height * (1 - (j + 0.5) / 5),
                f"{hits} / {n}",
                va="center",
                ha="right",
                fontsize=11.3,
            )
    colorbar(
        fig,
        [0.225, 0.083, 0.55, 0.033],
        cmap,
        norm,
        [-0.03, -0.015, 0, 0.015, 0.03, 0.045],
        ["−.030", "−.015", "0", "+.015", "+.030", "+.045"],
    )
    fig.text(0.20, 0.086, "Dense higher", ha="right", weight="bold", color=RUST, fontsize=11)
    fig.text(0.80, 0.086, "Wide higher", weight="bold", color=TEAL, fontsize=11)
    save(fig, folder, "seed_heatmap")


def turnover_chart(short, folder):
    fig, ax = plt.subplots(figsize=(10.5, 4.35))
    fig.subplots_adjust(left=0.30, right=0.86, top=0.81, bottom=0.07)
    ax.set(xlim=(-550, 800), ylim=(-0.54, 8.15))
    ax.set_axis_off()
    for x, label, align, color in [
        (-1245, "Study", "left", INK),
        (-870, "Predictor", "left", INK),
        (-175, "Lost", "center", RUST),
        (235, "Gained", "center", TEAL),
        (1090, "Net change", "right", INK),
    ]:
        ax.text(x, 8.55, label, color=color, fontsize=12, weight="bold", ha=align)
    for i, (stage, name) in enumerate(STUDIES):
        y = [7.55, 5.46, 3.37, 1.28][i]
        arm = ARMS[stage][1]
        ax.text(-1245, y, name, va="center", weight="bold", fontsize=11.8)
        ax.text(
            -1245, y - 0.83, f"{arm.title()}  ({stage})", va="center", color=MUTED, fontsize=10.9
        )
        if i:
            ax.plot([-1245, 1090], [y + 0.63] * 2, color=LINE, lw=0.8, clip_on=False)
        for j, (model, title) in enumerate(MODELS.items()):
            v = short.loc[stage, name, model, arm]
            yy = y - 0.83 * j
            lost, added = v.lost_per_draw, v.gained_per_draw
            ax.text(-870, yy, title, va="center", fontsize=11.1)
            for sign, amount, col, align in [(-1, lost, RUST, "right"), (1, added, TEAL, "left")]:
                ax.barh(yy, sign * amount, height=0.54, color=col)
                ax.text(
                    sign * (amount + 15),
                    yy,
                    f"{amount:.2f}",
                    color=col,
                    ha=align,
                    va="center",
                    fontsize=10.9,
                )
            ax.text(
                1090,
                yy,
                f"{added-lost:+.2f}",
                ha="right",
                va="center",
                weight="bold",
                fontsize=11.4,
            )
    ax.axvline(0, color=INK, lw=0.85)
    save(fig, folder, "turnover")


def example(folder):
    fig, ax = plt.subplots(figsize=(10.5, 2.77))
    fig.subplots_adjust(left=0.01, bottom=0.01, right=0.99, top=0.99)
    ax.set(xlim=(0, 35), ylim=(0, 9.3), aspect="equal")
    ax.axis("off")
    for x, title in [
        (0, "Species"),
        (10.2, "A"),
        (13.45, "B"),
        (16.7, "C"),
        (19.95, "D"),
        (23.2, "E"),
    ]:
        ax.text(x, 8.26, title, ha="center" if x else "left", weight="bold", fontsize=13)
    for y, label in [(6.60, "Field record"), (4.5, "Model list"), (2.4, "Outcome")]:
        ax.text(0, y, label, va="center", fontsize=12.7)
    for j, (obs, call) in enumerate(
        [(True, True), (True, False), (False, True), (True, True), (True, False)]
    ):
        x = 10.2 + 3.25 * j
        for y, member in [(6.6, obs), (4.5, call)]:
            if member:
                ax.plot(x, y, "o", ms=13.7, color=INK)
            else:
                ax.plot([x - 0.45, x + 0.45], [y, y], color="#9EAFB6", lw=1.6)
        text, col = ("TP", TEAL) if obs and call else (("FN", VIOLET) if obs else ("FP", RUST))
        ax.add_patch(Rectangle((x - 1.42, 1.56), 2.84, 1.68, color=col))
        ax.text(x, 2.4, text, color="white", ha="center", va="center", weight="bold", fontsize=11.8)
    ax.plot([25.9] * 2, [1.45, 8.78], color=LINE, lw=1.0)
    ax.text(27, 8.24, "One site", weight="bold", fontsize=13)
    ax.text(27, 6.45, "4 recorded", fontsize=12)
    ax.text(27, 4.34, "3 predicted", fontsize=12)
    ax.text(27, 2.14, "F1 = 4/7", weight="bold", color=TEAL, fontsize=14.5)
    ax.text(
        0,
        0.15,
        "Illustrative lists. A dot means the species appears in that list.",
        color=MUTED,
        fontsize=11.2,
    )
    save(fig, folder, "list_example")


def architecture(folder):
    """Schematic of the fine-tuned encoder. Glyphs depict operations, not observations."""
    fig, ax = plt.subplots(figsize=(10.5, 4.52))
    fig.subplots_adjust(left=0.01, bottom=0.01, right=0.99, top=0.99)
    ax.set(xlim=(0, 35), ylim=(0, 15), aspect="equal")
    ax.axis("off")

    def label(x, y, t, size=11, weight="normal", color=INK, align="center"):
        ax.text(
            x,
            y,
            t,
            fontsize=size,
            weight=weight,
            color=color,
            ha=align,
            va="center",
            linespacing=1.35,
        )

    def arrow(x, y, dx=1.75):
        ax.annotate(
            "",
            xy=(x + dx, y),
            xytext=(x, y),
            arrowprops=dict(
                arrowstyle="-|>", lw=1.55, color=MUTED, mutation_scale=12, shrinkA=0, shrinkB=0
            ),
        )

    label(0.2, 14.18, "Training", 12.5, "bold", TEAL, "left")
    label(0.2, 12.88, "GeoLifeCLEF pretraining", 12, "bold", INK, "left")
    label(0.2, 11.86, "20,000 surveys, 512 species", 10.9, "normal", MUTED, "left")
    arrow(8.76, 12.39, 1.8)
    label(14.98, 12.88, "Transfer encoder", 12, "bold")
    label(14.98, 11.86, "Replace species head", 10.9, "normal", MUTED)
    arrow(18.9, 12.39, 1.85)
    label(22, 12.88, "Fine-tune on field inventories", 12, "bold", INK, "left")
    label(22, 11.86, "One multilabel target per training site", 10.9, "normal", MUTED, "left")
    ax.plot([0.2, 34.8], [10.78] * 2, color=LINE, lw=1)
    label(0.2, 9.82, "Prediction at a held-out site", 12.5, "bold", TEAL, "left")
    # Stacked band planes and an 8 by 8 feature grid.
    for i, c in enumerate(["#BB654A", "#71A571", "#4A76A9", "#433F7E", "#02776B", "#9CDED3"]):
        x, y = 1.16 + i * 0.265, 4.72 + i * 0.26
        ax.add_patch(Rectangle((x, y), 3.12, 3.12, fc=c, ec="white", lw=0.8))
    for j in range(1, 5):
        ax.plot([x + j * 0.624] * 2, [y, y + 3.12], color="white", lw=0.49)
        ax.plot([x, x + 3.12], [y + j * 0.624] * 2, color="white", lw=0.49)
    for i in range(8):
        for j in range(8):
            ax.add_patch(
                Rectangle(
                    (10.18 + 0.53 * i, 4.82 + 0.53 * j), 0.49, 0.49, fc=BLUE, ec="none", alpha=0.85
                )
            )
    # Three attention layers. The first token represents the learned classification token.
    for i in range(3):
        for j in range(5):
            if i:
                for k in range(5):
                    ax.plot(
                        [18.95 + 1.79 * (i - 1), 18.95 + 1.79 * i],
                        [5.16 + k * 0.9, 5.16 + j * 0.9],
                        lw=0.63,
                        color="#A8B9C1",
                        zorder=0,
                    )
            ax.scatter(
                18.95 + 1.79 * i,
                5.16 + j * 0.9,
                s=118,
                marker="s" if j == 4 else "o",
                color=RUST if j == 4 else TEAL,
                edgecolors="white",
                linewidth=0.65,
            )
    # Schematic score ordering, with a cutoff after the first three bars.
    for i, width in enumerate([4.32, 3.78, 3.38, 2.52, 1.8, 0.9]):
        ax.add_patch(
            Rectangle((28.24, 8.36 - 0.69 * i), width, 0.47, fc=TEAL if i < 3 else LINE, ec="none")
        )
    ax.plot([27.98, 32.96], [6.88] * 2, lw=0.95, ls=(0, (3, 2)), color=RUST)
    label(33.53, 6.88, "K", 11, "bold", RUST)
    for start, length in [(6.25, 2.9), (15.26, 2.52), (23.73, 3.22)]:
        arrow(start, 6.95, length)
    for x, title, sub in [
        (3.49, "Sentinel-2", "64 × 64 pixels at 10 m\nRGB, NIR, NDVI, NDWI"),
        (12.27, "Convolutions", "Three stride-2 stages\n8 × 8 spatial tokens"),
        (20.72, "Transformer", "Three layers, four heads\n65 tokens of width 192"),
        (30.63, "Site classifier", "384 pooled features\nTop K eligible species"),
    ]:
        label(x, 3.53, title, 12.2, "bold")
        label(x, 1.70, sub, 10.65, "normal", MUTED)
    save(fig, folder, "architecture")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--basemap", type=Path, default=ROOT / "artifacts/field_paper_v1" / BASEMAP)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "xtick.color": MUTED})
    short, cells, effects = validate(
        table("inventory_maps", "cohorts_v1"), table("inventory_maps", "cells_v1")
    )
    land = basemap(args.basemap)
    design(args.out)
    forest(effects, args.out)
    error_maps(short, cells, land, args.out)
    difference_maps(short, cells, land, args.out)
    partition(short, args.out)
    followups(args.out)
    heatmap(args.out)
    turnover_chart(short, args.out)
    example(args.out)
    architecture(args.out)
    print("Verified 16 cohort summaries and 320 cell summaries against 440 draw scores.")


if __name__ == "__main__":
    main()
