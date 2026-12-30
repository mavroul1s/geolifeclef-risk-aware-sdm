"""Reproduce the 5C point estimates and figure using public aggregate files only."""

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/geolifeclef_area_hybrid"
STUDY = "geolifeclef_area_hybrid_v1"
ORDER = [(a, b) for a in ("NEON", "NWCA") for b in ("dense", "wide")]


def check(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{path.name} differs from its record")
    return path


def same(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-12)


def check_summaries(draws, by_seed, pooled, previous, seeds):
    keys = ["cohort", "training_seed", "allocation_seed"]
    prior = previous.set_index(keys, verify_integrity=True).sort_index()
    panels = draws.set_index(["layout", *keys], verify_integrity=True).sort_index()
    fields = ["cohort", "layout", "contrast"]
    effects = pooled.set_index(fields, verify_integrity=True).sort_index()
    raw = by_seed.set_index([*fields, "training_seed"], verify_integrity=True).sort_index()
    if [len(frame) for frame in [prior, panels, raw, effects]] != [350, 700, 70, 14]:
        raise ValueError("Incomplete aggregate tables")
    for col in ["hybrid", "supervised", "distance", "swapped"]:
        if not panels[col].between(0, 1).all():
            raise ValueError("Sample-F1 outside its range")
    for col in ["lost_hits", "added_hits"]:
        if not panels[col].between(0, panels.replacements).all():
            raise ValueError("Inconsistent hit counts")
    for layout in ("wide", "dense"):
        d = panels.loc[layout]
        pd.testing.assert_index_equal(d.index, prior.index)
        for col in ("distance", "supervised"):
            same(d[col], prior[f"{col}_{layout}"])

    def contrast(cohort, layout, name, estimates):
        key = (cohort, layout, name)
        points = estimates.loc[seeds].to_numpy()
        r = effects.loc[key]
        same(raw.loc[key].loc[seeds, "mean"], points)
        same(
            [r["mean"], r.positive_seeds, r.negative_seeds],
            [points.mean(), (points > 1e-14).sum(), (points < -1e-14).sum()],
        )
        family = "primary" if name == "hybrid_minus_distance" else "secondary"
        if r.family != family or not (raw.loc[key].family == family).all():
            raise ValueError("Unexpected contrast family")
        for prefix in ("", "resampled_"):
            if not (
                r[prefix + "adjusted_low"]
                <= r[prefix + "low"]
                <= r[prefix + "high"]
                <= r[prefix + "adjusted_high"]
            ):
                raise ValueError("Invalid uncertainty interval")

    for name in ("NEON", "NWCA"):
        means = {}
        for layout in ("wide", "dense"):
            d = panels.loc[layout, name].groupby(level="training_seed").mean()
            means[layout] = d.hybrid
            contrast(name, layout, "hybrid_minus_distance", d.hybrid - d.distance)
            contrast(name, layout, "hybrid_minus_supervised", d.hybrid - d.supervised)
            contrast(name, layout, "matched_minus_swapped", d.hybrid - d.swapped)
        contrast(name, "both", "hybrid_wide_minus_dense", means["wide"] - means["dense"])
    return panels.groupby(level=["cohort", "layout"]).mean(), effects


def verify():
    receipt = json.loads((OUT / "analysis_v1.json").read_text())
    check(ROOT / f"docs/{STUDY}.md", receipt["protocol_sha256"])
    cfg = json.loads(check(ROOT / f"configs/{STUDY}.json", receipt["config_sha256"]).read_text())
    audit = json.loads(check(OUT / "validation_v1.json", receipt["validation_sha256"]).read_text())
    remote = audit["remote"]
    nb = json.loads((ROOT / f"notebooks/{STUDY}.ipynb").read_text())
    code = "".join(nb["cells"][0]["source"])
    if not (
        len(nb["cells"]) == 1
        and hashlib.sha256(code.encode()).hexdigest() == remote["source_sha256"]
        and audit["cpu_matches"] == remote["cuda_rows"] == 1818000
        and audit["matched"] == cfg["matched_rows"] == 202000
        and audit["controls"] == cfg["swaps"] * audit["matched"]
        and remote["offline"]
        and remote["private"]
        and "T4" in remote["gpu"]
        and remote["version"] == 1
        and audit["new_fits"] == 0
        and receipt["verified_reference_draws"] == 350
        and all(
            audit[k] == receipt[k]
            for k in ("study", "protocol_sha256", "config_sha256", "analysis_5b_sha256")
        )
        and cfg["analysis_5b_sha256"] == receipt["analysis_5b_sha256"]
    ):
        raise ValueError("Unexpected run record")
    old = ROOT / "results/geolifeclef_area_seeds"
    prior = json.loads(check(old / "analysis_v1.json", receipt["analysis_5b_sha256"]).read_text())

    def table(folder, record, filename):
        return pd.read_csv(check(folder / filename, record["tables"][filename]))

    means, effects = check_summaries(
        table(OUT, receipt, "draws_v1.csv"),
        table(OUT, receipt, "by_seed_v1.csv"),
        table(OUT, receipt, "effects_v1.csv"),
        table(old, prior, "draws_v1.csv"),
        prior["seeds"],
    )
    if receipt["consistent_improvement"] != bool(
        (effects.loc[effects.family == "primary", "adjusted_low"] > 0).all()
    ):
        raise ValueError("Primary decision changed")
    return means, effects


def plot(means, effects):
    ink, muted, teal, orange = "#142F46", "#506479", "#007469", "#A14D23"
    fig = plt.figure(figsize=(14, 6.35), facecolor="white")
    fig.text(
        0.035,
        0.905,
        "Distance alone had the highest mean F1 in all four settings",
        fontsize=21,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.035,
        0.833,
        "Same two hectares per layout. Dense surveys 50 × 400 m². Wide surveys 100 × 200 m². Results average five training seeds.",
        fontsize=12,
        color=muted,
    )
    fig.text(0.035, 0.73, "A    Mean sample-F1", fontsize=13.5, weight="bold", color=ink)
    fig.text(
        0.533, 0.73, "B    Paired differences in sample-F1", fontsize=13.5, weight="bold", color=ink
    )
    left = fig.add_axes([0.035, 0.21, 0.468, 0.435])
    right = fig.add_axes([0.54, 0.21, 0.422, 0.435])
    left.axis("off")
    left.set_xlim(0, 1)
    right.axvline(0, color="#5D7387", lw=1.35, ls="--", zorder=1)
    right.spines[:].set_visible(False)
    right.tick_params(length=0, pad=7, colors=muted, labelsize=10)
    right.set_yticks([])
    right.set_axisbelow(True)
    right.grid(axis="x", color="#DAE3EA", lw=0.8)
    right.set_xlim(-0.043, 0.056)
    right.set_xticks([-0.04, -0.02, 0, 0.02, 0.04], ["−0.04", "−0.02", "0", "+0.02", "+0.04"])
    for ax in [left, right]:
        ax.set_ylim(-0.5, 3.5)
        ax.axhline(1.5, color="#BDCAD5", lw=1.0)
    for x, label in [
        (0, "Study"),
        (0.175, "Layout"),
        (0.47, "Distance"),
        (0.68, "Neural"),
        (0.885, "Hybrid"),
    ]:
        left.text(
            x,
            3.71,
            label,
            ha="left" if x < 0.3 else "center",
            fontsize=11.2,
            weight="bold",
            color=muted,
        )
    for y, key in zip(range(3, -1, -1), ORDER, strict=True):
        name, layout = key
        if y % 2:
            left.text(0, y, name, va="center", weight="bold", fontsize=12, color=ink)
        left.text(0.175, y, layout.title(), va="center", fontsize=12, color=muted)
        for x, method in [(0.47, "distance"), (0.68, "supervised"), (0.885, "hybrid")]:
            left.text(
                x,
                y,
                f"{means.loc[key,method]:.4f}",
                ha="center",
                va="center",
                fontsize=12.3,
                weight="bold" if method == "distance" else "normal",
                color=ink,
            )
        for delta, metric, color, title in [
            (0.15, "hybrid_minus_distance", orange, "Hybrid − distance"),
            (-0.15, "matched_minus_swapped", teal, "Hybrid − shifted hybrid"),
        ]:
            r = effects.loc[name, layout, metric]
            right.hlines(y + delta, r.adjusted_low, r.adjusted_high, lw=2.4, color=color, zorder=2)
            right.scatter(
                r["mean"],
                y + delta,
                s=61,
                color=color,
                edgecolor="white",
                linewidth=0.9,
                marker="o" if delta > 0 else "D",
                label=title if y == 3 else None,
                zorder=3,
            )
    right.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        fontsize=11,
        ncols=2,
        frameon=False,
        handletextpad=0.3,
        columnspacing=1.2,
        labelcolor=ink,
    )
    fig.text(
        0.035,
        0.088,
        "The shifted hybrid uses a different site's neural prediction from the same model. Each query has eight such controls.",
        fontsize=11,
        color=muted,
    )
    fig.text(
        0.035,
        0.038,
        "Bars show bootstrap intervals with seeds fixed, adjusted for four primary comparisons in orange and ten secondary comparisons in green.",
        fontsize=10.6,
        color=muted,
    )
    fig.savefig(OUT / "hybrid_v1.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    plot(*verify())
    print(
        "Verified 700 allocation summaries, 70 seed estimates and 14 contrasts from public tables."
    )
