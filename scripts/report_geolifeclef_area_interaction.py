"""Check Experiment 5A point estimates from public tables and draw the comparison."""

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/geolifeclef_area_interaction"
STUDY = "geolifeclef_area_interaction_v1"


def check(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{path.name} differs from its receipt")
    return path


def same(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def verify():
    receipt = json.loads((OUT / "analysis_v1.json").read_text())
    check(ROOT / f"docs/{STUDY}.md", receipt["protocol_sha256"])
    cfg = json.loads(check(ROOT / f"configs/{STUDY}.json", receipt["config_sha256"]).read_text())

    def read(base, info, name):
        return pd.read_csv(check(base / name, info["tables"][name]))

    paired = (
        read(OUT, receipt, "paired_draws_v1.csv")
        .set_index(["cohort", "seed"], verify_integrity=True)
        .sort_index()
    )
    effects = read(OUT, receipt, "effects_v1.csv").set_index("contrast", verify_integrity=True)
    if list(effects.index) != cfg["family"] or set(paired.index.levels[0]) != set(cfg["cohorts"]):
        raise ValueError("Unexpected contrasts")
    for name, spec in cfg["cohorts"].items():
        folder = ROOT / "results" / spec["directory"]
        original = json.loads(check(folder / "field_v1.json", spec["receipt_sha256"]).read_text())
        old = read(folder, original, "field_draws.csv")
        keys = ["arm", "allocation"] if name == "NEON" else ["method", "arm"]
        raw = old.pivot(index="seed", columns=keys, values="sample_f1")
        current = paired.loc[name]
        same(raw.index, current.index)
        if len(current) != spec["draws"]:
            raise ValueError("Draw count drift")
        for method in ["distance", "supervised"]:
            for layout in ["wide", "dense"]:
                arm = (
                    "supervised_matched"
                    if (name, method, layout) == ("NEON", "supervised", "dense")
                    else method
                )
                same(current[method + "_" + layout], raw[arm, layout])
            same(current[method + "_gain"], current[method + "_wide"] - current[method + "_dense"])
        for layout in ["wide", "dense"]:
            same(
                current[layout + "_gap"],
                current["distance_" + layout] - current["supervised_" + layout],
            )
        same(current.interaction, current.wide_gap - current.dense_gap)
        same(current.interaction, current.distance_gain - current.supervised_gain)
        same(current.interaction.mean(), effects.loc[name, "mean"])
        info = receipt["cohorts"][name]
        for metric, values in info["components"].items():
            same(values["mean"], current[metric].mean())
        signs = info["sensitivity"]["draw_signs"]
        same(
            [signs["positive"], signs["negative"]],
            [(current.interaction > 1e-14).sum(), (current.interaction < -1e-14).sum()],
        )
    same(
        effects.loc["NWCA_minus_NEON", "mean"],
        effects.loc["NWCA", "mean"] - effects.loc["NEON", "mean"],
    )
    if not (
        (effects.family_low <= effects.low)
        & (effects.low < effects.high)
        & (effects.high <= effects.family_high)
    ).all():
        raise ValueError("Inconsistent interval endpoints")
    return paired.groupby(level="cohort").mean(), effects


def plot(means, effects):
    ink, gray, geo, net = "#133049", "#475D72", "#007469", "#3D66A0"
    fig = plt.figure(figsize=(13, 5.6), facecolor="white")
    fig.text(
        0.04,
        0.91,
        "Which predictor gains more from surveying more sites?",
        fontsize=20,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.04,
        0.835,
        "Same two hectares, 100 × 200 m² versus 50 × 400 m². Scores are mean sample-F1.",
        fontsize=12,
        color=gray,
    )
    fig.text(0.04, 0.72, "A    Gain from wider sampling", weight="bold", fontsize=13, color=ink)
    fig.text(
        0.485,
        0.72,
        "B    Difference in gains  ·  distance minus supervised",
        weight="bold",
        fontsize=13,
        color=ink,
    )
    a = fig.add_axes([0.107, 0.23, 0.30, 0.39])
    b = fig.add_axes([0.585, 0.23, 0.36, 0.39])
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelcolor=gray, labelsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E4EAEE", lw=1)
    for i, (label, color, title) in enumerate(
        [("distance", geo, "Distance"), ("supervised", net, "Supervised")]
    ):
        y = np.array([1.0, 0.0]) + 0.14 - 0.28 * i
        v = means.loc[["NEON", "NWCA"], label + "_gain"]
        a.barh(y, v, height=0.20, color=color, label=title)
        for yi, xi in zip(y, v, strict=True):
            a.text(xi + 0.00055, yi, f"{xi:+.4f}", fontsize=10, color=ink, va="center")
    a.set_xlim(0, 0.0245)
    a.set_xticks([0, 0.01, 0.02], ["0", "0.01", "0.02"])
    a.set_yticks([1, 0], ["NEON", "NWCA"])
    a.set_ylim(-0.48, 1.48)
    a.legend(
        loc="lower left",
        bbox_to_anchor=(-0.04, 1),
        ncol=2,
        frameon=False,
        fontsize=10,
        labelcolor=ink,
        handlelength=1.1,
    )
    b.axvline(0, color=gray, lw=1.3, ls="--")
    b.set_xlim(-0.031, 0.046)
    b.set_xticks([-0.02, 0, 0.02, 0.04], ["−0.02", "0", "+0.02", "+0.04"])
    b.set_yticks([2, 1, 0], ["NEON", "NWCA", "NWCA − NEON"])
    b.set_ylim(-0.55, 2.66)
    b.text(
        0,
        1.06,
        "Point estimates and paired bootstrap intervals",
        transform=b.transAxes,
        fontsize=10,
        color=gray,
    )
    for y, (_, row) in zip([2, 1, 0], effects.iterrows(), strict=True):
        color = ink if y else "#884C20"
        b.hlines(y, row.family_low, row.family_high, lw=2, color=color)
        b.hlines(y, row.low, row.high, lw=6, color=color, alpha=0.43)
        b.scatter(row["mean"], y, color=color, s=52, zorder=4)
        b.text(
            row["mean"],
            y + 0.21,
            f"{row['mean']:+.5f}".replace("-", "−"),
            ha="center",
            va="bottom",
            fontsize=10.5,
            weight="bold",
            color=color,
        )
    fig.add_artist(plt.Line2D([0.45, 0.45], [0.175, 0.76], color="#DBE4EB", lw=1))
    fig.text(
        0.04,
        0.084,
        "Positive differences favor the distance rule. The bottom row compares the two study estimates.",
        fontsize=10.5,
        color=gray,
    )
    fig.text(
        0.04,
        0.036,
        "Thick bars show 95% intervals. Thin extensions give Bonferroni intervals for three comparisons. This analysis is exploratory.",
        fontsize=10.5,
        color=gray,
    )
    fig.savefig(OUT / "interaction_v1.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    plot(*verify())
    print("Verified both cohorts and all three point estimates using aggregate tables.")
