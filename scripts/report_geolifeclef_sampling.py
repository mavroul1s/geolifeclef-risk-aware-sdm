"""Render the Experiment 2A figure from aggregate tables, with no private inputs."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1] / "results/geolifeclef_sampling"
INK, GRAY, TEAL, ORANGE = "#162f45", "#475e72", "#10796e", "#b25220"
METHODS = [
    ("concentrated", "Concentrated", ORANGE),
    ("stratified", "Stratified", "#42628f"),
    ("spread", "Spread", TEAL),
    ("full", "Full training pool", "#92a3b2"),
]
NAMES = {"ausplots": "AusPlots", "neon": "NEON"}


def read(name, info):
    path = ROOT / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["tables"][name]["sha256"]:
        raise ValueError(f"Changed aggregate {name}")
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main():
    report = json.loads((ROOT / "field_v1.json").read_text())
    rates = {(r["cohort"], r["policy"]): r for r in read("summary.csv", report)}
    deltas = {
        (r["cohort"], r["metric"]): r
        for r in read("contrasts.csv", report)
        if r["comparison"] == "spread_minus_stratified"
    }
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 6.65))
    fig.subplots_adjust(left=0.169, right=0.962, bottom=0.33, top=0.749, wspace=0.22)
    fig.text(
        0.029,
        0.922,
        "Balancing field inventories across geographic groups",
        color=INK,
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.029,
        0.86,
        "Share of held-out occurrences whose species appears in training  /  20 paired half samples per dataset",
        color=GRAY,
        fontsize=11.2,
    )
    settings = [
        ("exposure_all", "A    All recorded species", 85, [0, 20, 40, 60, 80]),
        ("exposure_one_or_two", "B    Species on 1–2 plots in the cohort", 23, [0, 5, 10, 15, 20]),
    ]
    for ax, (key, title, limit, ticks) in zip(axes, settings, strict=True):
        ax.set_title(title, loc="left", color=INK, fontsize=12, weight="bold", pad=16)
        ax.set_xlim(0, limit)
        ax.set_ylim(-0.6, 9.17)
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.tick_params(length=0, colors=GRAY, labelsize=9.5, pad=6)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", c="#e1e9ed", lw=0.8)
        for i, (name, cohort) in enumerate(NAMES.items()):
            y = 8.15 - i * 5.05
            ax.text(0.01, y + 0.82, cohort, fontsize=10.6, color=INK, weight="bold", va="center")
            for j, (policy, label, color) in enumerate(METHODS):
                value = 100 * float(rates[name, policy][key])
                pos = y - j
                ax.barh(pos, value, height=0.63, color=color)
                bold = policy == "spread"
                if ax is axes[0]:
                    ax.text(
                        -0.032,
                        pos,
                        label,
                        transform=ax.get_yaxis_transform(),
                        ha="right",
                        va="center",
                        color=TEAL if bold else GRAY,
                        weight="bold" if bold else "normal",
                        fontsize=10,
                    )
                ax.text(
                    value + limit * 0.016,
                    pos,
                    f"{value:.2f}%",
                    va="center",
                    color=TEAL if bold else INK,
                    weight="bold" if bold else "normal",
                    fontsize=10,
                )
        ax.text(
            0,
            -0.235,
            "Spread minus Stratified, percentage points [95% CI]",
            transform=ax.transAxes,
            color=INK,
            fontsize=9.6,
            weight="bold",
        )
        for i, (name, cohort) in enumerate(NAMES.items()):
            row = deltas[name, key]
            vals = [100 * float(row[k]) for k in ("mean", "crossed_low", "crossed_high")]
            ax.text(0, -0.324 - 0.082 * i, cohort, transform=ax.transAxes, color=GRAY, fontsize=10)
            ax.text(
                0.263,
                -0.324 - 0.082 * i,
                f"{vals[0]:+.3f}    [{vals[1]:+.2f}, {vals[2]:+.2f}]",
                transform=ax.transAxes,
                color=TEAL,
                fontsize=10.3,
                weight="bold",
            )
    fig.text(
        0.029,
        0.073,
        "Full training pool uses twice the plot budget, up to rounding. All policies keep the same held-out groups.",
        color=GRAY,
        fontsize=9.8,
    )
    fig.text(
        0.029,
        0.033,
        "Intervals resample geographic groups and paired draws. Coverage measures training availability only.",
        color=GRAY,
        fontsize=9.8,
    )
    fig.savefig(ROOT / "field_v1.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
