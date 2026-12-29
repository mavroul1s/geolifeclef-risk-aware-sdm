"""Show per-plot F1 and paired allocation differences from verified 2B tables."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parents[1] / "results/geolifeclef_sampling_transfer"
INK, GRAY, A, B = "#142c42", "#486278", "#3f6396", "#137768"
METHODS = [
    ("frequency", "Frequency"),
    ("distance", "Distance"),
    ("labels_frozen", "Supervised · frozen"),
    ("image_teacher_frozen", "Image teacher · frozen"),
    ("environment_teacher_frozen", "Climate + soil · frozen"),
]
TUNED = [
    ("labels_tuned", "Supervised · tuned"),
    ("image_teacher_tuned", "Image teacher · tuned"),
    ("environment_teacher_tuned", "Climate + soil · tuned"),
]


def read(prefix, table):
    receipt = json.loads((RESULTS / f"{prefix}_v1.json").read_text())
    path = RESULTS / f"{prefix}_{table}.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != receipt["tables"][path.name]:
        raise ValueError(f"{path.name} differs from its receipt")
    with path.open() as stream:
        return list(csv.DictReader(stream))


def plot(gpu=False):
    scores, delta = {}, {}
    for prefix in ["field"] if gpu else ["controls", "frozen_cpu"]:
        for row in read(prefix, "scores"):
            scores[row["cohort"], row["arm"], row["policy"]] = float(row["sample_f1"])
        for row in read(prefix, "comparisons"):
            if row["policy_a"] == "spread" and row["policy_b"] == "stratified":
                delta[row["cohort"], row["arm_a"]] = [
                    float(row[k]) for k in ("mean", "crossed_low", "crossed_high")
                ]
    methods = METHODS + TUNED if gpu else METHODS
    n = len(methods)
    fig, axes = plt.subplots(
        2, 2, figsize=(11.8, 7.3 if not gpu else 9.5), gridspec_kw={"width_ratios": [1.01, 1]}
    )
    fig.subplots_adjust(left=0.225, right=0.937, top=0.75, bottom=0.15, wspace=0.25, hspace=0.38)
    fig.text(
        0.028,
        0.926,
        "Does balancing field inventories improve plot-level prediction?",
        fontsize=17,
        weight="bold",
        color=INK,
    )
    subtitle = "Controls and neural models" if gpu else "Local controls and frozen encoders"
    fig.text(
        0.028,
        0.868,
        subtitle + "   /   Original species rule   /   20 paired selections per cohort",
        fontsize=11,
        color=GRAY,
    )
    fig.text(0.226, 0.807, "●   Stratified", color=A, fontsize=10, weight="bold")
    fig.text(0.353, 0.807, "●   Spread", color=B, fontsize=10, weight="bold")
    fig.text(
        0.63,
        0.807,
        "Spread minus Stratified  ·  95% interval",
        fontsize=10,
        color=INK,
        weight="bold",
    )
    for row, (name, title) in enumerate([("ausplots", "AusPlots"), ("neon", "NEON")]):
        left, right = axes[row]
        for ax in (left, right):
            ax.set_ylim(-0.5, n - 0.5)
            ax.tick_params(length=0, colors=GRAY, labelsize=9.5, pad=6)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="x", c="#dfe8ee", lw=0.8)
        left.text(
            -0.565, 1.08, title, transform=left.transAxes, weight="bold", fontsize=12, color=INK
        )
        left.set_yticks(range(n), [m for a, m in reversed(methods)])
        left.set_xlim(0.04, 0.22)
        left.set_xticks([0.05, 0.10, 0.15, 0.20])
        right.set_yticks([])
        right.axvline(0, color=GRAY, ls="--", lw=1)
        low = min(-0.043, min(delta[name, a][1] for a, _ in methods) - 0.002)
        high = max(0.026, max(delta[name, a][2] for a, _ in methods) + 0.002)
        right.set_xlim(low, high)
        for i, (arm, _) in enumerate(reversed(methods)):
            a, b = (scores[name, arm, s] for s in ("stratified", "spread"))
            left.plot([a, b], [i + 0.14, i - 0.14], color="#98aabc", lw=1.5, zorder=1)
            for x, c, offset in [(a, A, 0.14), (b, B, -0.14)]:
                left.plot(x, i + offset, "o", mec="white", mew=0.7, color=c, ms=7)
            point, lo, hi = delta[name, arm]
            color = B if point > 0 else "#ad5223"
            right.plot([lo, hi], [i, i], color=color, lw=1.65)
            right.plot(point, i, "o", color=color, ms=6.3, mec="white", mew=0.65)
            right.text(
                1.02,
                i,
                f"{point:+.5f}".replace("-", "−"),
                transform=right.get_yaxis_transform(),
                color=color,
                va="center",
                fontsize=9.5,
            )
    axes[1, 0].set_xlabel("Mean sample-F1", color=INK)
    axes[1, 1].set_xlabel("Change in sample-F1", color=INK)
    fig.text(
        0.028,
        0.039,
        "Intervals resample geographic groups and paired selections. Both policies use the same plot and prediction budgets.",
        color=GRAY,
        fontsize=10,
    )
    path = RESULTS / ("field_v1.png" if gpu else "local_v1.png")
    fig.savefig(path, dpi=180, facecolor="white", bbox_inches="tight", pad_inches=0.23)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    plot(parser.parse_args().gpu)
