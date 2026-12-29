"""Visualize paired NEON exposures and prediction changes from the verified tables."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

OUT = Path(__file__).resolve().parents[1] / "results/geolifeclef_neon_area"
INK = "#142c42"
GRAY = "#486278"
DENSE = "#3f6396"
WIDE = "#096e61"
LINE = "#d8e5eb"


def plot(local):
    prefix = "controls" if local else "field"
    meta = json.loads((OUT / f"{prefix}_v1.json").read_text())

    def read(name):
        p = OUT / f"{prefix}_{name}.csv"
        if hashlib.sha256(p.read_bytes()).hexdigest() != meta["tables"][p.name]:
            raise ValueError(f"{name} differs from its receipt")
        return pd.read_csv(p)

    cov = read("coverage")
    diffs = read("comparisons").set_index("contrast")
    names = [
        ("frequency_wide_minus_dense", "Frequency"),
        ("distance_wide_minus_dense", "Distance"),
        ("distance_seen_wide_minus_dense", "Distance, all observed"),
    ]
    if not local:
        names = [
            ("supervised_wide_minus_dense_matched", "Supervised, equal updates"),
            ("supervised_wide_minus_dense_natural", "Supervised, equal epochs"),
        ] + names
    fig = plt.figure(figsize=(12.2, 5.9), facecolor="white")
    fig.text(
        0.045,
        0.91,
        "NEON  /  Spreading the same survey area across more locations",
        fontsize=17,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.045,
        0.843,
        "2 hectares per allocation     •     500 held-out plots across five folds     •     20 paired draws",
        color=GRAY,
        fontsize=11,
    )
    fig.text(0.045, 0.748, "Training coverage", fontsize=13, fontweight="bold", color=INK)
    for x, label, col in (
        (0.046, "●   Dense    50 × 400 m²", DENSE),
        (0.239, "●   Wide    100 × 200 m²", WIDE),
    ):
        fig.text(x, 0.689, label, fontsize=10, color=col, fontweight="bold")
    for j, (variable, title) in enumerate(
        [("exposure", "Seen in training"), ("eligibility", "Eligible for prediction")]
    ):
        ax = fig.add_axes([0.088 + 0.203 * j, 0.251, 0.129, 0.367])
        values = cov[cov.metric == variable].pivot(
            index="seed", columns="allocation", values="rate"
        )
        v = values[["dense", "wide"]].to_numpy()
        ax.plot([0, 1], v.T, color="#86aaa9", lw=0.86, alpha=0.72)
        means = v.mean(0)
        ax.plot([0, 1], means, color=INK, lw=2.3, zorder=3)
        for i, col in enumerate((DENSE, WIDE)):
            ax.scatter(np.full(len(v), i), v[:, i], color=col, s=9, alpha=0.58, zorder=2)
            ax.scatter([i], [means[i]], color=col, s=70, edgecolors="white", lw=1, zorder=4)
            ax.text(
                i,
                v[:, i].max() + 0.005,
                f"{means[i]:.2%}",
                fontsize=10,
                color=col,
                ha="center",
                weight="bold",
            )
        ax.set_xticks([0, 1], ["Dense", "Wide"])
        start = 0.48 if j == 0 else 0.18
        ax.set_xlim(-0.3, 1.3)
        ax.set_ylim(start, start + 0.123)
        ax.set_yticks(start + np.arange(4) * 0.04)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color=LINE)
        ax.tick_params(length=0, pad=5, labelsize=9, colors=GRAY)
        ax.spines[:].set_visible(False)
        ax.set_xlabel(title, color=INK, fontsize=10, labelpad=9)
    fig.text(0.477, 0.748, "Change in plot-level F1", fontsize=13, fontweight="bold", color=INK)
    fig.text(
        0.477, 0.689, "Wide minus Dense   /   pointwise 95% intervals", fontsize=10, color=GRAY
    )
    ax = fig.add_axes([0.673, 0.251, 0.216, 0.367])
    subset = diffs.loc[[k for k, _ in names]]
    ax.set_xlim(
        min(-0.008, float(subset.crossed_low.min()) - 0.003),
        max(0.028, float(subset.crossed_high.max()) + 0.003),
    )
    ax.set_ylim(-0.5, len(names) - 0.5)
    ax.axvline(0, color=GRAY, ls="--", lw=1)
    ax.grid(axis="x", color=LINE)
    ax.set_yticks(np.arange(len(names)), [s for _, s in reversed(names)])
    ax.tick_params(length=0, pad=7, labelsize=9.5, colors=GRAY)
    ax.set_xlabel("Difference in sample-F1", color=INK, fontsize=10, labelpad=9)
    ax.spines[:].set_visible(False)
    for j, (k, _) in enumerate(reversed(names)):
        r = diffs.loc[k]
        color = INK if r.primary else WIDE
        ax.plot([r.crossed_low, r.crossed_high], [j, j], lw=2, color=color)
        ax.scatter([r["mean"]], [j], color=color, edgecolors="white", s=65, zorder=3)
        ax.text(
            1.032,
            j,
            f"{r['mean']:+.5f}".replace("-", "−"),
            transform=ax.get_yaxis_transform(),
            color=color,
            va="center",
            weight="bold" if r.primary else "normal",
            fontsize=10,
        )
    fig.text(
        0.045,
        0.062,
        "Thin lines pair the same draw. Eligibility requires three selected plots in two groups. Intervals resample groups and draws.",
        color=GRAY,
        fontsize=10,
    )
    fig.savefig(OUT / f"{prefix}_v1.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--controls-only", action="store_true")
    plot(p.parse_args().controls_only)
