"""Reproduce the two-cohort field figure from the verified aggregate receipt."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator


RESULTS = Path(__file__).resolve().parents[1] / "results/geolifeclef_fewshot"
METHODS = {
    "expanded": "All observed species",
    "prototype": "Image prototypes",
    "hybrid": "Hybrid",
    "three_plots": "At least three plots",
    "expanded_restricted": "All trained, original list*",
    "hybrid_frequency": "Hybrid by frequency",
}
INK, GRAY, LINE = "#1E3141", "#526778", "#D5DEE4"
LOSS, GAIN = "#A63F35", "#007960"


def prepare(receipt):
    if not receipt["validation"]["scores_and_update_counts_reconciled"]:
        raise ValueError("A verified receipt is required")
    rows = {}
    for key, name in (("ausplots", "AusPlots"), ("neon", "NEON")):
        cohort = receipt["cohorts"][key]
        methods = cohort["metrics"]
        base = methods["baseline"]["sample_f1"]
        label = f"{name}   ·   {cohort['plots']} plots   ·   baseline F1 {base:.5f}"
        rows[label] = []
        for arm in METHODS:
            metrics = methods[arm]
            gain = metrics["sample_f1"] - base
            lower = metrics.get("paired_vs_baseline", {}).get("simultaneous_lower_bound")
            added = metrics["mean_new_hits"] * 100 / cohort["plots"]
            lost = metrics["mean_lost_hits"] * 100 / cohort["plots"]
            rows[label].append((gain, lower, added, lost))
    return rows


def plot(receipt, path):
    rows = prepare(receipt)
    target = receipt["config"]["practical_gain"]
    changes = [v for cohort in rows.values() for g, low, _, _ in cohort for v in (g, low) if v is not None]
    left, right = min(0, *changes), max(target, *changes)
    span = right - left
    limit = max(max(a, b) for cohort in rows.values() for _, _, a, b in cohort) * 1.26
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.7), sharex="col", width_ratios=(1.03, 1))
    fig.subplots_adjust(left=.207, right=.973, bottom=.185, top=.806, hspace=.45, wspace=.34)
    fig.text(.028, .948, "Changing the species list at a fixed field budget",
             color=INK, fontsize=18, weight="bold")
    fig.text(.028, .906, "Half of the available training plots in each spatial fold   /   "
             "Fixed prediction count per fold   /   Two training seeds", color=GRAY, fontsize=11)
    fig.text(.207, .851, "Change in sample-F1", fontsize=12, weight="bold", color=INK)
    fig.text(.649, .851, "Correct predictions per 100 plots", fontsize=12, weight="bold", color=INK)
    for i, (name, cohort) in enumerate(rows.items()):
        score, hits = axes[i]
        for ax in (score, hits):
            ax.set_ylim(5.58, -.64)
            ax.spines[:].set_visible(False)
            ax.axvline(0, lw=1.1, color=GRAY, zorder=1)
            ax.axhline(2.5, color=LINE, lw=.9, zorder=0)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color=LINE, lw=.5, alpha=.62)
            ax.tick_params(length=0, labelcolor=GRAY, pad=6, labelsize=10)
        score.text(-.485, 1.04, name, transform=score.transAxes, ha="left",
                   fontsize=11.2, weight="bold", color=INK)
        score.set_yticks(range(len(METHODS)), METHODS.values(), color=INK)
        score.set_xlim(left - .045 * span, right + .065 * span)
        score.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        score.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        score.axvline(target, color=GRAY, dashes=(3, 3), linewidth=1)
        hits.set_xlim(-limit, limit)
        hits.set_yticks([])
        hits.xaxis.set_major_locator(MaxNLocator(nbins=6, symmetric=True))
        if i == 0:
            hits.text(.43, 1.04, "Lost", color=LOSS, ha="right", fontsize=10.5, transform=hits.transAxes)
            hits.text(.57, 1.04, "Added", color=GAIN, ha="left", fontsize=10.5, transform=hits.transAxes)
        for y, (delta, low, added, lost) in enumerate(cohort):
            color = GAIN if delta > 0 else LOSS if delta < 0 else GRAY
            if low is not None:
                score.plot([low, delta], [y, y], color=color, lw=1.5)
                score.plot(low, y, marker="|", ms=8, color=color)
            score.plot(delta, y, "o", ms=6.5, color=color, mfc=color if low is not None else "white")
            score.text(1.02, y, f"{delta:+.5f}".replace("-", "−"), transform=score.get_yaxis_transform(),
                       va="center", color=color, fontsize=10, fontfamily="DejaVu Sans Mono")
            for value, shade, align, side in ((-lost, LOSS, "right", -1), (added, GAIN, "left", 1)):
                hits.barh(y, value, height=.5, color=shade)
                number = f"{abs(value):.1f}" if abs(value) >= .05 or not value else "<0.1"
                hits.text(value + side * limit * .027, y, number, color=shade, va="center",
                          ha=align, fontsize=9.4)
    fig.text(.028, .088, "Filled points show primary comparisons. The left tick marks the simultaneous 95% "
             "lower bound from resampling geographic groups.", color=GRAY, fontsize=10)
    fig.text(.028, .057, f"The dashed line marks the +{target:.2f} target. Open points show controls. "
             "*The expanded model selects only species eligible under the original rule.", color=GRAY, fontsize=10)
    fig.savefig(path, facecolor="white", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot(json.loads((RESULTS / "field_v1.json").read_text()), RESULTS / "field_v1.png")
