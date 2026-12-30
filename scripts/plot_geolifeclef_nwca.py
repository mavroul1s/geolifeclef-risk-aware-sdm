"""Plot training effort and regional selection from the public NWCA receipts."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parents[1] / "results/geolifeclef_nwca"
NAVY = "#153049"
TEAL = "#007469"
BLUE = "#3D66A0"
GRAY = "#475D72"
LIGHT = "#DFE6EC"
REGIONS = {
    "CPL": "Coastal Plains",
    "NAP": "Northern Appalachians",
    "NPL": "Northern Plains",
    "SAP": "Southern Appalachians",
    "SPL": "Southern Plains",
    "TPL": "Temperate Plains",
    "UMW": "Upper Midwest",
    "WMT": "Western Mountains",
    "XER": "Xeric",
}


def diagram():
    counts = json.loads((OUT / "input_audit_v1.json").read_text())["regional_counts"]
    cohort = json.loads((OUT / "cohort_v1.json").read_text())
    fig = plt.figure(figsize=(13, 6.6), facecolor="white")
    fig.text(
        0.04,
        0.925,
        "Wetland survey allocation at equal area",
        fontsize=22,
        weight="bold",
        color=NAVY,
    )
    fig.text(
        0.04,
        0.865,
        f"EPA NWCA 2021 cycle   /   {sum(cohort['status'].values())} geographically eligible sites   /   {cohort['adaptation_sites']} adaptation sites   /   {cohort['test_sites']} held-out test sites",
        fontsize=12,
        color=GRAY,
    )
    a = fig.add_axes([0.04, 0.135, 0.43, 0.65])
    b = fig.add_axes([0.52, 0.135, 0.45, 0.65])
    for ax in (a, b):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_axis_off()

    def label(ax, x, y, t, s=10, c=NAVY, weight="normal", ha="left"):
        ax.text(x, y, t, fontsize=s, color=c, fontweight=weight, ha=ha, va="center")

    label(a, 0, 0.98, "A   Sampling one of 50 training pairs", 14, NAVY, "bold")
    label(a, 0, 0.892, "Each square represents one 100 m² vegetation plot.", 10, GRAY)
    for x, name in [(0.42, "Site 1"), (0.798, "Site 2")]:
        label(a, x, 0.77, name, 11, NAVY, "bold", "center")
    for y, name, area, color, slots in [
        (0.63, "Wide", "2 + 2 plots", TEAL, ([1, 0, 1, 0, 0], [0, 1, 0, 1, 0])),
        (0.42, "Dense", "4 + 0 plots", BLUE, ([1, 1, 1, 1, 0], [0, 0, 0, 0, 0])),
    ]:
        label(a, 0, y + 0.021, name, 13, color, "bold")
        label(a, 0, y - 0.038, area, 10, GRAY)
        for cx, slot in zip((0.42, 0.798), slots, strict=True):
            for i, yes in enumerate(slot):
                a.add_patch(
                    Rectangle(
                        (cx - 0.145 + 0.06 * i, y - 0.033),
                        0.05,
                        0.066,
                        facecolor=color if yes else LIGHT,
                        edgecolor="none",
                    )
                )
    label(a, 0, 0.265, "Both designs sample 200 plots across two hectares.", 11, NAVY, "bold")
    label(a, 0, 0.185, "Wide visits 100 locations. Dense visits 50.", 10.5, GRAY)
    label(a, 0, 0.09, "At each held-out site, scoring uses all five plots.", 10.5, NAVY)
    label(b, 0, 0.98, "B   Complete Sentinel-2 coverage by region", 14, NAVY, "bold")
    label(b, 0, 0.892, "Sites with all pixels usable within 30 days of the visit", 10, GRAY)
    records = []
    for region, r in counts.items():
        total = sum(r.values())
        kept = r["adaptation"] + r["test"]
        records.append((kept / total, REGIONS[region], kept, total))
    for j, (pct, name, n, total) in enumerate(sorted(records, reverse=True)):
        y = 0.766 - j * 0.083
        label(b, 0, y, name, 10.5)
        for w, c in [(1, LIGHT), (pct, TEAL)]:
            b.add_patch(
                Rectangle((0.32, y - 0.018), 0.38 * w, 0.036, facecolor=c, edgecolor="none")
            )
        label(b, 0.81, y, f"{pct:.0%}", 10.5, NAVY, "bold", "right")
        label(b, 0.985, y, f"{n} / {total}", 10, GRAY, ha="right")
    fig.add_artist(plt.Line2D([0.486, 0.486], [0.16, 0.78], color=LIGHT, linewidth=1))
    fig.text(
        0.04,
        0.057,
        "The held-out sample covers 104 geographic groups. The nearest adaptation site is 34.65 km from the test set.",
        color=GRAY,
        fontsize=11,
    )
    fig.savefig(
        OUT / "design_v1.png",
        dpi=165,
        metadata={"Title": "NWCA survey effort and imagery coverage"},
    )
    plt.close(fig)


if __name__ == "__main__":
    diagram()
