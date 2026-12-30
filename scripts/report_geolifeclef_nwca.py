"""Verify the published NWCA draw summaries and plot matched NEON and NWCA effects."""

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/geolifeclef_nwca"
NEON = ROOT / "results/geolifeclef_neon_area"
INK = "#153049"
GRAY = "#475D72"
BLUE = "#3D66A0"
TEAL = "#007469"


def checked(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{path.name} differs from its receipt")
    return path


def verify():
    receipt = json.loads((OUT / "field_v1.json").read_text())
    for name in ("prediction_lock", "cohort", "adaptation"):
        checked(OUT / (name + "_v1.json"), receipt[name + "_sha256"])
    config = json.loads(
        checked(ROOT / "configs/geolifeclef_nwca_v1.json", receipt["config_sha256"]).read_text()
    )
    checked(ROOT / "docs/geolifeclef_nwca_v1.md", receipt["protocol_sha256"])
    tables = {
        file: pd.read_csv(checked(OUT / file, digest)) for file, digest in receipt["tables"].items()
    }
    draws = (
        tables["field_draws.csv"]
        .set_index(["method", "arm", "seed"], verify_integrity=True)
        .sort_index()
    )
    scores = tables["field_scores.csv"].set_index(["method", "arm"], verify_integrity=True)
    changes = tables["field_comparisons.csv"].set_index("contrast", verify_integrity=True)
    seeds = config["seed_start"] + 1000 * np.arange(config["draw_count"])
    bands = ["one_two", "three_nine", "ten_plus"]
    if len(draws) != 6 * len(seeds) or len(changes) != 5 or len(scores) != 10:
        raise ValueError("Incomplete tables")
    np.testing.assert_array_equal(draws[[b + "_hits" for b in bands]].sum(axis=1), draws.hits)
    np.testing.assert_allclose(
        draws[[b + "_f1" for b in bands]].sum(axis=1), draws.sample_f1, atol=1e-12, rtol=0
    )
    for method in ("supervised", "distance", "frequency", "eligibility", "exposure"):
        row = changes.loc[method + "_wide_minus_dense"]
        diff = scores.loc[(method, "wide"), "mean"] - scores.loc[(method, "dense"), "mean"]
        np.testing.assert_allclose(diff, row["mean"], atol=1e-12, rtol=0)
        if row.groups_improved + row.groups_worse + row.groups_tied != receipt["test_groups"]:
            raise ValueError("Missing groups")
        if method in ("eligibility", "exposure"):
            continue
        for arm in ("wide", "dense"):
            d = draws.loc[(method, arm)]
            s = scores.loc[(method, arm)]
            np.testing.assert_array_equal(d.index, seeds)
            np.testing.assert_allclose(
                [d.sample_f1.mean(), d.hits.mean()],
                [s["mean"], s.hits_per_draw],
                rtol=0,
                atol=1e-12,
            )
            for b in bands:
                np.testing.assert_allclose(
                    d[b + "_hits"].mean() / s[b + "_occurrences"],
                    s[b + "_recall"],
                    rtol=0,
                    atol=1e-12,
                )
                np.testing.assert_allclose(d[b + "_f1"].mean(), s[b + "_f1"], rtol=0, atol=1e-12)
        paired = draws.loc[(method, "wide")].sample_f1 - draws.loc[(method, "dense")].sample_f1
        np.testing.assert_allclose(
            [
                paired.min(),
                paired.mean(),
                paired.max(),
                (paired > 1e-14).sum(),
                (paired < -1e-14).sum(),
            ],
            [row.seed_min, row["mean"], row.seed_max, row.positive, row.negative],
            rtol=0,
            atol=1e-12,
        )
    primary = changes[changes.primary]
    if primary.index.tolist() != ["supervised_wide_minus_dense"]:
        raise ValueError("Unexpected primary")
    row = primary.iloc[0]
    passed = bool(row["mean"] >= config["minimum_gain"] and row.crossed_low > 0)
    if passed != receipt["replication_passed"] or passed != row.passes_target:
        raise ValueError("Incorrect replication decision")
    old = json.loads(checked(NEON / "field_v1.json", config["neon_reference"]).read_text())
    file = "field_comparisons.csv"
    reference = pd.read_csv(checked(NEON / file, old["tables"][file])).set_index("contrast")
    print(
        f"Checked {len(draws)} draw rows and {len(changes)} contrasts. Replication passed = {passed}"
    )
    return reference, changes


def plot(reference, changes):
    fig = plt.figure(figsize=(12, 5.6), facecolor="white")
    fig.text(
        0.038,
        0.906,
        "Effect of spreading two hectares over more sites",
        fontsize=20,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.038,
        0.835,
        "Change in mean sample-F1 for 100 × 200 m² versus 50 × 400 m², with paired 95% intervals",
        fontsize=12,
        color=GRAY,
    )
    ax = fig.add_axes([0.305, 0.207, 0.436, 0.525])
    ax.set_ylim(-0.6, 6.1)
    ax.set_xlim(-0.005, 0.031)
    ax.axvline(0, color=GRAY, lw=1.2)
    ax.axvline(0.01, color="#B96428", lw=1.3, ls=(0, (4, 3)))
    ax.text(0.01, 6.15, "+0.01 target", color="#A7551B", fontsize=10, ha="center", va="bottom")
    for x, label in [(-0.61, "Method"), (-0.32, "Cohort"), (1.005, "Change   [95% interval]")]:
        ax.text(
            x,
            6.15,
            label,
            fontsize=10,
            weight="bold",
            transform=ax.get_yaxis_transform(),
            color=GRAY,
            va="bottom",
        )
    for i, (method, name) in enumerate(
        [("supervised", "Supervised"), ("distance", "Distance"), ("frequency", "Frequency")]
    ):
        y = 5.1 - 2.25 * i
        ax.text(
            -0.61,
            y,
            name,
            transform=ax.get_yaxis_transform(),
            fontsize=11.5,
            color=INK,
            weight="bold",
            va="center",
        )
        if i < 2:
            ax.plot(
                [-0.61, 1.51],
                [y - 1.125] * 2,
                color="#DCE5EC",
                lw=1,
                clip_on=False,
                transform=ax.get_yaxis_transform(),
            )
        for data, cohort, offset, color, marker in [
            (reference, "NEON", 0.402, BLUE, "o"),
            (changes, "NWCA", -0.402, TEAL, "s"),
        ]:
            key = method + "_wide_minus_dense"
            if cohort == "NEON" and method == "supervised":
                key += "_matched"
            row = data.loc[key]
            mid, lo, hi = row["mean"], row.crossed_low, row.crossed_high
            ax.text(
                -0.32,
                y + offset,
                cohort,
                transform=ax.get_yaxis_transform(),
                fontsize=11,
                color=color,
                va="center",
            )
            ax.errorbar(
                mid,
                y + offset,
                xerr=[[mid - lo], [hi - mid]],
                fmt=marker,
                color=color,
                capsize=4,
                lw=2,
                ms=7,
            )
            txt = f"{mid:+.6f}  [{lo:+.6f}, {hi:+.6f}]".replace("-", "−")
            ax.text(
                1.005,
                y + offset,
                txt,
                transform=ax.get_yaxis_transform(),
                fontsize=9.6,
                color=INK,
                va="center",
            )
    ax.set_xticks([0, 0.01, 0.02, 0.03], ["0", "+0.01", "+0.02", "+0.03"])
    ax.tick_params(axis="x", colors=GRAY, length=0, labelsize=10)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    fig.text(
        0.038,
        0.061,
        "NEON was the development cohort. NWCA was the independent test. Only the supervised comparison had a decision threshold.",
        color=GRAY,
        fontsize=10.5,
    )
    fig.savefig(OUT / "field_v1.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    plot(*verify())
