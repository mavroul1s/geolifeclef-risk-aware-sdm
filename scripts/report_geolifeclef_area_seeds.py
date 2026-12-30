"""Verify Experiment 5B estimates and redraw the seed comparison from public aggregates."""

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/geolifeclef_area_seeds"
STUDY = "geolifeclef_area_seeds_v1"


def check(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{path.name} differs from its record")
    return path


def same(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-12)


def check_summaries(draws, by_seed, pooled, previous, cfg):
    seeds = [cfg["original_seed"], *cfg["new_seeds"]]
    margin = cfg["practical_gain"]
    prior = previous.set_index(["cohort", "seed"], verify_integrity=True).sort_index()
    panels = draws.set_index(["training_seed", "cohort", "allocation_seed"], verify_integrity=True)
    effects = pooled.set_index(["metric", "contrast"], verify_integrity=True)
    raw = by_seed.set_index(
        ["metric", "contrast", "training_seed"], verify_integrity=True
    ).sort_index()
    if len(panels) != 350 or len(effects) != 5 or len(raw) != 25:
        raise ValueError("Missing or additional seed summaries")
    for column in ["supervised_wide", "supervised_dense", "distance_wide", "distance_dense"]:
        if not panels[column].between(0, 1).all():
            raise ValueError("Sample-F1 outside its range")
    if not (raw.low <= raw.high).all():
        raise ValueError("Invalid training-seed interval")
    for seed in seeds:
        d = panels.loc[seed].sort_index()
        pd.testing.assert_index_equal(d.index, prior.index, check_names=False)
        same(d.distance_dense, prior.distance_dense)
        same(d.distance_wide, prior.distance_wide)
        if seed == seeds[0]:
            same(d.supervised_dense, prior.supervised_dense)
            same(d.supervised_wide, prior.supervised_wide)
        same(d.supervised_gain, d.supervised_wide - d.supervised_dense)
        same(d.interaction, d.distance_wide - d.distance_dense - d.supervised_gain)
        x = d.groupby(level="cohort").mean()
        for name in cfg["supervised_family"]:
            same(raw.at[("supervised", name, seed), "mean"], x.loc[name, "supervised_gain"])
            same(raw.at[("interaction", name, seed), "mean"], x.loc[name, "interaction"])
        same(
            raw.at[("interaction", "NWCA_minus_NEON", seed), "mean"],
            x.loc["NWCA", "interaction"] - x.loc["NEON", "interaction"],
        )
    for key, r in effects.iterrows():
        sel = raw.loc[key].loc[seeds]
        v = sel["mean"].to_numpy()
        same(
            [v.mean(), v[1:].mean(), v.std(ddof=1), v.min(), v.max(), (v > 0).sum(), (v < 0).sum()],
            [r["mean"], r.new_seeds_mean, r.seed_sd, r.minimum, r.maximum, r.positive, r.negative],
        )
        if r.consistent_direction != bool((v > 0).all() or (v < 0).all()):
            raise ValueError("Direction count mismatch")
        if key[0] == "supervised":
            passed = (v >= margin) & (sel.low.to_numpy() > 0)
            np.testing.assert_array_equal(passed, sel.meets_original_rule.to_numpy())
            same([passed.sum(), (v >= margin).sum()], [r.meets_original_rule, r.reaches_margin])
        for prefix in ("", "resampled_"):
            if not (
                r[prefix + "adjusted_low"]
                <= r[prefix + "low"]
                <= r[prefix + "high"]
                <= r[prefix + "adjusted_high"]
            ):
                raise ValueError("Invalid interval order")
    return raw, effects


def verify():
    receipt = json.loads((OUT / "analysis_v1.json").read_text())
    check(ROOT / f"docs/{STUDY}.md", receipt["protocol_sha256"])
    cfg = json.loads(check(ROOT / f"configs/{STUDY}.json", receipt["config_sha256"]).read_text())
    audit = json.loads(check(OUT / "validation_v1.json", receipt["validation_sha256"]).read_text())
    if not (
        audit["original_fits"] == 300
        and audit["new_fits"] == 1200
        and audit["exact_replay_lists"] == 604
        and audit["optimizer_seeds"]
        == receipt["seeds"]
        == [cfg["original_seed"], *cfg["new_seeds"]]
        and audit["matched_lists_total"] == 202000
        and audit["remote"]["updates"] == 120400
        and audit["remote"]["presentations"] == 2408000
        and audit["remote"]["offline"]
        and audit["remote"]["private"]
        and "T4" in audit["remote"]["gpu"]
        and receipt["reference_5a_sha256"] == cfg["reference_5a_sha256"]
    ):
        raise ValueError("Training receipt changed")
    old = ROOT / "results/geolifeclef_area_interaction"
    prior = json.loads(check(old / "analysis_v1.json", receipt["reference_5a_sha256"]).read_text())

    def table(folder, record, filename):
        return pd.read_csv(check(folder / filename, record["tables"][filename]))

    return check_summaries(
        table(OUT, receipt, "draws_v1.csv"),
        table(OUT, receipt, "by_seed_v1.csv"),
        table(OUT, receipt, "effects_v1.csv"),
        table(old, prior, "paired_draws_v1.csv"),
        cfg,
    )


def plot(raw, effects):
    ink, muted, rule = "#15344A", "#526579", "#DDE6EB"
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex="col", sharey=True)
    fig.subplots_adjust(left=0.215, right=0.97, top=0.81, bottom=0.18, wspace=0.10, hspace=0.22)
    fig.text(
        0.035,
        0.928,
        "How much does the training seed change the sampling gain?",
        fontsize=19,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.035,
        0.881,
        "Mean sample-F1 at fixed area, 100 × 200 m² versus 50 × 400 m². Each row uses the same allocation draws.",
        color=muted,
        fontsize=11.5,
    )
    for i, (name, color) in enumerate([("NEON", "#2A5D98"), ("NWCA", "#007269")]):
        for j, metric in enumerate(["supervised", "interaction"]):
            ax = axes[i, j]
            v = raw.loc[metric, name]
            s = effects.loc[metric, name]
            if i == 0:
                ax.set_title(
                    ["A    Supervised gain", "B    Distance gain minus supervised gain"][j],
                    loc="left",
                    color=ink,
                    fontsize=12,
                    weight="bold",
                    pad=16,
                )
            if j == 0:
                ax.text(
                    -0.43,
                    0.5,
                    name,
                    transform=ax.transAxes,
                    color=color,
                    weight="bold",
                    fontsize=13,
                    va="center",
                )
                ax.axvline(0.01, color="#B37118", lw=1.6, ls="--", zorder=1)
            ax.axvline(0, color=muted, lw=1.25, zorder=1)
            ax.axhspan(-0.5, 1.5, color="#F0F5F7", zorder=0)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color=rule, lw=0.9)
            ax.spines[:].set_visible(False)
            ax.set_ylim(-0.6, 6.65)
            ax.tick_params(length=0, pad=6, colors=muted, labelsize=10)
            ax.xaxis.set_major_locator(MultipleLocator(0.01))
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
            ax.set_yticks(
                range(6, -1, -1),
                ["Original", *map(str, v.index[1:]), "Five-seed mean", "Resample seeds"],
            )
            for index, (_, r) in enumerate(v.iterrows()):
                y = 6 - index
                ax.hlines(y, r.low, r.high, color=color, lw=1.8, zorder=2)
                ax.scatter(
                    r["mean"],
                    y,
                    marker="o",
                    facecolor="white" if index == 0 else color,
                    edgecolor=color,
                    lw=1.6,
                    s=41,
                    zorder=3,
                )
            for y, prefix in [(1, ""), (0, "resampled_")]:
                ax.hlines(
                    y,
                    s[prefix + "adjusted_low"],
                    s[prefix + "adjusted_high"],
                    color=ink,
                    lw=2.2,
                    zorder=2,
                )
                ax.scatter(s["mean"], y, marker="D", s=45, color=ink, zorder=3)
            ax.margins(x=0.08)
    fig.text(
        0.035,
        0.102,
        "Circles show individual seeds with 95% intervals. The open circle is the original training seed (20261129).",
        color=muted,
        fontsize=10.4,
    )
    fig.text(
        0.035,
        0.065,
        "Diamonds show adjusted intervals with seeds fixed or resampled. The dashed line marks the +0.01 supervised target.",
        color=muted,
        fontsize=10.4,
    )
    fig.text(
        0.035,
        0.028,
        "The supervised comparisons adjust for two estimates. The distance comparisons adjust for three, including NWCA minus NEON.",
        color=muted,
        fontsize=10.4,
    )
    fig.savefig(OUT / "seeds_v1.png", dpi=145, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(*verify())
    print(
        "Verified 350 paired draws, 25 seed estimates and 5 pooled contrasts from the public tables."
    )
