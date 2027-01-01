"""Audit 5D against public 5B aggregates and draw paired neural effects."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import StrMethodFormatter
from report_geolifeclef_area_seeds import check, same

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/geolifeclef_area_common"
PREVIOUS = ROOT / "results/geolifeclef_area_seeds"
STUDY = "geolifeclef_area_common_v1"
KEYS = ["cohort", "training_seed", "allocation_seed"]


def check_vocabulary(vocab, index, cfg):
    if len(vocab) != sum(cfg["pairs"].values()) or vocab.isna().any().any():
        raise ValueError("Incomplete eligibility table")
    for cohort, folds in [("NEON", range(5)), ("NWCA", [-1])]:
        v = vocab[vocab.cohort == cohort].set_index(
            ["allocation_seed", "fold"], verify_integrity=True
        )
        draws = index[index.get_level_values("cohort") == cohort].unique("allocation_seed")
        expected = pd.MultiIndex.from_product([draws, folds], names=v.index.names)
        pd.testing.assert_index_equal(v.index.sort_values(), expected.sort_values())
        if not (
            len(v) == cfg["pairs"][cohort]
            and (v.common - v.k).min() == cfg["minimum_surplus"][cohort]
            and (v.common <= v[["original_wide", "original_dense"]].min(axis=1)).all()
            and v.zero_positive_wide.between(0, 100).all()
            and v.zero_positive_dense.between(0, 50).all()
            and (v.groupby("fold").k.nunique() == 1).all()
            and (v.k.between(22, 27).all() if cohort == "NEON" else v.k.eq(25).all())
        ):
            raise ValueError("Incorrect eligible set sizes or list lengths")


def check_summaries(draws, seeds, effects, reference, cfg):
    panels = draws.set_index(KEYS, verify_integrity=True).sort_index()
    old = reference.set_index(KEYS, verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(panels.index, old.index)
    raw = seeds.set_index(
        ["cohort", "contrast", "training_seed"], verify_integrity=True
    ).sort_index()
    pooled = effects.set_index(["cohort", "method", "contrast"], verify_integrity=True).sort_index()
    if (len(panels), len(raw), len(pooled)) != (350, 30, 12):
        raise ValueError("Unexpected draw, seed or effect count")
    for frame in (panels, raw, pooled):
        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError("Nonfinite aggregate")
    if (raw.low > raw.high).any():
        raise ValueError("Reversed seed interval")
    for cohort, sites in [("NEON", 500), ("NWCA", 204)]:
        sub = panels.loc[cohort]
        for method in ("supervised", "distance"):
            gains = {}
            for policy in ("original", "common"):
                prefix = f"{policy}_{method}_"
                for arm in ("wide", "dense"):
                    score = sub[prefix + arm]
                    hits = sub[prefix + arm + "_hits"]
                    if not (
                        score.between(0, 1).all()
                        and hits.between(0, sites * (27 if cohort == "NEON" else 25)).all()
                        and (hits % 1 == 0).all()
                    ):
                        raise ValueError("Invalid F1 or hit count")
                    if policy == "original":
                        same(score, old.loc[cohort, method + "_" + arm])
                    if method == "distance":
                        for x in (score, hits):
                            if (x.groupby(level="allocation_seed").nunique() != 1).any():
                                raise ValueError("Distance predictions depend on training seed")
                gains[policy] = sub[prefix + "wide"] - sub[prefix + "dense"]
            gains["change"] = gains["common"] - gains["original"]
            for contrast, values in gains.items():
                row = pooled.loc[cohort, method, contrast]
                same(row["mean"], values.mean())
                if method == "supervised":
                    expected = values.groupby(level="training_seed").mean()
                    np.testing.assert_array_equal(expected.index, cfg["seeds"])
                    same(raw.loc[cohort, contrast]["mean"], expected)
                if row.family_size != (2 if method == "supervised" else 1):
                    raise ValueError("Unexpected interval family")
                for p in ("", "fixed_"):
                    if (
                        not row[p + "adjusted_low"]
                        <= row[p + "low"]
                        <= row[p + "high"]
                        <= row[p + "adjusted_high"]
                    ):
                        raise ValueError("Incorrect interval order")
    return raw, pooled


def verify():
    receipt = json.loads((OUT / "analysis_v1.json").read_text())
    check(ROOT / f"docs/{STUDY}.md", receipt["protocol_sha256"])
    cfg = json.loads(check(ROOT / f"configs/{STUDY}.json", receipt["config_sha256"]).read_text())
    audit = json.loads(check(OUT / "validation_v1.json", receipt["validation_sha256"]).read_text())
    previous = json.loads(
        check(PREVIOUS / "analysis_v1.json", cfg["analysis_5b_sha256"]).read_text()
    )
    cells = json.loads((ROOT / f"notebooks/{STUDY}.ipynb").read_text())["cells"]
    remote = audit["remote"]
    if not (
        len(cells) == 1
        and cells[0]["cell_type"] == "code"
        and not cells[0]["outputs"]
        and hashlib.sha256("".join(cells[0]["source"]).encode()).hexdigest()
        == remote["source_sha256"]
        and remote["version"] == 1
        and remote["private"]
        and remote["offline"]
        and "T4" in remote["gpu"]
        and 0 < remote["elapsed_seconds"] <= 60 * cfg["maximum_minutes"]
        and all(receipt[key] == cfg[key] for key in cfg.keys() & receipt.keys())
        and all(
            audit[key] == receipt[key]
            for key in ("study", "protocol_sha256", "config_sha256", "seeds", "analysis_5b_sha256")
        )
        and audit["pairs"] == cfg["pairs"]
        and audit["minimum_surplus"] == cfg["minimum_surplus"]
        and previous["seeds"] == cfg["seeds"]
        and cfg["study"] == STUDY
        and receipt["bootstrap_draws"] == 50000
        and receipt["original_draws_checked"] == 350
        and receipt["primary_family"] == receipt["change_family"] == ["NEON", "NWCA"]
        and audit["paired_initializations"] == sum(cfg["pairs"].values()) * len(cfg["seeds"]) == 750
        and audit["fits"] == 2 * audit["paired_initializations"]
        and remote["updates"] == audit["fits"] * cfg["updates_per_fit"] == 150000
        and remote["presentations"] == audit["fits"] * cfg["presentations_per_fit"] == 3000000
        and audit["site_lists"] == receipt["neural_lists_per_condition"] == 202000
        and receipt["distance_lists_per_condition"] == 40400
    ):
        raise ValueError("Inconsistent source, protocol or training receipt")

    def table(folder, info, name):
        return pd.read_csv(check(folder / name, info["tables"][name]))

    reference = table(PREVIOUS, previous, "draws_v1.csv")
    vocab = pd.read_csv(check(OUT / "vocabulary_v1.csv", audit["vocabulary_sha256"]))
    check_vocabulary(vocab, reference.set_index(KEYS).index, cfg)
    raw, pooled = check_summaries(
        table(OUT, receipt, "draws_v1.csv"),
        table(OUT, receipt, "by_seed_v1.csv"),
        table(OUT, receipt, "effects_v1.csv"),
        reference,
        cfg,
    )
    old = table(PREVIOUS, previous, "effects_v1.csv").set_index(["metric", "contrast"])
    for cohort in cfg["primary_family"]:
        r = pooled.loc[cohort, "supervised", "original"]
        p = old.loc["supervised", cohort]
        for col in ("low", "high", "adjusted_low", "adjusted_high"):
            same([r[col], r["fixed_" + col]], [p["resampled_" + col], p[col]])
    return raw, pooled, cfg["practical_gain"]


def allocation_summary():
    """Rebuild the manuscript's F1 and hit counts, keeping comparison populations separate."""
    receipt = json.loads((OUT / "analysis_v1.json").read_text())
    draws = pd.read_csv(check(OUT / "draws_v1.csv", receipt["tables"]["draws_v1.csv"]))
    original_seed = receipt["seeds"][0]
    rows = []
    for cohort, group in draws.groupby("cohort"):
        first = group[group.training_seed == original_seed]
        # A draw gets one vote, after averaging the five neural fits. Distance is deterministic.
        for policy, method, sample, seed_count in [
            ("original", "supervised", first, 1),
            ("original", "supervised", group, len(receipt["seeds"])),
            ("common", "supervised", group, len(receipt["seeds"])),
            ("original", "distance", first, 0),
            ("common", "distance", first, 0),
        ]:
            prefix = f"{policy}_{method}_"
            by_draw = (
                sample.filter(regex=f"^{prefix}")
                .rename(columns=lambda key: key.removeprefix(prefix))
                .groupby(sample.allocation_seed)
                .mean()
            )
            gain = by_draw.wide - by_draw.dense
            rows.append(
                dict(
                    cohort=cohort,
                    eligibility=policy,
                    method=method,
                    training_seeds=seed_count,
                    draws=len(gain),
                    positive_draws=int((gain > 0).sum()),
                    dense_f1=by_draw.dense.mean(),
                    wide_f1=by_draw.wide.mean(),
                    gain=gain.mean(),
                    dense_hits=by_draw.dense_hits.mean(),
                    wide_hits=by_draw.wide_hits.mean(),
                    net_hits=(by_draw.wide_hits - by_draw.dense_hits).mean(),
                )
            )
    return pd.DataFrame(rows)


def plot(pooled, margin, path):
    ink, muted, teal, ochre = "#183447", "#51677B", "#007266", "#A74C13"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.25), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=0.174, right=0.974, bottom=0.282, top=0.712, wspace=0.18)
    fig.text(
        0.028,
        0.908,
        "Does Wide retain its advantage with the same eligible species?",
        fontsize=18,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.028,
        0.842,
        "Sentinel-2 model   •   Wide, 100 sites × 200 m²     /     Dense, 50 sites × 400 m²   •   Five training seeds",
        fontsize=11.2,
        color=muted,
    )
    left, right = axes
    for ax, title, limits, ticks in (
        (left, "A    Wide minus Dense", (-0.0045, 0.028), [0, 0.01, 0.02]),
        (right, "B    Change in the gain", (-0.021, 0.010), [-0.02, -0.01, 0, 0.01]),
    ):
        ax.set_title(title, loc="left", pad=16, color=ink, weight="bold", fontsize=13.4)
        ax.set_xlim(limits)
        ax.set_ylim(-0.5, 1.52)
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))
        ax.set_yticks([])
        ax.tick_params(length=0, pad=7, labelsize=10.4, colors=muted)
        for t in ticks:
            ax.axvline(t, color="#8A9AA8" if t == 0 else "#E2E9ED", lw=1.1, zorder=0)
        ax.axhline(0.5, color="#D8E1E7", lw=1)
        ax.spines[:].set_visible(False)
    left.axvline(margin, color=ochre, lw=1.5, ls=(0, (4, 3)), zorder=1)
    left.set_xlabel("Mean sample-F1 gain", labelpad=9, fontsize=11, color=ink)
    right.set_xlabel("Shared gain minus original gain", labelpad=9, fontsize=11, color=ink)

    def estimate(ax, row, y, color, marker):
        x = row["mean"]
        ax.errorbar(
            x,
            y,
            xerr=[[x - row.adjusted_low], [row.adjusted_high - x]],
            fmt=marker,
            ms=8.5,
            markeredgecolor="white",
            mew=1,
            color=color,
            elinewidth=2.7,
            zorder=4,
        )
        ax.annotate(
            f"{x:+.4f}".replace("-", "−"),
            (x, y),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            color=color,
            weight="bold",
        )

    for cohort, label, y in [("NEON", "NEON", 1), ("NWCA", "NWCA wetlands", 0)]:
        rows = pooled.loc[cohort, "supervised"]
        left.text(
            -0.06,
            y + 0.034,
            label,
            transform=left.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=11.4,
            color=ink,
            weight="bold",
        )
        estimate(left, rows.loc["original"], y + 0.153, muted, "s")
        estimate(left, rows.loc["common"], y - 0.23, teal, "o")
        estimate(right, rows.loc["change"], y - 0.04, ink, "D")
    fig.text(0.03, 0.096, "■   Original eligibility", color=muted, fontsize=11, weight="bold")
    fig.text(0.245, 0.096, "●   Shared eligibility", color=teal, fontsize=11, weight="bold")
    fig.text(0.466, 0.096, "– –   +0.01 benchmark", color=ochre, fontsize=11, weight="bold")
    fig.text(
        0.03,
        0.038,
        "Lines show 95% bootstrap intervals adjusted across studies separately for gains and paired changes. Sites were reused.",
        color=muted,
        fontsize=10.2,
    )
    fig.savefig(path, dpi=240, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary", type=Path, help="Export scores and matched records per draw as CSV."
    )
    parser.add_argument(
        "--figure", type=Path, default=OUT / "common_v1.png", help="PNG or vector PDF output path."
    )
    args = parser.parse_args()
    raw, pooled, margin = verify()
    for name in ("NEON", "NWCA"):
        common = pooled.loc[name, "supervised", "common"]
        by_seed = raw.loc[name, "common"]["mean"]
        print(
            name,
            f"gain {common['mean']:+.6f} [{common.adjusted_low:+.6f}, {common.adjusted_high:+.6f}]",
            f"positive seeds {(by_seed>0).sum()}/5, at least {margin:.2f} {(by_seed>=margin).sum()}/5",
        )
    if args.summary:
        allocation_summary().to_csv(args.summary, index=False, float_format="%.9f")
    plot(pooled, margin, args.figure)
