"""Export aggregate paper tables, a rarity figure and a coverage audit. No fits or list edits."""

import argparse
import csv
import json

import numpy as np
from analyze_geolifeclef_fewshot import (
    BINS,
    FIELD_PACKAGES,
    OUT,
    RARITY,
    RECEIPT,
    THRESHOLDS,
    arrays,
    field_package,
    field_plans,
    file_digest,
    persist,
)

OUTPUT = RECEIPT.parent
COVERAGE = OUTPUT / "field_v1_opportunities.json"


def coverage_partition(truth, groups, folds, plans):
    """Classify every test occurrence by availability without constructing new predictions."""
    frequency = truth.sum(0)
    positive, label = np.nonzero(truth)
    total = frequency[label]
    in_group = np.zeros(len(positive), int)
    in_fold = np.zeros_like(in_group)
    in_training = np.zeros_like(in_group)
    for group in np.unique(groups):
        idx = groups[positive] == group
        if len(np.unique(folds[groups == group])) != 1:
            raise ValueError("A group spans multiple folds")
        in_group[idx] = truth[groups == group].sum(0)[label[idx]]
    for f, (test, budgets) in enumerate(plans):
        np.testing.assert_array_equal(test, np.flatnonzero(folds == f))
        train, _, _ = budgets["half"]
        full, _, _ = budgets["full"]
        np.testing.assert_array_equal(np.sort(full), np.flatnonzero(folds != f))
        if not np.isin(train, full).all():
            raise ValueError("Half-budget rows outside the adaptation fold")
        idx = folds[positive] == f
        in_fold[idx] = truth[test].sum(0)[label[idx]]
        in_training[idx] = truth[train].sum(0)[label[idx]]
    if not ((in_group <= in_fold) & (in_fold <= total) & (in_training <= total - in_fold)).all():
        raise ValueError("Non-nested exposure counts")
    reasons = {
        "single_record": total == 1,
        "multiple_records_same_group": (total > 1) & (in_group == total),
        "other_group_same_fold_only": (in_group < total) & (in_fold == total),
        "outside_fold_missed_by_half": (in_fold < total) & (in_training == 0),
        "exposed_half": in_training > 0,
    }
    np.testing.assert_array_equal(sum(v.astype(int) for v in reasons.values()), np.ones_like(total))
    result = {}
    for band, subset in (
        ("all", total > 0),
        ("one_or_two", total <= 2),
        ("3_to_9", (total >= 3) & (total <= 9)),
        ("ge10", total >= 10),
    ):
        counts = {key: int((subset & mask).sum()) for key, mask in reasons.items()}
        result[band] = dict(
            occurrences=int(subset.sum()),
            **counts,
            exposed_full=int((subset & (in_fold < total)).sum()),
            observed_outside_group=int((subset & (in_group < total)).sum()),
        )
    return result


def availability(receipt, stats, thresholds):
    package = FIELD_PACKAGES["nmavros"]
    cfg = receipt["config"]
    inputs, policy, *_ = field_package(cfg, package=package)
    result = {}
    for name in policy["cohorts"]:
        _, y, _, folds, groups, _ = arrays(
            package / f"{name}.npz", inputs["cohorts"][name]["array_sha256"], cfg["folds"]
        )
        plans = field_plans(y, folds, groups, cfg, policy)
        row = coverage_partition(y, groups, folds, plans)
        if (
            row["all"]["exposed_half"]
            != stats[name]["coverage"]["expanded"]["confirmed_in_vocabulary"]
            or row["one_or_two"]["exposed_half"] != thresholds[name]["2"]["exposed_occurrences"]
        ):
            raise ValueError("Exposure does not match the ranked-data analysis")
        result[name] = row
    return {
        "role": "posthoc_opportunities_only",
        "receipt_sha256": file_digest(RECEIPT),
        "cohorts": result,
    }


def write_csv(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def macro_contributions(stats, rarity):
    """Partition pooled macro-F1 over the fixed cohort vocabulary, including zero-hit taxa."""
    records = []
    for name, result in stats.items():
        bands = rarity[name]["by_full_cohort_frequency"]
        if sum(row["taxa"] for row in bands.values()) != result["species"]:
            raise ValueError("Frequency bands must cover the entire species list")
        for arm, scores in result["arms"].items():
            total = np.zeros_like(scores["macro_f1_by_seed"], dtype=float)
            for band, row in bands.items():
                weight = row["taxa"] / result["species"]
                macro = np.asarray(row[arm]["macro_f1_by_seed"])
                baseline = np.asarray(row["baseline"]["macro_f1_by_seed"])
                total += weight * macro
                records.append(
                    {
                        "cohort": name,
                        "method": arm,
                        "full_cohort_frequency": band,
                        "taxa": row["taxa"],
                        "occurrences": row["occurrences"],
                        "mean_hits": row[arm]["mean_hits"],
                        "within_band_macro_f1": macro.mean(),
                        "contribution_to_macro_f1": weight * macro.mean(),
                        "contribution_to_delta_vs_baseline": weight * (macro - baseline).mean(),
                    }
                )
            np.testing.assert_allclose(total, scores["macro_f1_by_seed"], rtol=0, atol=1e-12)
    return records


def tables(stats, macro):
    comparisons, support = [], []
    for name, result in stats.items():
        for arm, r in result["comparisons"].items():
            low, high = r.get("bonferroni_two_sided_ci95", (None, None))
            comparisons.append(
                dict(
                    cohort=name,
                    contrast=arm if "_vs_" in arm else arm + "_vs_baseline",
                    planned_comparison="planned_lower" in r,
                    delta=r["mean"],
                    planned_lower_bound=r.get("planned_lower"),
                    exploratory_ci95_low=r["ci95"][0],
                    exploratory_ci95_high=r["ci95"][1],
                    exploratory_family_ci95_low=low,
                    exploratory_family_ci95_high=high,
                    exploratory_holm_p=r.get("holm_six_p"),
                    equal_group_delta=r["equal_group_mean"],
                    leave_group_out_min=r["leave_group_out_range"][0],
                    leave_group_out_max=r["leave_group_out_range"][1],
                    wins=r["plots_win_tie_loss"][0],
                    ties=r["plots_win_tie_loss"][1],
                    losses=r["plots_win_tie_loss"][2],
                    **{f"seed_{i}": value for i, value in enumerate(r["seed_means"])},
                    **{f"fold_{i}": value for i, value in enumerate(r["fold_means"])},
                )
            )
        for arm, r in result["arms"].items():
            for band in BINS:
                row = r["bands"][band]
                support.append(
                    {
                        "cohort": name,
                        "method": arm,
                        "training_support": band,
                        "recorded_occurrences": row["observed"],
                        "recorded_taxa": row["distinct_confirmed_taxa"],
                        "mean_hits": row["mean_hits"],
                        "mean_predictions": row["mean_predictions"],
                        "recall": row["recall"]["point"],
                        "recall_ci95_low": row["recall"]["ci95"][0],
                        "recall_ci95_high": row["recall"]["ci95"][1],
                        "precision": row["precision"]["point"],
                        "mean_additions": row["mean_additions"],
                        "mean_removals": row["mean_removals"],
                        "delta_sample_f1_component": row["delta_f1_contribution"],
                        "observed_groups": row["groups_observed"],
                        "hit_groups": row["groups_with_hits_in_either_seed"],
                        "taxon_macro_recall": row["macro_recall_observed_taxa"],
                    }
                )
    write_csv(OUTPUT / "paired_comparisons.csv", comparisons)
    write_csv(OUTPUT / "training_support.csv", support)
    write_csv(OUTPUT / "macro_by_frequency.csv", macro)


def plot_rarity(stats, rarity, thresholds):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    ink, gray = "#142e42", "#4b6476"
    colors = ["#ae4f19", "#19786e", "#425a9a"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.85), gridspec_kw={"width_ratios": [1.1, 1]})
    fig.subplots_adjust(left=0.181, right=0.97, top=0.72, bottom=0.265, wspace=0.44)
    fig.text(
        0.024,
        0.915,
        "Few training records and low survey frequency measure different things",
        fontsize=16,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.024,
        0.85,
        "Image prototypes  /  Held-out plot inventories  /  Two adaptation seeds",
        fontsize=11,
        color=gray,
    )
    ax, bar = axes
    ax.set_title(
        "A    Recall by definition",
        loc="left",
        x=-0.48,
        pad=23,
        fontsize=12,
        weight="bold",
        color=ink,
    )
    bar.set_title(
        "B    Hits for species with 1–2 training plots",
        loc="left",
        x=-0.18,
        pad=23,
        fontsize=11.2,
        weight="bold",
        color=ink,
    )
    for area in (ax, bar):
        area.spines[:].set_visible(False)
        area.tick_params(length=0, pad=6, labelsize=10, colors=gray)
        area.set_axisbelow(True)
    ax.set_xlim(0, 0.13)
    ax.set_xticks(np.arange(0, 0.101, 0.025))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.set_ylim(8.15, -0.7)
    ax.grid(axis="x", lw=0.65, color="#dbe4e9")
    ax.axhline(3.75, color="#dbe4e9", lw=1)
    bar.set_xlim(0, 1)
    bar.set_ylim(4.5, -0.8)
    bar.set_xticks([])
    bar.set_yticks([])
    labels, pos = [], []
    for j, (name, title) in enumerate([("ausplots", "AusPlots"), ("neon", "NEON")]):
        offset = 4.5 * j
        low = stats[name]["arms"]["prototype"]["bands"]["one_or_two"]
        series = [low["recall"]] + [
            thresholds[name][n]["prototype"]["recall"] for n in ("2", "5", "9")
        ]
        for i, r in enumerate(series):
            y = offset + i
            pos.append(y)
            labels.append(
                [title + " · 1–2 in training", "1–2 in cohort", "1–5 in cohort", "1–9 in cohort"][i]
            )
            value = r["point"]
            color = ink if i == 0 else colors[0] if i == 1 else gray
            a, b = r["ci95"]
            ax.plot([a, b], [y, y], color=color, lw=1.6)
            ax.scatter(value, y, color=color, s=35 if i == 0 else 23, zorder=5)
            ax.text(
                b + 0.003,
                y,
                f"{value:.2%}",
                ha="left",
                va="center",
                color=color,
                fontsize=10,
                weight="bold" if i == 0 else "normal",
            )
        b = rarity[name]["by_full_cohort_frequency"]
        shares = [
            b[key]["prototype"]["mean_hits_from_1_to_2"] / low["mean_hits"]
            for key in ("two", "3_to_9", "ge10")
        ]
        np.testing.assert_allclose(sum(shares), 1)
        y = 2.75 * j
        bar.text(
            0,
            y - 0.42,
            f"{title}   ·   {low['mean_hits']:.1f} mean hits",
            color=ink,
            weight="bold",
            fontsize=11,
        )
        start = 0
        for i, share in enumerate(shares):
            bar.barh(y, share, left=start, height=0.49, color=colors[i])
            start += share
            x = [0, 0.355, 0.71][i]
            bar.text(
                x,
                y + 0.69,
                ["1–2 plots", "3–9 plots", "≥10 plots"][i],
                color=colors[i],
                fontsize=10,
            )
            bar.text(x, y + 1.1, f"{share:.2%}", color=colors[i], weight="bold", fontsize=12)
    ax.set_yticks(pos, labels)
    for i in [0, 4]:
        ax.get_yticklabels()[i].set_weight("bold")
        ax.get_yticklabels()[i].set_color(ink)
        ax.get_yticklabels()[i].set_fontsize(9)
    fig.text(
        0.024,
        0.137,
        "Training support counts records in the fitted half of each spatial split. Cohort frequency counts "
        "all recorded plots in that dataset.",
        color=gray,
        fontsize=10,
    )
    fig.text(
        0.024,
        0.085,
        "Bars in B partition hits from the 1–2 training group by cohort frequency. Intervals in A are "
        "pointwise 95% geographic bootstraps.",
        color=gray,
        fontsize=10,
    )
    fig.savefig(OUTPUT / "field_v1_rarity.png", dpi=180, facecolor="white")
    plt.close(fig)


def main(write):
    records = [json.loads(p.read_text()) for p in (OUT, RARITY, THRESHOLDS)]
    if not all(r["receipt_sha256"] == file_digest(RECEIPT) for r in records):
        raise ValueError("Mismatched study receipts")
    stats, rarity, thresholds = [r["cohorts"] for r in records]
    availability_result = availability(json.loads(RECEIPT.read_text()), stats, thresholds)
    persist(COVERAGE, availability_result, write)
    macro = macro_contributions(stats, rarity)
    if write:
        tables(stats, macro)
        plot_rarity(stats, rarity, thresholds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    main(parser.parse_args().write)
