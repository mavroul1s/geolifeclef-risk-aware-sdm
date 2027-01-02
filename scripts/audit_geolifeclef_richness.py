"""Post hoc review of 5B and 5D at the original site-specific list length.

Run without arguments to check aggregate tables. --rebuild verifies them against
the original private archives without writing field data or fitting any models.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results"
OUT = ROOT / "geolifeclef_richness"
KEY = ["cohort", "training_seed", "allocation_seed"]
STRATA = ("fits", "exceeds")
POLICIES = ("original", "common")
NETWORKS = {"NEON": (253, 247), "NWCA": (70, 134)}


def require(value, message):
    if not value:
        raise ValueError(message)


def partition(richness, length):
    """Classify after scoring. Equality belongs to the group that fits."""
    y, k = np.asarray(richness), np.asarray(length)
    require(y.ndim == 1 and y.shape == k.shape, "Incompatible site arrays")
    require(np.all(y >= 0) and np.all(k > 0), "Invalid richness or list length")
    usable = y <= k
    require(usable.any() and (~usable).any(), "Empty richness stratum")
    return dict(zip(STRATA, [usable, ~usable]))


def paired_samples(deltas, groups, strata, stream, seed_stream, n=50_000):
    """Reuse every multiplicity across subsets, then subtract within replicates."""
    g = np.unique(groups, return_inverse=True)[1]
    ng = int(g.max()) + 1
    ns, nd, sites = deltas["original"].shape
    require(len(g) == sites, "Mismatched groups")
    rng = np.random.default_rng(stream)
    wg = rng.multinomial(ng, [1 / ng] * ng, size=n).astype(float)
    wd = rng.multinomial(nd, [1 / nd] * nd, size=n).astype(float)
    ws = np.random.default_rng(seed_stream).multinomial(ns, [1 / ns] * ns, size=n) / ns
    estimates = {}
    for name, mask in strata.items():
        basis = (g[:, None] == np.arange(ng)) & mask[:, None]
        denominator = (wg @ basis.sum(0)) * nd
        require(np.all(denominator > 0), "A bootstrap subset has no sites")
        for policy in POLICIES:
            x = deltas[policy]
            require(x.shape == (ns, nd, sites) and np.isfinite(x).all(), "Invalid scores")
            sums = x @ basis.astype(float)
            total = sum(ws[:, i] * np.einsum("ij,ij->i", wd @ a, wg) for i, a in enumerate(sums))
            estimates[f"{policy}_{name}"] = total / denominator
    add_contrasts(estimates)
    return estimates


def add_contrasts(effects):
    for policy in POLICIES:
        effects[policy + "_gap"] = effects[policy + "_fits"] - effects[policy + "_exceeds"]
    effects["gap_change"] = effects["common_gap"] - effects["original_gap"]


def private_inputs():
    """Use the validated seed, allocation, fold and class ordering of 5D."""
    import score_geolifeclef_area_common as analysis

    plan, tasks, pred = analysis.validate(False)
    prior, reference = analysis.sources(plan)
    ref = pd.read_csv(ROOT / "geolifeclef_area_common/draws_v1.csv")
    for net in NETWORKS:
        study = prior["cohorts"][net]
        truth, groups, ev, _, _, jobs, _ = analysis.field(net, study, plan)
        k = np.zeros(len(ev), dtype=int)
        for length, job in jobs.values():
            rows = np.searchsorted(ev, job[1])
            np.testing.assert_array_equal(ev[rows], job[1])
            require(np.all((k[rows] == 0) | (k[rows] == length)), "List length drift")
            k[rows] = length
        draws = np.unique(ref.loc[ref.cohort == net, "allocation_seed"])
        g, scores, hits = analysis.populate(net, plan, study, tasks, reference, pred, draws)
        np.testing.assert_array_equal(g, groups)
        yield (
            net,
            truth.sum(1),
            k,
            groups,
            scores,
            hits,
            plan["seeds"],
            draws,
            plan[net]["bootstrap_seed"],
            plan["seed_bootstrap_stream"],
        )


def analyze(net, richness, k, groups, scores, hits, seeds, draws, stream, seed_stream):
    strata = partition(richness, k)
    deltas, rows = {}, []
    for policy in POLICIES:
        a, b = [(policy, arm, "supervised") for arm in ("wide", "dense")]
        x = scores[a] - scores[b]
        net_hits = hits[a] - hits[b]
        np.testing.assert_allclose(x, 2 * net_hits / (k + richness), rtol=0, atol=1e-14)
        deltas[policy] = x
        for label, mask in strata.items():
            means = x[:, :, mask].mean(2)
            totals = net_hits[:, :, mask].sum(2)
            for i, seed in enumerate(seeds):
                for j, draw in enumerate(draws):
                    rows.append(
                        {
                            "cohort": net,
                            "training_seed": seed,
                            "allocation_seed": draw,
                            "policy": policy,
                            "subset": label,
                            "sites": int(mask.sum()),
                            "delta": means[i, j],
                            "net_hits": int(totals[i, j]),
                        }
                    )
    samples = paired_samples(deltas, groups, strata, stream, seed_stream)
    frame = pd.DataFrame(rows)
    estimates = point_estimates(frame)
    effects = []
    for name, values in samples.items():
        lo, hi = np.quantile(values, [0.025, 0.975])
        effects.append(
            {"cohort": net, "effect": name, "mean": estimates[name], "low": lo, "high": hi}
        )
    return frame, pd.DataFrame(effects), samples


def point_estimates(frame):
    means = {p + "_" + s: g.delta.mean() for (p, s), g in frame.groupby(["policy", "subset"])}
    add_contrasts(means)
    return means


def verify(frame, effects, original):
    require(len(frame) == 1400 and len(effects) == 14, "Unexpected row counts")
    require(not frame.duplicated(KEY + ["policy", "subset"]).any(), "Duplicate allocation")
    anchor = original.set_index(KEY, verify_integrity=True).sort_index()
    require(len(anchor) == 350 and set(frame.cohort) == set(NETWORKS), "Study count")
    require(np.isfinite(effects[["mean", "low", "high"]]).all().all(), "Missing estimate")
    require((effects.low <= effects.high).all(), "Reversed interval")
    for policy in POLICIES:
        x = frame[frame.policy == policy].copy()
        require(len(x) == 700 and set(x.subset) == set(STRATA), "Policy count")
        expected = {
            (net, s): n
            for net, counts in NETWORKS.items()
            for s, n in zip(STRATA, counts, strict=True)
        }
        require(all(r.sites == expected[r.cohort, r.subset] for r in x.itertuples()), "Size")
        x["total"] = x.delta * x.sites
        a = x.groupby(KEY)[["sites", "total", "net_hits"]].sum().sort_index()
        pd.testing.assert_index_equal(a.index, anchor.index)
        wide, dense = (policy + "_supervised_" + arm for arm in ("wide", "dense"))
        np.testing.assert_allclose(
            a.total / a.sites, anchor[wide] - anchor[dense], rtol=0, atol=1e-12
        )
        np.testing.assert_array_equal(a.net_hits, anchor[wide + "_hits"] - anchor[dense + "_hits"])
    for net, x in frame.groupby("cohort"):
        means = point_estimates(x)
        report = effects[effects.cohort == net].set_index("effect", verify_integrity=True)
        require(set(means) == set(report.index), "Contrast labels")
        np.testing.assert_allclose(
            report["mean"], pd.Series(means).loc[report.index], rtol=0, atol=1e-12
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Check against private lists")
    args = parser.parse_args()
    frame = pd.read_csv(OUT / "paired_draws.csv")
    effects = pd.read_csv(OUT / "effects.csv")
    verify(frame, effects, pd.read_csv(ROOT / "geolifeclef_area_common/draws_v1.csv"))
    if args.rebuild:
        for inputs in private_inputs():
            a, b, _ = analyze(*inputs)
            for original, rebuilt in [(frame, a), (effects, b)]:
                pd.testing.assert_frame_equal(
                    original[original.cohort == inputs[0]].reset_index(drop=True),
                    rebuilt,
                    rtol=0,
                    atol=1e-12,
                    check_dtype=False,
                )
    print("All 350 paired allocations by seed agree with original F1 and hit counts.")
    print(effects.to_string(index=False))


if __name__ == "__main__":
    main()
