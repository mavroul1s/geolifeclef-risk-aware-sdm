"""Descriptive decomposition of the fixed, verified NEON matched-update contrast."""

import argparse
import csv
import json

import numpy as np
from audit_geolifeclef_sampling_transfer import check_contrast, check_numbers
from build_geolifeclef_neon_area import prepare
from prepare_geolifeclef_neon_area import BASE, OUT, save
from run_geolifeclef_sampling import file_digest, require
from score_geolifeclef_sampling_transfer import partition_hits


def partition(y, a, b, va, vb, bands):
    """Split net hits by vocabulary overlap and full-cohort frequency at a fixed K."""
    cells = partition_hits(y, a, b, va, vb)
    overlap = cells[:, :2] - cells[:, 2:]
    by_frequency = []
    for rank in [a, b]:
        correct = np.take_along_axis(y, rank, axis=1)
        by_frequency.append(np.stack([(correct & band[rank]).sum(1) for band in bands], axis=1))
    net = by_frequency[0] - by_frequency[1]
    np.testing.assert_array_equal(overlap.sum(1), net.sum(1))
    return np.column_stack((overlap, net))


def explain():
    plan, _, _, _, truth, _, groups, _, splits = prepare()
    receipt = json.loads((OUT / "field_v1.json").read_text())
    path = BASE / "field_kaggle_output/neon_area_ranks.npz"
    comparisons = OUT / "field_comparisons.csv"
    require(
        receipt["design_sha256"] == plan["design_sha256"]
        and file_digest(path) == receipt["remote"]["files_sha256"][path.name]
        and file_digest(comparisons) == receipt["tables"][comparisons.name],
        "Unexpected source",
    )
    with comparisons.open() as stream:
        (primary,) = [r for r in csv.DictReader(stream) if r["primary"] == "True"]
    index = {key: (k, data) for key, k, data in splits}
    names = ("eligible_one_arm", "eligible_both", "one_or_two", "three_to_nine", "at_least_ten")
    freq = truth.sum(0)
    bands = [freq <= 2, (freq > 2) & (freq < 10), freq >= 10]
    hits = np.zeros((len(plan["base_seeds"]), len(truth), len(names)), dtype=int)
    weighted = np.zeros_like(hits, dtype=float)
    coverage = np.zeros(hits.shape[:2], dtype=int)
    with np.load(path, allow_pickle=False) as archive:
        for i, seed in enumerate(plan["base_seeds"]):
            for f, k in enumerate(plan["k"]):
                token = f"{f}_{seed}"
                kw, wide = index[token + "_wide"]
                kd, dense = index[token + "_dense"]
                test = wide[1]
                np.testing.assert_array_equal(test, dense[1])
                a, b = archive[token + "_wide_once"], archive[token + "_dense_equal"]
                require(kw == kd == k and a.shape == b.shape == (len(test), k), "Unmatched lists")
                y = truth[test]
                hits[i, test] = partition(y, a, b, wide[3], dense[3], bands)
                weighted[i, test] = hits[i, test] * (2 / (k + y.sum(1)))[:, None]
                coverage[i, test] += 1
    require((coverage == 1).all(), "Expected every test plot once per draw")
    delta = weighted[:, :, :2].sum(2)
    check, sensitivity = check_contrast(
        delta, groups, plan["bootstrap_draws"], plan["bootstrap_seed"]
    )
    check_numbers(check, primary)
    return {
        "role": "post_hoc_hit_partition_and_group_sensitivity_without_refit",
        "field_receipt_sha256": file_digest(OUT / "field_v1.json"),
        "net_hits_per_draw": dict(zip(names, hits.sum(1).mean(0).tolist(), strict=True)),
        "sample_f1_contributions": dict(zip(names, weighted.mean((0, 1)).tolist(), strict=True)),
        "geographic_sensitivity": sensitivity,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = explain()
    save(
        OUT / "field_explanation_v1.json",
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        args.write,
    )
    print(json.dumps(result, indent=2))
