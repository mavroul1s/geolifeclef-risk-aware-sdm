"""Independently score the private Kaggle rankings and write an aggregate receipt."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from build_geolifeclef_fewshot import (
    BASE, CONFIG, FIELD_PACKAGES, LIMITS, PREVIOUS, PROTOCOL, RECEIPTS, ROOT, SLUG,
    approved_inputs, field_package, source,
)
from run_geolifeclef_distillation_field import field_plans
from run_geolifeclef_fewshot import ARMS, BINS, FITS, arrays, file_digest
from validate_geolifeclef_target_transfer import compare


RECEIPT = ROOT / "results/geolifeclef_fewshot/field_v1.json"
REPLICA = RECEIPT.with_name("field_v1_replication.json")


def read(path):
    return json.loads(path.read_text())


def user_exports(out, account):
    """Local validation of a user's two files, without claiming remote provenance."""
    config, _, _ = approved_inputs(account)
    if any(not 0 < (out / name).stat().st_size <= limit for name, limit in LIMITS.items()):
        raise ValueError("An export is empty or larger than the fixed output budget")
    code = source(config, file_digest(CONFIG))
    cells = read(ROOT / "notebooks/geolifeclef_fewshot_v1.ipynb")["cells"]
    if len(cells) != 1 or "".join(cells[0]["source"]) != code:
        raise ValueError("The distributed notebook changed")
    receipt = {"origin": "user_supplied_files", "remote_execution_verified": False,
               "local_reference_account": account,
               "local_code_sha256": hashlib.sha256(code.encode()).hexdigest(),
               "files_sha256": {name: file_digest(out / name) for name in LIMITS}}
    return account, config, receipt, read(out / "fewshot_report.json"), out


def verify_run(base):
    bundle, out = base / "field_kaggle", base / "field_kaggle_output"
    contract = read(bundle / "contract.json")
    remote = read(base / "remote.json")
    receipt = read(out / "kaggle_retrieval.json")
    report = read(out / "fewshot_report.json")
    owner, slug = contract["notebook"].split("/")
    combined = not contract["metadata"]["kernel_sources"]
    config, dataset, kernel = approved_inputs(owner, combined=combined)
    if combined:
        digests = read(base / "input_hashes.json")
        mounted = read(base / "dataset_receipt.json")
        if (mounted["ref"] != dataset or mounted["private"] is not True or mounted["status"] != "ready"
                or mounted["version"] != 1 or mounted["files_sha256"] != digests
                or len(digests) != 6 or digests["source_distillation_encoders.pt"] != config["checkpoint_sha256"]
                or digests["target_transfer_inputs_v1.json"] != config["inputs_sha256"]
                or digests["target_transfer_policy.json"] != config["target_policy_sha256"]):
            raise ValueError("Unexpected combined dataset or remote hashes")
        for key, expected in digests.items():
            if Path(key).name != key or file_digest(base / "dataset" / key) != expected:
                raise ValueError("Combined private input differs from staged files")
        receipt["combined_input"] = mounted
    program = source(config, file_digest(CONFIG))
    digest = hashlib.sha256(program.encode()).hexdigest()
    cells = read(bundle / "fewshot.ipynb")["cells"]
    if (slug not in (SLUG, SLUG + "-r2") or receipt["kernel"] != contract["notebook"]
            or contract["protocol_sha256"] != file_digest(PROTOCOL)
            or contract["config_sha256"] != file_digest(CONFIG)
            or len(cells) != 1 or "".join(cells[0]["source"]) != program
            or any(item["notebook_code_sha256"] != digest for item in (remote, receipt, contract))):
        raise ValueError("The study identity, protocol or notebook changed")
    if (remote["currentVersionNumber"] != receipt["version"] or receipt["version"] != 1
            or receipt["status"] != "complete" or remote["status"].lower() != "complete"
            or not remote["isPrivate"] or not remote["enableGpu"] or remote["enableInternet"]
            or remote["machineShape"] != "NvidiaTeslaT4" or remote["competitionDataSources"]
            or remote["datasetDataSources"] != [dataset]
            or remote["kernelDataSources"] != ([] if combined else [kernel])):
        raise ValueError("Kaggle configuration or terminal status changed")
    return "con1los" if combined else owner, config, receipt, report, out


def verify_exports(config, receipt, report, out):
    if (receipt["files_sha256"] != {key: file_digest(out / key) for key in LIMITS}
            or receipt["files_sha256"]["fewshot_ranks.npz"] != report["ranks_sha256"]
            or report["status"] != "passed" or report["config"] != config
            or report["config_sha256"] != file_digest(CONFIG)
            or "T4" not in report["gpu"] or report["fresh_assessment"] is not False
            or report["competition_submission"] is not False
            or not 0 < report["elapsed_seconds"] <= 60 * config["maximum_minutes"]):
        raise ValueError("Invalid run metadata or exported files")


def check_lists(ranks, vocab, counts, n, k, divisor):
    core, seen = vocab["baseline"], vocab["expanded"]
    slots = max(1, k // divisor)
    others = np.setdiff1d(seen, core)
    allowed = dict(vocab, expanded_restricted=core)
    for arm, values in ranks.items():
        if (values.shape != (n, k) or values.dtype != np.int16
                or np.any(np.diff(np.sort(values, axis=1), axis=1) == 0)
                or not np.isin(values, allowed.get(arm, seen)).all()):
            raise ValueError(f"Bad class, duplicate or wrong dimensions for {arm}")
    for arm in ("hybrid", "hybrid_frequency"):
        np.testing.assert_array_equal(ranks[arm][:, :-slots], ranks["baseline"][:, :-slots])
        if not np.isin(ranks[arm][:, -slots:], others).all():
            raise ValueError("The hybrid tail contains an ineligible class")
    by_count = others[np.lexsort((others, -counts[others]))][:slots]
    np.testing.assert_array_equal(ranks["hybrid_frequency"][:, -slots:], np.tile(by_count, (n, 1)))
    # Any top-K subsequence retained after filtering must lead the corresponding ranking.
    for source_arm, subset, target in (
            ("expanded", core, ranks["expanded_restricted"]),
            ("prototype", others, ranks["hybrid"][:, -slots:])):
        for row, restricted in zip(ranks[source_arm], target, strict=True):
            prefix = row[np.isin(row, subset)][:len(restricted)]
            np.testing.assert_array_equal(restricted[:len(prefix)], prefix)


def check_heads(record, prior, vocab, steps):
    training = record["training"]
    reference = prior["arms"]["labels_half"]
    if set(training) != set(FITS) or steps != reference["updates"]:
        raise ValueError("Unexpected number of fits or updates")
    for arm, item in training.items():
        hashes = item["initial_head_hashes"]
        expected = {key for key, ids in vocab.items() if np.isin(ids, vocab[arm]).all()}
        if (set(hashes) != expected or item["updates"] != steps
                or hashes["baseline"] != reference["head_initial_sha256"]
                or any(hashes[key] != training[key]["initial_head_hashes"][key] for key in expected)):
            raise ValueError("Inconsistent initial heads or unmatched training budgets")


def paired_check(delta, groups, boot, tail):
    ids, counts = np.unique(groups, return_counts=True)
    total = np.array([delta[groups == g].sum() for g in ids])
    draws = np.random.default_rng(boot["seed"]).choice(len(ids), (boot["repetitions"], len(ids)))
    values = total[draws].sum(1) / counts[draws].sum(1)
    return dict(mean_gain=float(delta.mean()), simultaneous_lower_bound=float(np.quantile(values, tail)),
                groups=len(ids), plots=len(delta), largest_group_fraction=float(counts.max() / len(delta)))


def rescore(truth, groups, rows, bins, config, policy):
    # Score explicit species lists with set operations, independent of the GPU report's
    # dense prediction tensors. Pool species counts over all folds within each seed.
    reference = rows["baseline"]
    targets = [set(np.flatnonzero(row)) for row in truth]
    total = np.bincount(bins[truth], minlength=len(BINS))
    freq = truth.sum(0)
    if not freq.all():
        raise ValueError("Unexpected unobserved species in the pooled vocabulary")
    scores, metrics = {}, {}
    tail = .05 / (len(config["primary_candidates"]) * len(policy["cohorts"]))
    for arm, predictions in rows.items():
        pred_bins, hit_bins = np.zeros(len(BINS)), np.zeros(len(BINS))
        added, lost = 0, 0
        macro, sample = [], []
        for j, choices in enumerate(predictions):
            hits = np.zeros(len(freq))
            selected = np.zeros(len(freq))
            f1 = []
            for i, ids in enumerate(choices):
                actual = targets[i]
                match = actual.intersection(ids)
                old = actual.intersection(reference[j][i])
                added += len(match - old)
                lost += len(old - match)
                f1.append(2 * len(match) / (len(actual) + len(ids)))
                selected[ids] += 1
                hits[list(match)] += 1
                pred_bins += np.bincount(bins[i, ids], minlength=len(BINS))
                hit_bins += np.bincount(bins[i, list(match)], minlength=len(BINS))
            sample.append(f1)
            macro.append(np.mean(2 * hits / (freq + selected)))
        n = len(predictions)
        scores[arm] = np.asarray(sample)
        strata = {key: dict(observed=int(total[i]), mean_hits=hit_bins[i] / n,
                            mean_predictions=pred_bins[i] / n,
                            recall=hit_bins[i] / (n * total[i]) if total[i] else None)
                  for i, key in enumerate(BINS)}
        metrics[arm] = dict(sample_f1=scores[arm].mean(), macro_f1=np.mean(macro),
                            sample_f1_by_seed=scores[arm].mean(1).tolist(), strata=strata,
                            mean_new_hits=added / n, mean_lost_hits=lost / n)
    for arm in config["primary_candidates"]:
        delta = (scores[arm] - scores["baseline"]).mean(0)
        metrics[arm]["paired_vs_baseline"] = paired_check(delta, groups, policy["bootstrap"], tail)
    return metrics


def validate_cohort(name, dataset, inputs, config, policy, result, old, ranks, previous):
    _, truth, _, folds, groups, _ = arrays(dataset / f"{name}.npz",
                                          inputs["cohorts"][name]["array_sha256"], config["folds"])
    plans = field_plans(truth, folds, groups, config, policy)
    if result["plots"] != len(truth) or result["groups"] != len(np.unique(groups)):
        raise ValueError("Incorrect cohort size")
    seeds = config["seeds"]
    rows = {arm: [[None] * len(truth) for _ in seeds] for arm in ARMS}
    bins = np.full(truth.shape, -1, dtype=np.int8)
    changed_order, changed_sets, total_updates = 0, 0, 0
    historical = np.zeros((len(seeds), len(truth)))
    for i, ((test, choices), fold, archived) in enumerate(zip(plans, result["folds"], old["folds"], strict=True)):
        train, core, k = choices["half"]
        counts = truth[train].sum(0)
        vocab = dict(baseline=core, expanded=np.flatnonzero(counts), three_plots=np.flatnonzero(counts >= 3))
        labels = np.select([counts == 0, counts < 3, ~np.isin(np.arange(len(counts)), core),
                            counts < config["common_minimum_plots"]], [0, 1, 2, 3], 4)
        bins[test] = labels
        expected = dict(fold=i, training=len(train), evaluation=len(test), k=k,
                        vocabularies={key: len(ids) for key, ids in vocab.items()})
        if {key: fold[key] for key in expected} != expected or archived["fold"] != i:
            raise ValueError("Incorrect folds, budget or vocabulary")
        steps = math.ceil(len(train) / policy["fit"]["batch_size"]) * policy["fit"]["epochs"]
        for j, (seed, record, prior) in enumerate(zip(seeds, fold["seeds"], archived["seeds"], strict=True)):
            if record["seed"] != seed or prior["seed"] != seed:
                raise ValueError("Seed mismatch")
            check_heads(record, prior, vocab, steps)
            total_updates += len(FITS) * steps
            prefix = f"{name}_{i}_{seed}_"
            lists = {arm: ranks[prefix + arm] for arm in ARMS}
            check_lists(lists, vocab, counts, len(test), k, config["hybrid_divisor"])
            orig = previous[prefix + "labels_half"]
            historical[j, test] = 2 * truth[test[:, None], orig].sum(1) / (truth[test].sum(1) + k)
            changed_order += int(np.any(lists["baseline"] != orig, axis=1).sum())
            changed_sets += int(np.any(np.sort(lists["baseline"], axis=1) != np.sort(orig, axis=1), axis=1).sum())
            for arm, matrix in lists.items():
                for index, values in zip(test, matrix, strict=True):
                    rows[arm][j][index] = values
    if np.any(bins < 0):
        raise ValueError("Incomplete coverage")
    metrics = rescore(truth, groups, rows, bins, config, policy)
    for arm, values in metrics.items():
        actual = dict(result["metrics"][arm])
        np.testing.assert_allclose(actual.pop("sample_f1_by_seed"), values.pop("sample_f1_by_seed"),
                                   rtol=0, atol=1e-12)
        compare(actual, values)
    compare(historical.mean(), old["sample_f1"]["labels_half"])
    return dict(plot_seed_pairs=int(historical.size), ordered_lists_changed=changed_order,
                sets_changed=changed_sets, archived_f1=float(historical.mean()),
                rerun_minus_archived_f1=float(metrics["baseline"]["sample_f1"] - historical.mean()),
                supervised_fits=len(plans) * len(seeds) * len(FITS), updates=total_updates)


def validate(base, user_output=None, account="con1los"):
    owner, config, retrieval, report, out = (
        verify_run(base) if user_output is None else user_exports(user_output, account))
    verify_exports(config, retrieval, report, out)
    package = FIELD_PACKAGES[owner]
    inputs, policy, *_ = field_package(config, package=package)
    prior = read(RECEIPTS / "field_scale_v1.json")
    cohorts = report["cohorts"]
    names = policy["cohorts"]
    expected = {f"{name}_{i}_{seed}_{arm}" for name in names for i in range(config["folds"])
                for seed in config["seeds"] for arm in ARMS}
    if set(cohorts) != set(names) or any(set(item["metrics"]) != set(ARMS) for item in cohorts.values()):
        raise ValueError("Missing or unexpected cohorts or methods")
    original = PREVIOUS / "field_kaggle_output/field_distillation_ranks.npz"
    with np.load(out / "fewshot_ranks.npz", allow_pickle=False) as ranks, np.load(original, allow_pickle=False) as old:
        if set(ranks.files) != expected or len(ranks.files) != len(expected):
            raise ValueError("Incorrect set of rankings")
        checks = {name: validate_cohort(name, package, inputs, config, policy, cohorts[name],
                                        prior["cohorts"][name], ranks, old) for name in names}
    report["validation"] = dict(retrieval, protocol_sha256=file_digest(PROTOCOL), ranking_arrays=len(expected),
                                cohort_checks=checks, scores_and_update_counts_reconciled=True)
    report["bootstrap"] = dict(policy["bootstrap"], per_cohort_lower_tail=.05 / (
        len(config["primary_candidates"]) * len(names)))
    decisions = {}
    for arm in config["primary_candidates"]:
        contrasts = [cohorts[name]["metrics"][arm]["paired_vs_baseline"] for name in names]
        decisions[arm] = all(row["mean_gain"] >= config["practical_gain"] and row["simultaneous_lower_bound"] > 0
                             for row in contrasts)
    report["joint_practical_target_met"] = decisions
    return report


def replication(original, duplicate):
    a, b = original["validation"], duplicate["validation"]
    if (("kernel" in a and a["kernel"] == b.get("kernel")) or original["config"] != duplicate["config"]
            or a.get("notebook_code_sha256", a.get("local_code_sha256"))
            != b.get("notebook_code_sha256", b.get("local_code_sha256"))
            or a["protocol_sha256"] != b["protocol_sha256"]):
        raise ValueError("Expected a second output with the same study configuration")
    return {
        "primary_kernel": a.get("kernel"),
        "primary_ranks_sha256": original["ranks_sha256"],
        "replica_ranks_sha256": duplicate["ranks_sha256"],
        "identical_rank_archive": original["ranks_sha256"] == duplicate["ranks_sha256"],
        "identical_training_records_and_metrics": original["cohorts"] == duplicate["cohorts"],
        "replica_validation": b,
        "replica_execution": {key: duplicate[key] for key in ("elapsed_seconds", "torch", "gpu", "finished_utc")},
        "additional_independent_samples": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--base", type=Path, default=BASE)
    inputs.add_argument("--user-output", type=Path, help="Directory with user-supplied report and ranks")
    parser.add_argument("--account", choices=FIELD_PACKAGES, default="con1los",
                        help="Reference package for user-supplied files")
    parser.add_argument("--write", action="store_true", help="Save a new verified receipt")
    parser.add_argument("--replica", action="store_true", help="Check the other execution against the first")
    args = parser.parse_args()
    verified = validate(args.base, args.user_output, args.account)
    record = replication(read(RECEIPT), verified) if args.replica else verified
    target = REPLICA if args.replica else RECEIPT
    encoded = json.dumps(record, indent=2, allow_nan=False) + "\n"
    if target.exists():
        if target.read_text() != encoded:
            raise ValueError("The archived receipt differs from the recomputed report")
    elif args.write:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x") as stream:
            stream.write(encoded)
    print(json.dumps(record if args.replica else {key: verified[key] for key in (
        "elapsed_seconds", "gpu", "joint_practical_target_met", "validation")}, indent=2))
