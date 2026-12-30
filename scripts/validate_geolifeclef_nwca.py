"""Audit NWCA training, then seal all predictions locally before reading any test inventory."""

import argparse
import hashlib
import json

import numpy as np
from sklearn.metrics.pairwise import haversine_distances

from audit_geolifeclef_neon_area import replay
from build_geolifeclef_neon_area import validate_remote
from build_geolifeclef_nwca import BUNDLE, KERNEL, NB, metadata, program
from freeze_geolifeclef_nwca import LOCK
from prepare_geolifeclef_nwca import BASE, SEAL, prepare, store_npz, read_role
from run_geolifeclef_sampling import checked, file_digest, require
from score_geolifeclef_sampling_transfer import check_ranking, controls
from screen_geolifeclef_nwca import CFG, record
from validate_geolifeclef_neon_area import check_fit


def verify_training(d, g, a, b, ids, jobs):
    # Rebuild the four-site mask one plot at a time, independently of vectorized encoding.
    original, _ = read_role("adaptation")
    rng = np.random.default_rng(CFG["subplot_seed"])
    manual = np.zeros((len(a), original.shape[1]), np.uint8)
    for i, full in zip(np.flatnonzero(a), original, strict=True):
        for j, plot in enumerate(rng.permutation(5)[:4]):
            manual[i, (full & (1 << int(plot))) > 0] |= 1 << j
    np.testing.assert_array_equal(np.flatnonzero(manual.any(0)), ids)
    np.testing.assert_array_equal(manual[:, ids], b)
    require(d.group.nunique() == len(np.unique(g)) and not manual[~a].any(), "Test exposure")
    require(len(jobs) == 100, "Unexpected split count")
    for j in range(CFG["draw_count"]):
        seed = CFG["seed_start"] + j * 1000
        alt = replay(g, a.astype(int), 0, seed, CFG["allocation_stream"])
        for arm, choices in alt.items():
            idx, t, y, core, masks, _ = jobs[f"{seed}_{arm}"]
            np.testing.assert_array_equal(idx, sorted(choices))
            np.testing.assert_array_equal(t, np.flatnonzero(~a))
            mask = np.array([sum(2**p for p in choices[i]) for i in idx], np.uint8)
            np.testing.assert_array_equal(masks, mask)
            require(
                sum(int(m).bit_count() for m in masks) == 200 and a[idx].all(), "Area or role drift"
            )
            labels = (manual[idx][:, ids] & mask[:, None]) > 0
            np.testing.assert_array_equal(y, labels)
            eligible = [
                i for i in np.flatnonzero(labels.sum(0) >= 3) if len(set(g[idx[labels[:, i]]])) >= 2
            ]
            np.testing.assert_array_equal(core, eligible)


def gpu(plan, model):
    contract = json.loads((BUNDLE / "contract.json").read_text())
    remote = json.loads((BASE / "remote.json").read_text())
    folder = BASE / "field_kaggle_output"
    retrieval = json.loads((folder / "kaggle_retrieval.json").read_text())
    meta = metadata(model)
    code = hashlib.sha256(program(plan).encode()).hexdigest()
    validate_remote(remote, meta, code)
    require(
        contract["metadata"] == meta
        and contract["notebook"] == retrieval["kernel"] == KERNEL
        and contract["notebook_code_sha256"] == retrieval["notebook_code_sha256"] == code
        and "".join(json.loads(NB.read_text())["cells"][0]["source"]) == program(plan)
        and contract["protocol_sha256"] == plan["protocol_sha256"]
        and contract["config_sha256"] == plan["config_sha256"]
        and retrieval["version"] == 1
        and retrieval["status"] == remote["status"] == "complete",
        "Invalid Kaggle receipt",
    )
    hashes = retrieval["files_sha256"]
    report = checked(folder / "nwca_report.json", hashes["nwca_report.json"])
    archive = folder / "nwca_ranks.npz"
    require(
        report["ranks_sha256"] == hashes[archive.name] == file_digest(archive)
        and all(
            report[key] == plan[key]
            for key in ["study", "config_sha256", "array_sha256", "design_sha256"]
        )
        and "T4" in report["gpu"]
        and 0 < report["elapsed_seconds"] <= 60 * plan["maximum_minutes"]
        and report["updates"] == 10000,
        "GPU output mismatch",
    )
    return (
        report,
        archive,
        dict(
            kernel=KERNEL,
            version=1,
            private=True,
            offline=True,
            source_sha256=code,
            files_sha256=hashes,
            **{k: report[k] for k in ("torch", "gpu", "elapsed_seconds", "updates")},
        ),
    )


def seal(write=False, preflight=False):
    plan, model, d, _, g, a, b, ids, jobs = prepare()
    verify_training(d, g, a, b, ids, jobs)
    if preflight:
        print("Verified 100 adaptation fits by independent allocation replay, no test observations")
        return
    report, archive, remote = gpu(plan, model)
    ranks = {}
    km = 6371.0088 * haversine_distances(np.radians(d[["lat", "lon"]].values))
    require(km[np.ix_(a, ~a)].min() > CFG["spatial_buffer_km"], "Test geography overlap")
    k = plan["fixed_k"]
    steps = 0
    with np.load(archive, allow_pickle=False) as pred:
        require(
            set(pred.files) == set(report["fits"]) == set(jobs) and len(pred.files) == 100,
            "Missing fits",
        )
        for key, data in jobs.items():
            train, test, y, core, _, digest = data
            repeat = 1 if key.endswith("_wide") else 2
            steps += check_fit(report["fits"][key], plan, k, data, plan["fit"], repeat)
            support = y.sum(0)
            seen = np.flatnonzero(support)
            labels = np.zeros_like(b, dtype=bool)
            labels[train] = y
            baseline = controls(
                labels, km, (train, test, digest, support, core, seen), k, plan["geo_bandwidth_km"]
            )
            for method, r in [
                ("supervised", pred[key]),
                ("distance", baseline["distance"]),
                ("frequency", baseline["frequency"]),
            ]:
                check_ranking(r, test, core, k)
                ranks[key + "_" + method] = ids[r].astype(np.int16)
    require(steps == 10000 and len(ranks) == 300, "Incomplete predictions")
    path = BASE / "locked_predictions.npz"
    store_npz(path, ranks, write)
    result = {
        "study": CFG["study"],
        "remote": remote,
        "fits": len(jobs),
        "presentations": sum(j["presentations"] for j in report["fits"].values()),
        "allocation_replays": len(jobs),
        "test_labels_used": False,
        "cohort_sha256": file_digest(LOCK),
        "design_sha256": plan["design_sha256"],
        "fixed_k": k,
        "prediction_matrices": len(ranks),
        "predictions_sha256": file_digest(path),
    }
    record(SEAL, result, write)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--write", action="store_true")
    opts = p.parse_args()
    seal(opts.write, opts.preflight)
