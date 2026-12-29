"""Replay the published field controls via chord distances, sparse matrices and 2A draws."""

import hashlib

import numpy as np
import pandas as pd
from build_geolifeclef_sampling_transfer import (
    FIELD_PACKAGES,
    ROOT,
    arrays,
    experiment,
    field_package,
)
from run_geolifeclef_sampling import OUTPUT, require
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from validate_geolifeclef_sampling import replay
from validate_geolifeclef_sampling_transfer import RESULTS


def geographic_kernel(name, raw, scale):
    frame = pd.read_csv(ROOT / f"data/geolifeclef_transfer/target_v1/assessment_input/{name}.csv")
    images = {
        hashlib.sha256(np.load(ROOT / p, allow_pickle=False).tobytes()).digest(): i
        for i, p in enumerate(frame.image_file)
    }
    row = [images[hashlib.sha256(img.tobytes()).digest()] for img in raw]
    lat, lon = np.radians(frame.iloc[row][["lat", "lon"]].to_numpy().T)
    xyz = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    angle = 2 * np.arcsin(np.clip(cdist(xyz, xyz) * 0.5, 0, 1))
    return np.exp(-angle * 6371.0088 / scale)


def replay_cohort(name, plan, pkg, inputs, receipt, design):
    raw, y, _, folds, group, _ = arrays(
        pkg / f"{name}.npz", inputs["cohorts"][name]["array_sha256"], 5
    )
    spatial = geographic_kernel(name, raw, plan["geo_bandwidth_km"])
    n = 0
    for seed in plan["base_seeds"]:
        for policy in plan["policies"]:
            ranks = {}
            for f, k in enumerate(plan["k"][name]):
                pool = np.flatnonzero(folds != f).tolist()
                test = np.flatnonzero(folds == f)
                train = sorted(replay(pool, group, seed + f, plan["priority_stream"])[policy])
                digest = hashlib.sha256(np.array(train, dtype="<i8").tobytes()).hexdigest()
                require(
                    digest == design.loc[(name, f, policy, seed), "selection_sha256"],
                    "Subset drift",
                )
                x = y[train]
                count = x.sum(0)
                spread = sum(x[group[train] == g].any(0).astype(int) for g in set(group[train]))
                geo = csr_matrix(x.T) @ spatial[np.ix_(train, test)]
                for tail, mask in [("", (count >= 3) & (spread >= 2)), ("_seen", count > 0)]:
                    for model, score in [
                        ("frequency", np.broadcast_to(count, geo.T.shape)),
                        ("distance", geo.T),
                    ]:
                        ids = np.flatnonzero(mask)
                        order = np.argsort(-score[:, ids], axis=1, kind="stable")[:, :k]
                        output = ranks.setdefault(model + tail, np.zeros_like(y))
                        output[test[:, None], ids[order]] = True
            for arm, p in ranks.items():
                reference = receipt.loc[(name, arm, policy, seed)]
                hits = p & y
                sample = (2 * hits.sum(1) / (p.sum(1) + y.sum(1))).mean()
                macro = (2 * hits.sum(0) / (p.sum(0) + y.sum(0))).mean()
                np.testing.assert_allclose(
                    [sample, macro], [reference.sample_f1, reference.macro_f1], atol=1e-12, rtol=0
                )
                require(
                    hits.sum() == reference.hits and p.sum() == reference.slots,
                    "Different hit or slot count",
                )
                n += 1
    return n


def main():
    plan, _, _ = experiment()
    pkg = FIELD_PACKAGES["nmavros"]
    inputs = field_package(plan, package=pkg)[0]
    receipt = pd.read_csv(
        RESULTS / "controls_draws.csv", index_col=["cohort", "arm", "policy", "seed"]
    ).sort_index()
    design = pd.read_csv(
        OUTPUT / "design.csv", index_col=["cohort", "fold", "policy", "base_seed"]
    ).sort_index()
    count = sum(replay_cohort(n, plan, pkg, inputs, receipt, design) for n in plan["k"])
    require(count == len(receipt) == 320, "Incomplete controls")
    print("Independently verified", count, "cohort, allocation, method and seed results.")


if __name__ == "__main__":
    main()
