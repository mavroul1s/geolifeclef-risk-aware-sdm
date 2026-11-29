"""Measure possible independent target folds using field metadata only."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics.pairwise import haversine_distances


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/geolifeclef_transfer"
OUT = ROOT / "results/geolifeclef_transfer"
EARTH_RADIUS_KM = 6371.0088
FOLDS = 5


def geography(visits, cohort, buffer_km):
    visits = visits[visits.metadata_candidate].sort_values(["visit_date", "visit"]).reset_index(drop=True)
    coords = visits[["lat", "lon"]].to_numpy(float)
    distance = haversine_distances(np.deg2rad(coords)) * EARTH_RADIUS_KM
    station = visits.station.to_numpy()
    adjacent = (distance <= buffer_km) | (station[:, None] == station[None, :])
    if cohort == "ausplots":
        blocks = (visits[["grid_x", "grid_y"]].to_numpy(int) // 100)
        adjacent |= (blocks[:, None, :] == blocks[None, :, :]).all(axis=2)
    group_count, group = connected_components(csr_matrix(adjacent), directed=False)
    keep = ~visits.duplicated(["station", "location"]).to_numpy()
    sizes = np.bincount(group[keep], minlength=group_count)
    if group_count < FOLDS or (sizes == 0).any():
        raise ValueError("Insufficient independent geographic groups")
    buckets = [[] for _ in range(FOLDS)]
    counts = np.zeros(FOLDS, dtype=np.int64)
    for key in np.argsort(-sizes, kind="stable"):
        fold = np.argmin(counts)
        counts[fold] += sizes[key]
        buckets[fold].append(key)
    assignment = np.full(group_count, -1, dtype=int)
    for fold, keys in enumerate(buckets):
        assignment[keys] = fold
    fold_by_visit = assignment[group]
    different = fold_by_visit[:, None] != fold_by_visit[None, :]
    minimum = float(distance[different].min())
    if minimum <= buffer_km or not np.array_equal(np.bincount(fold_by_visit[keep]), counts):
        raise ValueError("Between-fold distance or count failed")
    return {"independent_groups": group_count, "unique_locations": int(keep.sum()),
            "locations_per_fold": counts.tolist(), "groups_per_fold": list(map(len, buckets)),
            "largest_group": int(sizes.max()), "minimum_interfold_km_on_all_candidate_visits": round(minimum, 3)}


def main():
    sources, results = {}, {}
    for cohort in ("ausplots", "neon"):
        path = DATA / f"{cohort}_visits.csv"
        sources[cohort] = hashlib.sha256(path.read_bytes()).hexdigest()
        visits = pd.read_csv(path)
        results[cohort] = {str(buffer_km): geography(visits, cohort, buffer_km) for buffer_km in (10, 20, 50)}
    payload = {"final_split": False, "species_outcomes_read": False, "imagery_admission_applied": False,
               "role": "Geographic feasibility on metadata candidates with five potential outer folds",
               "candidate_visit_csv_sha256": sources, "cohorts": results}
    receipt = OUT / "geographic_feasibility.json"
    with receipt.open("x") as stream:
        stream.write(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
