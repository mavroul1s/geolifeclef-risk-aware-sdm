"""Freeze assessment images outside all previously inspected geographic groups."""

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import haversine_distances

from prepare_geolifeclef_target_inputs import (
    BUFFER_KM, COHORTS, EARTH_RADIUS_KM, LOOKBACK, OUT, TARGET, assign_folds,
    atomic_json, cohort_snapshot, digest, geography, metadata,
)
from prepare_geolifeclef_target_inventories import POLICY


def separated(cohort, rules):
    prior = metadata(cohort, "development")
    candidates = metadata(cohort, "assessment")
    all_rows = pd.concat([prior, candidates], ignore_index=True)
    groups = geography(all_rows, cohort)
    exposed = set(groups[:len(prior)])
    candidates = candidates.assign(spatial_group=groups[len(prior):])
    independent = candidates.loc[~candidates.spatial_group.isin(exposed)]
    mapping = independent[["station", "location", "spatial_group"]].astype(str).drop_duplicates()

    current, initial = cohort_snapshot(cohort, "assessment")
    current[["station", "location"]] = current[["station", "location"]].astype(str)
    retained = current.drop(columns="spatial_group").merge(mapping, on=["station", "location"],
        how="inner", sort=False, validate="one_to_one").sort_values("location_key").reset_index(drop=True)
    if (len(retained) < rules["minimum_assessed_plots"]
            or retained.spatial_group.nunique() < rules["minimum_assessed_groups"]):
        raise ValueError(f"{cohort} imagery falls below the planned spatial assessment floor")
    folds = rules["folds"]
    retained["fold"] = assign_folds(retained.spatial_group, folds)
    coordinates = np.deg2rad(retained[["lat", "lon"]].to_numpy(float))
    historic = np.deg2rad(prior[["lat", "lon"]].to_numpy(float))
    fold = retained.fold.to_numpy()
    cross = fold[:, None] != fold[None, :]
    train_distance = float((EARTH_RADIUS_KM * haversine_distances(coordinates))[cross].min())
    prior_distance = float(EARTH_RADIUS_KM * haversine_distances(coordinates, historic).min())
    if (set(fold) != set(range(folds)) or min(train_distance, prior_distance) <= BUFFER_KM
            or retained.groupby("station").fold.nunique().max() != 1):
        raise ValueError(f"{cohort} has overlapping geographic roles")

    report = {
        "candidate_locations": initial["candidate_locations"],
        "candidate_locations_outside_prior_groups": len(mapping),
        "ready_locations_before_prior_buffer": len(current),
        "ready_locations": len(retained),
        "prior_groups_removed_before_outcomes": True,
        "candidate_metadata_sha256": initial["candidate_metadata_sha256"],
        "label_outcomes_opened": False,
        "independent_groups": int(retained.spatial_group.nunique()),
        "groups_per_fold": retained.groupby("fold").spatial_group.nunique().sort_index().tolist(),
        "locations_per_fold": retained.fold.value_counts().sort_index().tolist(),
        "minimum_between_folds_km": train_distance,
        "minimum_to_prior_eligible_visit_km": prior_distance,
        "minimum_source_distance_km": float(retained.nearest_source_km.min()),
        "image_provider_counts": retained.image_provider.value_counts().to_dict(),
        "median_pixel_mean_lag_days": float(retained.pixel_mean_lag_days.median()),
    }
    return retained, report


def main():
    destination = TARGET / "assessment_input"
    public = OUT / "assessment_input_v1.json"
    if destination.exists() or public.exists():
        raise FileExistsError("An assessment input is already frozen")
    policy = json.loads(POLICY.read_text())
    report = {"snapshot_utc": datetime.now(timezone.utc).isoformat(), "role": "assessment",
              "species_outcome_fields_decoded": False, "geographic_buffer_km": BUFFER_KM,
              "maximum_contributing_scene_age_days": LOOKBACK, "cohorts": {},
              "planner_sha256": digest(Path(__file__)), "target_policy_sha256": digest(POLICY)}
    with tempfile.TemporaryDirectory(prefix=".assessment-input-", dir=TARGET) as scratch:
        staging = Path(scratch) / destination.name
        staging.mkdir()
        for cohort in COHORTS:
            rows, summary = separated(cohort, policy["assessment"])
            manifest = staging / f"{cohort}.csv"
            rows.to_csv(manifest, index=False, lineterminator="\n")
            report["cohorts"][cohort] = {**summary, "private_input_manifest_sha256": digest(manifest)}
        atomic_json(staging / "manifest.json", report)
        staging.rename(destination)
    with public.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
