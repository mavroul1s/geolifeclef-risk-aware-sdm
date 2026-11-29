"""Build geographically isolated transfer input manifests before reading species."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics.pairwise import haversine_distances

from cache_geolifeclef_transfer_cohort import atomic_json, field_locations, read_cache
from check_geolifeclef_transfer_geography import EARTH_RADIUS_KM
from continue_geolifeclef_field_inputs import FieldChip, select_chip
from prepare_geolifeclef_transfer_images import DATA, OUT, ROOT, PIXELS, digest
from probe_geolifeclef_alternate_imagery import LOOKBACK, RETRYABLE, cache_location


TARGET = DATA / "target_v1"
COHORTS = ("ausplots", "neon")
BUFFER_KM = 20
MIN_ASSESSMENT_PLOTS = 200
MIN_ASSESSMENT_GROUPS = 12
DEV_VISITS_PER_COHORT = 48


def metadata(cohort, role):
    source = DATA / f"{cohort}_visits.csv"
    frame = pd.read_csv(source)
    if role == "assessment":
        frame = frame.loc[frame.metadata_candidate]
    else:
        frame = frame.loc[frame.record_candidate & frame.prior_field_group & frame.train_distance_km.ge(10)]
    if (frame.empty or not np.isfinite(frame[["lat", "lon", "grid_x", "grid_y", "train_distance_km"]]).all().all()
            or not frame.train_distance_km.ge(10).all() or not frame.record_candidate.all()
            or not frame.prior_field_group.eq(role == "development").all()
            or frame.duplicated(["station", "location", "visit"]).any()):
        raise ValueError(f"Unexpected candidate metadata for {cohort} {role}")
    return frame.sort_values(["station", "location", "visit_date", "visit"]).reset_index(drop=True)


def geography(frame, cohort):
    coordinates = np.deg2rad(frame[["lat", "lon"]].to_numpy(float))
    distances = EARTH_RADIUS_KM * haversine_distances(coordinates)
    station = frame.station.to_numpy()
    linked = (distances <= BUFFER_KM) | (station[:, None] == station[None, :])
    if cohort == "ausplots":
        blocks = frame[["grid_x", "grid_y"]].to_numpy(int) // 100
        linked |= (blocks[:, None, :] == blocks[None, :, :]).all(axis=2)
    count, ordinal = connected_components(csr_matrix(linked), directed=False)
    site = [f"{station}:{location}" for station, location in zip(frame.station, frame.location)]
    keys = [
        hashlib.sha256("\n".join(sorted(set(site[index] for index in np.flatnonzero(ordinal == group))))
                       .encode()).hexdigest()
        for group in range(count)
    ]
    return np.array(keys)[ordinal]


def development_locations(cohort):
    frame = metadata(cohort, "development")
    frame = frame.assign(cohort=cohort, spatial_group=geography(frame, cohort))
    sites = []
    for (station, location), visits in frame.groupby(["station", "location"], sort=True):
        if visits.spatial_group.nunique() != 1:
            raise ValueError("A development site crosses geographic groups")
        key = hashlib.sha256(f"{cohort}:{station}:{location}".encode()).hexdigest()
        sites.append((visits.spatial_group.iloc[0], key, list(visits.itertuples(index=False))))
    ordered = pd.DataFrame(sites, columns=["group", "key", "visits"]).sort_values("key")
    ordered["rank"] = ordered.groupby("group").cumcount()
    return list(ordered.sort_values(["rank", "key"])[["key", "visits"]]
                .head(DEV_VISITS_PER_COHORT).itertuples(index=False, name=None))


def gather_development(cohort):
    directory = TARGET / "development_imagery" / cohort
    directory.mkdir(parents=True, exist_ok=True)
    sites = development_locations(cohort)
    contract = {
        "cohort": cohort,
        "role": "development",
        "metadata_sha256": digest(DATA / f"{cohort}_visits.csv"),
        "extractor_sha256": digest(Path(__file__).with_name("probe_geolifeclef_alternate_imagery.py")),
        "planner_sha256": digest(Path(__file__)),
        "max_locations": DEV_VISITS_PER_COHORT,
    }
    with (directory / ".batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = directory / "contract.json"
        if not identity.exists():
            atomic_json(identity, contract)
        if json.loads(identity.read_text()) != contract:
            raise ValueError("The prior-group development image contract changed")
        records = {key: read_cache(directory, key) for key, _ in sites}
        pending = [(key, visits) for key, visits in sites if records[key] is None
                   or (records[key]["status"] in RETRYABLE and records[key]["runs"] < 3)]
        with ThreadPoolExecutor(max_workers=3) as pool:
            tasks = [pool.submit(cache_location, directory, key, visits, records[key])
                     for key, visits in pending]
            for index, ((key, _), task) in enumerate(zip(pending, tasks), 1):
                records[key] = task.result()
                if index % 12 == 0 or index == len(pending):
                    print(json.dumps({"cohort": cohort, "role": "development", "processed": index}),
                          flush=True)
    counts = Counter(entry["status"] for entry in records.values() if entry is not None)
    print(json.dumps({"cohort": cohort, "role": "development", "selected": len(sites),
                      "imagery_status": dict(counts), "species_outcome_fields_decoded": False}), flush=True)


def development_chip(cohort, key, visits):
    directory = TARGET / "development_imagery" / cohort
    record = read_cache(directory, key)
    if record is None or record["status"] != "ready":
        return None
    attempt = record["attempts"][-1]
    matches = [row for row in visits if (str(row.visit), row.visit_date, str(row.location))
               == (attempt["visit"], record["visit_date"], attempt["id"])]
    used = attempt["used"]
    if (len(matches) != 1 or sum(scene["pixels"] for scene in used) != PIXELS**2
            or not all(0 <= scene["age_days"] <= LOOKBACK for scene in used)):
        raise ValueError("The development crop does not match its screened visit")
    lag = sum(scene["pixels"] * scene["age_days"] for scene in used) / PIXELS**2
    return FieldChip("planetary_computer", directory / f"{key}.npy", directory / f"{key}.json", matches[0], lag)


def assign_folds(groups, folds):
    count = Counter(groups)
    totals = [0] * folds
    assignment = {}
    for key in sorted(count, key=lambda value: (-count[value], value)):
        fold = int(np.argmin(totals))
        assignment[key] = fold
        totals[fold] += count[key]
    return np.array([assignment[group] for group in groups], dtype=int)


def cohort_snapshot(cohort, role):
    source = DATA / f"{cohort}_visits.csv"
    frame = metadata(cohort, role)
    groups = {(str(row.station), str(row.location)): group
              for row, group in zip(frame.itertuples(index=False), geography(frame, cohort))}
    sites = field_locations(source, cohort) if role == "assessment" else development_locations(cohort)
    rows = []
    for key, visits in sites:
        chip = (select_chip(cohort, key, visits) if role == "assessment"
                else development_chip(cohort, key, visits))
        if chip is None:
            continue
        visit = chip.visit
        pixels = np.load(chip.path, allow_pickle=False)
        if (pixels.dtype != np.float16 or pixels.shape != (4, PIXELS, PIXELS)
                or not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 2):
            raise ValueError("A cached image failed its array contract")
        rows.append({
            "cohort": cohort, "role": role, "location_key": key,
            "station": visit.station, "location": visit.location, "visit": str(visit.visit),
            "visit_date": visit.visit_date, "lat": visit.lat, "lon": visit.lon,
            "nearest_source_km": visit.train_distance_km,
            "spatial_group": groups[(str(visit.station), str(visit.location))],
            "image_provider": chip.provider, "image_file": str(chip.path.relative_to(ROOT)),
            "image_sha256": digest(chip.path), "image_receipt_sha256": digest(chip.receipt),
            "pixel_mean_lag_days": chip.pixel_mean_lag_days,
        })
    summary = {"candidate_locations": len(sites), "ready_locations": len(rows),
               "candidate_metadata_sha256": digest(source), "label_outcomes_opened": False}
    if not rows:
        return None, summary
    selected = pd.DataFrame(rows).sort_values("location_key").reset_index(drop=True)
    folds = 5 if role == "assessment" else 4
    selected["fold"] = assign_folds(selected.spatial_group, folds)
    coordinates = np.deg2rad(selected[["lat", "lon"]].to_numpy(float))
    fold = selected.fold.to_numpy()
    cross = fold[:, None] != fold[None, :]
    minimum = float((EARTH_RADIUS_KM * haversine_distances(coordinates))[cross].min()) if cross.any() else None
    groups_per_fold = selected.groupby("fold").spatial_group.nunique().reindex(range(folds), fill_value=0)
    if ((minimum is not None and minimum <= BUFFER_KM)
            or selected.groupby("spatial_group").fold.nunique().max() != 1
            or selected.groupby("station").fold.nunique().max() != 1):
        raise ValueError("An image cohort violates the geographic split")
    summary.update({
        "independent_groups": int(selected.spatial_group.nunique()),
        "groups_per_fold": groups_per_fold.tolist(),
        "locations_per_fold": selected.fold.value_counts().reindex(range(folds), fill_value=0).tolist(),
        "minimum_between_folds_km": minimum,
        "minimum_source_distance_km": float(selected.nearest_source_km.min()),
        "image_provider_counts": selected.image_provider.value_counts().to_dict(),
        "median_pixel_mean_lag_days": float(selected.pixel_mean_lag_days.median()),
    })
    return selected, summary


def snapshot(role, freeze):
    frames, counts = {}, {}
    for cohort in COHORTS:
        frames[cohort], counts[cohort] = cohort_snapshot(cohort, role)
    report = {"snapshot_utc": datetime.now(timezone.utc).isoformat(), "role": role,
              "species_outcome_fields_decoded": False, "geographic_buffer_km": BUFFER_KM,
              "maximum_contributing_scene_age_days": LOOKBACK, "cohorts": counts}
    if freeze:
        if any(not counts[cohort].get("minimum_between_folds_km") or
               0 in counts[cohort]["locations_per_fold"] for cohort in COHORTS):
            raise ValueError("A cohort cannot populate all geographic folds")
        if role == "assessment" and any(
                row["ready_locations"] < MIN_ASSESSMENT_PLOTS or row["independent_groups"] < MIN_ASSESSMENT_GROUPS
                for row in counts.values()):
            raise ValueError("Current imagery falls below the two-cohort assessment floor")
        target = TARGET / f"{role}_input"
        if target.exists():
            raise FileExistsError(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".input-", dir=target.parent) as temp:
            folder = Path(temp) / target.name
            folder.mkdir()
            for cohort, frame in frames.items():
                manifest = folder / f"{cohort}.csv"
                frame.to_csv(manifest, index=False, lineterminator="\n")
                counts[cohort]["private_input_manifest_sha256"] = digest(manifest)
            report["planner_sha256"] = digest(Path(__file__))
            protocol = ROOT / "configs" / "geolifeclef_target_transfer_v1.json"
            report["target_policy_sha256"] = digest(protocol)
            atomic_json(folder / "manifest.json", report)
            folder.rename(target)
        public = OUT / f"{role}_input_v1.json"
        with public.open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    collect = actions.add_parser("development-images")
    collect.add_argument("cohort", choices=COHORTS)
    prepare = actions.add_parser("snapshot")
    prepare.add_argument("role", choices=("development", "assessment"))
    prepare.add_argument("--freeze", action="store_true")
    options = parser.parse_args()
    if options.command == "development-images":
        gather_development(options.cohort)
    else:
        snapshot(options.role, options.freeze)
