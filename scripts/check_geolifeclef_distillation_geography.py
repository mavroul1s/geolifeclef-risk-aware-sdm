"""Count geographically fresh groups in the existing metadata without opening outcomes."""

import argparse
import hashlib
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from build_geolifeclef_transfer_source_job import write_json
from geolifeclef.neon_metadata import metadata_csv_bytes, project_csv_bytes
from prepare_geolifeclef_target_inputs import (
    BUFFER_KM, COHORTS, DATA, EARTH_RADIUS_KM, ROOT, TARGET, cohort_snapshot, digest, geography, metadata,
)


MIREN_URL = ("https://zenodo.org/records/15749536/files/"
             "MIREN_road_survey_%282007-2023%29_zen_v3_002507.csv?download=1")
MIREN_MD5 = "b640195cc44f252ccb6ddb28eb6fff13"
MIREN_PROJECTION_SHA = "e26f9aa8c980c6e7bde0e00ca7b92362861f610d4a442a8d74694d760221344e"
MIREN_FIELDS = ("Region", "Road", "Site", "Plot", "Year", "Latitude", "Longitude")


def counts(cohort):
    historic = metadata(cohort, "development")
    candidates = metadata(cohort, "assessment")
    all_rows = pd.concat([historic, candidates], ignore_index=True)
    groups = geography(all_rows, cohort)
    columns = ["station", "location"]
    sites = candidates[columns].astype(str).assign(group=groups[len(historic):]).drop_duplicates()
    if sites.duplicated(columns).any():
        raise ValueError("A candidate site intersects two spatial groups")
    consumed = TARGET / "assessment_input" / f"{cohort}.csv"
    inspected = pd.read_csv(consumed, usecols=columns, dtype=str).drop_duplicates()
    matched = sites.merge(inspected, on=columns, validate="one_to_one")
    if len(matched) != len(inspected):
        raise ValueError("Previously examined visits could not be joined to the metadata")
    exposed = set(matched.group) | set(groups[:len(historic)])
    fresh = sites.loc[~sites.group.isin(exposed)]
    image_ready, _ = cohort_snapshot(cohort, "assessment")
    ready = fresh.merge(image_ready[columns].astype(str), on=columns, validate="one_to_one")
    return {
        "metadata_candidate_locations": len(sites), "groups_with_assessment_outcomes": matched.group.nunique(),
        "remaining_candidate_locations": len(fresh), "remaining_independent_groups": fresh.group.nunique(),
        "remaining_ready_locations": len(ready), "remaining_groups_with_verified_imagery": ready.group.nunique(),
        "candidate_metadata_sha256": digest(DATA / f"{cohort}_visits.csv"),
        "previously_inspected_manifest_sha256": digest(consumed),
    }


def miren_projection(path):
    if not path.is_file():
        request = Request(MIREN_URL, headers={"User-Agent": "GeoLifeCLEF research metadata audit"})
        with urlopen(request, timeout=40) as response:
            payload = response.read(22_000_001)
        if hashlib.md5(payload).hexdigest() != MIREN_MD5:
            raise ValueError("MIREN release differs from the published artifact")
        columns, rows = project_csv_bytes(payload, MIREN_FIELDS)
        if tuple(columns) != MIREN_FIELDS:
            raise ValueError("MIREN metadata schema changed")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(metadata_csv_bytes(columns, rows))
    if digest(path) != MIREN_PROJECTION_SHA:
        raise ValueError("Projected MIREN metadata changed")
    return pd.read_csv(path, dtype={"Plot": str})


def miren_counts():
    path = ROOT / "data" / "geolifeclef_distillation_v1" / "miren_v3_metadata_projection.csv"
    rows = miren_projection(path)
    site = ["Region", "Road", "Site"]
    visit = [*site, "Year"]

    def triplets(frame):
        return frame.loc[frame.groupby(visit).Plot.transform("nunique").eq(3)]

    possible = rows.Year.ge(2017) & rows.Latitude.between(-90, 90) & rows.Longitude.between(-180, 180)
    latest = triplets(rows.loc[possible & rows.Plot.isin(["1", "2", "3"])]).copy()
    latest[["lat", "lon"]] = latest[["Latitude", "Longitude"]]
    file = ROOT / "data" / "raw" / "GLC25_PA_metadata_train.csv"
    source = pd.read_csv(file, usecols=["lat", "lon"]).drop_duplicates()
    previous = pd.concat([metadata(cohort, role)[["lat", "lon"]] for cohort in COHORTS
                          for role in ("development", "assessment")])

    def distance(reference):
        tree = BallTree(np.deg2rad(reference[["lat", "lon"]].to_numpy()), metric="haversine")
        values, _ = tree.query(np.deg2rad(latest[["lat", "lon"]].to_numpy()), k=1)
        return values[:, 0] * EARTH_RADIUS_KM

    prior_regions = latest.loc[distance(previous) <= BUFFER_KM, "Region"].unique()
    remaining = triplets(latest.loc[(distance(source) > 10.) & ~latest.Region.isin(prior_regions)])

    def summarize(frame):
        return {"distinct_transects": len(frame[site].drop_duplicates()),
                "distinct_named_regions": frame.Region.nunique(),
                "transect_years": len(frame[visit].drop_duplicates())}

    return {"source": "https://doi.org/10.5281/zenodo.15749536", "source_md5": MIREN_MD5,
            "metadata_projection_sha256": MIREN_PROJECTION_SHA, "assessment_outcomes_read": False,
            "metadata_first_year": 2017, "plot_slots": ["1", "2", "3"],
            "source_geolifeclef_metadata_sha256": digest(file), "minimum_source_distance_km": 10.0,
            "prior_field_exclusion_km": BUFFER_KM, "named_regions_overlapping_previous_field_sites": len(prior_regions),
            "all_candidates": summarize(latest), "after_geometry_screen": summarize(remaining),
            "exact_visit_dates_in_release": False, "image_timing_admitted": False}


def main(miren):
    if miren:
        report, name = miren_counts(), "miren_metadata_v1.json"
    else:
        report = {"assessment_outcomes_read": False, "buffer_km": BUFFER_KM,
                  "analysis": "The existing pinned metadata and image cache, after prior exposure removal",
                  "cohorts": {cohort: counts(cohort) for cohort in COHORTS}}
        name = "confirmation_geography_v1.json"
    path = ROOT / "results" / "geolifeclef_distillation" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, report)
    print(path.read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--miren", action="store_true")
    main(parser.parse_args().miren)
