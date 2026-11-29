"""Expand AusPlots and NEON candidate pools without decoding target species labels."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from audit_ausplots_metadata import ROOT, geographic_distance, projected_grid, read_visits, sha, valid_locations
from audit_ausplots_voucher_metadata import PROJECTIONS, SITE, VISIT, audit, fetch_projection
from geolifeclef.neon_metadata import metadata_csv_bytes, project_csv_bytes
from geolifeclef.neon_survey import full_plot_completeness


DATA = ROOT / "data/geolifeclef_transfer"
OUT = ROOT / "results/geolifeclef_transfer"
PROTOCOL = ROOT / "docs/geolifeclef_transfer_protocol.md"
GLC = ROOT / "data/raw/GLC25_PA_metadata_train.csv"
LEGACY = ROOT / "data/independent_data_audit/sage_eval_plot_metadata.csv"
PRIOR_NEON = ROOT / "data/confirmation_e4/selected_plots.csv"
NEON_CONFIG = ROOT / "configs/neon_metadata_projection.json"
NEON_MANIFEST_2023 = ROOT / "data/neon_bridge/neon_2023_manifest.json"
NEON_PROJECTION_2023 = ROOT / "results/neon_bridge/survey_metadata_retrieval.json"
NEON_YEARS = (2022, 2023, 2024, 2025)
RELEASE = "RELEASE-2026"
NEON_REQUIRED = {"siteID", "plotID", "subplotID", "boutNumber", "decimalLatitude", "decimalLongitude",
                 "samplingImpractical", "biophysicalCriteria", "endDate", "geodeticDatum", "coordinateUncertainty"}


def write_json(path, result):
    with path.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


def source_ref():
    rows = pd.read_csv(GLC, usecols=["surveyId", "lat", "lon"]).drop_duplicates()
    coords = rows[["lon", "lat"]].to_numpy(float)
    if rows.surveyId.isna().any() or rows.surveyId.duplicated().any() or not valid_locations(coords).all():
        raise ValueError("GeoLifeCLEF source survey coordinates are ambiguous")
    return coords


def expand_ausplots():
    base = ROOT / "data/ausplots_metadata_audit"
    inputs = [base / "site_visits.json", base / "site_visits.headers", LEGACY]
    visits = read_visits(*inputs[:2])
    visits = visits.loc[visits.visit_date.ge("2017-01-01") & valid_locations(visits[["longitude", "latitude"]].to_numpy(float))].copy()
    visits["visit_date"] = visits.visit_date.dt.strftime("%Y-%m-%d")
    coords = visits[["longitude", "latitude"]].to_numpy(float)
    visits["grid_x"], visits["grid_y"] = projected_grid(coords).T
    visits["train_distance_km"] = geographic_distance(coords, source_ref())
    old = pd.read_csv(LEGACY, usecols=["Country", "Longitude", "Latitude", "GIVD_ID"])
    old = old.loc[old.Country.eq("Australia") & old.GIVD_ID.eq("AU-AU-002"), ["Longitude", "Latitude"]].to_numpy(float)
    old = old[valid_locations(old)]
    visits["legacy_field_distance_km"] = geographic_distance(coords, old)
    visits["site_has_earlier_visit"] = False  # Unused in the shared record parser.
    if visits[VISIT].duplicated().any():
        raise ValueError("Nonunique source visit IDs")
    payloads = {}
    delivery = {}
    for table in PROJECTIONS:
        ids = sorted(visits[VISIT].tolist())
        group_size = 5 if table == "veg_pi" else 50
        batches = [ids[start:start + group_size] for start in range(0, len(ids), group_size)]
        cache = DATA / "ausplots_projections" / table
        cache.mkdir(exist_ok=True, parents=True)

        def batch(selected):
            key = hashlib.sha256(json.dumps(selected).encode()).hexdigest()[:20]
            path = cache / f"{key}.json"
            if path.is_file():
                saved = json.loads(path.read_text())
                if saved["ids"] != selected:
                    raise ValueError("Cached visit keys differ")
                return saved
            rows, size, dates = fetch_projection(table, selected)
            entry = {"ids": selected, "rows": rows, "bytes": size, "dates": dates}
            temp = path.with_suffix(".partial")
            temp.write_text(json.dumps(entry, separators=(",", ":")))
            temp.replace(path)
            return entry

        payloads[table] = []
        sizes, dates = [], set()
        with ThreadPoolExecutor(max_workers=4) as pool:
            for index, entry in enumerate(pool.map(batch, batches), 1):
                payloads[table].extend(entry["rows"])
                sizes.append(entry["bytes"])
                dates.update(value for value in entry["dates"] if value)
                if index % 25 == 0 or index == len(batches):
                    print(f"AusPlots {table}: {index}/{len(batches)} projections", flush=True)
        delivery[table] = {"batches": len(batches), "rows": len(payloads[table]),
                           "bytes": sum(sizes), "dates": sorted(dates)}
    rows, old_audit = audit(visits, payloads)
    selected = rows.merge(visits[[VISIT, "latitude", "longitude", "legacy_field_distance_km"]],
                          on=VISIT, validate="one_to_one")
    selected = selected.rename(columns={SITE: "location", VISIT: "visit", "latitude": "lat", "longitude": "lon"})
    selected = selected.drop(columns="site_has_earlier_visit")
    selected["station"] = selected.location
    selected["record_candidate"] = (selected.plot_is_100m_by_100m.eq(True) & selected.enhanced_effort
        & selected.voucher_rows.gt(0) & selected.blank_voucher_barcodes.eq(0) & selected.duplicate_voucher_keys.eq(0)
        & selected.voucher_date_disagreements.eq(0) & selected.point_barcodes_unlinked.eq(0)
        & selected.point_barcodes_ambiguous.eq(0))
    geo = selected.train_distance_km.ge(10)
    legacy = selected.legacy_field_distance_km.le(1)
    historic_locations = set(selected.loc[legacy, "location"])
    selected["prior_field_group"] = selected.location.isin(historic_locations)
    selected["metadata_candidate"] = selected.record_candidate & geo & ~selected.prior_field_group
    return selected, inputs, {"delivery": delivery, "restored_record_totals": old_audit["record_totals"]}


def neon_manifest(year, sites, token):
    if year == 2023:
        return json.loads(NEON_MANIFEST_2023.read_text()), NEON_MANIFEST_2023
    path = DATA / f"neon_manifest_{year}.json"
    if not path.is_file():
        params = {"productCode": "DP1.10058.001", "siteCodes": sites, "release": RELEASE,
                  "startDateMonth": f"{year}-01", "endDateMonth": f"{year}-12", "package": "basic",
                  "includeProvisional": False}
        url = "https://data.neonscience.org/api/v0/data/query"
        req = Request(url, data=json.dumps(params).encode(), headers={"X-API-Token": token,
                      "Accept": "application/json", "Content-Type": "application/json"})
        with urlopen(req, timeout=35) as response:
            data = response.read(10_000_001)
        if len(data) > 10_000_000:
            raise ValueError("NEON metadata catalog exceeded byte cap")
        parsed = json.loads(data)
        if "releases" not in parsed.get("data", {}):
            raise ValueError(f"NEON manifest does not contain releases for {year}")
        path.write_bytes(data)
    return json.loads(path.read_text()), path


def list_neon_files(manifest, year, sites, tables):
    releases = manifest["data"]["releases"]
    if not releases:
        print(f"NEON {year}: no packages in {RELEASE}", flush=True)
        return
    if len(releases) != 1 or releases[0]["release"] != RELEASE:
        raise ValueError("NEON release differs from frozen scope")
    for package in releases[0]["packages"]:
        if (package["siteCode"] not in sites or not package["month"].startswith(f"{year}-")
                or package["packageType"] != "basic"):
            raise ValueError("Unexpected NEON package")
        for file in package["files"]:
            table = next((value for value in tables if f".{value}." in file["name"]), None)
            if table:
                yield {**file, "table": table, "site": package["siteCode"], "month": package["month"]}


def project_neon(file, allow, prior):
    if file["name"] in prior:
        record = prior[file["name"]]
        path = ROOT / record["metadata_file"]
        if file["md5"] != record["source_MD5_verified"] or sha(path) != record["metadata_sha256"]:
            raise ValueError("Previously projected NEON metadata differs")
        return path, 0
    path = DATA / "neon_projections" / f"{file['md5']}.csv"
    if path.is_file():
        return path, 0
    url = urlsplit(file["url"])
    if url.scheme != "https" or url.hostname != "storage.googleapis.com" or not 0 < file["size"] <= 2_000_000:
        raise ValueError("Unexpected NEON storage source or size")
    for attempt in range(3):
        try:
            with urlopen(file["url"], timeout=30) as response:
                raw = response.read(file["size"] + 1)
            break
        except HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504} or attempt == 2:
                raise RuntimeError(f"NEON storage HTTP {error.code}") from None
            time.sleep(2 ** (attempt + 1))
    if len(raw) != file["size"] or hashlib.md5(raw).hexdigest() != file["md5"]:
        raise ValueError("Raw transport did not match declared NEON file identity")
    columns, rows = project_csv_bytes(raw, allow)
    if not NEON_REQUIRED.issubset(columns) or any(row[columns.index("siteID")] != file["site"] for row in rows):
        raise ValueError("NEON metadata fields or site mismatch")
    temp = path.with_suffix(f".{hashlib.sha256(file['name'].encode()).hexdigest()[:12]}.partial")
    temp.write_bytes(metadata_csv_bytes(columns, rows))
    temp.replace(path)
    return path, file["size"]


def expand_neon(token):
    cfg = json.loads(NEON_CONFIG.read_text())
    product = ROOT / "data/neon_confirmation_feasibility/plant_product.json"
    site_codes = sorted({record["siteCode"] for record in json.loads(product.read_text())["data"]["siteCodes"]})
    prior = {file["source_name"]: file for file in json.loads(NEON_PROJECTION_2023.read_text())["files"]}
    prior_stations = set(pd.read_csv(PRIOR_NEON, usecols=["site"]).site.unique())
    files, paths = [], []
    for year in NEON_YEARS:
        manifest, path = neon_manifest(year, site_codes, token)
        paths.append(path)
        files.extend(list_neon_files(manifest, year, site_codes, cfg["allowed_tables"]))
    amount = sum(file["size"] for file in files)
    if amount > 330_000_000 or len({file["name"] for file in files}) != len(files):
        raise ValueError("NEON file cap or unique file contract exceeded")
    print(f"NEON manifest: {len(files)} tables, {amount} bytes including cached 2023", flush=True)
    (DATA / "neon_projections").mkdir(exist_ok=True, parents=True)
    metadata, transferred = [], 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        projections = pool.map(lambda file: project_neon(file, cfg["allowed_fields"], prior), files)
        for number, (file, (path, size)) in enumerate(zip(files, projections), 1):
            frame = pd.read_csv(path, dtype=str, keep_default_na=False)
            if not set(frame).issubset(cfg["allowed_fields"]) or not NEON_REQUIRED.issubset(frame):
                raise ValueError("Unapproved fields in projected NEON metadata")
            frame["table"] = file["table"]
            metadata.append(frame)
            transferred += size
            if number % 100 == 0 or number == len(files):
                print(f"NEON metadata: {number}/{len(files)} tables", flush=True)
    meta = pd.concat(metadata, ignore_index=True).drop_duplicates()
    dates = pd.to_datetime(meta.endDate.str.slice(0, 10), errors="coerce")
    meta = meta.loc[dates.dt.year.isin(NEON_YEARS)].copy()
    meta["date"] = dates.loc[meta.index].dt.strftime("%Y-%m-%d")
    meta["year"] = dates.loc[meta.index].dt.year
    records = []
    for (station, location, year, bout), group in meta.groupby(["siteID", "plotID", "year", "boutNumber"], sort=True):
        if not (station and location and bout):
            raise ValueError("Missing NEON station, plot or bout")
        coord = group[["decimalLongitude", "decimalLatitude"]].apply(pd.to_numeric, errors="coerce").drop_duplicates()
        lon, lat = coord.iloc[0].to_numpy(float)
        uncertainty = pd.to_numeric(group.coordinateUncertainty, errors="coerce")
        quality = full_plot_completeness(group[["subplotID", "table", "samplingImpractical", "biophysicalCriteria"]].to_dict("records"))
        records.append(dict(station=station, location=location, visit=f"{year}:{bout}", visit_date=group.date.max(),
                            lon=lon, lat=lat, coordinate_valid=bool(len(coord) == 1
                            and group.geodeticDatum.eq("WGS84").all() and uncertainty.notna().all()
                            and 0 < uncertainty.min() <= uncertainty.max() <= 100), **quality))
    frame = pd.DataFrame(records)
    valid = valid_locations(frame[["lon", "lat"]].to_numpy(float)) & frame.coordinate_valid
    frame["train_distance_km"] = np.nan
    coords = frame.loc[valid, ["lon", "lat"]].to_numpy(float)
    frame.loc[valid, "train_distance_km"] = geographic_distance(coords, source_ref())
    grid = projected_grid(coords)
    frame.loc[valid, "grid_x"], frame.loc[valid, "grid_y"] = grid.T
    frame["prior_field_group"] = frame.station.isin(prior_stations)
    frame["record_candidate"] = frame.full_plot_eligible & valid
    frame["metadata_candidate"] = frame.record_candidate & frame.train_distance_km.ge(10) & ~frame.prior_field_group
    return frame, [*paths, product, NEON_CONFIG, NEON_PROJECTION_2023, PRIOR_NEON], {
        "release": RELEASE, "years": list(NEON_YEARS), "manifest_files": len(files),
        "total_manifest_bytes": amount, "new_raw_transport_bytes": transferred,
        "previously_opened_stations_reserved": len(prior_stations),
        "raw_outcome_files_retained": False,
        "metadata_projection": "Transported CSV bytes were projected to the metadata field allowlist before decoding values."}


def geographic_counts(frame):
    valid = frame[["grid_x", "grid_y"]].dropna().to_numpy(dtype=np.int64)
    return {"visits": len(frame), "locations": int(frame.location.nunique()), "stations": int(frame.station.nunique()),
            "cells_1km": len(np.unique(valid, axis=0)), "blocks_100km": len(np.unique(valid // 100, axis=0))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("ausplots", "neon"))
    parser.add_argument("--neon-token-file", type=Path, default=Path.home() / "API Keys/NEON/default/neon_api_key")
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    report = OUT / f"{args.dataset}_metadata.json"
    if report.is_file():
        raise FileExistsError(report)
    if args.dataset == "ausplots":
        rows, paths, extra = expand_ausplots()
    else:
        rows, paths, extra = expand_neon(args.neon_token_file.read_text().strip())
    candidates = rows[rows.metadata_candidate].sort_values(["visit_date", "visit"])
    earliest = candidates.drop_duplicates(["station", "location"])
    audit_path = DATA / f"{args.dataset}_visits.csv"
    rows.to_csv(audit_path, index=False)
    result = {"audit_utc": datetime.now(timezone.utc).isoformat(), "cohort": args.dataset,
              "source_pa_training_survey_count": len(source_ref()),
              "candidate_min_distance_from_GLC_train_km": round(float(candidates.train_distance_km.min()), 3) if len(candidates) else None,
              "all_date_eligible": geographic_counts(rows), "record_quality": geographic_counts(rows[rows.record_candidate]),
              "record_quality_prior_field_groups": geographic_counts(rows[rows.record_candidate & rows.prior_field_group]),
              "all_metadata_candidates": geographic_counts(candidates), "earliest_metadata_candidate_per_plot_or_site": geographic_counts(earliest),
              "eligible_locations_by_year": {str(year): geographic_counts(part) for year, part in candidates.groupby(candidates.visit_date.str[:4])},
              "species_outcome_fields_decoded": False, "satellite_input_checked": False,
              "private_audit_sha256": sha(audit_path), "retrieval": extra,
              "inputs_sha256": {str(p.relative_to(ROOT)): sha(p) for p in [GLC, PROTOCOL, Path(__file__), *paths]}}
    write_json(report, result)
    print(json.dumps({k: v for k, v in result.items() if k not in {"retrieval", "inputs_sha256"}}, indent=2))


if __name__ == "__main__":
    main()
