"""Test near-visit field imagery from the public Microsoft Sentinel archive."""

import argparse
import calendar
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
import fcntl
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen

import numpy as np
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform
from rasterio.windows import Window
from shapely.geometry import Point, shape

from cache_geolifeclef_transfer_cohort import atomic_json, field_locations, read_cache
from prepare_geolifeclef_transfer_images import DATA, OUT, PIXELS, digest, field_samples


API = "https://planetarycomputer.microsoft.com/api/"
ASSETS = ("B04", "B03", "B02", "B08")
LOOKBACK = 30
RETRYABLE = {"catalog_read_failure", "image_read_failure"}


@lru_cache(maxsize=100)
def windows(lon, lat, start, end):
    # Send one-degree grid boxes and calendar periods. Exact matching is local.
    query = urlencode({"collections": "sentinel-2-l2a", "bbox": f"{lon},{lat},{lon + 1},{lat + 1}",
                       "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z", "limit": 100})
    with urlopen(f"{API}stac/v1/search?{query}", timeout=20) as response:
        payload = response.read(12_000_001)
    if len(payload) > 12_000_000:
        raise ValueError("Scene catalog response exceeds limit")
    items = json.loads(payload)["features"]
    if len(items) >= 100:
        days = (end - start).days
        if days == 0:
            raise ValueError("One day exceeded the catalog page limit")
        middle = start + timedelta(days=days // 2)
        return windows(lon, lat, start, middle) + windows(lon, lat, middle + timedelta(days=1), end)
    return tuple(items)


def available(row):
    visit = date.fromisoformat(row.visit_date)
    first = visit - timedelta(days=LOOKBACK)
    month = first.replace(day=1)
    point = Point(row.lon, row.lat)
    scenes = []
    while month <= visit:
        end = month.replace(day=calendar.monthrange(month.year, month.month)[1])
        for item in windows(math.floor(row.lon), math.floor(row.lat), month, end):
            props = item["properties"]
            age = (visit - date.fromisoformat(props["datetime"][:10])).days
            if (0 <= age <= LOOKBACK and item.get("geometry")
                    and set((*ASSETS, "SCL")).issubset(item["assets"])
                    and shape(item["geometry"]).covers(point)):
                scenes.append((age, float(props.get("eo:cloud_cover", 101)), item["id"], item))
        month = end + timedelta(days=1)
    return sorted(scenes, key=lambda record: (record[1] > 45, *record[:3]))[:8]


@lru_cache(maxsize=12)
def storage_access(host, container):
    account = host.split(".")[0]
    with urlopen(f"{API}sas/v1/token/{account}/{container}", timeout=16) as response:
        return json.load(response)["token"]


def link(item, band):
    href = item["assets"][band]["href"]
    parsed = urlsplit(href)
    host = parsed.hostname
    container = parsed.path.split("/")[1]
    if (parsed.scheme != "https" or parsed.query or parsed.username or not host
            or not host.startswith("sentinel2l2a") or not host.endswith(".blob.core.windows.net")
            or container != "sentinel2-l2"):
        raise ValueError("Unexpected public Sentinel storage")
    return f"{href}?{storage_access(host, container)}"


def chip(item, band, options):
    with rasterio.open(link(item, band)) as src:
        res = (20., 20.) if band == "SCL" else (10., 10.)
        if src.res != res or not src.crs or not src.crs.is_projected:
            raise ValueError("Incompatible Sentinel grid")
        with WarpedVRT(src, **options) as dst:
            return dst.read(1)


def extract(row):
    scenes = available(row)
    details = {"id": str(row.location), "catalog_candidates": len(scenes), "used": [], "read_failures": 0}
    if not scenes:
        return {**details, "status": "no_catalog_scenes"}, None
    pixels = np.zeros((4, PIXELS, PIXELS), dtype=np.float32)
    has_value = np.zeros((PIXELS, PIXELS), dtype=bool)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="15",
                      GDAL_HTTP_CONNECTTIMEOUT="8", GDAL_HTTP_MAX_RETRY="1"):
        grid = None
        for age, _, scene_id, scene in scenes:
            try:
                if grid is None:
                    with rasterio.open(link(scene, "B04")) as red:
                        x, y = transform("EPSG:4326", red.crs, [row.lon], [row.lat])
                        i, j = red.index(x[0], y[0], op=round)
                        window = Window(j - PIXELS // 2, i - PIXELS // 2, PIXELS, PIXELS)
                        grid = {"crs": red.crs, "transform": red.window_transform(window),
                                "height": PIXELS, "width": PIXELS, "src_nodata": 0, "nodata": 0}
                usable = np.isin(chip(scene, "SCL", grid), (4, 5, 6))
                if usable.mean() < .50 or not (usable & ~has_value).any():
                    continue
                values = np.stack([chip(scene, band, grid) for band in ASSETS])
                baseline = float(scene["properties"]["s2:processing_baseline"])
            except (OSError, rasterio.errors.RasterioError, ValueError):
                details["read_failures"] += 1
                continue
            usable &= (values != 0).all(0) & ~has_value
            if not usable.any():
                continue
            # The provider's baseline rule is cross-checked against Collection 1.
            offset = 1000 if baseline >= 4. else 0
            pixels[:, usable] = np.clip((values[:, usable].astype(np.float32) - offset) / 10000, 0, 2)
            has_value |= usable
            details["used"].append({"item": scene_id, "age_days": age, "pixels": int(usable.sum())})
            if has_value.all():
                return {**details, "status": "ready"}, pixels
    status = "image_read_failure" if details["read_failures"] else "incomplete_pixels"
    return {**details, "status": status, "usable_fraction": float(has_value.mean())}, None


def check(row):
    try:
        return extract(row)
    except (OSError, ValueError) as error:
        return {"id": str(row.location), "status": "catalog_read_failure", "kind": type(error).__name__}, None


def save_chip(file, pixels):
    partial = file.with_suffix(".npy.partial")
    with partial.open("wb") as stream:
        np.save(stream, pixels.astype(np.float16), allow_pickle=False)
    partial.replace(file)
    return digest(file)


def cache_location(root, key, visits, previous):
    attempts = []
    row, image = visits[0], None
    for row in visits:
        record, image = check(row)
        record["visit"] = str(row.visit)
        attempts.append(record)
        if image is not None or record["status"] in RETRYABLE:
            break
    result = {"status": attempts[-1]["status"], "attempts": attempts,
              "runs": 1 if previous is None else previous["runs"] + 1}
    if image is not None:
        result["image_sha256"] = save_chip(root / f"{key}.npy", image)
        result["visit_date"] = row.visit_date
        result["used_later_visit"] = row.visit != visits[0].visit
    if previous is not None:
        result["earlier_read_failures"] = [*previous.get("earlier_read_failures", []), previous["attempts"]]
    atomic_json(root / f"{key}.json", result)
    return result


def cache_batch(cohort, limit):
    root = DATA / "alternate_field_cache" / cohort
    root.mkdir(parents=True, exist_ok=True)
    metadata = DATA / f"{cohort}_visits.csv"
    contract = {"cohort": cohort, "metadata_sha256": digest(metadata), "runner_sha256": digest(Path(__file__)),
                "location_order_helper_sha256": digest(Path(__file__).with_name("cache_geolifeclef_transfer_cohort.py"))}
    sites = field_locations(metadata, cohort)
    with (root / ".batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = root / "contract.json"
        if not identity.is_file():
            atomic_json(identity, contract)
        if json.loads(identity.read_text()) != contract:
            raise ValueError("Field cache contract changed")
        existing = {key: read_cache(root, key) for key, _ in sites}
        pending = [(key, rows) for key, rows in sites if existing[key] is None]
        retries = [(key, rows) for key, rows in sites if existing[key] is not None
                   and existing[key]["status"] in RETRYABLE]
        selected = (pending + retries)[:limit]
        with ThreadPoolExecutor(max_workers=6) as pool:
            tasks = [pool.submit(cache_location, root, key, visits, existing[key]) for key, visits in selected]
            for (key, _), task in zip(selected, tasks):
                existing[key] = task.result()
                print(json.dumps({"cohort": cohort, "status": existing[key]["status"],
                                  "later_visit": existing[key].get("used_later_visit", False)}), flush=True)
        known = [entry for entry in existing.values() if entry is not None]
        ready = [entry for entry in known if entry["status"] == "ready"]
        ages = [sum(s["age_days"] * s["pixels"] for s in r["attempts"][-1]["used"]) / PIXELS**2 for r in ready]
        report = {"cohort": cohort, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                  "candidate_locations": len(sites), "batch_locations": len(selected),
                  "status_counts": dict(Counter(entry["status"] for entry in known)),
                  "ready_locations": len(ready), "target_labels_read": False,
                  "median_acquisition_lag_days": float(np.median(ages)) if ages else None,
                  "locations_using_later_qualified_visit": sum(r["used_later_visit"] for r in ready),
                  "contract": contract}
        if selected:
            report_key = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()[:12]
            atomic_json(OUT / f"alternate_{cohort}_batch_{report_key}.json", report)
        print(json.dumps(report, indent=2), flush=True)


def main(cohort):
    result_name = f"imagery_{cohort}_alternate"
    root = DATA / result_name
    root.mkdir()
    records = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = (row for row in field_samples() if row.cohort == cohort)
        for result, pixels in pool.map(check, rows):
            if pixels is not None:
                key = hashlib.sha256(result["id"].encode()).hexdigest()
                file = root / f"{key}.npy"
                result["sha256"] = save_chip(file, pixels)
            records.append(result)
            print(json.dumps({"completed": len(records), "status": result["status"]}), flush=True)
    detail = root / "local_provenance.json"
    detail.write_text(json.dumps(records, indent=2) + "\n")
    ready = [entry for entry in records if entry["status"] == "ready"]
    ages = [sum(r["pixels"] * r["age_days"] for r in entry["used"]) / PIXELS**2 for entry in ready]
    report = {"cohort": cohort, "n": len(records), "status_counts": dict(Counter(r["status"] for r in records)),
              "ready": len(ready), "median_acquisition_lag_days": float(np.median(ages)) if ages else None,
              "source": "Microsoft Planetary Computer Sentinel-2 L2A", "maximum_lag_days": LOOKBACK,
              "target_labels_read": False, "private_provenance_sha256": digest(detail),
              "script_sha256": digest(Path(__file__))}
    with (OUT / f"{result_name}.json").open("x") as stream:
        stream.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("ausplots", "neon"))
    parser.add_argument("--limit", type=int, help="Cache a bounded cohort batch instead of the fixed pilot sample")
    args = parser.parse_args()
    if args.limit is None:
        main(args.cohort)
    elif 1 <= args.limit <= 96:
        cache_batch(args.cohort, args.limit)
    else:
        parser.error("--limit must be in the range 1–96")
