"""Prepare a bounded, outcome-blind Sentinel-2 input feasibility sample."""

import argparse
import calendar
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform
from rasterio.windows import Window
from shapely.geometry import Point, shape


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/geolifeclef_transfer"
OUT = ROOT / "results/geolifeclef_transfer"
COLLECTION = "sentinel-2-c1-l2a"
CATALOG = "https://earth-search.aws.element84.com/v1/search"
BANDS = ("red", "green", "blue", "nir")
PIXELS = 64
LOOKBACK_DAYS = 120
MAX_SCENES = 8
MAX_CATALOG = 100
SAMPLE_PER_FIELD = 12
ALLOWED_COG = "e84-earth-search-sentinel-data.s3.us-west-2.amazonaws.com"
SEED = "20261128"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=256)
def catalog_window(cell_lon, cell_lat, first, last):
    # The service receives fixed one-degree cells and generic calendar ranges.
    # Exact coordinates, visit identifiers and footprint selection stay local.
    bounds = [cell_lon, cell_lat, cell_lon + 1, cell_lat + 1]
    query = urlencode({"collections": COLLECTION, "bbox": ",".join(f"{v:.6f}" for v in bounds),
                       "datetime": f"{first}T00:00:00Z/{last}T23:59:59Z", "limit": MAX_CATALOG})
    with urlopen(f"{CATALOG}?{query}", timeout=25) as response:
        body = response.read(12_000_001)
    if len(body) > 12_000_000:
        raise ValueError("Sentinel catalog response exceeded limit")
    catalog = json.loads(body)
    items = catalog["features"]
    if any(item["collection"] != COLLECTION for item in items):
        raise ValueError("Unexpected Sentinel-2 collection")
    if len(items) >= MAX_CATALOG:
        span = (last - first).days
        if span < 1:
            raise ValueError("A bounded Sentinel catalog query was incomplete")
        middle = first + timedelta(days=span // 2)
        return (catalog_window(cell_lon, cell_lat, first, middle)
                + catalog_window(cell_lon, cell_lat, middle + timedelta(days=1), last))
    return tuple(items)


def search(row):
    target = date.fromisoformat(row.visit_date)
    first = date(target.year, 1, 1) if row.cohort == "source" else target - timedelta(days=LOOKBACK_DAYS)
    month = first.replace(day=1)
    point = Point(row.lon, row.lat)
    items = []
    while month <= target:
        month_end = month.replace(day=calendar.monthrange(month.year, month.month)[1])
        for item in catalog_window(math.floor(row.lon), math.floor(row.lat), month, month_end):
            observed = date.fromisoformat(item["properties"]["datetime"][:10])
            if (first <= observed <= target and item.get("geometry")
                    and set((*BANDS, "scl")).issubset(item["assets"])
                    and shape(item["geometry"]).covers(point)):
                items.append(item)
        month = month_end + timedelta(days=1)
    return sorted(items, key=lambda item: (
        float(item["properties"].get("eo:cloud_cover", 101)) > 45,
        (target - date.fromisoformat(item["properties"]["datetime"][:10])).days,
        float(item["properties"].get("eo:cloud_cover", 101)), item["id"]))[:MAX_SCENES]


def read_asset(item, key):
    asset = item["assets"][key]
    href = asset["href"]
    url = urlsplit(href)
    if url.scheme != "https" or url.hostname != ALLOWED_COG or url.query or url.username:
        raise ValueError("Unexpected Sentinel-2 COG storage location")
    description, = asset["raster:bands"]
    expected_resolution = 20 if key == "scl" else 10
    if description["spatial_resolution"] != expected_resolution or description["nodata"] != 0:
        raise ValueError("Unexpected Sentinel grid resolution or nodata")
    if key != "scl" and (description["scale"] != .0001 or description["offset"] not in (0, -.1)):
        raise ValueError("Unexpected Sentinel reflectance scale or offset")
    return href, description


def grid_for(item, lon, lat):
    href, _ = read_asset(item, "red")
    with rasterio.open(href) as red:
        if not red.crs or not red.crs.is_projected or red.res != (10., 10.) or red.transform.b or red.transform.d:
            raise ValueError("Sentinel red grid is not a north-up 10 m projection")
        x, y = transform("EPSG:4326", red.crs, [lon], [lat])
        i, j = red.index(x[0], y[0], op=round)
        window = Window(j - PIXELS // 2, i - PIXELS // 2, PIXELS, PIXELS)
        return red.crs, red.window_transform(window)


def scene_image(item, grid):
    crs, affine = grid
    vrt_options = {"crs": crs, "transform": affine, "height": PIXELS, "width": PIXELS,
                   "src_nodata": 0, "nodata": 0, "resampling": Resampling.nearest}
    href, _ = read_asset(item, "scl")
    with rasterio.open(href) as src:
        with WarpedVRT(src, **vrt_options) as dst:
            good = np.isin(dst.read(1), (4, 5, 6))
    if good.mean() < .50:
        return None
    values = []
    for band in BANDS:
        href, meta = read_asset(item, band)
        with rasterio.open(href) as src:
            if src.res != (10., 10.) or not src.crs or not src.crs.is_projected:
                raise ValueError("Incompatible optical COG grid")
            if not (np.isclose(src.scales[0], meta["scale"]) and np.isclose(src.offsets[0], meta["offset"])):
                raise ValueError("Catalog and COG reflectance transforms disagree")
            with WarpedVRT(src, **vrt_options) as dst:
                stored = dst.read(1)
        good &= stored != 0
        values.append(np.clip(stored.astype(np.float32) * meta["scale"] + meta["offset"], 0, 2))
    return np.stack(values), good


def extract(row):
    scenes = search(row)
    record = {"cohort": row.cohort, "id": str(row.location), "catalog_scenes": len(scenes),
              "used_scenes": [], "clear_fraction": 0., "status": "no_catalog_scenes"}
    if not scenes:
        return record, None
    image = np.zeros((4, PIXELS, PIXELS), dtype=np.float32)
    seen = np.zeros((PIXELS, PIXELS), dtype=bool)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="1",
                      GDAL_HTTP_TIMEOUT="18", GDAL_HTTP_CONNECTTIMEOUT="8", GDAL_NUM_THREADS="1"):
        grid = grid_for(scenes[0], row.lon, row.lat)
        for item in scenes:
            result = scene_image(item, grid)
            if result is None:
                continue
            values, good = result
            usable = good & ~seen
            if not usable.any():
                continue
            image[:, usable] = values[:, usable]
            seen |= usable
            acquired = item["properties"]["datetime"][:10]
            age = (date.fromisoformat(row.visit_date) - date.fromisoformat(acquired)).days
            if age < 0 or (row.cohort != "source" and age > LOOKBACK_DAYS):
                raise ValueError("Scene date exceeds the requested range")
            record["used_scenes"].append({"id": item["id"], "age_days": age, "pixels": int(usable.sum())})
            if seen.all():
                break
    record["clear_fraction"] = float(seen.mean())
    record["status"] = "incomplete_pixels"
    if not seen.all():
        return record, None
    if not np.isfinite(image).all() or (image < 0).any() or (image > 2).any():
        raise ValueError("Nonfinite or out-of-range Sentinel tensor")
    record["status"] = "ready"
    return record, image


def bounded_extract(row):
    try:
        return extract(row)
    except (OSError, rasterio.errors.RasterioError, ValueError) as error:
        return {"cohort": row.cohort, "id": str(row.location), "status": "read_failure",
                "error_type": type(error).__name__, "http_status": getattr(error, "code", None)}, None


def field_samples():
    for cohort in ("ausplots", "neon"):
        source = pd.read_csv(DATA / f"{cohort}_visits.csv")
        candidates = source[source.metadata_candidate].sort_values(["visit_date", "visit"])
        candidates = candidates.drop_duplicates(["station", "location"]).copy()
        candidates["rank"] = candidates.location.map(
            lambda value: hashlib.sha256(f"{SEED}:{cohort}:{value}".encode()).hexdigest())
        candidates["block_x"] = candidates.grid_x // 100
        candidates["block_y"] = candidates.grid_y // 100
        take = candidates.sort_values("rank").drop_duplicates(["block_x", "block_y"])
        if cohort == "neon":
            take = take.drop_duplicates("station")
        yield from take.head(SAMPLE_PER_FIELD).assign(cohort=cohort).itertuples(index=False)


def source_samples(path):
    if path is None:
        return [], {}
    with np.load(path, allow_pickle=False) as data:
        official = {int(identifier): image.astype(np.float32) for identifier, image
                    in zip(data["survey_ids"], data["reflectance"])}
    rows = pd.read_csv(ROOT / "data/raw/GLC25_PA_metadata_train.csv",
                       usecols=["surveyId", "lon", "lat", "year"]).drop_duplicates()
    rows = rows[rows.surveyId.isin(official)].rename(columns={"surveyId": "location"}).copy()
    if len(rows) != len(official) or not rows.year.between(2017, 2022).all():
        raise ValueError("Kaggle reference and source metadata differ")
    # The GeoLifeCLEF file identifies the observation year only. Use a fixed
    # late-summer cutoff to compare the footprint and seasonal reflectance.
    rows["visit_date"] = rows.year.astype(int).astype(str) + "-08-31"
    return list(rows.assign(cohort="source").itertuples(index=False)), official


def experiment(stage, source_refs, revision):
    output = f"imagery_{stage}" if revision == 1 else f"imagery_{stage}_r{revision}"
    directory = DATA / output
    directory.mkdir()
    rows, official = source_samples(source_refs)
    if stage == "field":
        rows = list(field_samples())
    summaries, outcomes = {}, {row.cohort: [] for row in rows}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for count, (record, image) in enumerate(pool.map(bounded_extract, rows), 1):
            cohort = record["cohort"]
            if image is not None:
                key = hashlib.sha256(f"{cohort}:{record['id']}".encode()).hexdigest()
                path = directory / f"{key}.npy"
                np.save(path, image.astype(np.float16), allow_pickle=False)
                pixel_stats = np.quantile(image, [.01, .5, .99], axis=(1, 2))
                record.update({"image_file": path.name, "sha256": digest(path), "image_quantiles": pixel_stats.tolist(),
                               "zero_pixel_fraction": (image == 0).mean((1, 2)).tolist()})
                if cohort == "source":
                    expected = official[int(record["id"])]
                    record["band_mean_offset"] = (image - expected).mean(axis=(1, 2)).tolist()
                    record["band_mean_absolute_error"] = np.abs(image - expected).mean(axis=(1, 2)).tolist()
            outcomes[cohort].append(record)
            print(json.dumps({"done": count, "total": len(rows), "cohort": cohort, "status": record["status"]}), flush=True)
    for cohort, records in outcomes.items():
        ready = [record for record in records if record["status"] == "ready"]
        summary = {"attempted": len(records), "status_count": dict(Counter(r["status"] for r in records)),
                   "ready": len(ready)}
        if ready:
            summary["median_chip_quantiles_01_50_99_rgb_nir"] = np.median(
                [r["image_quantiles"] for r in ready], axis=0).tolist()
            summary["median_zero_pixel_fraction_rgb_nir"] = np.median(
                [r["zero_pixel_fraction"] for r in ready], axis=0).tolist()
            summary["median_weighted_acquisition_age_days"] = float(np.median([
                sum(s["age_days"] * s["pixels"] for s in r["used_scenes"]) / (PIXELS ** 2) for r in ready]))
            if cohort == "source":
                for key in ("band_mean_absolute_error", "band_mean_offset"):
                    summary[f"median_{key}"] = np.median([r[key] for r in ready], axis=0).tolist()
        summaries[cohort] = summary
    details = directory / "local_chip_provenance.json"
    details.write_text(json.dumps(outcomes, indent=2, allow_nan=False) + "\n")
    receipt = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "cohorts": summaries,
               "engineering_sample": True, "target_labels_read": False, "collection": COLLECTION,
               "field_lookback_days": LOOKBACK_DAYS, "source_query_uses_observation_year_only": bool(official),
               "source_QA_cutoff_mm_dd": "08-31" if official else None,
               "max_scenes": MAX_SCENES, "clear_pixel_fraction_required": 1.,
               "catalog_spatial_granularity": "Fixed one-degree cells. Exact plot matching and cropping are local.",
               "catalog_temporal_granularity": "Full calendar months, split into fixed subranges only if paginated.",
               "cog_contract": "Native 64 × 64 at 10 m, aligned RGB–NIR, nearest SCL 4/5/6, catalog and COG scale/offset agreement",
               "local_provenance_sha256": digest(details), "script_sha256": digest(Path(__file__))}
    with (OUT / f"{output}.json").open("x") as handle:
        handle.write(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("field", "source"))
    parser.add_argument("--source-reference", type=Path)
    parser.add_argument("--revision", type=int, default=1)
    args = parser.parse_args()
    if (args.stage == "source") != (args.source_reference is not None):
        parser.error("Source QA requires the private reference patch file")
    experiment(args.stage, args.source_reference, args.revision)
