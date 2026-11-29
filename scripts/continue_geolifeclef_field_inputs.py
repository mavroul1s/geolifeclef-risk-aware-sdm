"""Extend outcome-blind field imagery while retaining previously verified chips."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path

from cache_geolifeclef_transfer_cohort import atomic_json, field_locations, read_cache
from prepare_geolifeclef_transfer_images import DATA, OUT, PIXELS, digest
from probe_geolifeclef_alternate_imagery import LOOKBACK, RETRYABLE, cache_location


AUS_EXPANSION = DATA / "expanded_ausplots_pc"
ARCHIVES = {
    "ausplots": (
        ("planetary_computer", DATA / "alternate_ausplots_salvage"),
        ("planetary_computer", AUS_EXPANSION),
        ("earth_search_collection_1", DATA / "cohort_c1_64m10" / "ausplots"),
    ),
    "neon": (
        ("planetary_computer", DATA / "alternate_field_cache" / "neon"),
    ),
}


@dataclass(frozen=True)
class FieldChip:
    provider: str
    path: Path
    receipt: Path
    visit: object
    pixel_mean_lag_days: float


def select_chip(cohort, key, visits):
    """Choose the earliest verified near-visit chip available across the fixed caches."""
    candidates = []
    for provider, directory in ARCHIVES[cohort]:
        receipt = read_cache(directory, key)
        if receipt is None or receipt["status"] != "ready":
            continue
        attempt = receipt["attempts"][-1]
        contributions = attempt["used"] if provider == "planetary_computer" else attempt["used_scenes"]
        if not contributions or sum(entry["pixels"] for entry in contributions) != PIXELS**2:
            raise ValueError("A field chip lacks a complete pixel provenance count")
        if not all(0 <= entry["age_days"] <= LOOKBACK for entry in contributions):
            continue
        matching = [row for row in visits if (str(row.visit), row.visit_date)
                    == (attempt["visit"], receipt["visit_date"])]
        if len(matching) != 1 or str(matching[0].location) != attempt["id"]:
            raise ValueError("The field chip does not match its candidate visit")
        lag = sum(entry["pixels"] * entry["age_days"] for entry in contributions) / PIXELS**2
        candidates.append(FieldChip(provider, directory / f"{key}.npy", directory / f"{key}.json",
                                    matching[0], lag))
    return min(candidates, key=lambda chip: (
        chip.visit.visit_date, chip.provider != "planetary_computer", chip.pixel_mean_lag_days
    ), default=None)


def ausplots_batch(limit):
    """Use the public alternate archive only where a qualified crop is still missing."""
    metadata = DATA / "ausplots_visits.csv"
    locations = field_locations(metadata, "ausplots")
    AUS_EXPANSION.mkdir(exist_ok=True)
    contract = {
        "metadata_sha256": digest(metadata),
        "catalog_and_extractor_sha256": digest(Path(__file__).with_name("probe_geolifeclef_alternate_imagery.py")),
        "location_order_sha256": digest(Path(__file__).with_name("cache_geolifeclef_transfer_cohort.py")),
        "runner_sha256": digest(Path(__file__)),
        "max_scene_age_days": LOOKBACK,
    }
    with (AUS_EXPANSION / ".batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = AUS_EXPANSION / "contract.json"
        if not identity.exists():
            atomic_json(identity, contract)
        if json.loads(identity.read_text()) != contract:
            raise ValueError("AusPlots expansion cache inputs changed")
        ready_before = 0
        pending, retries = [], []
        for key, visits in locations:
            if select_chip("ausplots", key, visits) is not None:
                ready_before += 1
                continue
            previous = read_cache(AUS_EXPANSION, key)
            if previous is None:
                pending.append((key, visits, previous))
            elif previous["status"] in RETRYABLE and previous["runs"] < 3:
                retries.append((key, visits, previous))
        selected = (pending + retries)[:limit]
        status = Counter()
        with ThreadPoolExecutor(max_workers=6) as pool:
            tasks = [pool.submit(cache_location, AUS_EXPANSION, key, visits, previous)
                     for key, visits, previous in selected]
            for index, task in enumerate(tasks, 1):
                status[task.result()["status"]] += 1
                if index % 12 == 0 or index == len(tasks):
                    print(json.dumps({"cohort": "ausplots", "completed": index, "outcomes": dict(status)}),
                          flush=True)
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "cohort": "ausplots",
            "candidate_locations": len(locations),
            "batch_locations": len(selected),
            "status_counts": dict(status),
            "ready_locations_before": ready_before,
            "ready_locations": ready_before + status["ready"],
            "target_labels_read": False,
            "contract": contract,
        }
        if selected:
            fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
            atomic_json(OUT / f"expanded_ausplots_batch_{fingerprint}.json", payload)
        print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.limit <= 96:
        parser.error("--limit must be in the range 1–96")
    ausplots_batch(args.limit)
