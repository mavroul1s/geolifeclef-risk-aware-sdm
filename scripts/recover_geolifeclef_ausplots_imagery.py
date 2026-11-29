"""Recover AusPlots images from public alternate scenes after a Collection 1 miss."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path

from cache_geolifeclef_transfer_cohort import atomic_json, field_locations, read_cache
from prepare_geolifeclef_transfer_images import DATA, OUT, digest
from probe_geolifeclef_alternate_imagery import RETRYABLE, cache_location


def main(limit):
    root = DATA / "alternate_ausplots_salvage"
    root.mkdir(exist_ok=True)
    source = DATA / "cohort_c1_64m10/ausplots"
    locations = field_locations(DATA / "ausplots_visits.csv", "ausplots")
    with (root / ".batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = {key: read_cache(root, key) for key, _ in locations}
        failed = []
        for key, visits in locations:
            receipt = source / f"{key}.json"
            if not receipt.is_file():
                continue
            entry = json.loads(receipt.read_text())
            if entry["status"] != "ready":
                failed.append((key, visits, entry["status"]))
        pending = [record for record in failed if previous[record[0]] is None]
        retries = [record for record in failed if previous[record[0]] is not None
                   and previous[record[0]]["status"] in RETRYABLE]
        selected = (pending + retries)[:limit]
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(cache_location, root, key, visits, previous[key])
                       for key, visits, _ in selected]
            for (key, _, original), future in zip(selected, futures):
                previous[key] = future.result()
                print(json.dumps({"original_status": original, "recovery_status": previous[key]["status"]}),
                      flush=True)
        receipts = [record for record in previous.values() if record is not None]
        recovery = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "locations_attempted_this_batch": len(selected), "all_attempted_locations": len(receipts),
                    "original_status_in_batch": dict(Counter(entry[2] for entry in selected)),
                    "count_by_recovery_status": dict(Counter(entry["status"] for entry in receipts)),
                    "ready_locations": sum(entry["status"] == "ready" for entry in receipts),
                    "target_labels_read": False, "imagery_limit_days": 30,
                    "script_sha256": digest(Path(__file__))}
        if selected:
            identifier = hashlib.sha256(json.dumps(recovery, sort_keys=True).encode()).hexdigest()[:12]
            atomic_json(OUT / f"ausplots_alternate_recovery_{identifier}.json", recovery)
        print(json.dumps(recovery, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, required=True)
    options = parser.parse_args()
    if not 1 <= options.limit <= 48:
        parser.error("--limit must be in the range 1–48")
    main(options.limit)
