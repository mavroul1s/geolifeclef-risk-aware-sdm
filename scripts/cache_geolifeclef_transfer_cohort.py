"""Cache Sentinel chips in resumable, size-bounded outcome-blind field batches."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import prepare_geolifeclef_transfer_images as imagery


PROTOCOL = imagery.ROOT / "docs/geolifeclef_transfer_protocol.md"


def atomic_json(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def field_locations(path, cohort):
    frame = pd.read_csv(path)
    frame = frame[frame.metadata_candidate].sort_values(["visit_date", "visit"]).assign(cohort=cohort)
    groups = []
    for (station, location), visits in frame.groupby(["station", "location"], sort=True):
        first = visits.iloc[0]
        spatial = station if cohort == "neon" else f"{int(first.grid_x) // 100}:{int(first.grid_y) // 100}"
        key = hashlib.sha256(f"{cohort}:{station}:{location}".encode()).hexdigest()
        groups.append((spatial, key, list(visits.itertuples(index=False))))
    # Spread small batches across geographic groups before revisiting them.
    order = pd.DataFrame([(spatial, key, visits) for spatial, key, visits in groups],
                         columns=["group", "key", "visits"]).sort_values("key")
    order["group_rank"] = order.groupby("group").cumcount()
    return list(order.sort_values(["group_rank", "key"])[["key", "visits"]].itertuples(index=False, name=None))


def read_cache(directory, key):
    receipt = directory / f"{key}.json"
    if not receipt.is_file():
        return None
    previous = json.loads(receipt.read_text())
    if previous["status"] == "ready":
        chip = directory / f"{key}.npy"
        if not chip.is_file() or imagery.digest(chip) != previous["image_sha256"]:
            raise ValueError("Field cache row does not match its chip hash")
    return previous


def build_location(directory, key, rows, previous):
    attempts, selected = [], None
    for row in rows:
        record, image = imagery.bounded_extract(row)
        record["visit"] = str(row.visit)
        attempts.append(record)
        if image is not None:
            selected = row
            break
        if record["status"] == "read_failure":
            # Keep the visit order if an earlier candidate could not be checked.
            break
    result = {"status": attempts[-1]["status"], "attempts": attempts,
              "runs": 1 if previous is None else previous["runs"] + 1}
    if selected is not None:
        path = directory / f"{key}.npy"
        temp = path.with_suffix(".npy.partial")
        with temp.open("wb") as stream:
            np.save(stream, image.astype(np.float16), allow_pickle=False)
        temp.replace(path)
        result.update({"image_sha256": imagery.digest(path), "visit_date": selected.visit_date,
                       "selected_visit": str(selected.visit), "used_later_visit": selected.visit != rows[0].visit})
    if previous is not None:
        result["earlier_read_failures"] = [*previous.get("earlier_read_failures", []), previous["attempts"]]
    atomic_json(directory / f"{key}.json", result)
    return result


def cache_batch(cohort, limit):
    metadata = imagery.DATA / f"{cohort}_visits.csv"
    directory = imagery.DATA / "cohort_c1_64m10" / cohort
    directory.mkdir(parents=True, exist_ok=True)
    contract = {"cohort": cohort, "metadata_sha256": imagery.digest(metadata),
                "extractor_sha256": imagery.digest(Path(imagery.__file__)),
                "runner_sha256": imagery.digest(Path(__file__)), "protocol_sha256": imagery.digest(PROTOCOL)}
    locations = field_locations(metadata, cohort)
    with (directory / ".batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = directory / "contract.json"
        if not identity.is_file():
            atomic_json(identity, contract)
        if contract != json.loads(identity.read_text()):
            raise ValueError("The cohort cache contract differs. Use a new cache directory for revisions.")
        existing = {key: read_cache(directory, key) for key, _ in locations}
        pending = [(key, rows) for key, rows in locations if existing[key] is None]
        retry = [(key, rows) for key, rows in locations if existing[key] is not None
                 and existing[key]["status"] == "read_failure"]
        batch = (pending + retry)[:limit]
        with ThreadPoolExecutor(max_workers=6) as pool:
            tasks = [pool.submit(build_location, directory, key, rows, existing[key]) for key, rows in batch]
            for (key, _), future in zip(batch, tasks):
                existing[key] = future.result()
                print(json.dumps({"cohort": cohort, "update": existing[key]["status"],
                                  "later_visit": existing[key].get("used_later_visit", False)}), flush=True)
        done = [record for record in existing.values() if record is not None]
        payload = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "target_labels_read": False,
                   "cohort": cohort, "batch_locations": len(batch), "candidate_locations": len(locations),
                   "cached_locations": len(done), "ready_locations": sum(r["status"] == "ready" for r in done),
                   "pending_or_retryable": len(locations) - len(done) + sum(r["status"] == "read_failure" for r in done),
                   "later_visit_chosen": sum(r.get("used_later_visit", False) for r in done), "contract": contract}
        if batch:
            fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
            atomic_json(imagery.OUT / f"cohort_{cohort}_batch_{fingerprint}.json", payload)
        print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("ausplots", "neon"))
    parser.add_argument("--limit", type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.limit <= 96:
        parser.error("--limit must be in the range 1–96")
    cache_batch(args.cohort, args.limit)
