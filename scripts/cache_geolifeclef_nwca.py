"""Acquire outcome-blind 30-day NWCA images using the validated alternate archive."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path

import pandas as pd

from cache_geolifeclef_transfer_cohort import read_cache
from probe_geolifeclef_alternate_imagery import RETRYABLE, cache_location

BASE = Path(__file__).resolve().parents[1] / "data/geolifeclef_nwca_v1"
CACHE = BASE / "sentinel"


def cache_key(row):
    return sha256(
        f"nwca-v1:{row.UID}:{row.visit_date}:{row.lat:.8f}:{row.lon:.8f}".encode()
    ).hexdigest()


def acquire(row, retry):
    key = cache_key(row)
    old = read_cache(CACHE, key)
    if old and (not retry or old["status"] not in RETRYABLE):
        return old["status"]
    return cache_location(CACHE, key, [row], old)["status"]


def main(args):
    CACHE.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(BASE / args.manifest, dtype={"UID": str})
    table["visit"] = table["location"] = table.UID
    counts = Counter()
    if not table.UID.is_unique:
        raise ValueError("Repeated survey")
    with ThreadPoolExecutor(args.workers) as pool:
        tasks = [pool.submit(acquire, row, args.retry) for row in table.itertuples(index=False)]
        for i, t in enumerate(as_completed(tasks), 1):
            counts[t.result()] += 1
            if i % 25 == 0 or i == len(tasks):
                print(i, dict(counts), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--retry", action="store_true")
    p.add_argument("--manifest", default="eligible.csv")
    main(p.parse_args())
