"""Recover the four 100 m² NEON components without retaining raw outcome tables."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_geolifeclef_area_metadata import FILE, audit
from prepare_geolifeclef_target_inventories import (
    EXPECTED_SUBPLOTS,
    Inventory,
    NEON_TOKEN_FILE,
    POLICY,
    RELEASE,
    ROOT,
    TARGET,
    add_neon_record,
    digest,
    encode,
    full_plot_completeness,
    neon_files,
    picked_inputs,
    read_neon,
    refresh_neon_links,
)
from run_geolifeclef_sampling import checked, require

STUDY = "geolifeclef_neon_area_v1"
BASE = ROOT / "data" / STUDY
OUT = ROOT / "results/geolifeclef_neon_area"
ARRAY = BASE / "inputs/neon_parent_v1.npy"
RECEIPT = OUT / "reconstruction_v1.json"
ORIGINAL = TARGET / "assessment_inventory"
MANIFEST_HASH = "5944e8f2bbae679fedf362204907b15db4d4a6922218006dbdc0a398e1753052"
PREFLIGHT_HASH = "e6376e52987d656cdc06b4ac5489f6e6f41897225fbeac138ea01a094e7912dc"
PARENTS = ("31", "32", "40", "41")


def save(path, content, write):
    if write and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as stream:
            stream.write(content)
    require(path.read_text() == content, f"Unexpected change in {path.name}")


def parent_of(table, unit):
    small = table == "div_1m2Data"
    require(small or table == "div_10m2Data100m2Data", "Unexpected survey table")
    allowed = (
        EXPECTED_SUBPLOTS["1m2"]
        if small
        else EXPECTED_SUBPLOTS["10m2"] | EXPECTED_SUBPLOTS["100m2"]
    )
    require(unit in allowed, "Unexpected subplot or scale")
    return PARENTS.index(unit.split("_")[0])


def membership(keys, inventory, by_parent):
    taxa = sorted(set().union(*(inventory[k].positive for k in keys)))
    indices = {t: j for j, t in enumerate(taxa)}
    bits = np.zeros((len(keys), len(taxa)), np.uint8)
    for i, key in enumerate(keys):
        parents = by_parent[key]
        require(len(parents) == 4, "Need four parent inventories")
        require(
            set.union(*(p.positive for p in parents)) == inventory[key].positive,
            "Species union differs",
        )
        require(
            sum(p.unresolved for p in parents) == inventory[key].unresolved,
            "Unresolved count differs",
        )
        for j, p in enumerate(parents):
            bits[i, [indices[t] for t in p.positive]] |= 1 << j
    return bits


def reconstruct():
    manifest = checked(ORIGINAL / "manifest.json", MANIFEST_HASH)
    prior = manifest["cohorts"]["neon"]
    require(
        manifest["inventory_policy_sha256"] == digest(POLICY)
        and manifest["inventory_code_sha256"]
        == digest(ROOT / "scripts/prepare_geolifeclef_target_inventories.py")
        and digest(ORIGINAL / "neon.npz") == prior["derived_arrays_sha256"],
        "Historical reference changed",
    )
    require(audit() == checked(FILE, PREFLIGHT_HASH), "Metadata preflight drift")
    folder, choices = picked_inputs("assessment")
    selected = choices["neon"]
    require(
        digest(folder / "manifest.json") == manifest["frozen_input_sha256"]
        and selected.location_key.nunique() == len(selected) == 500,
        "Incorrect survey population",
    )
    files, hashes = neon_files(selected)
    require(
        len(files)
        == prior["public_files_md5_verified"]
        == len(set(f["name"] for f in files))
        == 142
        and hashes == prior["private_file_manifest_sha256_by_year"]
        and sum(f["size"] for f in files) == 48731643,
        "Unexpected source set",
    )
    refreshed = list(refresh_neon_links(files, NEON_TOKEN_FILE))
    require(len(refreshed) == len(files), "Incomplete catalogue response")
    print("Verified identity of", len(files), RELEASE, "tables", flush=True)
    records, dates = defaultdict(list), defaultdict(set)
    inventory = {key: Inventory() for key in selected.location_key}
    parts = {key: [Inventory() for _ in PARENTS] for key in inventory}
    table_counts = Counter()
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, (entry, rows) in enumerate(pool.map(read_neon, refreshed), 1):
            table = entry["table"]
            require(len(rows) > 0, "Empty table after filtering")
            for row in rows:
                bout, key, end = entry["plots"][row["plotID"]]
                date = row["endDate"][:10]
                require(
                    row["siteID"] == entry["site"]
                    and row["boutNumber"] == bout
                    and date.startswith(str(entry["year"]) + "-")
                    and date <= end,
                    "Visit drift",
                )
                unit = row["subplotID"]
                j = parent_of(table, unit)
                dates[key].add(date)
                records[key].append(
                    {f: row[f] for f in ("subplotID", "samplingImpractical", "biophysicalCriteria")}
                    | {"table": table}
                )
                add_neon_record(row, table, inventory[key])
                add_neon_record(row, table, parts[key][j])
                table_counts[table] += 1
            if i % 25 == 0:
                print(i, "tables verified", flush=True)
    for row in selected.itertuples(index=False):
        key = row.location_key
        require(
            max(dates[key]) == row.visit_date
            and full_plot_completeness(records[key])["full_plot_eligible"],
            "Incomplete or low quality survey",
        )
    with TemporaryDirectory(dir=BASE) as folder:
        result = encode(Path(folder), "neon", selected, inventory)
        require(
            all(result[k] == prior[k] for k in result if k != "derived_arrays_sha256"),
            "Inventory counts differ from the original cohort",
        )
        with (
            np.load(Path(folder) / "neon.npz", allow_pickle=False) as fresh,
            np.load(ORIGINAL / "neon.npz", allow_pickle=False) as ref,
        ):
            require(set(fresh.files) == set(ref.files), "Changed table schema")
            for k in ref.files:
                np.testing.assert_array_equal(fresh[k], ref[k], strict=True)
            bits = membership(list(selected.location_key), inventory, parts)
            np.testing.assert_array_equal(bits > 0, ref["confirmed"])
    marginal = np.array([int(np.count_nonzero(bits & (1 << j))) for j in range(4)])
    empty = [int(((bits & (1 << j)) == 0).all(1).sum()) for j in range(4)]
    counts = [sum(u.startswith(p + "_") for u in EXPECTED_SUBPLOTS["10m2"]) for p in PARENTS]
    require(
        counts == [1, 2, 2, 1]
        and {u.replace("_10_", "_1_") for u in EXPECTED_SUBPLOTS["10m2"]}
        == EXPECTED_SUBPLOTS["1m2"],
        "Unexpected nested units",
    )
    return bits, {
        "study": STUDY,
        "role": "previously_inspected_neon_development",
        "product": "DP1.10058.001",
        "release": RELEASE,
        "local_inventory_manifest_sha256": MANIFEST_HASH,
        "preflight_sha256": PREFLIGHT_HASH,
        "year_manifests": hashes,
        "matched_files_by_size_and_md5": len(files),
        "source_bytes": sum(f["size"] for f in files),
        "selected_rows": dict(table_counts),
        "raw_tables_retained": False,
        "parents": list(PARENTS),
        "nested_units_at_each_smaller_scale_per_parent": counts,
        "full_plot_m2": 400,
        "complete_parent_units": 4 * len(bits),
        "confirmed_parent_occurrences": int(marginal.sum()),
        "empty_confirmed_parent_lists": empty,
        "verified_inventory_fields": [
            "imagery",
            "confirmed",
            "unresolved_compatible",
            "fold",
            "group",
            "provider",
        ],
        "different_full_plot_lists": 0,
        "historical_array_sha256": prior["derived_arrays_sha256"],
        "membership_sha256": hashlib.sha256(bits.tobytes()).hexdigest(),
        **{k: v for k, v in result.items() if k != "derived_arrays_sha256"},
    }


def main(write):
    BASE.mkdir(mode=0o700, parents=True, exist_ok=True)
    bits, report = reconstruct()
    if write and not ARRAY.exists():
        ARRAY.parent.mkdir(mode=0o700, exist_ok=True)
        with ARRAY.open("xb") as stream:
            np.save(stream, bits, allow_pickle=False)
    np.testing.assert_array_equal(np.load(ARRAY, allow_pickle=False), bits, strict=True)
    report["membership_file_sha256"] = digest(ARRAY)
    save(RECEIPT, json.dumps(report, indent=2) + "\n", write)
    print(
        "Reconstructed",
        bits.shape,
        report["confirmed_species_occurrences"],
        "presences. Zero differences.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    main(parser.parse_args().write)
