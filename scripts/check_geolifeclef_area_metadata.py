"""Outcome-blind feasibility for stage 3, using existing NEON metadata projections only."""

import argparse
import json
from collections import Counter, defaultdict

import pandas as pd
from prepare_geolifeclef_target_inventories import (
    DATA,
    NEON_ID_FIELDS,
    NEON_PROJECTION_2023,
    NEON_RECORD_FIELDS,
    ROOT,
    TARGET,
    digest,
    neon_files,
)
from run_geolifeclef_sampling import checked, require

from geolifeclef.neon_survey import EXPECTED_SUBPLOTS, full_plot_completeness

FILE = ROOT / "results/geolifeclef_sampling_transfer/neon_area_metadata_v1.json"


def audit():
    config = json.loads((ROOT / "configs/geolifeclef_sampling_transfer_v1.json").read_text())
    folder = TARGET / "assessment_input"
    metadata = checked(folder / "manifest.json", config["geo_manifest_sha256"])
    source = folder / "neon.csv"
    require(
        digest(source) == metadata["cohorts"]["neon"]["private_input_manifest_sha256"],
        "Changed plot manifest",
    )
    frame = pd.read_csv(
        source,
        dtype=str,
        keep_default_na=False,
        usecols=[
            "location_key",
            "station",
            "location",
            "visit",
            "visit_date",
            "spatial_group",
            "fold",
        ],
    )
    files, hashes = neon_files(frame)
    prior = {r["source_name"]: r for r in json.loads(NEON_PROJECTION_2023.read_text())["files"]}
    verified = json.loads((TARGET / "assessment_inventory/manifest.json").read_text())["cohorts"][
        "neon"
    ]
    require(
        not verified["raw_files_retained"]
        and hashes == verified["private_file_manifest_sha256_by_year"]
        and len(files) == verified["public_files_md5_verified"],
        "Source mismatch",
    )
    records, dates = defaultdict(list), defaultdict(set)
    for entry in files:
        path = (
            ROOT / prior[entry["name"]]["metadata_file"]
            if entry["name"] in prior
            else (DATA / "neon_projections" / (entry["md5"] + ".csv"))
        )
        projection = pd.read_csv(
            path, keep_default_na=False, dtype=str, usecols=[*NEON_ID_FIELDS, *NEON_RECORD_FIELDS]
        )
        for record in projection.to_dict("records"):
            if record["plotID"] not in entry["plots"]:
                continue
            bout, key, date = entry["plots"][record["plotID"]]
            if record["boutNumber"] != bout:
                continue
            require(
                record["siteID"] == entry["site"] and record["endDate"][:10] <= date,
                "Unexpected visit",
            )
            dates[key].add(record["endDate"][:10])
            records[key].append({**record, "table": entry["table"]})
    require(len(records) == len(frame) == 500, "Missing historical plot metadata")
    for row in frame.itertuples(index=False):
        require(
            max(dates[row.location_key]) == row.visit_date
            and full_plot_completeness(records[row.location_key])["full_plot_eligible"],
            "Unverified effort or visit",
        )
    by_parent = {
        scale: Counter(unit.split("_")[0] for unit in ids)
        for scale, ids in EXPECTED_SUBPLOTS.items()
    }
    require(
        by_parent["1m2"] == by_parent["10m2"]
        and set(by_parent["10m2"]) == set(by_parent["100m2"])
        and sorted(by_parent["10m2"].values()) == [1, 1, 2, 2],
        "Unexpected nested effort",
    )
    folds = []
    for f in range(5):
        training = frame.loc[frame.fold != str(f)]
        sizes = training.groupby("spatial_group").size()
        require(
            sizes.min() >= 2 and len(sizes) <= 50 and (sizes // 2).sum() >= 50,
            "Infeasible matched groups",
        )
        folds.append(
            {
                "fold": f,
                "training_plots": len(training),
                "training_groups": len(sizes),
                "disjoint_location_pairs_within_groups": int((sizes // 2).sum()),
            }
        )
    return {
        "role": "development_metadata_only",
        "outcome_rows_read": 0,
        "location_manifest_sha256": digest(source),
        "projected_tables": len(files),
        "complete_nested_plots": len(records),
        "nested_units_per_parent": sorted(by_parent["1m2"].values()),
        "training_capacity": folds,
        "proposed_units_per_arm": {"100m2": 200, "10m2": 300, "1m2": 300},
        "inventory_reconstruction_verified": False,
        "fits": 0,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = audit()
    if args.write and not FILE.exists():
        with FILE.open("x") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    require(result == json.loads(FILE.read_text()), "Metadata receipt changed")
    print(result["complete_nested_plots"], "plots", result["training_capacity"])
