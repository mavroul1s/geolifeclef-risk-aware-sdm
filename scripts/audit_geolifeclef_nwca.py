"""Cross-check the EPA training memberships and spatial holdout without reading test labels."""

import argparse
import io
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from freeze_geolifeclef_nwca import LOCK
from prepare_geolifeclef_nwca import ARRAY, RECEIPT, roles
from screen_geolifeclef_nwca import (
    BASE,
    CFG,
    META,
    OUT,
    PLANT,
    REFERENCES,
    ROOT,
    file_digest,
    record,
    require,
)


def unit_sphere(frame):
    lat, lon = np.radians(frame.to_numpy(float)).T
    return np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))


def nearest_km(reference, query):
    chords = cKDTree(unit_sphere(reference)).query(unit_sphere(query))[0]
    return 12742.0176 * np.arcsin(chords / 2)


def matrix(train):
    # Filter by visit before parsing any field with pandas. Recreate using a long table.
    keys = {uid.encode() for uid in train}
    require(file_digest(META / PLANT) == CFG["files"][PLANT], "Cover snapshot")
    with (META / PLANT).open("rb") as stream:
        raw = next(stream) + b"".join(row for row in stream if row.split(b",", 1)[0] in keys)
    p = pd.read_csv(
        io.BytesIO(raw),
        usecols=["UID", "PLOT", "COVER", "SPECIES_NAME_ID", "SW", "NE"],
        dtype=str,
        encoding="latin1",
    )
    require(
        set(p.UID) == set(train) and p.groupby("UID").PLOT.nunique().eq(5).all(),
        "Missing adaptation visit",
    )
    require(
        file_digest(META / "planttaxa-data.csv") == CFG["files"]["planttaxa-data.csv"],
        "Taxonomy snapshot",
    )
    t = pd.read_csv(META / "planttaxa-data.csv", encoding="latin1", dtype=str)
    t = t.loc[
        t.TAXON_LEVEL.isin(["SP", "SSP", "VAR"])
        & t.NONVASC.isna()
        & t.HYBRID_SP.isna()
        & t.HYBRID_GENUS.isna()
    ].copy()
    t["species"] = t.NWCA_NAME.str.extract("^([A-Z-]+ [A-Z-]+)")
    r = p.loc[p.COVER.astype(float) > 0].merge(
        t[["SPECIES_NAME_ID", "species"]], on="SPECIES_NAME_ID", validate="many_to_one"
    )
    require(r[["SW", "NE"]].isin(["S", "M", "W"]).all().all(), "Incomplete nest codes")
    gen = np.random.default_rng(CFG["subplot_seed"])
    slots = pd.DataFrame(
        [
            (uid, idx, str(v + 1), 1 << j)
            for idx, uid in enumerate(train)
            for j, v in enumerate(gen.permutation(5)[:4])
        ],
        columns=["UID", "site", "PLOT", "bit"],
    )
    used = r.drop_duplicates(["UID", "PLOT", "species"]).merge(
        slots, on=["UID", "PLOT"], validate="many_to_one"
    )
    values = used.pivot_table(
        index="site", columns="species", values="bit", aggfunc="sum", fill_value=0
    )
    bits = values.reindex(range(len(train)), fill_value=0).to_numpy(np.uint8)
    return bits, {
        "resolved_positive_rows": len(r),
        "distinct_plot_species": r.drop_duplicates(["UID", "PLOT", "species"]).shape[0],
        "distinct_site_species": r.drop_duplicates(["UID", "species"]).shape[0],
        "distinct_species": r.species.nunique(),
    }


def audit(write=False):
    d, locked = roles()
    train = d.role.eq("adaptation")
    ll = d[["lat", "lon"]]
    dist = nearest_km(ll[train], ll[~train])
    np.testing.assert_allclose(dist.min(), locked["minimum_role_gap_km"], atol=1e-8, rtol=0)
    screen = json.loads((OUT / "screen_v1.json").read_text())
    old = []
    for name, pair in REFERENCES.items():
        path = ROOT / "data" / (name + ".csv")
        require(file_digest(path) == screen["prior"][name]["sha256"], "Prior site file drift")
        previous = pd.read_csv(path, usecols=list(pair))[list(pair)].dropna().drop_duplicates()
        old.append(nearest_km(previous, ll))
    require(np.min(old) > CFG["spatial_buffer_km"], "Prior exposure")
    bits, counts = matrix(d.UID[train].tolist())
    with np.load(ARRAY, allow_pickle=False) as pack:
        np.testing.assert_array_equal(pack["training_bits"], bits, strict=True)
        np.testing.assert_array_equal(pack["adapt"], train)
    receipt = json.loads(RECEIPT.read_text())
    require(
        all(v == receipt["adaptation_audit"][k] for k, v in counts.items()),
        "Adaptation hit mismatch",
    )
    candidates = BASE / "eligible.csv"
    require(file_digest(candidates) == screen["eligible_sha256"], "Candidate list drift")
    e = pd.read_csv(candidates, dtype={"UID": str})
    table = e.merge(d[["UID", "role"]], how="left", on="UID", validate="one_to_one")
    require(table.role.count() == len(d), "Unmatched chip")
    attrition = pd.crosstab(table.AG_ECO9, table.role.fillna("incomplete_pixels"))
    result = {
        "study": CFG["study"],
        "test_labels_read": False,
        "cohort_sha256": file_digest(LOCK),
        "adaptation_sha256": file_digest(RECEIPT),
        "training_memberships_compared": bits.size,
        "different_memberships": 0,
        "both_nest_codes_complete": counts["resolved_positive_rows"],
        "previous_coordinate_files": len(old),
        "minimum_prior_km": float(np.min(old)),
        "nearest_adaptation_km": dict(
            zip(["min", "median", "max"], np.quantile(dist, [0, 0.5, 1]).tolist(), strict=True)
        ),
        "regional_counts": attrition.to_dict(orient="index"),
    }
    record(OUT / "input_audit_v1.json", result, write)
    print("Verified", bits.size, "training entries and", len(old), "prior coordinate files")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    audit(p.parse_args().write)
