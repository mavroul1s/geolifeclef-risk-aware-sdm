"""NWCA 2021 admission. Project only effort and visit fields from the plant records."""

import argparse
import hashlib
import json
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from cache_geolifeclef_nwca import BASE
from prepare_geolifeclef_neon_area import ROOT, save
from run_geolifeclef_sampling import file_digest, require

META = BASE / "metadata"
OUT = ROOT / "results/geolifeclef_nwca"
CONF = ROOT / "configs/geolifeclef_nwca_v1.json"
CFG = json.loads(CONF.read_text())
PLANT = "plant_wide-sealed.csv"
KEYS = ["UID", "SITE_ID", "UNIQUE_ID", "VISIT_NO", "PSTL_CODE"]
EFFORT = [*KEYS, "PLOT", "PLOT_NOT_SAMPLED", "DATE_COL"]
REFERENCES = {
    "independent_data_audit/sage_eval_plot_metadata": ("Latitude", "Longitude"),
    "ausplots_metadata_audit/post_cutoff_visit_geometry": ("latitude", "longitude"),
    **{
        f: ("lat", "lon")
        for f in (
            "raw/GLC25_PA_metadata_train",
            "raw/GLC25_PA_metadata_test",
            "external_overlap_audit/PA_metadata_test_glc25",
            "external_overlap_audit/PA_metadata_test_iid",
            "external_overlap_audit/PA_metadata_test_ood",
            "external_replication_e1/cohort_roles",
            "confirmation_e3/locked_cohort",
            "confirmation_e4/source_calibration_roles",
            "confirmation_e4/selected_plots",
            "confirmation_e4/neon_assessment_roles",
            "taxonomic_resolution_t1/assessment_roles",
            "neon_bridge/plot_bout_metadata_audit",
            "neon_input_followup/candidate_cells",
            "geolifeclef_transfer/neon_visits",
            "geolifeclef_transfer/ausplots_visits",
        )
    },
}


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def record(path, obj, write):
    save(path, json.dumps(obj, indent=2, allow_nan=False) + "\n", write)


def sources(fetch):
    for name, digest in CFG["files"].items():
        path = META / name
        if not path.exists() and fetch:
            META.mkdir(parents=True, exist_ok=True)
            with urlopen(CFG["epa_url"] + name.replace("-sealed", "-data"), timeout=90) as r:
                body = r.read(30_000_001)
            require(hashlib.sha256(body).hexdigest() == digest, "EPA file changed")
            with path.open("xb") as stream:
                stream.write(body)
        require(file_digest(path) == digest, "EPA archive mismatch")


def read(name, columns):
    return pd.read_csv(META / name, encoding="latin1", dtype=str, usecols=columns)


def taxonomy():
    t = read(
        "planttaxa-data.csv",
        [
            "SPECIES_NAME_ID",
            "NWCA_NAME",
            "GENUS",
            "NONVASC",
            "TAXON_LEVEL",
            "HYBRID_SP",
            "HYBRID_GENUS",
        ],
    )
    require(t.SPECIES_NAME_ID.is_unique and t.SPECIES_NAME_ID.notna().all(), "Duplicate EPA taxon")
    ok = (
        t.TAXON_LEVEL.isin(["SP", "VAR", "SSP"])
        & t.NONVASC.ne("Y")
        & t.HYBRID_SP.isna()
        & t.HYBRID_GENUS.isna()
    )
    y = t.loc[ok]
    names = y.NWCA_NAME.str.split()
    require(
        (names.str[0] == y.GENUS.str.strip().str.upper()).all()
        and y.NWCA_NAME.str.match(r"^[A-Z-]+ [A-Z-]+( |$)").all(),
        "Check species binomials",
    )
    name = names.str[:2].str.join(" ")
    codes, levels = pd.factorize(name, sort=True)
    return t, dict(zip(y.SPECIES_NAME_ID, codes, strict=True)), len(levels)


def effort():
    # Do not compute record counts per site or extract species, cover or presence.
    e = read(PLANT, EFFORT).drop_duplicates()
    require(
        set(e.PLOT) == set("12345") and set(e.PLOT_NOT_SAMPLED.dropna()) <= {"Y"},
        "Unrecognized plot code",
    )
    e["skipped"] = e.PLOT_NOT_SAMPLED.eq("Y")
    return e.groupby([*KEYS, "DATE_COL"], as_index=False).agg(
        plots=("PLOT", "nunique"), skipped=("skipped", "any")
    )


def geometry(frame):
    alt = read("vegplotloc_wide-data.csv", [*KEYS, "PLOT", "VEG_PLOT_LAT", "VEG_PLOT_LON"])
    a = alt[alt.PLOT.notna()].merge(frame[[*KEYS, "lat", "lon"]], on=KEYS, validate="many_to_one")
    require(
        len(a) == alt.PLOT.count()
        and not a.duplicated(["UID", "PLOT"]).any()
        and set(a.PLOT) == set("12345"),
        "Unmatched alternate plots",
    )
    lat, lon, y, x = [
        np.deg2rad(a[c].astype(float)) for c in ("lat", "lon", "VEG_PLOT_LAT", "VEG_PLOT_LON")
    ]
    a["radius"] = 12742000 * np.arcsin(
        np.sqrt(np.sin((y - lat) / 2) ** 2 + np.cos(y) * np.cos(lat) * np.sin((x - lon) / 2) ** 2)
    )
    bounds = a.groupby("UID").radius.agg(["max", "count", "size"])
    complete = (bounds["count"] == bounds["size"]) & (bounds["max"] <= 250)
    alt_ok = frame.UID.isin(bounds.index[complete])
    fixed = frame.PLOT_LAYOUT.eq("STANDARD") & (~frame.UID.isin(bounds.index) | alt_ok)
    return fixed | (alt_ok & frame.UID.isin(bounds.index[bounds["count"] == 5]))


def separate(frame):
    distances = []
    report = {}
    for name, cols in REFERENCES.items():
        path = ROOT / "data" / (name + ".csv")
        ref = (
            pd.read_csv(path, usecols=list(cols))[list(cols)]
            .dropna()
            .drop_duplicates()
            .to_numpy(float)
        )
        require(len(ref) > 0 and (np.abs(ref) <= [90, 180]).all(), "Invalid historical coordinates")
        tree = BallTree(np.deg2rad(ref), metric="haversine")
        km = 6371.0088 * tree.query(np.deg2rad(frame[["lat", "lon"]]), k=1)[0][:, 0]
        distances.append(km)
        report[name] = {
            "sha256": file_digest(path),
            "reference_coordinates": len(ref),
            "within_buffer": int((km <= CFG["spatial_buffer_km"]).sum()),
        }
    keep = np.min(distances, axis=0) > CFG["spatial_buffer_km"]
    for entry, d in zip(report.values(), distances, strict=True):
        entry["min_retained_km"] = float(d[keep].min())
    return frame.loc[keep].copy(), report


def screen(fetch=False, write=False):
    sources(fetch)
    s = read(
        "siteinfo-data.csv",
        [
            *KEYS,
            "STUDY",
            "DATE_COL",
            "YEAR",
            "SITESAMP",
            "EVAL_CAT",
            "LAT_ANALYS",
            "LON_ANALYS",
            "AG_ECO9",
        ],
    )
    wet = [f"WETLAND_TYPE_{i}" for i in range(1, 6)]
    v = read(
        "vegplot_wide-data.csv",
        [*KEYS, "DATE_COL", "ACTUAL_DATE", "SAMPLE_TYPE", "PLOT_LAYOUT", "FLAG", *wet],
    )
    s = s[s.SITESAMP.eq("Y")].copy()
    require(
        s.UID.is_unique
        and v.UID.is_unique
        and s.STUDY.eq("NWCA").all()
        and s.EVAL_CAT.eq("Target_Sampled").all(),
        "Site flags",
    )
    t, lookup, species = taxonomy()
    s["visit_date"] = pd.to_datetime(s.DATE_COL, format="%m/%d/%Y")
    v = v.merge(effort(), how="left", on=[*KEYS, "DATE_COL"], validate="one_to_one")
    d = s.merge(v, on=KEYS, validate="one_to_one")
    require(
        len(d) == len(s) == len(v) == 1155
        and d.visit_date.eq(pd.to_datetime(d.DATE_COL_y, format="%d-%b-%y")).all()
        and d.YEAR.eq(d.visit_date.dt.strftime("%Y")).all(),
        "Bad visit join",
    )
    d["lat"] = d.LAT_ANALYS.astype(float)
    d["lon"] = d.LON_ANALYS.astype(float)
    require(d.lat.between(24, 50).all() and d.lon.between(-125, -66).all(), "Outside CONUS")
    d["footprint_ok"] = geometry(d)
    d = d.loc[d.VISIT_NO.eq("1")].copy()
    require(
        d.UNIQUE_ID.is_unique and d.SITE_ID.is_unique and len(d) == s.UNIQUE_ID.nunique(),
        "Repeated site",
    )
    sizes = {"sampled_visits": len(s), "first_visits": len(d)}
    checks = {
        "all_five_sampled": d.plots.eq(5)
        & d.skipped.eq(False)
        & d[wet].notna().all(axis=1)
        & d.FLAG.isna()
        & d.SAMPLE_TYPE.eq("VEGPLOT"),
        "visit_day_consistent": d.ACTUAL_DATE.isna()
        | d.visit_date.eq(pd.to_datetime(d.ACTUAL_DATE, format="%m/%d/%Y")),
        "geometry_checked": d.footprint_ok,
    }
    for key, mask in checks.items():
        d = d[mask.loc[d.index]]
        sizes[key] = len(d)
    eligible, prior = separate(d)
    sizes["spatially_eligible"] = len(eligible)
    eligible = eligible.sort_values("UID").reset_index(drop=True)
    eligible["visit_date"] = eligible.visit_date.dt.strftime("%Y-%m-%d")
    table = eligible[["UID", "UNIQUE_ID", "visit_date", "lat", "lon", "PLOT_LAYOUT", "AG_ECO9"]]
    require(not table.duplicated(["lat", "lon"]).any(), "Duplicate location")
    content = table.to_csv(index=False)
    save(BASE / "eligible.csv", content, write)
    receipt = {
        "study": CFG["study"],
        "outcomes_read": False,
        "config_sha256": file_digest(CONF),
        "site_counts": sizes,
        "public_taxonomy": {
            "taxon_ids": len(t),
            "retained_ids": len(lookup),
            "vascular_binomials": species,
        },
        "layouts": table.PLOT_LAYOUT.value_counts().to_dict(),
        "visits_by_year": table.visit_date.str[:4].value_counts().to_dict(),
        "spatial_buffer_km": CFG["spatial_buffer_km"],
        "prior": prior,
        "eligible_sha256": sha(content),
    }
    record(OUT / "screen_v1.json", receipt, write)
    return table, receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    print(screen(args.fetch, args.write)[1]["site_counts"])
