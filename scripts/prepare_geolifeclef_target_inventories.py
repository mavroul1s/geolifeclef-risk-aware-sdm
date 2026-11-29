"""Read only frozen field visits and encode confirmed, unresolved plant records."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import re
from pathlib import Path
import tempfile
import time
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from audit_ausplots_voucher_metadata import BARCODE, DATE, ENDPOINT, SITE, UNCERTAIN, VISIT
from audit_geolifeclef_transfer_cohorts import (
    NEON_CONFIG, NEON_MANIFEST_2023, NEON_PROJECTION_2023, RELEASE, list_neon_files,
)
from cache_geolifeclef_transfer_cohort import atomic_json
from geolifeclef.neon_assessment import selected_csv_rows
from geolifeclef.neon_survey import EXPECTED_SUBPLOTS, full_plot_completeness
from prepare_geolifeclef_target_inputs import COHORTS, DATA, OUT, ROOT, TARGET, digest, metadata


POLICY = ROOT / "configs" / "geolifeclef_target_transfer_v1.json"
NEON_TOKEN_FILE = Path.home() / "API Keys/NEON/default/neon_api_key"
APC = DATA / "apc_2026-11-15.parquet"
APC_SHA256 = "1b62c05860ab5f74b06609f1a2348239d51eb661a14cb038e5efb133608bc044"
AUS_FIELDS = (SITE, VISIT, BARCODE, DATE, UNCERTAIN)
AUS_LABEL_FIELDS = (*AUS_FIELDS, "standardised_scientific_name", "genus_species", "herbarium_determination")
NEON_ID_FIELDS = ("siteID", "plotID", "boutNumber", "endDate")
NEON_RECORD_FIELDS = ("subplotID", "samplingImpractical", "biophysicalCriteria")
NEON_LABEL_FIELDS = (*NEON_ID_FIELDS, *NEON_RECORD_FIELDS, "taxonID", "scientificName", "taxonRank",
                     "divDataType", "targetTaxaPresent", "identificationQualifier", "dataQF")
RANKS = {"species", "subspecies", "sub-species", "variety", "form"}
YES = {"yes", "y", "true", "1"}
UNSPECIFIED = {"aff", "cf", "genus", "indet", "none", "sp", "spp", "taxon", "unknown", "unidentified", "x"}
LATIN = re.compile(r"[a-z][a-z-]+")


def name_parts(value):
    words = (value or "").strip().casefold().split()
    if not words or not LATIN.fullmatch(words[0]) or words[0] in UNSPECIFIED:
        return None, None
    if len(words) < 2 or not LATIN.fullmatch(words[1]) or words[1] in UNSPECIFIED:
        return words[0], None
    return words[0], " ".join(words[:2])


@dataclass
class Inventory:
    positive: set = field(default_factory=set)
    genera: set = field(default_factory=set)
    unresolved: int = 0
    broad_unknown: bool = False

    def add(self, species, compatible_genus):
        if species is not None:
            self.positive.add(species)
        else:
            self.unresolved += 1
            if compatible_genus is None:
                self.broad_unknown = True
            else:
                self.genera.add(compatible_genus)


def picked_inputs(role):
    directory = TARGET / f"{role}_input"
    lock = json.loads((directory / "manifest.json").read_text())
    if (lock["role"] != role or lock["target_policy_sha256"] != digest(POLICY)
            or lock["species_outcome_fields_decoded"]):
        raise ValueError("Inventory access requires the matching outcome-blind manifest")
    selected = {}
    for cohort in COHORTS:
        file = directory / f"{cohort}.csv"
        info = lock["cohorts"][cohort]
        if (digest(file) != info["private_input_manifest_sha256"]
                or digest(DATA / f"{cohort}_visits.csv") != info["candidate_metadata_sha256"]):
            raise ValueError("A frozen visit selection or source metadata file changed")
        rows = pd.read_csv(file, dtype={"visit": str, "station": str, "location": str})
        allowed = set(metadata(cohort, role)[["station", "location", "visit"]].astype(str)
                      .itertuples(index=False, name=None))
        actual = set(rows[["station", "location", "visit"]].itertuples(index=False, name=None))
        if len(actual) != len(rows) or not actual <= allowed or not rows.role.eq(role).all():
            raise ValueError("An inventory request crosses its authorized visit roles")
        selected[cohort] = rows
    return directory, selected


def receive(request, cap, timeout):
    for attempt in range(3):
        try:
            with urlopen(request, timeout=timeout) as response:
                return response.read(cap + 1), response.headers.get("Content-Range", "")
        except OSError as error:
            if attempt == 2 or isinstance(error, HTTPError) and error.code not in {429, 500, 502, 503, 504}:
                raise
            time.sleep(1 + attempt)


def read_vouchers(visit_ids):
    query = urlencode({VISIT: f"in.({','.join(map(str, visit_ids))})",
                       "select": ",".join(AUS_LABEL_FIELDS),
                       "order": ",".join([VISIT, BARCODE]), "limit": 10000})
    request = Request(f"{ENDPOINT}/veg_voucher?{query}",
                      headers={"Accept": "application/json", "Prefer": "count=exact"})
    raw, content_range = receive(request, 4 * 1024**2, 35)
    if len(raw) > 4 * 1024**2:
        raise ValueError("Australian voucher projection exceeds its byte cap")
    rows = json.loads(raw)
    if (not isinstance(rows, list) or not rows or content_range != f"0-{len(rows) - 1}/{len(rows)}"
            or any(set(r) != set(AUS_LABEL_FIELDS) or r[VISIT] not in visit_ids for r in rows)):
        raise ValueError("Australian voucher response differs from the selected projection")
    return rows, hashlib.sha256(raw).hexdigest()


def exact_apc_species(path):
    if digest(path) != APC_SHA256:
        raise ValueError("The Australian Plant Census reference changed")
    columns = ["taxonRank", "taxonomicStatus", "proParte", "acceptedNameUsage", "scientificName", "canonicalName"]
    frame = pd.read_parquet(path, columns=columns).fillna("")
    species = frame.loc[frame.taxonRank.str.casefold().eq("species")]
    accepted = defaultdict(set)
    for row in species.loc[species.taxonomicStatus.eq("accepted")].itertuples(index=False):
        name = " ".join(row.canonicalName.casefold().split())
        if name and name == name_parts(name)[1]:
            accepted[row.scientificName].add(name)
    resolved_status = {"accepted", "heterotypic synonym", "homotypic synonym", "nomenclatural synonym", "taxonomic synonym"}
    aliases, ambiguous = defaultdict(set), set()
    for row in species.itertuples(index=False):
        names = {" ".join(name.casefold().split()) for name in (row.canonicalName, row.scientificName)} - {""}
        targets = accepted[row.acceptedNameUsage]
        if row.taxonomicStatus not in resolved_status or str(row.proParte).casefold() in YES or len(targets) != 1:
            ambiguous.update(names)
        else:
            for name in names:
                aliases[name].update(targets)
    return {name: next(iter(keys)) for name, keys in aliases.items()
            if len(keys) == 1 and name not in ambiguous}


def ausplots_inventories(selected):
    apc = exact_apc_species(APC)
    visits = {int(r.visit): r for r in selected.itertuples(index=False)}
    cached = {visit: [] for visit in visits}
    for projection in (DATA / "ausplots_projections" / "veg_voucher").glob("*.json"):
        for row in json.loads(projection.read_text())["rows"]:
            if row[VISIT] in cached:
                cached[row[VISIT]].append(tuple(row[key] for key in AUS_FIELDS))
    if any(not values for values in cached.values()):
        raise ValueError("A selected Australian visit has no verified voucher metadata")
    actual, inventories, hashes = defaultdict(list), {r.location_key: Inventory() for r in visits.values()}, []
    standardized_only = set()
    resolved_vouchers = Counter()
    ordered = sorted(visits)
    pages = [ordered[i:i + 20] for i in range(0, len(ordered), 20)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for rows, fingerprint in pool.map(read_vouchers, pages):
            hashes.append(fingerprint)
            for row in rows:
                visit = visits[row[VISIT]]
                if str(row[SITE]) != visit.location or (row[DATE] or "")[:10] != visit.visit_date:
                    raise ValueError("A voucher belongs to an unexpected site or date")
                actual[row[VISIT]].append(tuple(row[key] for key in AUS_FIELDS))
                raw_standardized = row["standardised_scientific_name"] or ""
                raw_species = row["genus_species"] or ""
                genus, species = name_parts(raw_species)
                _, standardized = name_parts(raw_standardized)
                clear = row[UNCERTAIN] is False
                if clear and species and species == standardized:
                    standardized_only.add(visit.location_key)
                    resolved_vouchers["tern_standardized"] += 1
                    resolved = apc.get(species, species)
                elif clear and not raw_species.strip() and not raw_standardized.strip():
                    raw_herbarium = " ".join((row["herbarium_determination"] or "").casefold().split())
                    resolved = apc.get(raw_herbarium)
                    if resolved is not None:
                        resolved_vouchers["exact_apc_herbarium"] += 1
                else:
                    resolved = None
                inventories[visit.location_key].add(resolved, genus if clear and not species else None)
    if any(Counter(cached[key]) != Counter(actual[key]) for key in cached):
        raise ValueError("Australian voucher identities or quality flags changed since metadata screening")
    return inventories, {"public_projection_pages": len(hashes), "projection_sha256": hashes,
                         "voucher_metadata_matches_frozen_screen": True,
                         "apc_reference_sha256": APC_SHA256, "apc_exact_aliases": len(apc),
                         "visits_with_tern_standardized_species": len(standardized_only),
                         "resolved_vouchers_by_method": dict(resolved_vouchers)}


def neon_files(selected):
    identity = defaultdict(dict)
    for row in selected.itertuples(index=False):
        year, bout = row.visit.split(":")
        identity[int(year), row.station][row.location] = (bout, row.location_key, row.visit_date)
    dictionary = json.loads(NEON_CONFIG.read_text())
    prior = {r["source_name"]: r for r in json.loads(NEON_PROJECTION_2023.read_text())["files"]}
    product = ROOT / "data" / "neon_confirmation_feasibility" / "plant_product.json"
    sites = {r["siteCode"] for r in json.loads(product.read_text())["data"]["siteCodes"]}
    found, manifest_hashes = [], {}
    for year in sorted({year for year, _ in identity}):
        path = NEON_MANIFEST_2023 if year == 2023 else DATA / f"neon_manifest_{year}.json"
        manifest_hashes[str(year)] = digest(path)
        for entry in list_neon_files(json.loads(path.read_text()), year, sites, dictionary["allowed_tables"]):
            wanted = identity.get((year, entry["site"]))
            if not wanted:
                continue
            previous = prior.get(entry["name"])
            if previous:
                projection = ROOT / previous["metadata_file"]
                if (previous["source_MD5_verified"] != entry["md5"]
                        or digest(projection) != previous["metadata_sha256"]):
                    raise ValueError("The prior NEON metadata file changed")
            else:
                projection = DATA / "neon_projections" / f"{entry['md5']}.csv"
            frame = pd.read_csv(projection, dtype=str, keep_default_na=False, usecols=NEON_ID_FIELDS)
            plots = {}
            for row in frame.itertuples(index=False):
                if row.plotID in wanted and wanted[row.plotID][0] == row.boutNumber:
                    if row.siteID != entry["site"] or not row.endDate.startswith(f"{year}-"):
                        raise ValueError("An outcome file contains ambiguous plot, bout or date identity")
                    plots[row.plotID] = wanted[row.plotID]
            if plots:
                found.append({**entry, "year": year, "plots": plots})
    return found, manifest_hashes


def refresh_neon_links(files, token_file):
    token = token_file.read_text().strip()
    if not token:
        raise ValueError("NEON catalogue token is empty")
    by_year = defaultdict(list)
    for entry in files:
        by_year[entry["year"]].append(entry)
    fields = ("name", "site", "month", "table", "size", "md5")
    for year, expected in sorted(by_year.items()):
        sites = sorted({entry["site"] for entry in expected})
        tables = sorted({entry["table"] for entry in expected})
        query = {"productCode": "DP1.10058.001", "siteCodes": sites, "release": RELEASE,
                 "startDateMonth": f"{year}-01", "endDateMonth": f"{year}-12", "package": "basic",
                 "includeProvisional": False}
        request = Request("https://data.neonscience.org/api/v0/data/query", data=json.dumps(query).encode(),
                          headers={"X-API-Token": token, "Accept": "application/json",
                                   "Content-Type": "application/json"})
        raw, _ = receive(request, 10_000_000, 35)
        if len(raw) > 10_000_000:
            raise ValueError("NEON catalogue exceeded its expected size")
        found = defaultdict(list)
        for entry in list_neon_files(json.loads(raw), year, sites, tables):
            found[tuple(entry[key] for key in fields)].append(entry["url"])
        for entry in expected:
            urls = found[tuple(entry[key] for key in fields)]
            if len(urls) != 1:
                raise ValueError("A renewed NEON entry differs from its pinned published file")
            yield {**entry, "url": urls[0]}


def read_neon(entry):
    url = urlsplit(entry["url"])
    if url.scheme != "https" or url.hostname != "storage.googleapis.com" or not 0 < entry["size"] <= 2_000_000:
        raise ValueError("The published NEON file differs from its expected source")
    raw, _ = receive(entry["url"], entry["size"], 45)
    if len(raw) != entry["size"] or hashlib.md5(raw).hexdigest() != entry["md5"]:
        raise ValueError("The published NEON file failed its size or MD5 check")
    selected = {plot: visit[0] for plot, visit in entry["plots"].items()}
    rows = list(selected_csv_rows(raw, selected, NEON_LABEL_FIELDS))
    return entry, rows


def add_neon_record(row, table, inventory):
    if table == "div_1m2Data" and row.get("divDataType", "").casefold() != "plantspecies":
        return
    present = row["targetTaxaPresent"].strip().casefold()
    code = row["taxonID"].strip()
    if not code and present in {"", "no", "n", "false", "0"}:
        return
    genus, species = name_parts(row["scientificName"])
    rank = row["taxonRank"].strip().casefold()
    quality = row.get("dataQF", "").strip() in {"", "0", "0.0"}
    unqualified = row["identificationQualifier"].strip().casefold() in {"", "na", "none", "no qualifier"}
    resolved = bool(code and present in YES and quality and unqualified and rank in RANKS)
    compatible_genus = genus if unqualified and quality and rank == "genus" and present in YES else None
    inventory.add(species if resolved else None, compatible_genus)


def neon_inventories(selected, token_file=NEON_TOKEN_FILE):
    files, manifest_hashes = neon_files(selected)
    if not files or sum(f["size"] for f in files) > 330_000_000:
        raise ValueError("The selected NEON files exceed their verified source scope")
    inventories = {key: Inventory() for key in selected.location_key}
    metadata_rows, dates = defaultdict(list), defaultdict(set)
    files_with_quality_column = 0
    with ThreadPoolExecutor(max_workers=3) as pool:
        for entry, rows in pool.map(read_neon, list(refresh_neon_links(files, token_file))):
            files_with_quality_column += any("dataQF" in row for row in rows)
            for row in rows:
                _, key, visit_date = entry["plots"][row["plotID"]]
                if row["siteID"] != entry["site"] or row["endDate"][:10] > visit_date:
                    raise ValueError("A decoded NEON record differs from its frozen visit")
                dates[key].add(row["endDate"][:10])
                table = entry["table"]
                metadata_rows[key].append({**{name: row[name] for name in NEON_RECORD_FIELDS}, "table": table})
                nested = EXPECTED_SUBPLOTS["1m2"] if table == "div_1m2Data" else (
                    EXPECTED_SUBPLOTS["10m2"] | EXPECTED_SUBPLOTS["100m2"])
                if row["subplotID"] in nested:
                    add_neon_record(row, table, inventories[key])
    for visit in selected.itertuples(index=False):
        key = visit.location_key
        if (not dates[key] or max(dates[key]) != visit.visit_date
                or not full_plot_completeness(metadata_rows[key])["full_plot_eligible"]):
            raise ValueError("The decoded NEON visit does not reproduce the nested plot screen")
    return inventories, {"public_files_md5_verified": len(files), "raw_files_retained": False,
                         "refreshed_links_match_pinned_release": True,
                         "files_with_record_quality_column": files_with_quality_column,
                         "private_file_manifest_sha256_by_year": manifest_hashes,
                         "neon_nested_plot_checks_reproduced": True}


def encode(folder, cohort, selected, inventories):
    active = selected.loc[[bool(inventories[key].positive) for key in selected.location_key]].copy()
    if active.empty:
        raise ValueError("No selected plot has a confirmed species")
    species = sorted(set().union(*(inventories[key].positive for key in active.location_key)))
    index = {species: i for i, species in enumerate(species)}
    genera = np.array([value.split()[0] for value in species])
    images = []
    confirmed = np.zeros((len(active), len(species)), dtype=bool)
    unresolved = np.zeros_like(confirmed)
    for i, visit in enumerate(active.itertuples(index=False)):
        path = ROOT / visit.image_file
        if digest(path) != visit.image_sha256:
            raise ValueError("A frozen target image changed")
        images.append(np.load(path, allow_pickle=False))
        record = inventories[visit.location_key]
        confirmed[i, [index[name] for name in record.positive]] = True
        unresolved[i] = record.broad_unknown or np.isin(genera, list(record.genera))
    output = folder / f"{cohort}.npz"
    np.savez_compressed(output, imagery=np.stack(images), confirmed=confirmed,
                        unresolved_compatible=unresolved & ~confirmed,
                        fold=active.fold.to_numpy(dtype=np.int16),
                        group=pd.factorize(active.spatial_group, sort=True)[0].astype(np.int16),
                        provider=active.image_provider.eq("planetary_computer").to_numpy(dtype=np.uint8))
    return {"selected_visits": len(selected), "scorable_visits": len(active),
            "empty_confirmed_lists": len(selected) - len(active),
            "scorable_groups": int(active.spatial_group.nunique()),
            "scorable_per_fold": {str(k): int(v) for k, v in active.fold.value_counts().sort_index().items()},
            "confirmed_species": len(species), "confirmed_species_occurrences": int(confirmed.sum()),
            "unresolved_records": sum(record.unresolved for record in inventories.values()),
            "visits_with_unresolved_records": sum(bool(record.unresolved) for record in inventories.values()),
            "visits_with_broad_unknowns": sum(record.broad_unknown for record in inventories.values()),
            "derived_arrays_sha256": digest(output)}


def main(role):
    if role == "assessment":
        development = OUT / "target_development_v1.json"
        if not development.is_file():
            raise ValueError("Assessment access requires the documented development precision check")
        checked = json.loads(development.read_text())
        if (checked["status"] != "passed" or checked["role"] != "development"
                or checked["policy_sha256"] != digest(POLICY)
                or any("development_precision" not in checked["cohorts"][cohort] for cohort in COHORTS)):
            raise ValueError("Development evidence does not match the assessment configuration")
    directory, selected = picked_inputs(role)
    output = TARGET / f"{role}_inventory"
    if output.exists():
        raise FileExistsError(output)
    report = {"role": role, "assessment_outcomes_opened": role == "assessment", "cohorts": {},
              "inventory_policy_sha256": digest(POLICY), "inventory_code_sha256": digest(Path(__file__)),
              "frozen_input_sha256": digest(directory / "manifest.json"),
              "started_utc": datetime.now(timezone.utc).isoformat()}
    with tempfile.TemporaryDirectory(prefix=".inventory-", dir=TARGET) as temporary:
        staging = Path(temporary) / output.name
        staging.mkdir()
        try:
            for cohort, parser in (("ausplots", ausplots_inventories), ("neon", neon_inventories)):
                inventories, source = parser(selected[cohort])
                report["cohorts"][cohort] = {**encode(staging, cohort, selected[cohort], inventories), **source}
        except Exception as error:
            report["status"] = "failed"
            report["failure_kind"] = type(error).__name__
            fingerprint = hashlib.sha256(report["started_utc"].encode()).hexdigest()[:12]
            atomic_json(OUT / f"{role}_inventory_failed_{fingerprint}.json", report)
            raise
        report["status"] = "passed"
        atomic_json(staging / "manifest.json", report)
        staging.rename(output)
    with (OUT / f"{role}_inventory_v1.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("development", "assessment"))
    main(parser.parse_args().role)
