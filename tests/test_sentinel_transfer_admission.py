import pandas as pd

import freeze_geolifeclef_transfer_assessment as assessment
import prepare_geolifeclef_target_inventories as inventories


def test_neon_basic_table_can_confirm_species_without_optional_quality_flag():
    record = {"taxonID": "PLANT1", "targetTaxaPresent": "Y", "divDataType": "plantSpecies",
              "taxonRank": "species", "scientificName": "Plantus exemplaris", "identificationQualifier": ""}
    inventory = inventories.Inventory()

    inventories.add_neon_record(record, "div_1m2Data", inventory)
    inventories.add_neon_record({**record, "dataQF": "1", "scientificName": "Plantus dubius"},
                                "div_1m2Data", inventory)

    assert inventory.positive == {"plantus exemplaris"}
    assert inventory.unresolved == 1


def test_apc_alias_requires_one_accepted_species_and_no_misapplication(monkeypatch):
    frame = pd.DataFrame([
        ("Species", "accepted", False, "Plantus exemplar L.", "Plantus exemplar L.", "Plantus exemplar"),
        ("Species", "nomenclatural synonym", False, "Plantus exemplar L.", "Oldus exemplar A.", "Oldus exemplar"),
        ("Species", "misapplied", False, "Plantus exemplar L.", "Oldus exemplar B.", "Oldus exemplar"),
        ("Species", "nomenclatural synonym", True, "Plantus exemplar L.", "Oldus incertus", "Oldus incertus"),
    ], columns=["taxonRank", "taxonomicStatus", "proParte", "acceptedNameUsage", "scientificName", "canonicalName"])
    monkeypatch.setattr(inventories.pd, "read_parquet", lambda path, columns: frame[columns])
    monkeypatch.setattr(inventories, "digest", lambda path: inventories.APC_SHA256)

    names = inventories.exact_apc_species("pinned.parquet")

    assert names["oldus exemplar a."] == "plantus exemplar"
    assert "oldus exemplar" not in names
    assert "oldus incertus" not in names


def test_assessment_excludes_transitive_connections_to_prior_groups(monkeypatch):
    columns = ["station", "location", "lat", "lon"]
    prior = pd.DataFrame([("PRIOR", "prior", 0, 0)], columns=columns)
    prospective = pd.DataFrame([
        ("A", "a", 0, .15), ("B", "b", 0, .30), ("C", "c", 0, .60), ("D", "d", 0, 1.00),
    ], columns=columns)
    ready = prospective.assign(location_key=["a", "b", "c", "d"], spatial_group=["ab", "ab", "c", "d"],
                               nearest_source_km=100, image_provider="planetary_computer", pixel_mean_lag_days=4)
    monkeypatch.setattr(assessment, "metadata", lambda cohort, role: prior if role == "development" else prospective)
    monkeypatch.setattr(assessment, "cohort_snapshot", lambda cohort, role: (ready, {
        "candidate_locations": 4, "candidate_metadata_sha256": "metadata"}))

    selected, report = assessment.separated("neon", {"folds": 2, "minimum_assessed_plots": 2,
                                                       "minimum_assessed_groups": 2})

    assert set(selected.location) == {"c", "d"}
    assert min(report["minimum_to_prior_eligible_visit_km"], report["minimum_between_folds_km"]) > 20
