"""Create the training-only NWCA bundle. Test outcomes require a validated prediction seal."""

import argparse
import csv
import json
from collections import Counter

import numpy as np
import pandas as pd

from build_geolifeclef_fewshot import FIELD_PACKAGES, approved_inputs, field_package
from cache_geolifeclef_nwca import CACHE
from freeze_geolifeclef_nwca import LOCK, PROTOCOL
from prepare_geolifeclef_neon_area import save
from run_geolifeclef_nwca import allocations, read_nwca
from screen_geolifeclef_nwca import (
    BASE,
    CFG,
    CONF,
    META,
    OUT,
    PLANT,
    ROOT,
    file_digest,
    record,
    require,
    taxonomy,
)

ACCOUNT = "nmavros"
FOLDER = BASE / "input"
ARRAY = FOLDER / "nwca_train_v1.npz"
RECEIPT = OUT / "adaptation_v1.json"
STAGE3 = (
    ROOT
    / "data/geolifeclef_distillation_scale_v1/source_kaggle_output/source_distillation_encoders.pt"
)
SEAL = OUT / "prediction_lock_v1.json"
NOTICE = """US Environmental Protection Agency, NWCA 2021, National Aquatic Resource Surveys.
https://www.epa.gov/national-aquatic-resource-surveys/data-national-aquatic-resource-surveys
Derived training-only plot membership. We acknowledge the EPA, states, Tribes
and other partners who collected, processed and verified the observations.
Contains modified Copernicus Sentinel data (2021-2022) via Microsoft Planetary Computer.
Cloud-screened research image crops. No site names, taxon names or test inventories.
"""


def roles():
    lock = json.loads(LOCK.read_text())
    require(
        lock["planning"]["admitted"]
        and lock["config_sha256"] == file_digest(CONF)
        and lock["protocol_sha256"] == file_digest(PROTOCOL)
        and lock["manifest_sha256"] == file_digest(BASE / "roles.csv")
        and lock["screen_sha256"] == file_digest(OUT / "screen_v1.json"),
        "Invalid role lock",
    )
    d = pd.read_csv(BASE / "roles.csv", dtype={"UID": str})
    require(
        d.UID.is_unique
        and set(d.role) == {"adaptation", "test"}
        and d.groupby("group").role.nunique().max() == 1,
        "Bad geographic split",
    )
    return d, lock


def cover(value):
    v = value.strip().upper()
    if v in ("", "NA", "NULL"):
        return None
    if v in ("T", "TR", "TRACE", "+", "<1", "<1%"):
        return True
    c = float(v)
    require(0 <= c <= 100, "Invalid EPA cover")
    return c > 0


def selected_rows(path, allowed):
    # UID is first. Discard all other lines before decoding any of their fields.
    keys = {str(uid).encode("ascii") for uid in allowed}
    with path.open("rb") as stream:
        header = next(stream).decode("latin1").strip().split(",")
        require(header[0] == "UID", "Unknown identifier column")
        fields = [
            header.index(k) for k in ("UID", "PLOT", "PLOT_NOT_SAMPLED", "SPECIES_NAME_ID", "COVER")
        ]
        for line in stream:
            if line.partition(b",")[0].strip(b'"') not in keys:
                continue
            row = next(csv.reader([line.decode("latin1")], strict=True))
            require(len(row) == len(header), "Incomplete plant row")
            yield tuple(row[j].strip() for j in fields)


def inventories(uids, rows, valid, lookup, n):
    index = {uid: i for i, uid in enumerate(uids)}
    counts = Counter()
    bits = np.zeros((len(index), n), dtype=np.uint8)
    effort = np.zeros(len(index), np.uint8)
    for uid, plot, skipped, code, value in rows:
        require(uid in index and plot in set("12345") and not skipped, "Invalid plot or role")
        i = index[uid]
        mask = 1 << (int(plot) - 1)
        effort[i] |= mask
        positive = cover(value)
        if positive is None:
            counts["missing_cover"] += 1
        elif not positive:
            counts["zero_cover"] += 1
        elif code not in lookup:
            counts["unresolved_or_excluded_positive"] += 1
            if code and code not in valid:
                counts["unmatched_taxon_positive"] += 1
        else:
            counts["resolved_positive_rows"] += 1
            bits[i, lookup[code]] |= mask
    require(
        len(index) == len(uids) and (effort == 31).all(),
        "Expected five sampled plots at every site",
    )
    counts["empty_five_plot_sites"] = int((~bits.any(1)).sum())
    counts["distinct_site_species"] = int((bits != 0).sum())
    counts["distinct_species"] = int(bits.any(0).sum())
    counts["distinct_plot_species"] = int(sum(np.count_nonzero(bits & (1 << i)) for i in range(5)))
    return bits, dict(sorted(counts.items()))


def read_role(role):
    d, _ = roles()
    require(role in ("adaptation", "test"), "Unknown role")
    if role == "test":
        seal = json.loads(SEAL.read_text())
        require(
            seal["cohort_sha256"] == file_digest(LOCK)
            and seal["fits"] == 100
            and seal["predictions_sha256"] == file_digest(BASE / "locked_predictions.npz"),
            "No fixed predictions",
        )
    for name in [PLANT, "planttaxa-data.csv"]:
        require(file_digest(META / name) == CFG["files"][name], "EPA file changed")
    t, lookup, n = taxonomy()
    uids = d.loc[d.role.eq(role), "UID"].tolist()
    return inventories(uids, selected_rows(META / PLANT, uids), set(t.SPECIES_NAME_ID), lookup, n)


def four_plots(bits, seed):
    rng = np.random.default_rng(seed)
    order = np.stack([rng.permutation(5)[:4] for _ in bits])
    chosen = np.zeros_like(bits)
    for j in range(4):
        chosen |= (((bits >> order[:, j, None]) & 1) << j).astype(np.uint8)
    return chosen


def store_npz(path, arrays, write):
    if write and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
    with np.load(path, allow_pickle=False) as archive:
        require(set(archive.files) == set(arrays), "Extra arrays")
        for key, x in arrays.items():
            np.testing.assert_array_equal(x, archive[key], strict=True)


def prepare(write=False):
    d, lock = roles()
    original, _, model = approved_inputs(ACCOUNT)
    _, policy, *_ = field_package(original, package=FIELD_PACKAGES[ACCOUNT])
    require(
        file_digest(STAGE3) == original["checkpoint_sha256"]
        and CFG["optimizer_seed"] == original["seeds"][0],
        "Source contract",
    )
    membership, stats = read_role("adaptation")
    chosen = four_plots(membership, CFG["subplot_seed"])
    ids = np.flatnonzero(chosen.any(0))
    chips = []
    for row in d.itertuples(index=False):
        path = CACHE / (row.cache_key + ".npy")
        require(file_digest(path) == row.image_sha256, "Unexpected chip")
        chips.append(np.load(path, allow_pickle=False))
    store_npz(
        ARRAY,
        dict(
            images=np.stack(chips),
            group=d.group.to_numpy(np.int32),
            adapt=d.role.eq("adaptation").to_numpy(),
            training_bits=chosen[:, ids],
        ),
        write,
    )
    save(FOLDER / "attribution.txt", NOTICE, write)
    plan = {k: v for k, v in CFG.items() if k not in ("files", "epa_url")}
    plan.update(
        {k: lock[k] for k in ["config_sha256", "protocol_sha256", "adaptation_sites", "test_sites"]}
    )
    plan.update(
        inventory=policy["inventory"],
        fit=policy["fit"],
        array_sha256=file_digest(ARRAY),
        checkpoint_sha256=original["checkpoint_sha256"],
        cohort_sha256=file_digest(LOCK),
    )
    raw, g, a, b = read_nwca(ARRAY, plan)
    jobs, k, sha = allocations(g, a, b, plan)
    plan.update(fixed_k=k, design_sha256=sha)
    require(len(jobs) == 100 and k >= 1 and len(ids) > 0, "Incomplete allocation set")
    summary = {
        "study": CFG["study"],
        "cohort_sha256": file_digest(LOCK),
        "test_inventory_accessed": False,
        "adaptation_audit": stats,
        "adaptation_taxa_four_plots": len(ids),
        "fixed_k": k,
        "design_sha256": sha,
        "array_sha256": plan["array_sha256"],
        "checkpoint_sha256": plan["checkpoint_sha256"],
        "allocated_fits": len(jobs),
    }
    for arm in ["wide", "dense"]:
        sets = [j for key, j in jobs.items() if key.endswith(arm)]
        summary[arm] = {
            "minimum_eligible_taxa": min(len(j[3]) for j in sets),
            "mean_eligible_taxa": float(np.mean([len(j[3]) for j in sets])),
            "mean_empty_selected_sites": float(np.mean([(~j[2].any(1)).sum() for j in sets])),
        }
    record(RECEIPT, summary, write)
    return plan, model, d, raw, g, a, b, ids, jobs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    prepare(p.parse_args().write)
    print(RECEIPT.read_text())
