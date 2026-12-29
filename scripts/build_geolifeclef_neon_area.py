"""Package and retrieve the private Experiment 3 notebook. No submission on build."""

import argparse
import hashlib
import json
from datetime import datetime, timezone

import nbformat
import numpy as np
from build_geolifeclef_fewshot import (
    FIELD_PACKAGES,
    approved_inputs,
    collect,
    field_package,
    select,
    source,
)
from prepare_geolifeclef_neon_area import ARRAY, BASE, RECEIPT, ROOT, STUDY, save
from run_geolifeclef_neon_area import arrays, check_bits, design_hash, designs
from run_geolifeclef_sampling import OUTPUT, checked, file_digest, require
from stage_geolifeclef_neon_area import ACCOUNT, CONFIG, DATASET, KERNEL, client, private_dataset

PROTOCOL = ROOT / f"docs/{STUDY}.md"
NB = ROOT / f"notebooks/{STUDY}.ipynb"
BUNDLE = BASE / "field_kaggle"
LIMITS = {"neon_area_ranks.npz": 4 * 1024**2, "neon_area_report.json": 256 * 1024}
DESIGN_SHA = "cb6ea6eb96dd555807ab5aa1104ae3c2b15cb433ce4038a6d2237510ef4637e1"


def prepare():
    cfg = json.loads(CONFIG.read_text())
    receipt = checked(RECEIPT, cfg["reconstruction_sha256"])
    old = checked(
        ROOT / "results/geolifeclef_sampling_transfer/field_v1.json", cfg["reference_2b_sha256"]
    )
    prior = checked(OUTPUT / "field_v1.json", old["reference_sha256"])
    reference, ds, model = approved_inputs(ACCOUNT)
    pkg = FIELD_PACKAGES[ACCOUNT]
    inputs, policy, *_ = field_package(reference, package=pkg)
    plan = {
        **cfg,
        "base_seeds": prior["config"]["base_seeds"],
        "k": prior["cohorts"]["neon"]["k_by_fold"],
        "protocol_sha256": file_digest(PROTOCOL),
        "config_sha256": file_digest(CONFIG),
        "design_sha256": DESIGN_SHA,
    }
    for key in ("inputs_sha256", "target_policy_sha256", "checkpoint_sha256"):
        plan[key] = reference[key]
    for key in ("membership_sha256", "membership_file_sha256", "historical_array_sha256"):
        plan[key] = receipt[key]
    require(
        receipt["different_full_plot_lists"] == 0
        and receipt["complete_parent_units"] == 2000
        and file_digest(ARRAY) == plan["membership_file_sha256"]
        and plan["historical_array_sha256"] == inputs["cohorts"]["neon"]["array_sha256"]
        and len(plan["base_seeds"]) == 20
        and plan["optimizer_seed"] == reference["seeds"][0],
        "Admission failed",
    )
    raw, y, _, fold, group, _ = arrays(pkg / "neon.npz", plan["historical_array_sha256"], 5)
    bits = np.load(ARRAY, allow_pickle=False)
    check_bits(bits, y, plan)
    splits = list(designs(bits, group, fold, plan, policy))
    require(len(splits) == 200 and design_hash(splits) == DESIGN_SHA, "Unplanned design")
    metadata = {
        "id": KERNEL,
        "title": "Glc25 3 Neon Area V1 20261229",
        "code_file": "neon_area.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "competition_sources": [],
        "kernel_sources": [model],
        "dataset_sources": [ds, DATASET],
    }
    return plan, metadata, policy, raw, y, fold, group, bits, splits


def program(plan):
    previous = source({}, "").split("def decode_prototypes(")[0]
    sampling = (ROOT / "scripts/run_geolifeclef_sampling.py").read_text()
    runner = (ROOT / "scripts/run_geolifeclef_neon_area.py").read_text()
    return (
        "\n\n".join(
            [
                previous,
                select(sampling, ("require",)),
                runner[runner.index("def pairs_for_fold(") :],
                f"area_run({plan!r})",
            ]
        )
        + "\n"
    )


def build():
    plan, meta, *_ = prepare()
    code = program(plan)
    compile(code, "<Area>", "exec")
    cell = nbformat.v4.new_code_cell(code, id="matched-neon-area")
    nb = nbformat.v4.new_notebook(
        cells=[cell],
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
    )
    nbformat.validate(nb)
    contract = {
        "notebook": KERNEL,
        "metadata": meta,
        "config_sha256": file_digest(CONFIG),
        "protocol_sha256": file_digest(PROTOCOL),
        "notebook_code_sha256": hashlib.sha256(code.encode()).hexdigest(),
    }
    BUNDLE.mkdir(mode=0o700, parents=True, exist_ok=True)
    for path in (NB, BUNDLE / meta["code_file"]):
        save(path, nbformat.writes(nb) + "\n", True)
    save(BUNDLE / "kernel-metadata.json", json.dumps(meta, indent=2) + "\n", True)
    save(BUNDLE / "contract.json", json.dumps(contract, indent=2) + "\n", True)
    print("Validated 200 allocations", contract["notebook_code_sha256"])


def validate_remote(record, meta, digest):
    require(
        record["isPrivate"]
        and record["enableGpu"]
        and not record["enableInternet"]
        and record["machineShape"] == "NvidiaTeslaT4"
        and record["currentVersionNumber"] == 1
        and not record["competitionDataSources"]
        and record["kernelDataSources"] == meta["kernel_sources"]
        and sorted(record["datasetDataSources"]) == sorted(meta["dataset_sources"])
        and record["notebook_code_sha256"] == digest,
        "Unexpected private T4 version or inputs",
    )


def status():
    api = client()
    remote = api.process_response(
        api.kernel_pull_with_http_info(*KERNEL.split("/"), _request_timeout=30)
    )
    keys = (
        "isPrivate",
        "enableGpu",
        "enableInternet",
        "datasetDataSources",
        "kernelDataSources",
        "competitionDataSources",
        "currentVersionNumber",
        "machineShape",
    )
    fields = {k: remote["metadata"][k] for k in keys}
    cells = json.loads(remote["blob"]["source"])["cells"]
    contract = json.loads((BUNDLE / "contract.json").read_text())
    require(len(cells) == 1 and contract["notebook"] == KERNEL, "Unexpected version")
    fields["notebook_code_sha256"] = hashlib.sha256(
        "".join(cells[0]["source"]).encode()
    ).hexdigest()
    validate_remote(fields, contract["metadata"], contract["notebook_code_sha256"])
    fields["status"] = api.kernels_status(KERNEL)["status"].lower()
    fields["checked_utc"] = datetime.now(timezone.utc).isoformat()
    (BASE / "remote.json").write_text(json.dumps(fields, indent=2) + "\n")
    print(json.dumps(fields, indent=2), flush=True)


def submit():
    build()
    api = client()
    private_dataset(api)
    meta = json.loads((BUNDLE / "kernel-metadata.json").read_text())
    require(
        api.kernels_status(meta["kernel_sources"][0])["status"].lower() == "complete",
        "Missing weights",
    )
    require(
        not (BASE / "requested.json").exists() and not (BASE / "remote.json").exists(),
        "A launch is already recorded",
    )
    stamp = {
        "kernel": KERNEL,
        "requested_at_utc": datetime.now(timezone.utc).isoformat(),
        "sha256": file_digest(NB),
    }
    save(BASE / "requested.json", json.dumps(stamp, indent=2) + "\n", True)
    response = api.kernels_push(str(BUNDLE))
    print("Requested private run", getattr(response, "url", KERNEL), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "submit", "status", "collect"))
    action = p.parse_args().action
    if action == "build":
        build()
    elif action == "submit":
        submit()
    else:
        status()
        if action == "collect":
            collect("field", 1, 0, base=BASE, output_limits=LIMITS)
