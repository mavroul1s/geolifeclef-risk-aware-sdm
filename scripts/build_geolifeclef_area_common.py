"""Build and run Experiment 5D using the private, pinned inputs of 5B."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import build_geolifeclef_area_seeds as seeds
import nbformat
import numpy as np
from build_geolifeclef_fewshot import collect, select
from build_geolifeclef_neon_area import validate_remote
from prepare_geolifeclef_neon_area import ROOT, save
from prepare_geolifeclef_nwca import record
from run_geolifeclef_area_common import common_design, common_schedule, shared_tasks
from run_geolifeclef_sampling import checked, file_digest, require
from stage_geolifeclef_neon_area import client
from validate_geolifeclef_sampling_transfer import head_digest

STUDY = "geolifeclef_area_common_v1"
CONFIG = ROOT / f"configs/{STUDY}.json"
PROTOCOL = ROOT / f"docs/{STUDY}.md"
NB = ROOT / f"notebooks/{STUDY}.ipynb"
BASE = ROOT / "data" / STUDY
OUT = ROOT / "results/geolifeclef_area_common"
BUNDLE = BASE / "field_kaggle"
KERNEL = "nmavros/glc25-5d-area-common-v1-20261231"
LIMITS = {"area_common_ranks.npz": 16 * 1024**2, "area_common_report.json": 2 * 1024**2}
REF = seeds.OUT / "analysis_v1.json"


def prepare():
    cfg = json.loads(CONFIG.read_text())
    ref = checked(REF, cfg["analysis_5b_sha256"])
    old = checked(seeds.OUT / "validation_v1.json", ref["validation_sha256"])
    prev, meta, original = seeds.prepare()
    require(
        cfg["study"] == STUDY
        and cfg["stage"] == "5D"
        and cfg["maximum_minutes"] == 90
        and cfg["seeds"] == ref["seeds"] == old["optimizer_seeds"]
        and cfg["bootstrap_draws"] == prev["bootstrap_draws"] == 50000
        and cfg["seed_bootstrap_stream"] == prev["seed_bootstrap_stream"]
        and cfg["primary_family"] == cfg["change_family"] == ["NEON", "NWCA"]
        and cfg["alpha"] == 0.05
        and cfg["practical_gain"] == 0.01
        and cfg["updates_per_fit"] == prev["updates_per_fit"] == 100
        and cfg["presentations_per_fit"] == prev["presentations_per_fit"] == 2000
        and ref["config_sha256"] == prev["config_sha256"]
        and ref["protocol_sha256"] == prev["protocol_sha256"]
        and old["remote"]["designs"]
        == {name: prev[name]["design_sha256"] for name in cfg["pairs"]},
        "Unexpected study or 5B reference",
    )
    tasks = shared_tasks(original)
    plan = {
        **cfg,
        "config_sha256": file_digest(CONFIG),
        "protocol_sha256": file_digest(PROTOCOL),
        "common_sha256": common_design(tasks),
        "NEON": prev["NEON"],
        "NWCA": prev["NWCA"],
    }
    metadata = {
        **meta,
        "id": KERNEL,
        "title": "Glc25 5D Area Common V1 20261231",
        "code_file": "area_common.ipynb",
    }
    return plan, metadata, tasks


def program(plan):
    # Extract the exact training and data routines used by the archived 5B notebook.
    common = (ROOT / "scripts/run_geolifeclef_area_common.py").read_text()
    reusable = seeds.program({}).split("def seed_schedule(")[0]
    trainer = select(
        (ROOT / "scripts/run_geolifeclef_area_seeds.py").read_text(), ("load_designs", "train_one")
    )
    return (
        "\n\n".join(
            [
                reusable.rstrip(),
                trainer,
                common[common.index("def shared_tasks(") :].rstrip(),
                f"common_run({plan!r})",
            ]
        )
        + "\n"
    )


def smoke(code, plan, expected):
    scope = {}
    exec(compile(code.rsplit("\ncommon_run(", 1)[0], "<5D definitions>", "exec"), scope)
    pkg = seeds.FIELD_PACKAGES[seeds.ACCOUNT]
    with TemporaryDirectory() as td:
        for path in (
            seeds.STAGE3,
            seeds.PARENTS,
            seeds.WET_ARRAY,
            pkg / "neon.npz",
            pkg / "target_transfer_inputs_v1.json",
            pkg / "target_transfer_policy.json",
        ):
            (Path(td) / path.name).symlink_to(path.resolve())
        images, weights, original = scope["load_designs"](Path(td), plan)
    tasks = scope["shared_tasks"](original)
    schedule = list(scope["common_schedule"](plan, tasks))
    require(
        schedule == list(common_schedule(plan, expected))
        and len(schedule) == len(set(tag for tag, _, _ in schedule)) == 1500,
        "Invalid schedule",
    )
    for key, (k, data) in tasks.items():
        j, expected_data = expected[key]
        require(k == j and data[-1] == expected_data[-1], "Different selection")
        for a, b in zip(data[:-1], expected_data[:-1], strict=True):
            np.testing.assert_array_equal(a, b, strict=True)
        other = key.rsplit("_", 1)[0] + ("_dense" if key.endswith("_wide") else "_wide")
        both = set(original[key][1][3]) & set(original[other][1][3])
        np.testing.assert_array_equal(data[3], sorted(both))
    # Fit one epoch for every seed in each layout and study on training-only rows.
    fit = {**plan["NWCA"]["fit"], "epochs": 1}
    for cohort in plan["pairs"]:
        prefix = next(key.rsplit("_", 1)[0] for key in tasks if key.startswith(cohort + "_"))
        for seed in plan["seeds"]:
            heads = []
            for arm in ("wide", "dense"):
                key = prefix + "_" + arm
                k, (idx, _, y, core, masks, digest) = tasks[key]
                sample = {key: (k, (idx, idx[:3], y, core, masks, digest))}
                pred, info = scope["train_one"](images, weights, sample, fit, seed, key)
                require(
                    info["initial_head"] == head_digest(len(core), seed)
                    and info["updates"] == 5
                    and info["presentations"] == 100
                    and pred.shape == (3, k)
                    and np.isin(pred, core).all(),
                    "CPU check failed",
                )
                heads.append(info["initial_head"])
            require(heads[0] == heads[1], "Unmatched paired initializations")


def build():
    plan, meta, tasks = prepare()
    code = program(plan)
    compile(code, "<5D>", "exec")
    smoke(code, plan, tasks)
    nb = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_code_cell(code, id="paired-common-species")],
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
    )
    nbformat.validate(nb)
    contract = {
        "notebook": KERNEL,
        "metadata": meta,
        "config_sha256": plan["config_sha256"],
        "protocol_sha256": plan["protocol_sha256"],
        "notebook_code_sha256": hashlib.sha256(code.encode()).hexdigest(),
    }
    BUNDLE.mkdir(mode=0o700, parents=True, exist_ok=True)
    for p in (NB, BUNDLE / meta["code_file"]):
        save(p, nbformat.writes(nb) + "\n", True)
    record(BUNDLE / "kernel-metadata.json", meta, True)
    record(BUNDLE / "contract.json", contract, True)
    require(
        {p.name for p in BUNDLE.iterdir()}
        == {"kernel-metadata.json", "contract.json", meta["code_file"]}
        and all(p.is_file() and not p.is_symlink() for p in BUNDLE.iterdir()),
        "Unexpected files",
    )
    print(
        "Verified 150 paired vocabularies, 20 CPU checks, 1,500 fits scheduled.",
        contract["notebook_code_sha256"],
        flush=True,
    )
    return meta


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
    require(len(cells) == 1 and contract["notebook"] == KERNEL, "Unexpected job")
    fields["notebook_code_sha256"] = hashlib.sha256(
        "".join(cells[0]["source"]).encode()
    ).hexdigest()
    validate_remote(fields, contract["metadata"], contract["notebook_code_sha256"])
    fields["status"] = api.kernels_status(KERNEL)["status"].lower()
    fields["checked_utc"] = datetime.now(timezone.utc).isoformat()
    (BASE / "remote.json").write_text(json.dumps(fields, indent=2) + "\n")
    print(KERNEL, fields["machineShape"], fields["status"], fields["checked_utc"], flush=True)


def verify_inputs(api, meta):
    require(
        not any(k.ref == KERNEL for k in api.kernels_list(mine=True, page_size=100)),
        "A notebook with this reference already exists",
    )
    seeds.verify_parent(api, seeds.PARENTS.parent)
    seeds.wet_private(api)
    ds = meta["dataset_sources"][0]
    matches = [d for d in api.dataset_list(mine=True, search="glc25") if d.ref == ds]
    require(
        len(matches) == 1 and matches[0].isPrivate and matches[0].currentVersionNumber == 1,
        "Expected the original private assessment dataset",
    )
    require(
        {"neon.npz", "target_transfer_inputs_v1.json", "target_transfer_policy.json"}
        <= {f.name for f in api.dataset_list_files(ds).files},
        "Incomplete NEON input",
    )
    model = meta["kernel_sources"][0]
    src = api.process_response(
        api.kernel_pull_with_http_info(*model.split("/"), _request_timeout=30)
    )
    require(
        src["metadata"]["isPrivate"] and api.kernels_status(model)["status"].lower() == "complete",
        "Source checkpoint unavailable",
    )
    print("Private datasets and checkpoint verified", flush=True)


def submit():
    require(
        not (BASE / "remote.json").exists() and not (BASE / "requested.json").exists(),
        "Already requested",
    )
    meta = build()
    api = client()
    verify_inputs(api, meta)
    stamp = {
        "kernel": KERNEL,
        "requested_at_utc": datetime.now(timezone.utc).isoformat(),
        "sha256": file_digest(NB),
    }
    with (BASE / "requested.json").open("x") as handle:
        json.dump(stamp, handle, indent=2)
    result = api.kernels_push(str(BUNDLE))
    require(not getattr(result, "error", None), "Kaggle did not accept the request")
    print("Requested private run", getattr(result, "url", KERNEL), flush=True)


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
