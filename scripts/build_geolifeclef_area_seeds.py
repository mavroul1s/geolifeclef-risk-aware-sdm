"""Build, check and launch the private Experiment 5B offline T4 notebook once."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
import numpy as np
from build_geolifeclef_fewshot import FIELD_PACKAGES, collect, select, source
from build_geolifeclef_neon_area import prepare as neon_prepare, validate_remote
from build_geolifeclef_nwca import DATASET as WET_DATASET, private_dataset as wet_private
from prepare_geolifeclef_neon_area import ARRAY as PARENTS, ROOT, save
from prepare_geolifeclef_nwca import (
    ARRAY as WET_ARRAY,
    STAGE3,
    SEAL,
    prepare as wet_prepare,
    record,
)
from run_geolifeclef_sampling import checked, file_digest, require
from stage_geolifeclef_neon_area import ACCOUNT, client, verify as verify_parent
from validate_geolifeclef_sampling_transfer import head_digest

STUDY = "geolifeclef_area_seeds_v1"
CONFIG = ROOT / f"configs/{STUDY}.json"
PROTOCOL = ROOT / f"docs/{STUDY}.md"
NB = ROOT / f"notebooks/{STUDY}.ipynb"
BASE = ROOT / "data" / STUDY
OUT = ROOT / "results/geolifeclef_area_seeds"
BUNDLE = BASE / "field_kaggle"
KERNEL = "nmavros/glc25-5b-area-seeds-v1-20261230"
LIMITS = {"area_seeds_ranks.npz": 16 * 1024**2, "area_seeds_report.json": 1024**2}
REF = ROOT / "results/geolifeclef_area_interaction/analysis_v1.json"


def metadata(original):
    return {
        **original,
        "id": KERNEL,
        "title": "Glc25 5B Area Seeds V1 20261230",
        "code_file": "area_seeds.ipynb",
        "dataset_sources": [*original["dataset_sources"], WET_DATASET],
    }


def prepare():
    cfg = json.loads(CONFIG.read_text())
    reference = checked(REF, cfg["reference_5a_sha256"])
    old = [
        checked(
            ROOT / f"results/geolifeclef_{sub}/field_v1.json",
            reference["cohorts"][tag]["field_sha256"],
        )
        for tag, sub in [("NEON", "neon_area"), ("NWCA", "nwca")]
    ]
    n, original, policy, *_, splits = neon_prepare()
    w, model, *_, jobs = wet_prepare()
    seal = checked(SEAL, old[1]["prediction_lock_sha256"])
    require(
        n["design_sha256"] == old[0]["design_sha256"]
        and w["design_sha256"] == seal["design_sha256"]
        and w["fixed_k"] == seal["fixed_k"]
        and n["checkpoint_sha256"] == w["checkpoint_sha256"]
        and n["optimizer_seed"] == w["optimizer_seed"] == cfg["original_seed"]
        and w["fit"] == policy["fit"]
        and w["inventory"] == policy["inventory"]
        and cfg["study"] == STUDY
        and cfg["maximum_minutes"] == 75
        and original["kernel_sources"] == [model]
        and original["is_private"]
        and original["enable_gpu"]
        and not original["enable_internet"]
        and not original["competition_sources"],
        "Training contract mismatch",
    )
    for plan, receipt in zip([n, w], old, strict=True):
        require(
            all(plan[key] == receipt[key] for key in ["config_sha256", "protocol_sha256", "study"]),
            "Original study contract changed",
        )
    plan = {
        **cfg,
        "config_sha256": file_digest(CONFIG),
        "protocol_sha256": file_digest(PROTOCOL),
        "NEON": n,
        "NWCA": w,
    }
    tasks = {"NEON_" + key: (j, d) for key, j, d in splits}
    tasks.update({"NWCA_" + key: (w["fixed_k"], d) for key, d in jobs.items()})
    return plan, metadata(original), tasks


def program(plan):
    def fragment(filename, *names):
        return select((ROOT / "scripts" / (filename + ".py")).read_text(), names)

    runner = (ROOT / "scripts/run_geolifeclef_area_seeds.py").read_text()
    return (
        "\n\n".join(
            [
                source({}, "").split("def decode_prototypes(")[0],
                fragment("run_geolifeclef_sampling", "require"),
                fragment(
                    "run_geolifeclef_neon_area",
                    "pairs_for_fold",
                    "check_design",
                    "masked_inventory",
                    "designs",
                    "design_hash",
                    "check_bits",
                    "fit_area",
                ),
                fragment("run_geolifeclef_nwca", "read_nwca", "allocations"),
                runner[runner.index("def seed_schedule(") :],
                f"seed_run({plan!r})",
            ]
        )
        + "\n"
    )


def smoke(code, plan, tasks):
    scope = {}
    exec(compile(code.rsplit("\nseed_run(", 1)[0], "<5B definitions>", "exec"), scope)
    pkg = FIELD_PACKAGES[ACCOUNT]
    with TemporaryDirectory() as td:
        for path in [
            STAGE3,
            PARENTS,
            WET_ARRAY,
            pkg / "neon.npz",
            pkg / "target_transfer_inputs_v1.json",
            pkg / "target_transfer_policy.json",
        ]:
            (Path(td) / path.name).symlink_to(path.resolve())
        images, weights, actual = scope["load_designs"](Path(td), plan)
    require(list(tasks) == list(actual), "Changed task order")
    for key, (k, data) in actual.items():
        j, old = tasks[key]
        require(j == k and data[-1] == old[-1], "Design digest changed")
        for a, b in zip(data[:-1], old[:-1], strict=True):
            np.testing.assert_array_equal(a, b)
    schedule = list(scope["seed_schedule"](plan, actual))
    require(len(schedule) == len(set(tag for tag, _, _ in schedule)) == 1204, "Duplicate jobs")
    # Exercise both layouts, studies and all five seed initializations on training rows only.
    fit = {**plan["NWCA"]["fit"], "epochs": 1}
    train_jobs = {}
    for key in plan["replay_keys"]:
        k, (idx, _, *rest) = actual[key]
        train_jobs[key] = (k, (idx, idx[:3], *rest))
    for key in train_jobs:
        k, (_, _, _, core, _, _) = train_jobs[key]
        heads = set()
        for seed in [plan["original_seed"], *plan["new_seeds"]]:
            ranks, info = scope["train_one"](images, weights, train_jobs, fit, seed, key)
            require(
                info["initial_head"] == head_digest(len(core), seed)
                and info["updates"] == 5
                and info["presentations"] == 100
                and ranks.shape == (3, k)
                and np.isin(ranks, core).all(),
                "Packaged trainer failed the CPU check",
            )
            heads.add(info["initial_head"])
        require(len(heads) == 5, "Repeated classifier initialization")


def build():
    plan, meta, tasks = prepare()
    code = program(plan)
    compile(code, "<5B>", "exec")
    smoke(code, plan, tasks)
    nb = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_code_cell(code, id="matched-area-seeds")],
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
        "Verified 300 allocations, 20 CPU checks and notebook",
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
    verify_parent(api, PARENTS.parent)
    wet_private(api)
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
    meta = build()
    api = client()
    verify_inputs(api, meta)
    stamp = {
        "kernel": KERNEL,
        "requested_at_utc": datetime.now(timezone.utc).isoformat(),
        "sha256": file_digest(NB),
    }
    require(not (BASE / "remote.json").exists(), "Already launched")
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
