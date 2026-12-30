"""Private, one-version NWCA T4 packaging, release checks and retrieval."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
import numpy as np
import torch

from build_geolifeclef_fewshot import source, select, collect
from build_geolifeclef_neon_area import validate_remote
from prepare_geolifeclef_nwca import (
    ARRAY,
    BASE,
    FOLDER,
    ROOT,
    STAGE3,
    file_digest,
    prepare,
    record,
    require,
    save,
)
from stage_geolifeclef_neon_area import client

KERNEL = "nmavros/glc25-4-nwca-area-v1-20261230"
DATASET = "nmavros/glc25-nwca-adaptation-v1-20261230"
BUNDLE = BASE / "field_kaggle"
NB = ROOT / "notebooks/geolifeclef_nwca_v1.ipynb"
LIMITS = {"nwca_ranks.npz": 4 * 1024**2, "nwca_report.json": 256 * 1024}


def program(plan):
    scaffold = source({}, "").split("def decode_prototypes(")[0]

    def fragment(filename, *names):
        return select((ROOT / "scripts" / (filename + ".py")).read_text(), names)

    return (
        "\n\n".join(
            [
                scaffold,
                fragment("run_geolifeclef_sampling", "require"),
                fragment("run_geolifeclef_neon_area", "pairs_for_fold", "check_design", "fit_area"),
                fragment("run_geolifeclef_nwca", "read_nwca", "allocations", "nwca_run"),
                f"nwca_run({plan!r})",
            ]
        )
        + "\n"
    )


def metadata(model):
    return {
        "id": KERNEL,
        "title": "Glc25 4 NWCA Area V1 20261230",
        "code_file": "nwca_area.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "competition_sources": [],
        "kernel_sources": [model],
        "dataset_sources": [DATASET],
    }


def smoke(plan, jobs, raw):
    # Execute the notebook definitions directly on CPU. No held-out site predictions.
    code = program(plan).rsplit("\nnwca_run(", 1)[0]
    scope = {}
    exec(compile(code, "<NWCA smoke>", "exec"), scope)
    _, g, a, b = scope["read_nwca"](ARRAY, plan)
    local, k, design = scope["allocations"](g, a, b, plan)
    require(
        k == plan["fixed_k"] and design == plan["design_sha256"] and local.keys() == jobs.keys(),
        "Notebook mismatch",
    )
    state = torch.load(STAGE3, map_location="cpu", weights_only=True)
    images = torch.from_numpy(
        scope["sentinel_channels"](raw, state["mean"].numpy(), state["std"].numpy())
    )
    for key in list(local)[:2]:
        idx, _, y, core, mask, digest = local[key]
        mock = (idx, idx[:3], y, core, mask, digest)
        ranks, meta = scope["fit_area"](
            images,
            mock,
            k,
            state["encoders"]["labels"],
            {**plan["fit"], "epochs": 1},
            plan["optimizer_seed"],
            1 if key.endswith("_wide") else 2,
        )
        require(
            meta["updates"] == 5 and ranks.shape == (3, k) and np.isin(ranks, core).all(),
            "CPU reference smoke failed",
        )


def build():
    plan, model, _, raw, *_, jobs = prepare()
    smoke(plan, jobs, raw)
    meta = metadata(model)
    code = program(plan)
    compile(code, "<NWCA>", "exec")
    nb = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_code_cell(code, id="nwca-equal-area")],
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
    for path in (NB, BUNDLE / meta["code_file"]):
        save(path, nbformat.writes(nb) + "\n", True)
    record(BUNDLE / "kernel-metadata.json", meta, True)
    record(BUNDLE / "contract.json", contract, True)
    ds = {
        "id": DATASET,
        "title": "Glc25 NWCA Adaptation V1 20261230",
        "licenses": [{"name": "other"}],
        "description": "Private EPA training inventories and Sentinel-2 crops for the matched area study. See attribution.txt.",
    }
    record(FOLDER / "dataset-metadata.json", ds, True)
    require(
        {p.name for p in FOLDER.iterdir()}
        == {ARRAY.name, "attribution.txt", "dataset-metadata.json"}
        and all(p.is_file() and not p.is_symlink() for p in FOLDER.iterdir()),
        "Unexpected input payload",
    )
    print("Notebook and CPU checks passed", contract["notebook_code_sha256"], flush=True)
    return meta


def private_dataset(api):
    matches = [d for d in api.dataset_list(mine=True, search="glc25") if d.ref == DATASET]
    if not matches:
        matches = [d for d in api.dataset_list(mine=True) if d.ref == DATASET]
    require(
        len(matches) == 1 and matches[0].isPrivate and matches[0].currentVersionNumber == 1,
        "Expected private v1",
    )
    names = {f.name for f in api.dataset_list_files(DATASET).files}
    require(names == {ARRAY.name, "attribution.txt"}, "Input manifest mismatch")
    with TemporaryDirectory(dir=BASE) as td:
        for name in sorted(names):
            api.dataset_download_file(DATASET, name, path=td, quiet=True, force=True)
            require(
                file_digest(Path(td) / name) == file_digest(FOLDER / name), "Remote bytes mismatch"
            )
    print("Verified private version 1 and both file digests", flush=True)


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


def launch(action):
    meta = build()
    if action == "build":
        return
    api = client()
    if action == "stage":
        require(
            not any(d.ref == DATASET for d in api.dataset_list(mine=True, search="nwca")),
            "Dataset exists",
        )
        response = api.dataset_create_new(
            str(FOLDER), public=False, quiet=True, convert_to_csv=False
        )
        require(not getattr(response, "error", None), "Input upload failed")
        print("Private input requested", DATASET)
        return
    private_dataset(api)
    require(
        api.kernels_status(meta["kernel_sources"][0])["status"].lower() == "complete",
        "Missing weights",
    )
    require(
        not (BASE / "requested.json").exists() and not (BASE / "remote.json").exists(),
        "Launch already recorded",
    )
    stamp = {
        "kernel": KERNEL,
        "requested_at_utc": datetime.now(timezone.utc).isoformat(),
        "sha256": file_digest(NB),
    }
    record(BASE / "requested.json", stamp, True)
    response = api.kernels_push(str(BUNDLE))
    print("Requested private run", getattr(response, "url", KERNEL), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "stage", "submit", "status", "collect"))
    action = p.parse_args().action
    if action in ("build", "stage", "submit"):
        launch(action)
    else:
        status()
        if action == "collect":
            collect("field", 1, 0, base=BASE, output_limits=LIMITS)
