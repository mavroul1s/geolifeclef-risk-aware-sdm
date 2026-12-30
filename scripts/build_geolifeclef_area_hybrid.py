"""Build, verify and retrieve a single private Kaggle GPU rank-fusion job."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
import numpy as np
import torch

from build_geolifeclef_fewshot import collect
from build_geolifeclef_neon_area import validate_remote
from prepare_geolifeclef_area_hybrid import (
    ARRAY,
    BASE,
    CONFIG,
    FOLDER,
    MANIFEST,
    NB,
    PROTOCOL,
    ROOT,
    config,
    file_digest,
    record,
    require,
)
from prepare_geolifeclef_neon_area import save
from stage_geolifeclef_neon_area import client

KERNEL = "nmavros/glc25-5c-area-hybrid-v1-20261230"
DATASET = "nmavros/glc25-5c-rank-overlap-v1-20261230"
BUNDLE = BASE / "field_kaggle"
LIMITS = {"hybrid_masks.npz": 16 * 1024**2, "hybrid_report.json": 32 * 1024}


def metadata():
    return dict(
        id=KERNEL,
        title="Glc25 5C Area Hybrid V1 20261230",
        code_file="hybrid.ipynb",
        language="python",
        kernel_type="notebook",
        is_private=True,
        enable_gpu=True,
        enable_internet=False,
        competition_sources=[],
        kernel_sources=[],
        dataset_sources=[DATASET],
    )


def program(plan):
    return (
        ROOT / "scripts/run_geolifeclef_area_hybrid.py"
    ).read_text() + f"\n\nhybrid_run({plan!r})\n"


def literal(geo, neural):
    """Independent sort directly on species identifiers for small test cases."""
    k = len(geo)
    g = {v: k - i for i, v in enumerate(geo)}
    n = {v: k - i for i, v in enumerate(neural)}
    require(len(g) == len(n) == k and len(neural) == k, "Invalid component list")

    def score(v):
        a, b = g.get(v, 0), n.get(v, 0)
        return a + b, a, b

    top = set(sorted(set(g) | set(n), key=score, reverse=True)[:k])
    return [
        sum(1 << j for j, v in enumerate(row) if v in keep)
        for row, keep in [(geo, top), (neural, top - set(g))]
    ]


def smoke(plan):
    code = program(plan)
    compile(code, "<5C>", "exec")
    scope = {}
    exec(compile(code.rsplit("\nhybrid_run(", 1)[0], "<5C definitions>", "exec"), scope)
    require(scope["digest"](ARRAY) == plan["array_sha256"], "Package digest mismatch")
    rng = np.random.default_rng(2026123008)
    with np.load(ARRAY, allow_pickle=False) as packed:
        require(
            sorted(packed.files) == sorted(plan["counts"])
            and sum(plan["counts"].values()) == 1818000,
            "Incorrect private payload",
        )
        for k in plan["widths"]:
            name = f"k{k}"
            scope["check_overlap"](packed[name], k, plan["counts"][name])
            a = list(range(k))
            lists = [a, a[::-1], list(range(k, 2 * k))]
            lists.extend(rng.choice(2 * k, size=k, replace=False).tolist() for _ in range(125))
            x = np.array([[v if v < k else -1 for v in b] for b in lists], np.int8)
            scope["check_overlap"](x, k, len(x))
            masks = scope["fuse"](torch.tensor(x, dtype=torch.long)).numpy()
            np.testing.assert_array_equal(masks, [literal(a, b) for b in lists])
    print("All 512 CPU reference cases and all anonymous inputs verified", flush=True)


def build():
    plan = json.loads(MANIFEST.read_text())
    require(
        all(plan[key] == v for key, v in config().items())
        and plan["config_sha256"] == file_digest(CONFIG)
        and plan["protocol_sha256"] == file_digest(PROTOCOL),
        "Wrong hybrid protocol",
    )
    smoke(plan)
    code = program(plan)
    meta = metadata()
    nb = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_code_cell(code, id="matched-hybrid")],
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
    for path in (NB, BUNDLE / meta["code_file"]):
        save(path, nbformat.writes(nb) + "\n", True)
    record(BUNDLE / "kernel-metadata.json", meta, True)
    record(BUNDLE / "contract.json", contract, True)
    record(
        FOLDER / "dataset-metadata.json",
        dict(
            id=DATASET,
            title="Glc25 5C Rank Overlap V1 20261230",
            licenses=[{"name": "other"}],
            description="Private aggregate of anonymous row-relative rank overlaps for a field study. No species or site identifiers.",
        ),
        True,
    )
    for folder, names in [
        (BUNDLE, {"kernel-metadata.json", "contract.json", meta["code_file"]}),
        (FOLDER, {"dataset-metadata.json", ARRAY.name}),
    ]:
        require(
            {p.name for p in folder.iterdir()} == names
            and all(p.is_file() and not p.is_symlink() for p in folder.iterdir()),
            "Unexpected files",
        )
    print("Verified notebook", contract["notebook_code_sha256"], flush=True)


def datasets(api):
    return [d for d in api.dataset_list(mine=True, search="glc25") if d.ref == DATASET]


def verify_private(api):
    matches = datasets(api)
    require(
        len(matches) == 1 and matches[0].isPrivate and matches[0].currentVersionNumber == 1,
        "Expected private v1 rank overlap dataset",
    )
    require(
        [f.name for f in api.dataset_list_files(DATASET).files] == [ARRAY.name],
        "Unexpected data files",
    )
    with TemporaryDirectory(dir=BASE) as td:
        api.dataset_download_file(DATASET, ARRAY.name, path=td, quiet=True, force=True)
        require(
            file_digest(Path(td) / ARRAY.name) == file_digest(ARRAY), "Private input bytes differ"
        )
    print("Verified private version 1 input bytes", flush=True)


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
    build()
    if action == "build":
        return
    api = client()
    if action == "stage":
        require(not datasets(api), "Input dataset already exists")
        new = api.dataset_create_new(str(FOLDER), public=False, quiet=True, convert_to_csv=False)
        require(not getattr(new, "error", None), "Private upload failed")
        print("Requested private input", DATASET)
        return
    verify_private(api)
    require(
        not (BASE / "remote.json").exists()
        and not any(k.ref == KERNEL for k in api.kernels_list(mine=True, page_size=100)),
        "A launch is already recorded",
    )
    with (BASE / "requested.json").open("x") as f:
        json.dump(
            {
                "kernel": KERNEL,
                "sha256": file_digest(NB),
                "requested_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            f,
            indent=2,
        )
    result = api.kernels_push(str(BUNDLE))
    require(not getattr(result, "error", None), "Kaggle did not accept the request")
    print("Requested private T4 run", getattr(result, "url", KERNEL), flush=True)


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
