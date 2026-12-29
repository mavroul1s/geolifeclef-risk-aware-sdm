"""Package the fixed 2B notebook. The build, status and collect commands never submit a job."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import nbformat
from build_geolifeclef_fewshot import (
    DIAGNOSTICS,
    FIELD_PACKAGES,
    ROOT,
    approved_inputs,
    arrays,
    collect,
    field_package,
    file_digest,
    select,
    source,
    status,
)
from run_geolifeclef_sampling import OUTPUT, checked, require
from run_geolifeclef_sampling_transfer import allocation_key, planned_splits, selection_hash

STUDY = "geolifeclef_sampling_transfer_v1"
CONFIG = ROOT / f"configs/{STUDY}.json"
PROTOCOL = ROOT / f"docs/{STUDY}.md"
NB = ROOT / f"notebooks/{STUDY}.ipynb"
BASE = ROOT / f"data/{STUDY}"
SLUG = "glc25-2b-sampling-transfer-v1-20261229"
LIMITS = {"sampling_transfer_report.json": 512 * 1024, "sampling_transfer_ranks.npz": 32 * 1024**2}


def experiment(account="nmavros"):
    config = json.loads(CONFIG.read_text())
    reference = checked(OUTPUT / "field_v1.json", config["reference_sha256"])
    old = reference["config"]
    first, dataset, kernel = approved_inputs(account)
    pkg = FIELD_PACKAGES[account]
    inputs, policy, *_ = field_package(first, package=pkg)
    design = OUTPUT / "design.csv"
    require(file_digest(design) == reference["tables"]["design.csv"]["sha256"], "2A table mismatch")
    with design.open() as stream:
        index = {
            allocation_key(r["cohort"], r["fold"], r["base_seed"], r["policy"]): r
            for r in csv.DictReader(stream)
            if r["policy"] in config["policies"]
        }
    plan = {
        **config,
        "base_seeds": old["base_seeds"],
        "priority_stream": old["priority_stream"],
        "k": {n: v["k_by_fold"] for n, v in reference["cohorts"].items()},
        "selections": {},
        "protocol_sha256": file_digest(PROTOCOL),
    }
    for key in ["inputs_sha256", "target_policy_sha256", "checkpoint_sha256"]:
        plan[key] = first[key]
    require(
        len(index) == 400 and first["seeds"][0] == plan["optimizer_seed"], "Budget or seed mismatch"
    )
    for name in plan["k"]:
        _, y, _, folds, groups, _ = arrays(
            pkg / f"{name}.npz", inputs["cohorts"][name]["array_sha256"], 5
        )
        splits = planned_splits(name, y, groups, folds, plan, policy)
        for key, k, data in splits:
            saved = index.pop(key)
            require(
                data[2] == saved["selection_sha256"]
                and k == int(saved["k"])
                and len(data[4]) == int(saved["core_taxa"]),
                "2A overlap or list mismatch",
            )
        plan["selections"][name] = selection_hash(splits)
    require(not index, "Missing 2A rows")
    return plan, dataset, kernel


def program(plan):
    previous = source({}, "").split("def predict_split(")[0]
    sampling = (ROOT / "scripts/run_geolifeclef_sampling.py").read_text()
    runner = (ROOT / "scripts/run_geolifeclef_sampling_transfer.py").read_text()
    parts = [
        previous,
        select(DIAGNOSTICS.read_text(), ("fit_frozen",)),
        select(sampling, ("require", "rounds", "layouts")),
        runner[runner.index("def prepare_allocation(") :],
        f"transfer_run({plan!r}, {file_digest(CONFIG)!r})",
    ]
    return "\n\n".join(parts) + "\n"


def build(base, account):
    plan, dataset, kernel = experiment(account)
    code = program(plan)
    compile(code, "<2B>", "exec")
    cell = nbformat.v4.new_code_cell(code, id="field-sampling-2b")
    nb = nbformat.v4.new_notebook(
        cells=[cell],
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
    )
    nbformat.validate(nb)
    target = base / "field_kaggle"
    meta = {
        "id": account + "/" + SLUG,
        "title": SLUG.replace("-", " ").title(),
        "code_file": "sampling_transfer.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "dataset_sources": [dataset],
        "kernel_sources": [kernel],
        "competition_sources": [],
    }
    contract = {
        "notebook": meta["id"],
        "metadata": meta,
        "config_sha256": file_digest(CONFIG),
        "protocol_sha256": file_digest(PROTOCOL),
        "notebook_code_sha256": hashlib.sha256(code.encode()).hexdigest(),
    }
    target.mkdir(mode=0o700, parents=True, exist_ok=True)
    for path, content in [
        (target / meta["code_file"], nbformat.writes(nb) + "\n"),
        (NB, nbformat.writes(nb) + "\n"),
        (target / "kernel-metadata.json", json.dumps(meta, indent=2) + "\n"),
        (target / "contract.json", json.dumps(contract, indent=2) + "\n"),
    ]:
        if path.exists():
            require(path.read_text() == content, f"Refusing to overwrite {path}")
        else:
            with path.open("x") as stream:
                stream.write(content)
    print("Validated 400 paired 2A selections", contract["notebook_code_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "status", "collect"))
    parser.add_argument("--account", default="nmavros")
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--version", type=int, default=1)
    args = parser.parse_args()
    if args.action == "build":
        build(args.base, args.account)
    else:
        status(args.base, args.version)
        if args.action == "collect":
            collect("field", args.version, 0, base=args.base, output_limits=LIMITS)
