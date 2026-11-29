"""Package numeric field arrays and a standalone private Kaggle transfer notebook."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from build_geolifeclef_transfer_source_job import TRANSFER, V27, V29, RUNNER, select, write_json
from prepare_geolifeclef_target_inventories import POLICY
from prepare_geolifeclef_target_inputs import COHORTS, OUT, TARGET, ROOT, digest
from run_geolifeclef_target_transfer import arrays, supported_classes
from run_geolifeclef_transfer_source import WIDTH


RUN = ROOT / "scripts" / "run_geolifeclef_target_transfer.py"
BUILDER = Path(__file__).resolve()


def notebook_code(role, policy_sha, package_sha, checkpoint_sha):
    source = RUN.read_text()
    parsed = ast.parse(source)
    imports = [
        ast.get_source_segment(source, node)
        for node in parsed.body if isinstance(node, (ast.Import, ast.ImportFrom))
        and not (getattr(node, "module", "").startswith("geolifeclef.")
                 or getattr(node, "module", "") == "run_geolifeclef_transfer_source")
    ]
    functions = [node.name for node in parsed.body if isinstance(node, ast.FunctionDef)]
    return "\n\n".join([
        "\n".join([*imports, "from types import SimpleNamespace"]),
        select(V27.read_text(), ("ConvResidual",)),
        "legacy = SimpleNamespace(ConvResidual=ConvResidual)",
        select(V29.read_text(), ("SensorAttention",)),
        select(TRANSFER.read_text(), ("sentinel_channels", "SentinelTransfer")),
        f"WIDTH = {WIDTH}",
        select(RUNNER.read_text(), ("make_model",)),
        select(source, functions),
        f"run({role!r}, {policy_sha!r}, {package_sha!r}, {checkpoint_sha!r})"
    ]) + "\n"


def build(role, account):
    inventory = TARGET / f"{role}_inventory"
    record = json.loads((inventory / "manifest.json").read_text())
    source = json.loads((OUT / "source_scale.json").read_text())
    config = json.loads(POLICY.read_text())
    policy_sha = digest(POLICY)
    checkpoint_sha = source["checkpoint_sha256"]
    if (record["role"] != role or record["status"] != "passed" or record["inventory_policy_sha256"] != policy_sha
            or source["validation"]["checkpoint_epoch"] != 8):
        raise ValueError("Preparing a Kaggle fit requires the checked inventory, policy and final source encoder")
    if role == "assessment":
        precision = json.loads((OUT / "assessment_precision_v1.json").read_text())
        if (precision["status"] != "planned" or precision["policy_sha256"] != policy_sha
                or precision["frozen_assessment_input_sha256"] != record["frozen_input_sha256"]
                or precision["inventory_code_sha256"] != record["inventory_code_sha256"]
                or any(row["scorable_visits"] < config[role]["minimum_assessed_plots"]
                       or row["scorable_groups"] < config[role]["minimum_assessed_groups"]
                       for row in record["cohorts"].values())):
            raise ValueError("A two-cohort assessment inventory falls outside its documented admission")
    folds = config[role]["folds"]
    field = {}
    for cohort in COHORTS:
        source_file = inventory / f"{cohort}.npz"
        expected = record["cohorts"][cohort]["derived_arrays_sha256"]
        images, truth, _, fold, group, _ = arrays(source_file, expected, folds)
        vocabulary_sizes = [
            len(supported_classes(truth[fold != i], group[fold != i], config["inventory"]))
            for i in range(folds)
        ]
        if min(vocabulary_sizes) < 2:
            raise ValueError(f"{cohort} has an adaptation fold with fewer than two supported species")
        field[cohort] = {"array_sha256": expected, "image_count": len(images), "inventory_classes": truth.shape[1],
                       "adaptation_vocabulary_by_fold": vocabulary_sizes, "bytes": source_file.stat().st_size}

    dataset_slug = f"glc25-transfer-{role}-inputs-v1-20261129"
    kernel_slug = f"glc25-sentinel-transfer-{role}-v1-20261129"
    dataset = f"{account}/{dataset_slug}"
    kernel = f"{account}/{kernel_slug}"
    package = {"role": role, "policy_sha256": policy_sha, "checkpoint_sha256": checkpoint_sha, "cohorts": field}
    destination = TARGET / f"{role}_kaggle"
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(prefix=".package-", dir=destination.parent) as scratch:
        staging = Path(scratch) / destination.name
        data, job = staging / "dataset", staging / "notebook"
        data.mkdir(parents=True)
        job.mkdir()
        for cohort in COHORTS:
            shutil.copyfile(inventory / f"{cohort}.npz", data / f"{cohort}.npz")
        shutil.copyfile(POLICY, data / "target_transfer_policy.json")
        manifest = data / "target_transfer_inputs_v1.json"
        write_json(manifest, package)
        write_json(data / "dataset-metadata.json", {
            "title": f"GeoLifeCLEF transfer {role} inputs",
            "id": dataset, "licenses": [{"name": "CC-BY-4.0"}],
        })
        (data / "Attribution.txt").write_text(
            "Sentinel-2 imagery contains modified Copernicus Sentinel data. "
            "Field inventory sources are TERN AusPlots (https://github.com/ternaustralia/ausplotsR) and "
            "NEON DP1.10058.001 RELEASE-2026 (https://data.neonscience.org/data-products/DP1.10058.001/RELEASE-2026). "
            "Australian Plant Census names are from the APCalign 2026-11-15 archive "
            "(https://github.com/traitecoevo/APCalign/releases/tag/2026-11-15). "
            "Field data are licensed under CC BY 4.0. Numeric arrays are derived from these public products.\n"
        )
        package_sha = digest(manifest)
        code = notebook_code(role, policy_sha, package_sha, checkpoint_sha)
        compile(code, "target_transfer.ipynb", "exec")
        write_json(job / "target_transfer.ipynb", {
            "cells": [{"cell_type": "code", "id": "target-transfer", "execution_count": None,
                       "metadata": {}, "outputs": [], "source": code.splitlines(keepends=True)}],
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
            "nbformat": 4, "nbformat_minor": 5,
        })
        write_json(job / "kernel-metadata.json", {
            "title": kernel_slug.replace("-", " ").title(), "id": kernel, "code_file": "target_transfer.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
            "enable_internet": False, "dataset_sources": [dataset],
            "kernel_sources": [source["validation"]["kernel"]], "competition_sources": [],
        })
        receipt = {**package, "dataset": dataset, "notebook": kernel,
                   "local_inventory_manifest_sha256": digest(inventory / "manifest.json"),
                   "inventory_code_sha256": record["inventory_code_sha256"],
                   "source_notebook": source["validation"]["kernel"], "package_sha256": package_sha,
                   "notebook_code_sha256": hashlib.sha256(code.encode()).hexdigest(),
                   "files_sha256": {path.name: digest(path) for path in sorted(data.iterdir())},
                   "code_sha256": {str(path.relative_to(ROOT)): digest(path)
                                   for path in (BUILDER, RUN, RUNNER, V27, V29, TRANSFER)}}
        write_json(staging / "contract.json", receipt)
        staging.rename(destination)
    print(json.dumps(receipt, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("development", "assessment"))
    parser.add_argument("--account", required=True)
    args = parser.parse_args()
    build(args.role, args.account)
