"""Build the offline few-shot notebook and collect its pinned Kaggle outputs."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np

from build_geolifeclef_distillation_job import (
    DIAGNOSTICS, FIELD_PACKAGES, ROOT, RUNNER, TRANSFER, TRANSFER_TARGET, V27, V29,
    check_encoders, field_package, select, write_json,
)
from collect_geolifeclef_target_transfer import collect
from run_geolifeclef_distillation_field import field_plans
from run_geolifeclef_fewshot import WIDTH, arrays, design, file_digest

CONFIG = ROOT / "configs/geolifeclef_fewshot_v1.json"
RUN = ROOT / "scripts/run_geolifeclef_fewshot.py"
PROTOCOL = ROOT / "docs/geolifeclef_fewshot_v1.md"
BASE = ROOT / "data/geolifeclef_fewshot_v1"
PREVIOUS = ROOT / "data/geolifeclef_distillation_scale_v1_con1los"
RECEIPTS = ROOT / "results/geolifeclef_distillation"
LIMITS = {"fewshot_ranks.npz": 2 * 1024**2, "fewshot_report.json": 256 * 1024}
SLUG = "glc25-fewshot-field-v1-20261228"
INPUT_SLUG = "glc25-fewshot-inputs-v1-20261228"


def source(config, digest):
    local = RUN.read_text()
    imports = local[:local.index("from geolifeclef.transfer_sentinel")]
    return "\n\n".join([
        imports.rstrip(),
        "from types import SimpleNamespace",
        f"WIDTH = {WIDTH}",
        select(V27.read_text(), ("ConvResidual",)),
        "legacy = SimpleNamespace(ConvResidual=ConvResidual)",
        select(V29.read_text(), ("SensorAttention",)),
        select(TRANSFER.read_text(), ("sentinel_channels", "SentinelTransfer")),
        select(RUNNER.read_text(), ("make_model",)),
        select(DIAGNOSTICS.read_text(), ("stratified_half",)),
        select(TRANSFER_TARGET.read_text(), ("file_digest", "unique_file", "arrays",
                                              "supported_classes", "paired")),
        local[local.index("FITS ="):].rstrip(),
        f"fewshot_run({config!r}, {digest!r})",
    ]) + "\n"


def approved_inputs(account, *, combined=False):
    if not re.fullmatch(r"[a-z0-9_-]{2,40}", account):
        raise ValueError("Invalid account identifier")
    config = json.loads(CONFIG.read_text())
    original = json.loads((ROOT / "configs/geolifeclef_distillation_scale_v1.json").read_text())
    old = json.loads((RECEIPTS / "field_scale_v1.json").read_text())
    prior = json.loads((RECEIPTS / "source_scale_v1.json").read_text())
    field = original["field"]
    if (any(field[key] != config[key] for key in ("folds", "seeds", "subset_seed", "maximum_minutes"))
            or old["ranks_sha256"] != config["prior_ranks_sha256"]
            or not old["validation"]["prediction_sets_scores_and_update_counts_reconciled"]
            or not prior["validation"]["source_roles_rankings_and_matched_updates_reconciled"]
            or config["source_encoder"] != "labels"):
        raise ValueError("The half-budget or source contract has changed")
    path = PREVIOUS / "source_kaggle_output/source_distillation_encoders.pt"
    previous_ranks = PREVIOUS / "field_kaggle_output/field_distillation_ranks.npz"
    if (file_digest(path) != config["checkpoint_sha256"] or prior["checkpoint_sha256"] != file_digest(path)
            or check_encoders(path) != prior["validation"]["target_head_feature_sha256"]
            or file_digest(previous_ranks) != config["prior_ranks_sha256"]):
        raise ValueError("Scale weights or previously saved rankings have changed")
    package = FIELD_PACKAGES["con1los" if combined else account]
    inputs, policy, dataset, _, _ = field_package(config, package=package)
    for name in policy["cohorts"]:
        _, y, _, folds, groups, _ = arrays(package / f"{name}.npz",
                                           inputs["cohorts"][name]["array_sha256"], config["folds"])
        old_plans = field_plans(y, folds, groups, field, policy)
        for i, (test, choices) in enumerate(old_plans):
            train, core, old_k = choices["half"]
            fit, held, vocab, k, _ = design(y, folds, groups, i, config, policy)
            for new, previous in ((held, test), (fit, train), (vocab["baseline"], core), (k, old_k)):
                np.testing.assert_array_equal(new, previous)
    if combined:
        return config, f"{account}/{INPUT_SLUG}", None
    kernel = prior["validation"]["kernel"]
    if account == "nmavros":
        copy = ROOT / "data/geolifeclef_distillation_scale_v1/source_kaggle_output"
        if file_digest(copy / path.name) != config["checkpoint_sha256"]:
            raise ValueError("The alternative source checkpoint changed")
        kernel = json.loads((copy / "kaggle_retrieval.json").read_text())["kernel"]
    if any(entry.split("/")[0] != account for entry in (dataset, kernel)):
        raise ValueError("Unexpected private input owner")
    return config, dataset, kernel


def stage_combined(base, config, dataset):
    """Stage an allowlisted local package for a private single-dataset mount."""
    directory = base / "dataset"
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    package = FIELD_PACKAGES["con1los"]
    names = ("ausplots.npz", "neon.npz", "target_transfer_inputs_v1.json",
             "target_transfer_policy.json", "Attribution.txt")
    sources = [package / name for name in names]
    sources.append(PREVIOUS / "source_kaggle_output/source_distillation_encoders.pt")
    digests = {}
    for src in sources:
        target = directory / src.name
        shutil.copyfile(src, target)
        digests[src.name] = file_digest(target)
        if digests[src.name] != file_digest(src):
            raise ValueError(f"Bad copy of {src.name}")
    if digests["source_distillation_encoders.pt"] != config["checkpoint_sha256"]:
        raise ValueError("The encoder checkpoint differs from the original run")
    write_json(directory / "dataset-metadata.json", {
        "id": dataset, "title": "GLC25 few-shot field inputs and encoder weights",
        "licenses": [{"name": "other"}],
        "description": ("Private study inputs. Field array attribution and terms are in Attribution.txt. "
                        "The research checkpoint is supplied for this experiment only."),
    })
    write_json(base / "input_hashes.json", digests)


def build(base, account, retry=False, combined=False):
    config, dataset, kernel = approved_inputs(account, combined=combined)
    digest = file_digest(CONFIG)
    code = source(config, digest)
    compile(code, "fewshot.ipynb", "exec")
    notebook = {
        "cells": [{"cell_type": "code", "id": "fewshot-field", "execution_count": None,
                   "metadata": {}, "outputs": [], "source": code.splitlines(keepends=True)}],
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    directory = base / "field_kaggle"
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "fewshot.ipynb", notebook)
    slug = SLUG + ("-r2" if retry else "")
    meta = {"id": f"{account}/{slug}", "title": slug.replace("-", " ").title(),
            "code_file": "fewshot.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_internet": False,
            "dataset_sources": [dataset], "kernel_sources": [] if combined else [kernel],
            "competition_sources": []}
    write_json(directory / "kernel-metadata.json", meta)
    contract = {"notebook": meta["id"], "config_sha256": digest,
                "notebook_code_sha256": hashlib.sha256(code.encode()).hexdigest(),
                "protocol_sha256": file_digest(PROTOCOL), "metadata": meta}
    write_json(directory / "contract.json", contract)
    if combined:
        stage_combined(base, config, dataset)
    print(json.dumps(contract, indent=2))


def status(base, version):
    """Keep the minimal remote configuration needed to audit a private run."""
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    contract = json.loads((base / "field_kaggle/contract.json").read_text())
    owner, slug = contract["notebook"].split("/")
    response = api.process_response(api.kernel_pull_with_http_info(owner, slug, _request_timeout=30))
    cells = json.loads(response["blob"]["source"])["cells"]
    keys = ("isPrivate", "enableGpu", "enableInternet", "datasetDataSources", "kernelDataSources",
            "competitionDataSources", "currentVersionNumber", "machineShape")
    record = {key: response["metadata"][key] for key in keys}
    meta = contract["metadata"]
    digest = hashlib.sha256("".join(cells[0]["source"]).encode()).hexdigest()
    if (len(cells) != 1 or digest != contract["notebook_code_sha256"]
            or record["currentVersionNumber"] != version or record["machineShape"] != "NvidiaTeslaT4"
            or not record["isPrivate"] or not record["enableGpu"] or record["enableInternet"]
            or record["competitionDataSources"] or record["datasetDataSources"] != meta["dataset_sources"]
            or record["kernelDataSources"] != meta["kernel_sources"]):
        raise ValueError("Unexpected notebook version, permissions, GPU or inputs")
    record["status"] = api.kernels_status(contract["notebook"])["status"].lower()
    record["checked_utc"] = datetime.now(timezone.utc).isoformat()
    record["notebook_code_sha256"] = digest
    (base / "remote.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "collect", "status"))
    parser.add_argument("--account", default="con1los")
    parser.add_argument("--combined", action="store_true", help="Stage field arrays and weights as one input")
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--retry", action="store_true", help="Build the replacement for the deleted queued job")
    parser.add_argument("--wait-minutes", type=float, default=0)
    args = parser.parse_args()
    if args.action == "build":
        build(args.base, args.account, args.retry, args.combined)
    else:
        if args.action == "collect":
            collect("field", args.version, args.wait_minutes, base=args.base, output_limits=LIMITS)
        status(args.base, args.version)
