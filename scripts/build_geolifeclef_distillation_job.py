"""Build, retrieve and verify the private GeoLifeCLEF distillation experiments."""

import argparse
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from build_geolifeclef_transfer_source_job import ROOT, RUNNER, TRANSFER, V27, V29, select, write_json
from collect_geolifeclef_target_transfer import collect
from geolifeclef.transfer_sentinel import sentinel_channels
from run_geolifeclef_distillation_field import (
    FIELD_ARMS, field_array_metadata, field_plans, paired_field_contrasts, summarize_field,
)
from run_geolifeclef_distillation_source import (
    ARMS, array_sha, source_design, source_identity, source_scores, source_top_k,
)
from run_geolifeclef_target_transfer import arrays, score
from run_geolifeclef_transfer_source import SEED, WIDTH, file_sha, make_model
from validate_geolifeclef_target_transfer import compare


RESULTS = ROOT / "results" / "geolifeclef_distillation"
CONFIG = ROOT / "configs" / "geolifeclef_distillation_pilot_v1.json"
SOURCE_RUNNER = ROOT / "scripts" / "run_geolifeclef_distillation_source.py"
V32 = ROOT / "scripts" / "v32_notebook_core.py"
FIELD_RUNNER = ROOT / "scripts" / "run_geolifeclef_distillation_field.py"
TRANSFER_TARGET = ROOT / "scripts" / "run_geolifeclef_target_transfer.py"
DIAGNOSTICS = ROOT / "scripts" / "geolifeclef_target_diagnostics.py"
TARGET_JOBS = ROOT / "data" / "geolifeclef_transfer" / "target_v1"
FIELD_PACKAGES = {
    "nmavros": TARGET_JOBS / "diagnostics_nmavros_kaggle" / "dataset",
    "con1los": TARGET_JOBS / "assessment_kaggle" / "dataset",
}
FIELD_PACKAGE = FIELD_PACKAGES["nmavros"]
SOURCE_OUTPUTS = {
    "source_distillation_report.json": 128 * 1024,
    "source_distillation_ranks.npz": 1024**2,
    "source_distillation_encoders.pt": 32 * 1024**2,
}
FIELD_OUTPUTS = {
    "field_distillation_report.json": 128 * 1024,
    "field_distillation_ranks.npz": 2 * 1024**2,
}


@dataclass(frozen=True)
class Study:
    name: str
    base: Path
    config: Path

    def report(self, role):
        return RESULTS / f"{role}_{self.name}_v1.json"

    def slug(self, role):
        if self.name == "scale":
            return f"glc25-distill-{role}-scale-v1-20261129"
        return f"glc25-climate-soil-distill-{role}-v1-20261129"


STUDIES = {
    "pilot": Study("pilot", ROOT / "data" / "geolifeclef_distillation_v1", CONFIG),
    "scale": Study("scale", ROOT / "data" / "geolifeclef_distillation_scale_v1",
                   ROOT / "configs" / "geolifeclef_distillation_scale_v1.json"),
}


def source_code(config, config_sha):
    local = SOURCE_RUNNER.read_text()
    body = local[local.index("ARMS ="):].rstrip()
    imports = """from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import time
from types import SimpleNamespace
from typing import Iterable

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.warp import transform
import torch
from torch import nn
from torch.nn import functional as F"""
    return "\n\n".join([
        imports,
        f"SEED = {SEED}\nWIDTH = {WIDTH}",
        select(V27.read_text(), ("discover_data_root", "construct_patch_path", "ConvResidual", "aligned_environment")),
        "legacy = SimpleNamespace(ConvResidual=ConvResidual)",
        select(V29.read_text(), ("SensorAttention", "sentinel_band_indices")),
        select(V32.read_text(), ("asymmetric_loss",)),
        select(TRANSFER.read_text(), ("sentinel_channels", "SentinelTransfer")),
        select(RUNNER.read_text(), ("source_blocks", "source_roles", "label_arrays", "read_patch", "collect_images",
                                    "statistics", "make_model", "file_sha")),
        body,
        f"source_run({config!r}, {config_sha!r}, Path('/kaggle/working'))",
    ]) + "\n"


def build_notebook(study, role, account, code, competition, datasets=(), kernels=(), **inputs):
    compile(code, f"{role}_distillation.ipynb", "exec")
    job = study.base / f"{role}_kaggle"
    job.mkdir(parents=True, exist_ok=False)
    file_name = f"{role}_distillation.ipynb"
    slug = study.slug(role)
    notebook = f"{account}/{slug}"
    write_json(job / file_name, {
        "cells": [{"cell_type": "code", "id": f"distillation-{role}", "execution_count": None,
                   "metadata": {}, "outputs": [], "source": code.splitlines(keepends=True)}],
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    })
    write_json(job / "kernel-metadata.json", {
        "id": notebook, "title": slug.replace("-", " ").title(), "code_file": file_name,
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
        "enable_internet": False, "dataset_sources": list(datasets), "competition_sources": list(competition),
        "kernel_sources": list(kernels),
    })
    write_json(job / "contract.json", {
        "notebook": notebook, "config_sha256": file_sha(study.config),
        "notebook_code_sha256": hashlib.sha256(code.encode()).hexdigest(), **inputs,
    })
    print(notebook, flush=True)


def source_inputs(config):
    metadata = ROOT / "data" / "raw" / "GLC25_PA_metadata_train.csv"
    if file_sha(metadata) != config["metadata_sha256"]:
        raise ValueError("The pinned official metadata snapshot changed")
    raw = pd.read_csv(metadata, usecols=["surveyId", "speciesId", "lat", "lon", "year"])
    return source_design(raw, config)


def build_source(study, account):
    config = json.loads(study.config.read_text())
    if study.name == "scale":
        source_inputs(config["source"])
    build_notebook(study, "source", account, source_code(config, file_sha(study.config)), ("geolifeclef-2025",))


def field_code(config, config_sha, inputs_sha, checkpoint_sha, target_policy_sha):
    local = FIELD_RUNNER.read_text()
    body = local[local.index("FIELD_ARMS ="):].rstrip()
    imports = """from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn"""
    return "\n\n".join([
        imports,
        f"WIDTH = {WIDTH}",
        select(V27.read_text(), ("ConvResidual",)),
        "legacy = SimpleNamespace(ConvResidual=ConvResidual)",
        select(V29.read_text(), ("SensorAttention",)),
        select(TRANSFER.read_text(), ("sentinel_channels", "SentinelTransfer")),
        select(RUNNER.read_text(), ("make_model",)),
        select(DIAGNOSTICS.read_text(), ("stratified_half",)),
        select(TRANSFER_TARGET.read_text(), ("file_digest", "unique_file", "arrays", "supported_classes",
                                              "predict", "train_arm", "score", "paired")),
        body,
        f"field_run({config!r}, {config_sha!r}, {inputs_sha!r}, {checkpoint_sha!r}, "
        f"{target_policy_sha!r}, Path('/kaggle/working'))",
    ]) + "\n"


def field_package(anchor=None, *, package=FIELD_PACKAGE):
    contract = json.loads((TARGET_JOBS / "assessment_kaggle" / "contract.json").read_text())
    path = package / "target_transfer_inputs_v1.json"
    inputs = json.loads(path.read_text())
    policy = package / "target_transfer_policy.json"
    if (file_sha(path) != contract["package_sha256"] or file_sha(policy) != contract["policy_sha256"]
            or inputs["role"] != "assessment"):
        raise ValueError("The historical numeric field package changed")
    if anchor is not None and (
        file_sha(path) != anchor["inputs_sha256"] or file_sha(policy) != anchor["target_policy_sha256"]
    ):
        raise ValueError("The numeric package or target policy differs from the field pilot")
    dataset = json.loads((package / "dataset-metadata.json").read_text())["id"]
    return inputs, json.loads(policy.read_text()), dataset, file_sha(path), file_sha(policy)


def build_field(study, account):
    source = json.loads(study.report("source").read_text())
    if not source["validation"]["source_roles_rankings_and_matched_updates_reconciled"]:
        raise ValueError("Expected the verified source run before field work")
    config = json.loads(study.config.read_text())
    if source["config_sha256"] != file_sha(study.config):
        raise ValueError("The source checkpoint has a different training contract")
    package = FIELD_PACKAGES[account]
    inputs, policy, dataset, input_sha, target_policy_sha = field_package(config.get("field_anchor"), package=package)
    kernel = source["validation"]["kernel"]
    if not all(value.split("/")[0] == account for value in (kernel, dataset)):
        raise ValueError("Both private mounts must belong to the authenticated account")
    for name in policy["cohorts"]:
        _, truth, _, fold, group, _ = arrays(package / f"{name}.npz",
                                            inputs["cohorts"][name]["array_sha256"], config["field"]["folds"])
        field_plans(truth, fold, group, config["field"], policy)
    checkpoint_sha = source["checkpoint_sha256"]
    code = field_code(config, file_sha(study.config), input_sha, checkpoint_sha, target_policy_sha)
    build_notebook(study, "field", account, code, (), datasets=(dataset,), kernels=(kernel,), inputs_sha256=input_sha,
                   checkpoint_sha256=checkpoint_sha, target_policy_sha256=target_policy_sha)


def checked_outputs(study, role, names):
    contract = json.loads((study.base / f"{role}_kaggle" / "contract.json").read_text())
    output = study.base / f"{role}_kaggle_output"
    receipt = json.loads((output / "kaggle_retrieval.json").read_text())
    if (receipt["status"] != "complete" or receipt["kernel"] != contract["notebook"]
            or receipt["notebook_code_sha256"] != contract["notebook_code_sha256"]
            or contract["config_sha256"] != file_sha(study.config)
            or receipt["files_sha256"] != {name: file_sha(output / name) for name in names}):
        raise ValueError("Private Kaggle output fails notebook, policy or file verification")
    return contract, output, receipt


def check_encoders(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (set(checkpoint) != {"encoders", "mean", "std", "width"} or checkpoint["width"] != WIDTH
            or set(checkpoint["encoders"]) != set(ARMS)):
        raise ValueError("Unexpected encoder checkpoint structure")
    torch.set_num_threads(2)
    raw = np.random.default_rng(17).uniform(0, .6, (2, 4, 64, 64)).astype(np.float32)
    probe = torch.from_numpy(sentinel_channels(raw, checkpoint["mean"].numpy(), checkpoint["std"].numpy()))
    feature_hash = {}
    for arm, weights in checkpoint["encoders"].items():
        vectors = []
        for count in (3, 7):
            model = make_model(count).eval()
            receipt = model.load_state_dict(weights, strict=False)
            if (set(receipt.missing_keys) != {"head.weight", "head.bias"} or receipt.unexpected_keys
                    or not all(torch.isfinite(tensor).all() for tensor in weights.values())):
                raise ValueError(f"Encoder fails the new classification head contract for {arm}")
            with torch.inference_mode():
                vectors.append(model.features(probe))
        if not torch.equal(*vectors) or not torch.isfinite(vectors[0]).all():
            raise ValueError("The source encoder changed features with the number of target species")
        feature_hash[arm] = array_sha(vectors[0].numpy())
    if len(set(feature_hash.values())) != len(ARMS):
        raise ValueError("One of the exported arms duplicates another arm")
    return feature_hash


def verify_source(study):
    contract, output, receipt = checked_outputs(study, "source", SOURCE_OUTPUTS)
    report = json.loads((output / "source_distillation_report.json").read_text())
    config = json.loads(study.config.read_text())["source"]
    path = output / "source_distillation_encoders.pt"
    ranked_path = output / "source_distillation_ranks.npz"
    if (report["status"] != "passed" or report["config_sha256"] != contract["config_sha256"]
            or report["target_labels_read"] or report["competition_submission"]
            or not 0 < report["elapsed_seconds"] <= config["maximum_minutes"] * 60
            or report["checkpoint_sha256"] != file_sha(path) or report["ranks_sha256"] != file_sha(ranked_path)):
        raise ValueError("The source experiment report differs from its contract")
    roles, vocabulary, labels, coverage, partition = source_inputs(config)
    if (report["metadata_sha256"] != config["metadata_sha256"]
            or report["source_roles"] != source_identity(roles) or report["source_occurrence_coverage"] != coverage
            or report["vocabulary_sha256"] != array_sha(vocabulary.astype("<i8"))
            or report["source_species"] != len(vocabulary)
            or set(report["source_patch_geometry"]) != set(roles)):
        raise ValueError("The source roles, vocabulary or imagery do not reproduce")
    for role, specs in report["source_patch_geometry"].items():
        if (sum(spec["surveys"] for spec in specs) != len(roles[role])
                or any(spec["native_shape"] != [64, 64] or spec["native_resolution"] != [10.0, 10.0]
                       or spec["band_indices"] != [0, 1, 2, 3] for spec in specs)):
            raise ValueError("Some source inputs do not follow the pinned Sentinel geometry")
    if {name: data["source"] for name, data in report["environmental_tables"].items()} != config["environmental_tables"]:
        raise ValueError("The teacher read unexpected environmental sources")
    if study.name == "scale":
        pilot = json.loads(STUDIES["pilot"].report("source").read_text())
        for name, data in report["environmental_tables"].items():
            if any(data[key] != pilot["environmental_tables"][name][key] for key in ("sha256", "columns")):
                raise ValueError("A source environmental table differs from the pilot")
    folds = report["teacher_folds"]
    if [row["fold"] for row in folds] != list(range(config["teacher_folds"])):
        raise ValueError("The source teacher folds are incomplete")
    supported = 0
    for fold, row in enumerate(folds):
        fit, pred = np.flatnonzero(partition != fold), np.flatnonzero(partition == fold)
        count = int((labels["train"][fit].sum(0) >= config["minimum_teacher_occurrences"]).sum())
        supported += len(pred) * count
        if (row["fit_surveys"] != len(fit) or row["soft_target_surveys"] != len(pred)
                or row["supported_species"] != count
                or row["fit_blocks"] != roles["train"].iloc[fit].block.nunique()
                or row["soft_target_blocks"] != roles["train"].iloc[pred].block.nunique()
                or row["soft_target_order_sha256"] != array_sha(roles["train"].iloc[pred].surveyId.to_numpy(dtype="<i8"))):
            raise ValueError("A teacher fold is inconsistent with the locked prediction roles")
        check_fits(row["fits"], ARMS[1:], len(fit), config)
    if (not math.isclose(report["teacher_supported_target_fraction"], supported / labels["train"].size, abs_tol=1e-7)
            or report["mean_supported_teacher_logit_distance"] <= 0.0):
        raise ValueError("The teacher signal coverage or separation cannot be validated")
    check_fits(report["student_fits"], ARMS, len(labels["train"]), config)
    with np.load(ranked_path, allow_pickle=False) as archive:
        ranked = dict(archive)
    if set(ranked) != {*ARMS, "frequency", "teacher_image_teacher", "teacher_environment_teacher"}:
        raise ValueError("Incomplete source development predictions")
    frequency = labels["train"].sum(0)
    k = source_top_k(labels["train"], config)
    for matrix in ranked.values():
        if (matrix.shape != (len(labels["development"]), k) or matrix.dtype.kind not in "iu"
                or matrix.min() < 0 or matrix.max() >= len(vocabulary)
                or np.any(np.diff(np.sort(matrix, axis=1), axis=1) == 0)):
            raise ValueError("Invalid class ranking in the source artifact")
    if (report["top_k"] != k or not np.all(ranked["frequency"] == np.argsort(-frequency, kind="stable")[:k])
            or not all(math.isclose(report["development_sample_f1"][key], value, abs_tol=1e-12)
                       for key, value in source_scores(labels["development"], ranked).items())):
        raise ValueError("Reported source development F1 differs from the returned predictions")
    report["validation"] = {**receipt, "target_head_feature_sha256": check_encoders(path),
                            "source_roles_rankings_and_matched_updates_reconciled": True}
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_json(study.report("source"), report)
    print(json.dumps(report["development_sample_f1"], indent=2))


def check_fits(fits, arms, rows, config):
    expected = math.ceil(rows / config["batch_size"]) * config["epochs"]
    if (set(fits) != set(arms) or len({fit["initial_state_sha256"] for fit in fits.values()}) != 1
            or any(fit["updates"] != expected or len(fit["epoch_mean_loss"]) != config["epochs"]
                   or not np.isfinite(fit["epoch_mean_loss"]).all() for fit in fits.values())):
        raise ValueError("A training match or fixed update budget does not verify")


def field_scores(report, ranks_path, inputs, policy, config):
    with np.load(ranks_path, allow_pickle=False) as archive:
        all_ranks = dict(archive)
    verified_scores = {}
    for name in policy["cohorts"]:
        result = report["cohorts"][name]
        _, truth, unknown, fold, group, _ = arrays(
            FIELD_PACKAGE / f"{name}.npz", inputs["cohorts"][name]["array_sha256"], config["folds"]
        )
        plans = field_plans(truth, fold, group, config, policy)
        scores = {arm: np.full((len(config["seeds"]), len(truth)), np.nan) for arm in FIELD_ARMS}
        cover = {"half": 0, "full": 0}
        for number, (row, (heldout, choices)) in enumerate(zip(result["folds"], plans, strict=True)):
            expected_budgets = {budget: field_array_metadata(*option, policy["fit"])
                                for budget, option in choices.items()}
            if (row["fold"] != number or row["evaluation_plots"] != len(heldout)
                    or row["evaluation_groups"] != len(np.unique(group[heldout]))
                    or row["budgets"] != expected_budgets
                    or [item["seed"] for item in row["seeds"]] != config["seeds"]):
                raise ValueError("A reported field split or label budget differs from the locked design")
            for budget, (_, classes, _) in choices.items():
                cover[budget] += int(truth[heldout][:, classes].sum())
            for i, item in enumerate(row["seeds"]):
                arms = item["arms"]
                if set(arms) != set(FIELD_ARMS) or len({
                        value["head_initial_sha256"] for arm, value in arms.items() if arm.endswith("_half")
                        }) != 1:
                    raise ValueError("The matched half-label field heads are inconsistent")
                for arm, details in arms.items():
                    budget = "full" if arm == "labels_full" else "half"
                    _, classes, k = choices[budget]
                    ranked = all_ranks.pop(f"{name}_{number}_{item['seed']}_{arm}")
                    if (ranked.shape != (len(heldout), k) or ranked.dtype.kind not in "iu"
                            or not np.isin(ranked, classes).all()
                            or np.any(np.diff(np.sort(ranked, axis=1), axis=1) == 0)
                            or details["updates"] != expected_budgets[budget]["updates"]):
                        raise ValueError("Field prediction sets or update counts do not verify")
                    scores[arm][i, heldout] = score(truth[heldout], unknown[heldout], ranked)[0]
        summary = summarize_field(scores, group, config, policy)
        summary["heldout_occurrence_support"] = {budget: count / int(truth.sum()) for budget, count in cover.items()}
        compare({key: value for key, value in result.items() if key != "folds"}, summary)
        verified_scores[name] = (scores, group)
    if all_ranks:
        raise ValueError("The Kaggle output contains unexpected field predictions")
    return verified_scores


def verify_field(study):
    contract, output, receipt = checked_outputs(study, "field", FIELD_OUTPUTS)
    report = json.loads((output / "field_distillation_report.json").read_text())
    study_config = json.loads(study.config.read_text())
    config = study_config["field"]
    inputs, policy, _, input_sha, target_policy_sha = field_package(study_config.get("field_anchor"))
    source = json.loads(study.report("source").read_text())
    ranks_path = output / "field_distillation_ranks.npz"
    expected = {"inputs_sha256": input_sha, "target_policy_sha256": target_policy_sha,
                "checkpoint_sha256": source["checkpoint_sha256"], "config_sha256": file_sha(study.config)}
    if (any(contract[key] != value or report[key] != value for key, value in expected.items())
            or report["status"] != "passed" or report["role"] != "previously_inspected_field_development"
            or report["fresh_assessment"] or report["competition_submission"]
            or report["ranks_sha256"] != file_sha(ranks_path)
            or not 0 < report["elapsed_seconds"] <= config["maximum_minutes"] * 60
            or set(report["cohorts"]) != set(policy["cohorts"])):
        raise ValueError("The private field report differs from the pinned inputs or field role")
    scores = field_scores(report, ranks_path, inputs, policy, config)
    if study.name == "scale":
        pilot = STUDIES["pilot"]
        pilot_config = json.loads(pilot.config.read_text())["field"]
        pilot_report = json.loads(pilot.report("field").read_text())
        _, pilot_output, _ = checked_outputs(pilot, "field", FIELD_OUTPUTS)
        if (pilot_config != config or pilot_report["inputs_sha256"] != input_sha
                or pilot_report["target_policy_sha256"] != target_policy_sha):
            raise ValueError("Field-scale comparison requires the same field contract as the pilot")
        prior = field_scores(pilot_report, pilot_output / ranks_path.name, inputs, policy, config)
        report["paired_contrast_change_since_pilot"] = {
            name: paired_field_contrasts({arm: values[arm] - prior[name][0][arm] for arm in FIELD_ARMS},
                                         groups, policy)[0]
            for name, (values, groups) in scores.items()
        }
    report["validation"] = {**receipt, "prediction_sets_scores_and_update_counts_reconciled": True}
    write_json(study.report("field"), report)
    print(json.dumps({name: data["sample_f1"] for name, data in report["cohorts"].items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = {"build-source": build_source, "build-field": build_field,
               "verify-source": verify_source, "verify-field": verify_field}
    parser.add_argument("action", choices=(*actions, "collect-source", "collect-field"))
    parser.add_argument("--profile", choices=STUDIES, default="pilot")
    parser.add_argument("--account", default="nmavros")
    parser.add_argument("--work-dir", type=Path, help="Use a separate notebook and retrieval directory")
    parser.add_argument("--version", default=1, type=int)
    parser.add_argument("--wait-minutes", default=0, type=float)
    args = parser.parse_args()
    study = STUDIES[args.profile]
    if args.work_dir is not None:
        study = replace(study, base=args.work_dir)
    if args.action.startswith("build-"):
        actions[args.action](study, args.account)
    elif args.action.startswith("collect-"):
        role = args.action.removeprefix("collect-")
        limits = SOURCE_OUTPUTS if role == "source" else FIELD_OUTPUTS
        collect(role, args.version, args.wait_minutes, base=study.base, output_limits=limits)
    else:
        actions[args.action](study)
