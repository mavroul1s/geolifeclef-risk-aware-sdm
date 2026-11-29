"""Verify the frozen private Kaggle export and prepare the aggregate source receipt."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from build_geolifeclef_transfer_source_job import notebook_code
from run_geolifeclef_transfer_source import PROFILES, WIDTH, file_sha, make_model, source_roles
from geolifeclef.transfer_sentinel import sentinel_channels


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data" / "geolifeclef_transfer"
RESULTS = ROOT / "results" / "geolifeclef_transfer"


def verify():
    submitted = json.loads((RESULTS / "source_scale_submission.json").read_text())
    package = BASE / "source_scale_job_r2"
    notebook = json.loads((package / "source_transfer.ipynb").read_text())
    kaggle = json.loads((package / "kernel-metadata.json").read_text())
    code = "".join(notebook["cells"][0]["source"])
    code_sha = hashlib.sha256(code.encode()).hexdigest()
    if (len(notebook["cells"]) != 1 or code_sha != submitted["notebook_code_sha256"]
            or code != notebook_code("scale")
            or any(file_sha(ROOT / file) != expected for file, expected in submitted["files_sha256"].items())
            or kaggle["id"] != submitted["kernel"] or submitted["version"] != 1
            or not kaggle["is_private"] or not kaggle["enable_gpu"] or kaggle["enable_internet"]
            or kaggle["competition_sources"] != ["geolifeclef-2025"]
            or kaggle["dataset_sources"] or kaggle["kernel_sources"]):
        raise ValueError("The frozen source notebook or Kaggle inputs do not match its submission receipt")

    output = BASE / "source_scale_output"
    path = output / "sentinel_encoder.pt"
    report_path = output / "source_report.json"
    report = json.loads(report_path.read_text())
    profile = PROFILES["scale"]
    if (report["status"] != "passed" or report["profile"] != "scale" or report["parameters"] != profile
            or report["target_labels_read"] or report["competition_submission"]
            or report["elapsed_seconds"] > profile["maximum_minutes"] * 60
            or report["checkpoint_sha256"] != file_sha(path)
            or report["checkpoint_bytes"] != path.stat().st_size
            or report["checkpoint_feature_reproduction_max_absolute_error"] != 0.0):
        raise ValueError("The returned GeoLifeCLEF checkpoint or execution report did not verify")

    metadata = ROOT / "data" / "raw" / "GLC25_PA_metadata_train.csv"
    if file_sha(metadata) != report["metadata_sha256"]:
        raise ValueError("Source metadata input hash changed")
    rows = pd.read_csv(metadata, usecols=["surveyId", "lon", "lat", "year"]).drop_duplicates()
    roles = source_roles(rows, profile)
    for name, frame in roles.items():
        expected = {
            "rows": len(frame), "spatial_blocks": int(frame.block.nunique()),
            "survey_ids_sha256": hashlib.sha256(frame.surveyId.to_numpy(dtype="<i8").tobytes()).hexdigest(),
        }
        if report["source_roles"][name] != expected:
            raise ValueError(f"The {name} split differs from the frozen source split")
        formats = report["source_tiff_formats"][name]
        if (sum(row["surveys"] for row in formats) != len(frame)
                or any(row["native_shape"] != [64, 64] or row["native_resolution"] != [10., 10.]
                       or row["band_indices"] != [0, 1, 2, 3] for row in formats)):
            raise ValueError("A source TIFF does not match the 640 m RGB–NIR input contract")

    history = report["training"]["history"]
    if ([item["epoch"] for item in history] != list(range(1, profile["epochs"] + 1))
            or not all(0 <= item["development_sample_f1"] <= 1 and np.isfinite(item["mean_loss"])
                       for item in history)
            or not 0 <= report["training"]["frequency_baseline_sample_f1"] <= 1):
        raise ValueError("Reported development scores or the fixed training schedule changed")

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    mean, std = checkpoint["mean"], checkpoint["std"]
    if (set(checkpoint) != {"state_dict", "mean", "std", "width"} or checkpoint["width"] != WIDTH
            or mean.tolist() != report["reflectance_mean_rgb_nir"]
            or std.tolist() != report["reflectance_std_rgb_nir"]
            or not all(torch.isfinite(tensor).all() for tensor in checkpoint["state_dict"].values())):
        raise ValueError("Incompatible normalization or encoder parameters")
    torch.set_num_threads(2)
    probe = np.random.default_rng(1234).uniform(0, .6, (2, 4, 64, 64)).astype(np.float32)
    x = torch.from_numpy(sentinel_channels(probe, mean.numpy(), std.numpy()))
    features = []
    for head_width in (7, 11):
        model = make_model(head_width).eval()
        keys = model.load_state_dict(checkpoint["state_dict"], strict=False)
        if set(keys.missing_keys) != {"head.weight", "head.bias"} or keys.unexpected_keys:
            raise ValueError("The encoder does not load with a fresh target classifier")
        with torch.inference_mode():
            activation = model.features(x)
            if activation.shape != (2, 2 * WIDTH) or not torch.isfinite(activation).all():
                raise ValueError("Encoder activations failed a shape or finiteness check")
            features.append(activation)
    if not torch.equal(*features):
        raise ValueError("Target head size changed the encoder activations")

    report["validation"] = {
        "kernel": submitted["kernel"],
        "version": submitted["version"],
        "notebook_code_sha256": code_sha,
        "remote_report_sha256": file_sha(report_path),
        "source_metadata_rows": len(rows),
        "source_splits_reproduced": True,
        "local_synthetic_encoder_activations_identical_across_two_target_heads": True,
        "checkpoint_epoch": history[-1]["epoch"],
    }
    return report


if __name__ == "__main__":
    verified = verify()
    with (RESULTS / "source_scale.json").open("x") as stream:
        json.dump(verified, stream, indent=2, allow_nan=False)
        stream.write("\n")
