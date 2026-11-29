"""Train one Sentinel-only reference on the official GeoLifeCLEF Kaggle mount."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import signal
import time

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.warp import transform
import torch
from torch import nn

from geolifeclef.transfer_sentinel import SentinelTransfer, sentinel_channels
from scripts.v27_notebook_core import construct_patch_path, discover_data_root
from scripts.v29_notebook_core import SensorAttention, sentinel_band_indices


SEED = 20261128
PROFILES = {
    "pilot": {"train_limit": 2048, "development_limit": 384, "maximum_species": 512,
              "epochs": 2, "maximum_minutes": 22, "read_workers": 4},
    "scale": {"train_limit": 20000, "development_limit": 2048, "maximum_species": 5016,
              "epochs": 8, "maximum_minutes": 165, "read_workers": 16},
}
WIDTH = 192
BATCH = 48


def source_roles(rows, profile):
    """Allocate fixed geographic groups with metadata only."""
    frame = source_blocks(rows)
    random = np.random.default_rng(SEED)
    roles = {}
    for name, dev, limit in [("train", False, profile["train_limit"]), ("development", True, profile["development_limit"])]:
        available = frame.loc[frame.development.eq(dev)].sort_values("surveyId")
        take = random.choice(len(available), size=min(limit, len(available)), replace=False)
        chosen = available.iloc[take].sort_values("surveyId")
        if len(chosen) != limit:
            raise ValueError("Source role has insufficient rows for the fixed profile")
        roles[name] = chosen.reset_index(drop=True)
    if set(roles["train"].block) & set(roles["development"].block):
        raise ValueError("Source development blocks overlap training")
    return roles


def source_blocks(rows):
    if rows.surveyId.duplicated().any() or not np.isfinite(rows[["lon", "lat"]]).all().all():
        raise ValueError("Expected unique source survey IDs and finite coordinates")
    x, y = transform("EPSG:4326", "EPSG:6933", rows.lon.to_list(), rows.lat.to_list())
    grid = np.floor(np.column_stack([x, y]) / 100_000).astype(np.int64)
    groups = [f"{a}:{b}" for a, b in grid]
    group_dev = {key: int(hashlib.sha256(f"{SEED}:{key}".encode()).hexdigest(), 16) % 8 == 0
                 for key in sorted(set(groups))}
    return rows[["surveyId"]].assign(block=groups, development=[group_dev[key] for key in groups])


def label_arrays(pairs, roles, limit, *, species=None):
    if species is None:
        train = pairs[pairs.surveyId.isin(roles["train"].surveyId)]
        frequency = train.groupby("speciesId").size().rename("count").reset_index()
        species = frequency.loc[frequency["count"].ge(3)].sort_values(["count", "speciesId"], ascending=[False, True])
        species = np.sort(species.speciesId.iloc[:limit].to_numpy(dtype=np.int64))
    elif len(species) != limit or np.any(np.diff(species) <= 0):
        raise ValueError("Fixed source vocabulary differs from the configured size or order")
    if len(species) < 2:
        raise ValueError("Source training vocabulary is too small")
    labels, occurrence_coverage = {}, {}
    for role, frame in roles.items():
        use = pairs[pairs.surveyId.isin(frame.surveyId)]
        usable = use[use.speciesId.isin(species)]
        y = np.zeros((len(frame), len(species)), dtype=bool)
        y[pd.Index(frame.surveyId).get_indexer(usable.surveyId), np.searchsorted(species, usable.speciesId)] = True
        if not len(use) or not y.any():
            raise ValueError("The fixed source role has no usable labels")
        labels[role] = y
        occurrence_coverage[role] = len(usable) / len(use)
    return species, labels, occurrence_coverage


def read_patch(path):
    # Read the small file once from the mount. GDAL can inspect its bands and
    # georeferencing in memory instead of making auxiliary-path lookups.
    with MemoryFile(path.read_bytes()) as mem, mem.open() as src:
        if src.count != 4 or min(src.height, src.width) < 64:
            raise ValueError(f"Incompatible official Sentinel TIFF dimensions: {(src.count, src.height, src.width)}")
        order = sentinel_band_indices(src.descriptions, [value.name for value in src.colorinterp])
        values = src.read([i + 1 for i in order], out_shape=(4, 64, 64),
                          out_dtype="float32", resampling=Resampling.bilinear)
        if not np.isfinite(values).all():
            raise ValueError("Official source patch contains nonfinite values")
        info = (src.dtypes[0], str(src.crs), tuple(order), str(src.nodata),
                src.height, src.width, tuple(round(value, 6) for value in src.res))
    return np.clip(values / 10000.0, 0, 2).astype(np.float16), info


def collect_images(root, ids, role, workers):
    paths = [construct_patch_path(root / "SatelitePatches/PA-train", survey) for survey in ids]
    images = np.empty((len(paths), 4, 64, 64), np.float16)
    input_types = Counter()
    began = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (image, info) in enumerate(pool.map(read_patch, paths)):
            images[i] = image
            input_types[info] += 1
            if (i + 1) % 512 == 0 or i + 1 == len(paths):
                print(json.dumps({"stage": role, "images": i + 1, "seconds": round(time.monotonic() - began, 1)}), flush=True)
    descriptions = [{"dtype": spec[0], "crs": spec[1], "band_indices": spec[2], "nodata": spec[3],
                     "native_shape": spec[4:6], "native_resolution": spec[6], "surveys": number}
                    for spec, number in sorted(input_types.items())]
    return images, descriptions, time.monotonic() - began


def statistics(images):
    total = np.zeros(4, dtype=np.float64)
    square = total.copy()
    count = len(images) * 64 * 64
    for start in range(0, len(images), 256):
        chunk = images[start:start + 256].astype(np.float32)
        total += chunk.sum((0, 2, 3), dtype=np.float64)
        square += np.square(chunk).sum((0, 2, 3), dtype=np.float64)
    mean = total / count
    return mean.astype(np.float32), np.sqrt(np.maximum(square / count - mean**2, 1e-8)).astype(np.float32)


def make_model(species):
    return SentinelTransfer(SensorAttention(1, 1, species, WIDTH))


def batch_inputs(images, indices, mean, std, device):
    return torch.from_numpy(sentinel_channels(images[indices], mean, std)).to(device)


def sample_f1(target, predictions):
    hit = target[np.arange(len(target))[:, None], predictions].sum(1)
    return float(np.mean(2 * hit / (target.sum(1) + predictions.shape[1])))


def evaluate(model, images, labels, mean, std, k, device):
    model.eval()
    prediction = []
    with torch.inference_mode():
        for start in range(0, len(images), BATCH):
            indices = slice(start, start + BATCH)
            logits = model(batch_inputs(images, indices, mean, std, device))
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Nonfinite source development logits")
            prediction.append(torch.argsort(logits, descending=True, stable=True)[:, :k].cpu().numpy())
    return sample_f1(labels, np.concatenate(prediction))


def train(images, labels, mean, std, profile, device):
    train_labels = labels["train"]
    frequency = train_labels.sum(0)
    k = min(len(frequency), max(1, int(np.median(train_labels.sum(1)))))
    best_species = np.argsort(-frequency, kind="stable")[:k]
    baseline = sample_f1(labels["development"], np.tile(best_species, (len(labels["development"]), 1)))
    model = make_model(train_labels.shape[1]).to(device)
    ratio = np.sqrt(len(train_labels) / frequency - 1).clip(1, 32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.as_tensor(ratio, device=device, dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.02)
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(SEED)
    history = []
    for epoch in range(1, profile["epochs"] + 1):
        model.train()
        order, total = rng.permutation(len(train_labels)), 0.0
        began = time.monotonic()
        for start in range(0, len(order), BATCH):
            indices = order[start:start + BATCH]
            batch = batch_inputs(images["train"], indices, mean, std, device)
            target = torch.as_tensor(train_labels[indices], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = criterion(model(batch), target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite source training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 2.)
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach()) * len(indices)
        score = evaluate(model, images["development"], labels["development"], mean, std, k, device)
        epoch_log = {"epoch": epoch, "mean_loss": total / len(order), "development_sample_f1": score,
                     "seconds": round(time.monotonic() - began, 3)}
        print(json.dumps(epoch_log), flush=True)
        history.append(epoch_log)
    return model, {"history": history, "frequency_baseline_sample_f1": baseline, "training_median_top_k": k}


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_reference_images(rows, development, images, output):
    """Save a geographically dispersed, label-free source QA slice privately."""
    years = rows.set_index("surveyId").year
    eligible = development.loc[development.surveyId.map(years).between(2017, 2022)]
    ranked = eligible.assign(rank=eligible.surveyId.map(
        lambda value: hashlib.sha256(f"image-qa:{SEED}:{value}".encode()).hexdigest()))
    anchor = ranked.sort_values("rank").drop_duplicates("block").head(16)
    if len(anchor) < 8:
        raise ValueError("Insufficient source imagery QA anchors")
    np.savez_compressed(output, survey_ids=anchor.surveyId.to_numpy(np.int64),
                        reflectance=images[anchor.index.to_numpy()])
    return {"count": len(anchor), "sha256": file_sha(output)}


def main(profile_name, output, root=None):
    profile = PROFILES[profile_name]
    output.mkdir(parents=True, exist_ok=True)
    receipt = output / "source_report.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    if not torch.cuda.is_available():
        raise RuntimeError("Source training requires a Kaggle CUDA run")
    began = time.monotonic()

    def expire(*_):
        raise TimeoutError("Fixed source profile wall time exceeded")

    signal.signal(signal.SIGALRM, expire)
    signal.alarm(profile["maximum_minutes"] * 60)
    try:
        torch.manual_seed(SEED)
        torch.set_num_threads(4)
        device = torch.device("cuda")
        root = discover_data_root([Path("/kaggle/input")]) if root is None else root
        metadata = root / "GLC25_PA_metadata_train.csv"
        rows = pd.read_csv(metadata, usecols=["surveyId", "lon", "lat", "year"]).drop_duplicates()
        if len(rows) != 88987:
            raise ValueError("GeoLifeCLEF PA training survey count changed")
        roles = source_roles(rows, profile)
        pairs = pd.read_csv(metadata, usecols=["surveyId", "speciesId"]).dropna().drop_duplicates().astype(np.int64)
        species, labels, occurrence_coverage = label_arrays(pairs, roles, profile["maximum_species"])
        images, source_format, read_times = {}, {}, {}
        for role, frame in roles.items():
            images[role], source_format[role], read_times[role] = collect_images(
                root, frame.surveyId, role, profile["read_workers"])
        mean, std = statistics(images["train"])
        model, training = train(images, labels, mean, std, profile, device)
        reference = None
        if profile_name == "pilot":
            reference = save_reference_images(rows, roles["development"], images["development"],
                                              output / "source_reference_patches.npz")
        path = output / "sentinel_encoder.pt"
        torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items() if not k.startswith("head.")},
                    "mean": torch.from_numpy(mean), "std": torch.from_numpy(std), "width": WIDTH}, path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        restored = make_model(len(species)).to(device).eval()
        keys = restored.load_state_dict(checkpoint["state_dict"], strict=False)
        if set(keys.missing_keys) != {"head.weight", "head.bias"} or keys.unexpected_keys:
            raise ValueError("Sentinel encoder checkpoint does not reload exactly")
        with torch.inference_mode():
            x = batch_inputs(images["development"], slice(0, 8), mean, std, device)
            error = float(torch.max(torch.abs(model.features(x) - restored.features(x))))
        if error > 1e-6:
            raise ValueError("Weights-only checkpoint feature check failed")
        sample = images["train"][::max(1, len(images["train"]) // 64)].astype(np.float32)
        report = {"status": "passed", "profile": profile_name, "parameters": profile,
                  "finished_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.monotonic() - began,
                  "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "source_species": len(species),
                  "model_parameters": sum(value.numel() for value in model.parameters()), "metadata_sha256": file_sha(metadata),
                  "source_roles": {name: {"rows": len(frame), "spatial_blocks": frame.block.nunique(),
                      "survey_ids_sha256": hashlib.sha256(frame.surveyId.to_numpy(dtype="<i8").tobytes()).hexdigest()}
                                   for name, frame in roles.items()}, "source_tiff_formats": source_format,
                  "image_loading_seconds": read_times,
                  "reflectance_mean_rgb_nir": mean.tolist(), "reflectance_std_rgb_nir": std.tolist(),
                  "reflectance_quantiles_01_50_99_rgb_nir": np.quantile(sample, [.01, .5, .99], axis=(0, 2, 3)).tolist(),
                  "source_occurrence_coverage": occurrence_coverage, "training": training,
                  "checkpoint_sha256": file_sha(path), "checkpoint_bytes": path.stat().st_size,
                  "checkpoint_feature_reproduction_max_absolute_error": error,
                  "private_reference_images": reference,
                  "target_labels_read": False, "competition_submission": False}
        receipt.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(report), flush=True)
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working"))
    args = parser.parse_args()
    main(args.profile, args.output)
