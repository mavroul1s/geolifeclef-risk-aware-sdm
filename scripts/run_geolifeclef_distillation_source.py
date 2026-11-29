"""Fit the GeoLifeCLEF teacher and students on a private Kaggle GPU."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from geolifeclef.transfer_sentinel import sentinel_channels
from scripts.run_geolifeclef_transfer_source import (
    WIDTH, collect_images, file_sha, label_arrays, make_model, source_blocks, source_roles, statistics,
)
from scripts.v27_notebook_core import aligned_environment, discover_data_root
from scripts.v29_notebook_core import SensorAttention
from scripts.v32_notebook_core import asymmetric_loss


ARMS = ("labels", "image_teacher", "environment_teacher")


class ClimateSoilTeacher(nn.Module):
    """Keep the v32 Sentinel trunk, environmental projection and attention blocks."""

    def __init__(self, environment_dim, species):
        super().__init__()
        base = SensorAttention(environment_dim, 1, species, WIDTH)
        self.image, self.environment = base.image, base.environment
        self.cls, self.encoder, self.norm, self.head = base.cls, base.encoder, base.norm, base.head
        self.position = nn.Parameter(
            torch.cat((base.position.detach()[:, :65], base.position.detach()[:, -2:-1]), 1)
        )

    def forward(self, images, environment):
        image = self.image(images).flatten(2).transpose(1, 2)
        env = self.environment(environment)[:, None]
        if self.training:
            image, env = [tokens * torch.bernoulli(tokens.new_full((len(tokens), 1, 1), .9))
                          for tokens in (image, env)]
        tokens = torch.cat((self.cls.expand(len(image), -1, -1), image, env), 1)
        encoded = self.encoder(tokens + self.position)
        return self.head(self.norm(torch.cat((encoded[:, 0], encoded[:, 1:].mean(1)), 1)))


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def state_sha(model):
    digest = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def source_identity(roles):
    return {
        role: {"surveys": len(rows), "blocks": int(rows.block.nunique()),
               "ordered_survey_sha256": array_sha(rows.surveyId.to_numpy(dtype="<i8"))}
        for role, rows in roles.items()
    }


def teacher_partitions(blocks, count):
    """Assign whole blocks to folds, balancing survey counts deterministically."""
    group, inverse, size = np.unique(blocks, return_inverse=True, return_counts=True)
    if len(group) < count:
        raise ValueError("Not enough source spatial blocks for teacher cross-fitting")
    allocation = np.empty(len(group), dtype=np.int16)
    totals = [0] * count
    for g in sorted(range(len(group)), key=lambda i: (-size[i], group[i])):
        fold = min(range(count), key=lambda i: (totals[i], i))
        allocation[g] = fold
        totals[fold] += int(size[g])
    return allocation[inverse]


def teacher_order_hashes(training, partition, count):
    return [array_sha(training.loc[partition == fold, "surveyId"].to_numpy(dtype="<i8"))
            for fold in range(count)]


def expand_source_training(frame, training, partition, total, count, seed):
    """Keep the pilot rows and fold membership, then draw evenly within those blocks."""
    if total % count:
        raise ValueError("Source scale must balance survey counts across teacher folds")
    block_folds = training[["block"]].assign(teacher_fold=partition).drop_duplicates()
    if block_folds.block.duplicated().any():
        raise ValueError("A pilot training block spans multiple teacher folds")
    block_folds = block_folds.set_index("block")["teacher_fold"]
    eligible = frame.loc[
        ~frame.development & frame.block.isin(block_folds.index) & ~frame.surveyId.isin(training.surveyId)
    ].sort_values("surveyId")
    random = np.random.default_rng(seed)
    additions = []
    for fold in range(count):
        pool = eligible.loc[eligible.block.isin(block_folds.index[block_folds == fold])]
        size = total // count - int(np.count_nonzero(partition == fold))
        if not 0 <= size <= len(pool):
            raise ValueError("A fixed teacher fold has insufficient expansion surveys")
        additions.append(pool.iloc[random.choice(len(pool), size=size, replace=False)])
    expanded = pd.concat([training, *additions]).sort_values("surveyId").reset_index(drop=True)
    return expanded, expanded.block.map(block_folds).to_numpy(dtype=np.int16)


def source_design(raw, source):
    """Rebuild the exact pilot, and add rows only if the scale design is selected."""
    rows = raw.drop(columns="speciesId").drop_duplicates()
    pairs = raw[["surveyId", "speciesId"]].dropna().drop_duplicates().astype(np.int64)
    anchor = source.get("scale_anchor")
    roles = source_roles(rows, source if anchor is None else {
        "train_limit": anchor["source_roles"]["train"]["surveys"],
        "development_limit": source["development_limit"],
    })
    species, labels, coverage = label_arrays(pairs, roles, source["maximum_species"])
    count = source["teacher_folds"]
    partition = teacher_partitions(roles["train"].block.to_numpy(), count)
    if anchor is not None:
        if (source_identity(roles) != anchor["source_roles"]
                or array_sha(species.astype("<i8")) != anchor["vocabulary_sha256"]
                or teacher_order_hashes(roles["train"], partition, count) != anchor["teacher_order_sha256"]
                or source_top_k(labels["train"], {}) != source["top_k"]):
            raise ValueError("The frozen pilot surveys, vocabulary, teacher folds or decoder changed")
        roles["train"], partition = expand_source_training(
            source_blocks(rows), roles["train"], partition, source["train_limit"], count,
            anchor["expansion_seed"],
        )
        if {"source_roles": source_identity(roles),
            "teacher_order_sha256": teacher_order_hashes(roles["train"], partition, count)} != source["scale_split"]:
            raise ValueError("The expanded surveys or teacher folds differ from the frozen split")
        species, labels, coverage = label_arrays(pairs, roles, source["maximum_species"], species=species)
    return roles, species, labels, coverage, partition


def source_top_k(train_labels, source):
    return source.get("top_k", min(train_labels.shape[1], max(1, int(np.median(train_labels.sum(1))))))


def image_tensor(raw_images, mean, std, device):
    images = torch.empty((sum(map(len, raw_images.values())), 6, 64, 64), dtype=torch.float32, device=device)
    offset = 0
    for array in raw_images.values():
        for start in range(0, len(array), 128):
            channels = torch.from_numpy(sentinel_channels(array[start:start + 128], mean, std))
            images[offset:offset + len(channels)].copy_(channels)
            offset += len(channels)
    return images


def read_environment(root, ids, tables):
    values, details = [], {}
    for modality, relative in tables.items():
        path = root / relative
        frame = aligned_environment(path, ids)
        if not len(frame.columns) or {"latitude", "longitude", "coordinates"} & {
                str(name).casefold() for name in frame.columns}:
            raise ValueError(f"Unexpected {modality} predictor schema")
        x = frame.to_numpy(np.float32)
        values.append(x)
        details[modality] = {"source": relative, "sha256": file_sha(path),
                             "columns": list(map(str, frame.columns)),
                             "missing_values": int((~np.isfinite(x)).sum())}
    return np.concatenate(values, axis=1), details


def normalize_environment(environment, fit):
    """Fit normalization on the teacher's fitting rows only."""
    observed = np.isfinite(environment)
    raw = np.where(observed, environment, 0.0).astype(np.float64)
    count = observed[fit].sum(0).clip(min=1)
    mean = raw[fit].sum(0) / count
    centered = np.where(observed, raw - mean, 0.0)
    std = np.sqrt((centered[fit] ** 2).sum(0) / count).clip(min=1e-4)
    values = np.clip(centered / std, -8.0, 8.0)
    return np.concatenate((values, (~observed).astype(np.float32)), 1).astype(np.float32)


def distillation_loss(logits, teacher_logits, observed, temperature):
    """Bernoulli soft supervision for multilabel prediction on supported species."""
    student = logits.float() / temperature
    teacher = teacher_logits.float() / temperature
    soft = F.binary_cross_entropy_with_logits(student, teacher.sigmoid(), reduction="none")
    return temperature ** 2 * (soft * observed).sum() / observed.sum().clamp_min(1)


def fit_source(model, call, labels, indices, source, seed, objective):
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.02)
    generator = np.random.default_rng(seed)
    updates, history = 0, []
    for _ in range(source["epochs"]):
        model.train()
        order, total = generator.permutation(indices), 0.0
        for start in range(0, len(order), source["batch_size"]):
            ids = order[start:start + source["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            loss = objective(call(ids), labels[ids], ids)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite source training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            total += float(loss.detach()) * len(ids)
        history.append(total / len(indices))
    return {"updates": updates, "epoch_mean_loss": history}


def source_logits(model, call, rows, batch_size):
    model.eval()
    with torch.inference_mode():
        logits = torch.cat([call(rows[i:i + batch_size]).cpu()
                            for i in range(0, len(rows), batch_size)])
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Nonfinite source logits")
    return logits


def crossfit_teachers(images, raw_environment, truth, labels, roles, partition, source, device):
    training = np.arange(len(labels["train"]))
    development = np.arange(len(training), len(images))
    species = truth.shape[1]
    logits = {arm: torch.full((len(training), species), float("nan")) for arm in ARMS[1:]}
    dev_prob = {arm: torch.zeros((len(development), species)) for arm in ARMS[1:]}
    support = torch.zeros((len(training), species), dtype=torch.bool)
    history = []
    for fold in range(source["teacher_folds"]):
        fitting, inference = training[partition != fold], training[partition == fold]
        frequency = labels["train"][fitting].sum(0)
        supported = frequency >= source["minimum_teacher_occurrences"]
        if not supported.any():
            raise ValueError("The teacher fold supplies no supported distillation targets")
        support[inference] = torch.from_numpy(supported)
        aux = torch.from_numpy(normalize_environment(raw_environment, fitting)).to(device)
        zeros = torch.zeros_like(aux)
        positive = torch.as_tensor(np.clip((20 / np.maximum(frequency, 1)) ** .25, 1, 3),
                                   device=device, dtype=torch.float32)
        prior = torch.as_tensor((frequency + .5) / (len(fitting) + 1), dtype=torch.float32)
        seed = source["seed"] + fold + 100
        row = {"fold": fold, "fit_surveys": len(fitting), "soft_target_surveys": len(inference),
               "fit_blocks": int(roles["train"].iloc[fitting].block.nunique()),
               "soft_target_blocks": int(roles["train"].iloc[inference].block.nunique()),
               "soft_target_order_sha256": array_sha(roles["train"].iloc[inference].surveyId.to_numpy(dtype="<i8")),
               "supported_species": int(supported.sum()), "fits": {}}
        for arm, environment in zip(ARMS[1:], (zeros, aux), strict=True):
            torch.manual_seed(seed)
            model = ClimateSoilTeacher(aux.shape[1], species)
            with torch.no_grad():
                model.head.bias.copy_(prior.logit())
            init = state_sha(model)
            model.to(device)

            def call(ids):
                return model(images[ids], environment[ids])

            def objective(output, label, _):
                return asymmetric_loss(output, label, positive, clip=.02, gamma=4.0)

            fit = fit_source(model, call, truth, fitting, source, seed, objective)
            logits[arm][inference] = source_logits(model, call, inference, source["batch_size"])
            dev_prob[arm] += source_logits(model, call, development, source["batch_size"]).sigmoid()
            row["fits"][arm] = {**fit, "initial_state_sha256": init}
        if row["fits"][ARMS[1]]["initial_state_sha256"] != row["fits"][ARMS[2]]["initial_state_sha256"]:
            raise AssertionError("Teacher initializations differ within a fold")
        history.append(row)
        print(json.dumps({"stage": "teachers", **row}), flush=True)
    if not all(torch.isfinite(values).all() for values in logits.values()):
        raise ValueError("At least one student survey lacks an out-of-fold teacher prediction")
    distance = float((logits[ARMS[1]][support] - logits[ARMS[2]][support]).abs().mean())
    if distance <= 0.0:
        raise ValueError("The two teacher signals are identical on all eligible targets")
    return logits, support, dev_prob, history, distance


def train_students(images, truth, labels, logits, support, source, device):
    train_labels = labels["train"]
    frequency = train_labels.sum(0)
    ratio = torch.as_tensor(np.sqrt(len(train_labels) / frequency - 1).clip(1, 32),
                            device=device, dtype=torch.float32)
    hard_loss = nn.BCEWithLogitsLoss(pos_weight=ratio)
    train = np.arange(len(train_labels))
    development = np.arange(len(train), len(images))
    support = support.to(device)
    states, predictions, history = {}, {}, {}
    k = source_top_k(train_labels, source)
    for arm in ARMS:
        torch.manual_seed(source["seed"])
        model = make_model(len(frequency))
        init = state_sha(model)
        model.to(device)
        soft = None if arm == "labels" else logits[arm].to(device)

        def call(ids):
            return model(images[ids])

        def objective(output, label, ids):
            hard = hard_loss(output, label)
            if soft is None:
                return hard
            return hard + source["distillation_weight"] * distillation_loss(
                output, soft[ids], support[ids], source["temperature"]
            )

        fit = fit_source(model, call, truth, train, source, source["seed"], objective)
        ranking = torch.argsort(source_logits(model, call, development, source["batch_size"]),
                                descending=True, stable=True)[:, :k]
        states[arm] = {name: tensor.cpu() for name, tensor in model.state_dict().items()
                       if not name.startswith("head.")}
        predictions[arm] = ranking.numpy()
        history[arm] = {**fit, "initial_state_sha256": init}
        print(json.dumps({"stage": "student", "arm": arm, **history[arm]}), flush=True)
    if len({row["initial_state_sha256"] for row in history.values()}) != 1:
        raise AssertionError("Student initializations differ")
    if len({row["updates"] for row in history.values()}) != 1:
        raise AssertionError("Student update budgets differ")
    predictions["frequency"] = np.tile(np.argsort(-frequency, kind="stable")[:k], (len(development), 1))
    return states, predictions, history, k


def source_scores(labels, predictions):
    return {
        arm: float((2 * labels[np.arange(len(labels))[:, None], ranked].sum(1)
                    / (labels.sum(1) + ranked.shape[1])).mean())
        for arm, ranked in predictions.items()
    }


def source_run(config, config_sha, output):
    source = config["source"]
    if not torch.cuda.is_available():
        raise RuntimeError("Source distillation requires a private Kaggle GPU")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    output.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()

    def expire(*_):
        raise TimeoutError("Fixed source distillation wall time exceeded")

    signal.signal(signal.SIGALRM, expire)
    signal.alarm(source["maximum_minutes"] * 60)
    try:
        device = torch.device("cuda")
        root = discover_data_root([Path("/kaggle/input")])
        metadata = root / "GLC25_PA_metadata_train.csv"
        expected = file_sha(metadata)
        if expected != source["metadata_sha256"]:
            raise ValueError("The official PA source metadata changed")
        columns = ["surveyId", "speciesId", "lon", "lat", "year"]
        raw = pd.read_csv(metadata, usecols=columns)
        roles, species, labels, coverage, partition = source_design(raw, source)
        ids = np.concatenate([frame.surveyId.to_numpy(np.int64) for frame in roles.values()])
        environment, tables = read_environment(root, ids, source["environmental_tables"])
        print(json.dumps({"stage": "environment", "surveys": len(ids), "sources": tables}), flush=True)
        raw_images, geometry, read_seconds = {}, {}, {}
        for role, frame in roles.items():
            raw_images[role], geometry[role], read_seconds[role] = collect_images(
                root, frame.surveyId, role, source["read_workers"]
            )
        for specs in geometry.values():
            if any(tuple(x["native_shape"]) != (64, 64) or tuple(x["native_resolution"]) != (10.0, 10.0)
                   for x in specs):
                raise ValueError("Source imagery differs from the verified 640 m target geometry")
        mean, std = statistics(raw_images["train"])
        images = image_tensor(raw_images, mean, std, device)
        del raw_images
        truth = torch.as_tensor(np.concatenate(list(labels.values())), dtype=torch.float32, device=device)
        logits, support, teacher_dev, teachers, distance = crossfit_teachers(
            images, environment, truth, labels, roles, partition, source, device
        )
        states, predictions, students, k = train_students(
            images, truth, labels, logits, support, source, device
        )
        teacher_predictions = {
            f"teacher_{arm}": torch.argsort(scores, descending=True, stable=True)[:, :k].numpy()
            for arm, scores in teacher_dev.items()
        }
        all_predictions = {**predictions, **teacher_predictions}
        ranks = output / "source_distillation_ranks.npz"
        np.savez_compressed(ranks, **{key: array.astype(np.int16) for key, array in all_predictions.items()})
        checkpoint = output / "source_distillation_encoders.pt"
        torch.save({"encoders": states, "mean": torch.from_numpy(mean), "std": torch.from_numpy(std),
                    "width": WIDTH}, checkpoint)
        report = {
            "status": "passed", "config_sha256": config_sha, "source_roles": source_identity(roles),
            "metadata_sha256": expected, "environmental_tables": tables, "source_patch_geometry": geometry,
            "source_read_seconds": read_seconds, "vocabulary_sha256": array_sha(species.astype("<i8")),
            "source_species": len(species), "source_occurrence_coverage": coverage, "top_k": k,
            "teacher_folds": teachers, "teacher_supported_target_fraction": float(support.float().mean()),
            "mean_supported_teacher_logit_distance": distance, "student_fits": students,
            "development_sample_f1": source_scores(labels["development"], all_predictions),
            "checkpoint_sha256": file_sha(checkpoint), "ranks_sha256": file_sha(ranks),
            "target_labels_read": False, "competition_submission": False, "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__, "elapsed_seconds": time.monotonic() - began,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        }
        (output / "source_distillation_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(report, allow_nan=False), flush=True)
    finally:
        signal.alarm(0)
