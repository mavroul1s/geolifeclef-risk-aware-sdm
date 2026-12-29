"""Reproduce the 2B supervised and prototype rankings locally, one fit per allocation."""

import argparse
import hashlib
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from build_geolifeclef_fewshot import PREVIOUS
from build_geolifeclef_sampling_transfer import (
    BASE,
    CONFIG,
    FIELD_PACKAGES,
    arrays,
    experiment,
    field_package,
    file_digest,
    planned_splits,
    program,
    require,
    selection_hash,
)
from run_geolifeclef_fewshot import adapt, infer_blocks, prototypes, top
from score_geolifeclef_sampling_transfer import check_ranking
from validate_geolifeclef_sampling_transfer import verify_split

from geolifeclef.transfer_sentinel import sentinel_channels

FOLDER = BASE / "supervised_cpu"
WORKER = {}


def training_contract(plan):
    return {
        "config_sha256": file_digest(CONFIG),
        "notebook_source_sha256": hashlib.sha256(program(plan).encode()).hexdigest(),
        "trainer_sha256": file_digest(Path(__file__)),
        "torch": str(torch.__version__),
        "threads_per_fit": 1,
    }


def load_design(plan):
    pkg = FIELD_PACKAGES["nmavros"]
    inputs, policy, *_ = field_package(plan, package=pkg)
    cohorts = {}
    for name in plan["k"]:
        raw, y, _, folds, groups, _ = arrays(
            pkg / f"{name}.npz", inputs["cohorts"][name]["array_sha256"], 5
        )
        splits = planned_splits(name, y, groups, folds, plan, policy)
        require(selection_hash(splits) == plan["selections"][name], "Unexpected 2A design")
        cohorts[name] = raw, y, folds, groups, splits
    return cohorts, policy["fit"]


def fit_supervised(images, y, data, k, state, fit, seed):
    train, held, digest, counts, core, seen = data
    model, details = adapt(
        images, y, train, {"baseline": core, "expanded": seen}, "baseline", seed, state, fit
    )
    with torch.inference_mode():
        size = fit["batch_size"]
        tuned = top(infer_blocks(model, images, held, size), core, k)
        features = infer_blocks(model.features, images, train, size)
        query = infer_blocks(model.features, images, held, size)
        sim = prototypes(features, y[train][:, seen], query)
        order = np.argsort(-counts[seen], kind="stable")
        proto = top(sim[:, order], seen[order], k)
    record = {
        "initial_head_sha256": details["initial_head_hashes"]["baseline"],
        "selection_sha256": digest,
        "updates_per_fit": details["updates"],
        "core": len(core),
        "seen": len(seen),
        "k": k,
    }
    return {"labels_tuned": tuned, "prototype": proto}, record


def read_split(path, contract, key, k, data, fit, seed):
    with np.load(path, allow_pickle=False) as archive:
        require(set(archive.files) == {"meta", "labels_tuned", "prototype"}, "Missing array")
        meta = json.loads(archive["meta"].item())
        require(meta["contract"] == contract and meta["key"] == key, "Different CPU contract")
        steps = verify_split(meta["split"], k, data, fit, seed)
        ranks = {arm: archive[arm] for arm in ("labels_tuned", "prototype")}
        check_ranking(ranks["labels_tuned"], data[1], data[4], k)
        check_ranking(ranks["prototype"], data[1], data[5], k)
        return ranks, steps


def initialize(plan, contract):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    require(training_contract(plan) == contract, "CPU source changed")
    source = PREVIOUS / "source_kaggle_output/source_distillation_encoders.pt"
    require(file_digest(source) == plan["checkpoint_sha256"], "Unexpected checkpoint")
    state = torch.load(source, map_location="cpu", weights_only=True)
    cohorts, fit = load_design(plan)
    for raw, truth, _, _, splits in cohorts.values():
        images = torch.from_numpy(
            sentinel_channels(raw, state["mean"].numpy(), state["std"].numpy())
        )
        for key, k, data in splits:
            WORKER[key] = (
                images,
                truth,
                data,
                k,
                state["encoders"]["labels"],
                fit,
                plan["optimizer_seed"],
            )


def replay(key, contract):
    args = WORKER[key]
    _, _, data, k, _, fit, seed = args
    path = FOLDER / f"{key}.npz"
    if not path.exists():
        ranks, split = fit_supervised(*args)
        meta = json.dumps({"key": key, "contract": contract, "split": split})
        with NamedTemporaryFile(dir=FOLDER, suffix=".partial") as f:
            np.savez_compressed(f, meta=meta, **ranks)
            f.flush()
            read_split(f.name, contract, key, k, data, fit, seed)
            path.hardlink_to(f.name)
    _, steps = read_split(path, contract, key, k, data, fit, seed)
    return steps


def main(workers):
    start = time.monotonic()
    FOLDER.mkdir(mode=0o700, parents=True, exist_ok=True)
    plan, _, _ = experiment()
    contract = training_contract(plan)
    cohorts, _ = load_design(plan)
    # Interleave cohorts so each full seed finishes before later draws accumulate.
    keys = [s[0] for pair in zip(*(v[-1] for v in cohorts.values()), strict=True) for s in pair]
    require(len(keys) == len(set(keys)) == 400, "Unexpected allocation count")
    del cohorts
    updates = 0
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
        initargs=(plan, contract),
    ) as pool:
        jobs = [pool.submit(replay, key, contract) for key in keys]
        for i, job in enumerate(as_completed(jobs), start=1):
            updates += job.result()
            if i == 1 or i % 10 == 0:
                print(
                    i,
                    "fits verified",
                    updates,
                    "steps",
                    round(time.monotonic() - start, 1),
                    "seconds",
                    flush=True,
                )
    require(updates == 56000, "Incomplete supervised budget")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 7))
    main(parser.parse_args().workers)
