"""CPU replication of only the frozen 2B arms with a label-free feature cache."""

import argparse
import hashlib
import json
import math
import time
from collections import defaultdict

import numpy as np
import torch
from build_geolifeclef_fewshot import PREVIOUS
from build_geolifeclef_sampling_transfer import (
    BASE,
    CONFIG,
    FIELD_PACKAGES,
    PROTOCOL,
    arrays,
    experiment,
    field_package,
    file_digest,
    planned_splits,
    selection_hash,
)
from geolifeclef_target_diagnostics import fit_frozen
from run_geolifeclef_sampling import as_csv, require
from run_geolifeclef_transfer_source import make_model
from score_geolifeclef_sampling_transfer import aggregate, explain_difference, pool_predictions
from validate_geolifeclef_sampling_transfer import RESULTS

from geolifeclef.transfer_sentinel import sentinel_channels


def features(images, state, batch):
    model = make_model(2)
    loaded = model.load_state_dict(state, strict=False)
    require(
        set(loaded.missing_keys) == {"head.weight", "head.bias"} and not loaded.unexpected_keys,
        "Unexpected encoder state",
    )
    model.eval()
    with torch.no_grad():
        x = torch.cat([model.features(block) for block in images.split(batch)])
    require(torch.isfinite(x).all().item() and not x.requires_grad, "Invalid cached features")
    return x


def fit_cached(x, y, train, held, core, k, seed, policy):
    """Match the historical fresh linear head, ordering, optimizer and loss."""
    torch.manual_seed(seed)
    head = make_model(len(core)).head.eval()
    init = hashlib.sha256(
        b"".join(v.detach().numpy().tobytes() for v in head.parameters())
    ).hexdigest()
    fit_y = y[np.ix_(train, core)]
    pos = np.sqrt(len(train) / fit_y.sum(0) - 1).clip(1, 32)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos, dtype=torch.float32))
    opt = torch.optim.AdamW(
        head.parameters(), lr=policy["learning_rate"], weight_decay=policy["weight_decay"]
    )
    rng = np.random.default_rng(seed)
    n = 0
    data = x[train]
    labels = torch.tensor(fit_y, dtype=torch.float32)
    for _ in range(policy["epochs"]):
        order = rng.permutation(len(train))
        for start in range(0, len(order), policy["batch_size"]):
            idx = order[start : start + policy["batch_size"]]
            opt.zero_grad(set_to_none=True)
            loss = criterion(head(data[idx]), labels[idx])
            require(torch.isfinite(loss).item(), "Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), policy["gradient_norm_limit"], error_if_nonfinite=True
            )
            opt.step()
            n += 1
    with torch.no_grad():
        logits = head(x[held])
    require(torch.isfinite(logits).all().item(), "Nonfinite scores")
    idx = torch.argsort(logits, descending=True, stable=True)[:, :k].numpy()
    return core[idx], init, n


def replicate(plan, state, package, policy, inputs, path):
    start = time.monotonic()
    out, checks = {}, {}
    updates = 0
    for name in plan["k"]:
        raw, y, _, folds, group, _ = arrays(
            package / f"{name}.npz", inputs["cohorts"][name]["array_sha256"], 5
        )
        images = torch.from_numpy(
            sentinel_channels(raw, state["mean"].numpy(), state["std"].numpy())
        )
        fit = policy["fit"]
        splits = planned_splits(name, y, group, folds, plan, policy)
        require(selection_hash(splits) == plan["selections"][name], "2A split mismatch")
        matrices = {
            m: features(images, state["encoders"][m], fit["batch_size"]) for m in plan["encoders"]
        }
        for number, (key, k, data) in enumerate(splits):
            train, held, _, _, core, _ = data
            heads = set()
            for model, x in matrices.items():
                ranks, initial, steps = fit_cached(
                    x, y, train, held, core, k, plan["optimizer_seed"], fit
                )
                heads.add(initial)
                require(
                    steps == math.ceil(len(train) / fit["batch_size"]) * fit["epochs"],
                    "Update count",
                )
                updates += steps
                if number == 0:
                    ref, initial_ref, n_ref = fit_frozen(
                        images,
                        y,
                        train,
                        held,
                        core,
                        k,
                        plan["optimizer_seed"],
                        state["encoders"][model],
                        fit,
                        torch.device("cpu"),
                    )
                    require(initial_ref == initial and n_ref == steps, "Reference mismatch")
                    checks[f"{name}_{model}"] = {
                        "plots": len(held),
                        "ordered_lists_changed": int((ref != ranks).any(1).sum()),
                        "sets_changed": int((np.sort(ref) != np.sort(ranks)).any(1).sum()),
                    }
                out[key + "_" + model + "_frozen"] = ranks.astype(np.int16)
            require(len(heads) == 1, "Mismatched heads")
            if number == 0 or (number + 1) % 25 == 0:
                print(
                    name,
                    number + 1,
                    "subsets",
                    round(time.monotonic() - start, 1),
                    "seconds",
                    flush=True,
                )
        del images, matrices
    require(len(out) == 1200 and updates == 168000, "Incorrect CPU budget")
    with path.open("xb") as stream:
        np.savez_compressed(stream, **out)
    return {
        "cpu_rank_sha256": file_digest(path),
        "reference_replays": checks,
        "seconds": time.monotonic() - start,
        "torch": str(torch.__version__),
        "fits": len(out),
        "updates": updates,
        "check_fits": len(checks),
        "config_sha256": file_digest(CONFIG),
        "protocol_sha256": file_digest(PROTOCOL),
    }


def export(plan, pkg, policy, inputs, archive, meta, write):
    require(
        file_digest(archive) == meta["cpu_rank_sha256"]
        and file_digest(CONFIG) == meta["config_sha256"]
        and meta["protocol_sha256"] == file_digest(PROTOCOL),
        "CPU archive or protocol drift",
    )
    records = defaultdict(list)
    used = set()
    with np.load(archive, allow_pickle=False) as ranks:

        def pull(key, _k, _data):
            out = {}
            for name in plan["encoders"]:
                arm = name + "_frozen"
                item = key + "_" + arm
                used.add(item)
                out[arm] = ranks[item]
            return out

        for name in plan["k"]:
            _, y, _, fold, groups, _ = arrays(
                pkg / f"{name}.npz", inputs["cohorts"][name]["array_sha256"], 5
            )
            splits = planned_splits(name, y, groups, fold, plan, policy)
            preds = pool_predictions(splits, plan, pull)
            draws, scores, comparisons = aggregate(name, plan, y, groups, preds)
            records["draws"].extend(draws)
            records["scores"].extend(scores)
            records["comparisons"].extend(comparisons)
            records["partition"].extend(
                explain_difference(name, y, plan, splits, preds, comparisons)
            )
        require(len(used) == 1200 and set(ranks.files) == used, "Incomplete CPU record")
    files = {f"frozen_cpu_{k}.csv": as_csv(v) for k, v in records.items()}
    files["frozen_cpu_v1.json"] = (
        json.dumps(
            {
                **meta,
                "role": "secondary_cpu_replay_no_fine_tuning",
                "tables": {n: hashlib.sha256(v.encode()).hexdigest() for n, v in files.items()},
            },
            indent=2,
        )
        + "\n"
    )
    for filename, content in files.items():
        dest = RESULTS / filename
        if write and not dest.exists():
            with dest.open("x") as stream:
                stream.write(content)
        require(dest.read_text() == content, "Changed CPU table " + filename)
    print("Verified", len(used), "rank matrices")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    plan, _, _ = experiment()
    pkg = FIELD_PACKAGES["nmavros"]
    inputs, policy, *_ = field_package(plan, package=pkg)
    path = BASE / "frozen_cpu.npz"
    receipt = BASE / "frozen_cpu.json"
    if args.fit:
        BASE.mkdir(parents=True, exist_ok=True)
        require(not path.exists() and not receipt.exists(), "Preserving prior run")
        source = PREVIOUS / "source_kaggle_output/source_distillation_encoders.pt"
        require(file_digest(source) == plan["checkpoint_sha256"], "Wrong weights")
        state = torch.load(source, map_location="cpu", weights_only=True)
        meta = replicate(plan, state, pkg, policy, inputs, path)
        with receipt.open("x") as stream:
            json.dump(meta, stream, indent=2)
    export(plan, pkg, policy, inputs, path, json.loads(receipt.read_text()), args.write)


if __name__ == "__main__":
    main()
