"""Build a private, source-only Kaggle notebook from checked project modules."""

import argparse
import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/run_geolifeclef_transfer_source.py"
TRANSFER = ROOT / "src/geolifeclef/transfer_sentinel.py"
V27 = ROOT / "scripts/v27_notebook_core.py"
V29 = ROOT / "scripts/v29_notebook_core.py"


def select(source, names):
    definitions = {node.name: node for node in ast.parse(source).body if isinstance(
        node, (ast.ClassDef, ast.FunctionDef))}
    return "\n\n".join(ast.get_source_segment(source, definitions[name]) for name in names)


def notebook_code(profile):
    runner = RUNNER.read_text()
    imports = [
        ast.get_source_segment(runner, node) for node in ast.parse(runner).body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        and not getattr(node, "module", "").startswith(("scripts.", "geolifeclef."))
    ]
    functions = [node.name for node in ast.parse(runner).body if isinstance(node, ast.FunctionDef)]
    constants = runner[runner.index("SEED ="):runner.index("def source_roles")]
    return "\n\n".join([
        "\n".join([*imports, "from typing import Iterable", "from types import SimpleNamespace"]),
        select(V27.read_text(), ("construct_patch_path", "discover_data_root", "ConvResidual")),
        "legacy = SimpleNamespace(ConvResidual=ConvResidual)",
        select(V29.read_text(), ("sentinel_band_indices", "SensorAttention")),
        select(TRANSFER.read_text(), ("sentinel_channels", "SentinelTransfer")),
        constants.rstrip(),
        select(runner, functions),
        f"main({profile!r}, Path('/kaggle/working'))",
    ]) + "\n"


def write_json(path, payload):
    with path.open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def build(directory, account, slug, profile):
    code = notebook_code(profile)
    compile(code, "source_transfer.ipynb", "exec")
    directory.mkdir(parents=True, exist_ok=False)
    notebook = {
        "cells": [{"cell_type": "code", "id": "source-training", "execution_count": None,
                   "metadata": {}, "outputs": [], "source": code.splitlines(keepends=True)}],
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    write_json(directory / "source_transfer.ipynb", notebook)
    write_json(directory / "kernel-metadata.json", {
        "id": f"{account}/{slug}", "title": slug.replace("-", " ").title(), "code_file": "source_transfer.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
        "enable_internet": False, "dataset_sources": [], "competition_sources": ["geolifeclef-2025"],
        "kernel_sources": [],
    })
    write_json(directory.parent / f"{directory.name}_contract.json", {
        "kernel": f"{account}/{slug}", "profile": profile, "payload": "Standalone project code only",
        "inputs": "Official GeoLifeCLEF competition mount; no target data",
        "code_sha256": hashlib.sha256(code.encode()).hexdigest(),
        "files_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in (Path(__file__), RUNNER, TRANSFER, V27, V29)},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--account", required=True)
    parser.add_argument("--slug", required=True)
    parser.add_argument("--profile", choices=("pilot", "scale"), required=True)
    args = parser.parse_args()
    build(args.directory, args.account, args.slug, args.profile)
