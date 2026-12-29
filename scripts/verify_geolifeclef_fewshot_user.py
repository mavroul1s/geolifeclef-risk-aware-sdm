"""Audit the user's version 1 without changing the frozen job or its offline requirement."""

import argparse
import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

from build_geolifeclef_fewshot import CONFIG, LIMITS, PROTOCOL, ROOT, file_digest, source
from validate_geolifeclef_fewshot import RECEIPT, read, validate

BASE = ROOT / "data/geolifeclef_fewshot_user_v1"
REF = "nmavros/notebookc5103ef6b8"
HASHES = {
    "fewshot_ranks.npz": "84ac814abb192b726b87c5b0efef113e7ecd2579ae1aef4fdb4a35cd0cdeb78f",
    "fewshot_report.json": "9b97145b264df5c4105e4a63e05288f8be2a1a1a779fab25f2f33ff20d94fba7",
}
META = {
    "id": 155725420,
    "currentVersionNumber": 1,
    "isPrivate": True,
    "enableGpu": True,
    "machineShape": "NvidiaTeslaT4",
    "enableInternet": True,
    "datasetDataSources": ["nmavros/glc25-transfer-assessment-inputs-v1-20261129"],
    "kernelDataSources": ["nmavros/glc25-distill-source-scale-v1-20261129"],
    "competitionDataSources": [],
    "notebook_code_sha256": "dd46570ed8b0f50be041017f90a0e1b7c77db55085b0e044f59317854218ecd9",
}
PROTOCOL_SHA = "0b007d58d4e8e9f1c57f144350b9a253cf740d6ff6a3500d86e1101b131bf14d"


def fetch(base):
    from kaggle.api.kaggle_api_extended import KaggleApi

    if base.exists():
        raise FileExistsError(base)
    api = KaggleApi()
    api.authenticate()

    def head():
        result = api.process_response(api.kernel_pull_with_http_info(*REF.split("/")))
        meta = {k: result["metadata"][k] for k in META if k != "notebook_code_sha256"}
        cells = json.loads(result["blob"]["source"])["cells"]
        code = [
            "".join(c["source"])
            for c in cells
            if c["cell_type"] == "code" and "".join(c["source"]).strip()
        ]
        meta["notebook_code_sha256"] = hashlib.sha256("\n".join(code).encode()).hexdigest()
        if len(code) != 1 or meta != META or api.kernels_status(REF)["status"] != "complete":
            raise ValueError("Expected the completed user version 1")
        return meta, code

    meta, code = head()
    outputs = api.process_response(api.kernel_output_with_http_info(*REF.split("/")))["files"]
    if sorted(x["fileName"] for x in outputs) != sorted(HASHES):
        raise ValueError("Unexpected export list")
    with tempfile.TemporaryDirectory(dir=base.parent) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir(mode=0o700)
        for item in outputs:
            name = item["fileName"]
            if not item["url"].startswith("https://"):
                raise ValueError("Unexpected protocol")
            with urlopen(item["url"], timeout=40) as stream:
                data = stream.read(LIMITS[name] + 1)
            if hashlib.sha256(data).hexdigest() != HASHES[name]:
                raise ValueError("Output hash mismatch")
            (stage / name).write_bytes(data)
        if head() != (meta, code):
            raise ValueError("Remote inputs changed")
        receipt = {
            "metadata": meta,
            "kernel": REF,
            "status": "complete",
            "files_sha256": HASHES,
            "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        (stage / "remote.json").write_text(json.dumps(receipt, indent=2) + "\n")
        (stage / "code.json").write_text(json.dumps(code))
        stage.rename(base)


def verify(base=BASE):
    remote = read(base / "remote.json")
    program = source(read(CONFIG), file_digest(CONFIG))
    if (
        remote["kernel"] != REF
        or remote["status"] != "complete"
        or remote["metadata"] != META
        or remote["files_sha256"] != HASHES
        or file_digest(PROTOCOL) != PROTOCOL_SHA
        or read(base / "code.json") != [program]
        or hashlib.sha256(program.encode()).hexdigest() != META["notebook_code_sha256"]
    ):
        raise ValueError("User notebook metadata, protocol or source mismatch")
    report = validate(base, user_output=base, account="nmavros")
    checks = report["validation"]
    if checks["files_sha256"] != HASHES:
        raise ValueError("Unexpected user exports")
    checks.update(
        origin="authenticated_user_kaggle_version",
        kernel=REF,
        version=1,
        remote_execution_verified=True,
        metadata=META,
        offline_requirement_met=False,
        notebook_code_sha256=META["notebook_code_sha256"],
        deviation="Internet enabled on user run. Source identical to fixed notebook.",
    )
    return report


def persist(path, data, write):
    content = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"Different aggregate already exists at {path}")
    elif write:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as stream:
            stream.write(content)
    else:
        raise FileNotFoundError(f"Missing receipt {path}. Pass --write for first creation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch", action="store_true", help="Download into a new private folder only"
    )
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        fetch(BASE)
    report = verify()
    persist(RECEIPT, report, args.write)
    print(json.dumps(report["validation"], indent=2))
