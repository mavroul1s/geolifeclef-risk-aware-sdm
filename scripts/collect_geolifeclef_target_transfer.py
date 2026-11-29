"""Retrieve the two expected outputs from an exact private Kaggle notebook version."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
from time import monotonic, sleep
from urllib.parse import urlsplit
from urllib.request import urlopen

from prepare_geolifeclef_target_inputs import TARGET, atomic_json


OUTPUTS = {"target_transfer_report.json": 256 * 1024, "target_transfer_row_scores.npz": 1024**2}


def collect(role, version, wait_minutes, *, base=None, output_limits=None):
    from kaggle.api.kaggle_api_extended import KaggleApi

    base = TARGET if base is None else base
    output_limits = OUTPUTS if output_limits is None else output_limits
    bundle = base / f"{role}_kaggle"
    contract = json.loads((bundle / "contract.json").read_text())
    reference = contract["notebook"]
    owner, slug = reference.split("/")
    api = KaggleApi()
    api.authenticate()

    def head():
        remote = api.process_response(api.kernel_pull_with_http_info(owner, slug))
        remote_version = remote["metadata"]["currentVersionNumber"]
        notebook = json.loads(remote["blob"]["source"])
        cell = notebook["cells"]
        code = "".join(cell[0]["source"])
        if (remote_version != version or len(cell) != 1
                or hashlib.sha256(code.encode()).hexdigest() != contract["notebook_code_sha256"]):
            raise ValueError("The current private Kaggle version differs from the pinned target notebook")
        return remote_version

    head()
    deadline = monotonic() + wait_minutes * 60
    previous = None
    while True:
        status = api.kernels_status(reference)["status"].lower()
        if status != previous:
            print(json.dumps({"notebook": reference, "version": version, "status": status}), flush=True)
            previous = status
        if status in {"complete", "error", "cancelled", "canceled"}:
            break
        remaining = deadline - monotonic()
        if remaining <= 0:
            return
        sleep(min(20, remaining))

    result = api.process_response(api.kernel_output_with_http_info(owner, slug))
    head()
    if status != "complete":
        failed = base / f"{role}_kaggle_failed_v{version}.log"
        with failed.open("x") as stream:
            stream.write(result.get("log") or status)
        raise RuntimeError(f"Private {role} Kaggle version {version} finished with status {status}")
    names = [value["fileName"] for value in result["files"]]
    if sorted(names) != sorted(output_limits):
        raise ValueError("Kaggle did not return the expected artifacts")

    directory = base / f"{role}_kaggle_output"
    if directory.exists():
        raise FileExistsError(directory)
    checksums = {}
    with tempfile.TemporaryDirectory(prefix=".kaggle-output-", dir=base) as scratch:
        staging = Path(scratch) / directory.name
        staging.mkdir()
        for item in result["files"]:
            name, url = item["fileName"], item["url"]
            if urlsplit(url).scheme != "https":
                raise ValueError("Kaggle returned a non-HTTPS download")
            with urlopen(url, timeout=40) as response:
                payload = response.read(output_limits[name] + 1)
            if not 0 < len(payload) <= output_limits[name]:
                raise ValueError("A returned Kaggle artifact exceeds its expected size")
            checksums[name] = hashlib.sha256(payload).hexdigest()
            (staging / name).write_bytes(payload)
        (staging / f"{slug}.log").write_text(result.get("log") or "", encoding="utf-8")
        receipt = {"kernel": reference, "version": head(), "status": status,
                   "notebook_code_sha256": contract["notebook_code_sha256"], "files_sha256": checksums,
                   "verified_at_utc": datetime.now(timezone.utc).isoformat()}
        atomic_json(staging / "kaggle_retrieval.json", receipt)
        staging.rename(directory)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("development", "assessment", "diagnostics"))
    parser.add_argument("--version", required=True, type=int)
    parser.add_argument("--wait-minutes", default=0, type=float)
    args = parser.parse_args()
    collect(args.role, args.version, args.wait_minutes)
