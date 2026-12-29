"""Stage the single numeric NEON parent matrix on the existing private research account."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare_geolifeclef_neon_area import ARRAY, BASE, RECEIPT, ROOT, STUDY, save
from run_geolifeclef_sampling import checked, file_digest, require

CONFIG = ROOT / f"configs/{STUDY}.json"
ACCOUNT = "nmavros"
DATASET = "nmavros/glc25-neon-area-parents-v1-20261229"
KERNEL = "nmavros/glc25-3-neon-area-v1-20261229"
NOTICE = """National Ecological Observatory Network (NEON). Plant presence and percent cover.
DP1.10058.001 RELEASE-2026. https://data.neonscience.org/data-products/DP1.10058.001/RELEASE-2026
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/
Derived plot and species membership in four parent subplots, 2022-2024. The
filtered and indexed matrix omits location identifiers and taxon names.
"""


def stage():
    config = json.loads(CONFIG.read_text())
    receipt = checked(RECEIPT, config["reconstruction_sha256"])
    require(file_digest(ARRAY) == receipt["membership_file_sha256"], "Parent matrix changed")
    meta = {
        "id": DATASET,
        "title": "GLC25 NEON Area Parents V1 20261229",
        "licenses": [{"name": "CC-BY-4.0"}],
        "description": "Derived research matrix for a private matched-area analysis. Attribution in NEON_attribution.txt.",
    }
    folder = ARRAY.parent
    save(folder / "dataset-metadata.json", json.dumps(meta, indent=2) + "\n", True)
    save(folder / "NEON_attribution.txt", NOTICE, True)
    intended = {ARRAY.name, "NEON_attribution.txt", "dataset-metadata.json"}
    require(
        {p.name for p in folder.iterdir()} == intended
        and all(p.is_file() and not p.is_symlink() for p in folder.iterdir()),
        "Unexpected dataset files",
    )
    return folder


def client():
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    require(api.config_values.get("username") == ACCOUNT, "Unexpected account")
    return api


def private_dataset(api):
    matches = [d for d in api.dataset_list(mine=True, search="glc25") if d.ref == DATASET]
    if not matches:
        matches = [d for d in api.dataset_list(mine=True) if d.ref == DATASET]
    require(
        len(matches) == 1 and matches[0].isPrivate and matches[0].currentVersionNumber == 1,
        "Expected private version 1",
    )
    return matches[0]


def verify(api, folder):
    private_dataset(api)
    names = {f.name for f in api.dataset_list_files(DATASET).files}
    require(names == {ARRAY.name, "NEON_attribution.txt"}, "Unexpected Kaggle inputs")
    with TemporaryDirectory(dir=BASE) as td:
        for name in sorted(names):
            api.dataset_download_file(DATASET, name, path=td, quiet=True, force=True)
            require(
                file_digest(Path(td) / name) == file_digest(folder / name),
                "Downloaded input changed",
            )
    print("Verified private version 1 and both file digests", DATASET)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("stage", "create-private", "verify"))
    args = p.parse_args()
    folder = stage()
    if args.action == "create-private":
        api = client()
        require(
            not any(d.ref == DATASET for d in api.dataset_list(mine=True)), "Input already exists"
        )
        response = api.dataset_create_new(
            str(folder), public=False, quiet=True, convert_to_csv=False
        )
        require(not getattr(response, "error", None), "Dataset upload failed")
        print("Private dataset requested", DATASET)
    elif args.action == "verify":
        verify(client(), folder)
