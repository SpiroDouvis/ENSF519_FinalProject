"""Download and package the OzFish crops required by this project's notebook.

The official OzFish crop collection contains roughly 80,000 images.  This
project applies its predeclared, performance-independent eligibility rule
(at least 1,000 images and 20 deployments per formal species), which selects
30,061 crops across 15 species.  The output filename matches the Colab
notebook's expected name, but the archive contains this project subset rather
than every crop in the upstream collection.

Source: https://github.com/open-AIMS/ozfish
Dataset DOI: https://doi.org/10.25845/5e28f062c5097
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ozfish.data import load_metadata, select_species  # noqa: E402


API_ROOT = "https://storage.pawsey.org.au/api"
CROP_ROOT = "/FDFML/crops"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PROVENANCE = """OzFish project crop subset

This archive was downloaded from the official AIMS/Pawsey OzFish collection.
It contains the 30,061 crop images required by the ENSF 519 project notebook,
selected before model training using the documented rule: formal species with
at least 1,000 crop records and at least 20 independent deployments.

It is not the complete upstream collection of roughly 80,000 crops.

Dataset citation:
Australian Institute of Marine Science (AIMS), University of Western
Australia (UWA), and Curtin University. (2019). OzFish Dataset - Machine
learning dataset for Baited Remote Underwater Video Stations.
https://doi.org/10.25845/5e28f062c5097

Official project page: https://github.com/open-AIMS/ozfish
License: Creative Commons Attribution 3.0 Australia
"""


def request_json(
    url: str,
    *,
    method: str = "GET",
    token: str | None = None,
    payload: object | None = None,
    timeout: int = 120,
) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"User-Agent": "ENSF519-OzFish-downloader/1.0"}
    if token:
        headers["X-Auth-Token"] = token
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method=method,
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def public_token() -> str:
    response = request_json(f"{API_ROOT}/login/public", method="POST")
    token = response.get("token")
    if not token:
        raise RuntimeError(f"Pawsey did not issue a public token: {response}")
    return str(token)


def prepare_downloads(token: str, names: list[str]) -> list[dict]:
    paths = [f"{CROP_ROOT}/{name}" for name in names]
    response = request_json(
        f"{API_ROOT}/m/public/download/prepare",
        method="POST",
        token=token,
        payload={"filePaths": paths},
    )
    if not response.get("success"):
        raise RuntimeError(f"Pawsey download preparation failed: {response}")
    result = response.get("result", [])
    if len(result) != len(names):
        raise RuntimeError(
            f"Pawsey prepared {len(result)} URLs for {len(names)} requested files"
        )
    unavailable = [item.get("fileName") for item in result if not item.get("url")]
    if unavailable:
        raise RuntimeError(
            "Some Pawsey crops are offline or unavailable; rerun later. "
            f"Examples: {unavailable[:5]}"
        )
    return result


def valid_png(path: Path) -> bool:
    try:
        if path.stat().st_size <= len(PNG_SIGNATURE):
            return False
        with path.open("rb") as stream:
            return stream.read(len(PNG_SIGNATURE)) == PNG_SIGNATURE
    except OSError:
        return False


def download_one(item: dict, destination: Path, retries: int = 5) -> Path:
    name = str(item["fileName"])
    target = destination / name
    if valid_png(target):
        return target

    part = target.with_suffix(target.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(
                str(item["url"]),
                headers={"User-Agent": "ENSF519-OzFish-downloader/1.0"},
            )
            with urllib.request.urlopen(request, timeout=180) as response:
                with part.open("wb") as stream:
                    shutil.copyfileobj(response, stream, length=1024 * 1024)
            if not valid_png(part):
                raise RuntimeError(f"Downloaded content is not a valid PNG: {name}")
            os.replace(part, target)
            return target
        except (OSError, RuntimeError, urllib.error.URLError) as error:
            last_error = error
            part.unlink(missing_ok=True)
            if attempt + 1 < retries:
                time.sleep(min(2**attempt, 15))
    raise RuntimeError(f"Failed to download {name}: {last_error}")


def selected_names(metadata_path: Path, config_path: Path) -> list[str]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    metadata = load_metadata(metadata_path)
    selected, statistics = select_species(
        metadata,
        min_images=int(config["min_images_per_class"]),
        min_deployments=int(config["min_deployments_per_class"]),
    )
    expected_rows = int(config["expected_selected_rows"])
    expected_classes = int(config["expected_selected_classes"])
    if len(selected) != expected_rows or len(statistics) != expected_classes:
        raise RuntimeError(
            "Metadata selection drifted from the reviewed configuration: "
            f"found {len(selected):,} rows/{len(statistics)} classes, expected "
            f"{expected_rows:,}/{expected_classes}."
        )
    names = selected["file_name"].astype(str).tolist()
    if len(names) != len(set(names)):
        raise RuntimeError("Selected metadata contains duplicate crop filenames")
    return names


def build_archive(source: Path, output: Path, names: list[str]) -> None:
    missing = [name for name in names if not valid_png(source / name)]
    if missing:
        raise RuntimeError(
            f"Cannot build archive: {len(missing):,} images are missing or invalid. "
            f"Examples: {missing[:5]}"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".part")
    temporary.unlink(missing_ok=True)
    print(f"Packaging {len(names):,} PNGs into {output.name} (ZIP64, no recompression)...")
    with zipfile.ZipFile(
        temporary,
        mode="w",
        compression=zipfile.ZIP_STORED,
        allowZip64=True,
    ) as archive:
        for index, name in enumerate(names, start=1):
            archive.write(source / name, arcname=name)
            if index % 2_000 == 0 or index == len(names):
                print(f"  packaged {index:,}/{len(names):,}")
        archive.writestr("OZFISH_DATASET_SOURCE.txt", PROVENANCE)
        archive.writestr("selected_crop_filenames.txt", "\n".join(names) + "\n")
    os.replace(temporary, output)


def validate_archive(output: Path, names: list[str]) -> None:
    with zipfile.ZipFile(output) as archive:
        entries = set(archive.namelist())
        missing = [name for name in names if name not in entries]
        bad = archive.testzip()
    if missing or bad:
        raise RuntimeError(
            f"Archive validation failed: missing={len(missing):,}, first_bad={bad}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata",
        type=Path,
        default=REPO_ROOT / "data" / "crop_metadata.csv",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "data.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "archives" / "OzFish_full_crops.zip",
    )
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=REPO_ROOT / ".tmp" / "ozfish_project_crops",
    )
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--api-batch-size", type=int, default=200)
    parser.add_argument(
        "--keep-files",
        action="store_true",
        help="Keep downloaded loose PNGs after the validated ZIP is created.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    names = selected_names(args.metadata, args.config)
    args.download_dir.mkdir(parents=True, exist_ok=True)
    already_present = sum(valid_png(args.download_dir / name) for name in names)
    print(
        f"Required project crops: {len(names):,}; resumable local cache: "
        f"{already_present:,}"
    )

    completed = already_present
    progress_lock = threading.Lock()
    for start in range(0, len(names), args.api_batch_size):
        batch_names = names[start : start + args.api_batch_size]
        missing_names = [
            name for name in batch_names if not valid_png(args.download_dir / name)
        ]
        if not missing_names:
            continue

        token = public_token()
        items = prepare_downloads(token, missing_names)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(download_one, item, args.download_dir): item
                for item in items
            }
            for future in as_completed(futures):
                future.result()
                with progress_lock:
                    completed += 1
                    if completed % 250 == 0 or completed == len(names):
                        print(f"Downloaded {completed:,}/{len(names):,}")

    build_archive(args.download_dir, args.output, names)
    validate_archive(args.output, names)
    size_gib = args.output.stat().st_size / (1024**3)
    print(f"Validated archive: {args.output} ({size_gib:.2f} GiB)")

    if not args.keep_files:
        shutil.rmtree(args.download_dir)
        print(f"Removed resumable cache after successful validation: {args.download_dir}")


if __name__ == "__main__":
    main()
