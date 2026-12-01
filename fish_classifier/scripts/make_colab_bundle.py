"""Build one upload-friendly Colab ZIP without local environments or caches."""

from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "archives" / "ENSF519_FinalProject_colab.zip"

EXCLUDED_DIRECTORIES = {
    ".git",
    ".venv",
    ".tmp",
    ".pytest_cache",
    ".ipynb_checkpoints",
    "__pycache__",
    # Large/uploadable artifacts live here and must never be nested inside the
    # project code bundle.
    "archives",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo"}
EXCLUDED_TOP_LEVEL_FILES = {
    # Uploaded to Drive separately; embedding this would make the code bundle
    # needlessly multi-gigabyte.
    "OzFish_full_crops.zip",
    "OzFish_full_crops.zip.zip",
    # Empty/local scratch notebook, not part of the reproducible workflow.
    "test.ipynb",
}


def should_include(path: Path, output: Path) -> bool:
    relative = path.relative_to(REPO_ROOT)
    if path.resolve() == output.resolve():
        return False
    if len(relative.parts) == 1 and relative.name in EXCLUDED_TOP_LEVEL_FILES:
        return False
    if any(part in EXCLUDED_DIRECTORIES for part in relative.parts):
        return False
    if path.suffix.lower() in EXCLUDED_SUFFIXES:
        return False
    if relative.parts[:2] in {("results", "runs"), ("results", "runs_fast_dev")}:
        return False
    if relative.parts and relative.parts[0] == "checkpoints" and path.name != ".gitkeep":
        return False
    if relative.parts[:2] == ("figures", "generated") and path.name != ".gitkeep":
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    files: list[Path] = []
    for current, directory_names, file_names in os.walk(REPO_ROOT, topdown=True):
        directory_names[:] = [
            name for name in directory_names if name not in EXCLUDED_DIRECTORIES
        ]
        current_path = Path(current)
        relative_directory = current_path.relative_to(REPO_ROOT)
        if relative_directory.parts[:2] in {
            ("results", "runs"),
            ("results", "runs_fast_dev"),
            ("figures", "generated"),
        }:
            directory_names[:] = []
        for name in file_names:
            path = current_path / name
            if should_include(path, output):
                files.append(path)
    total_bytes = sum(path.stat().st_size for path in files)
    print(f"Bundling {len(files):,} files ({total_bytes / 1024**2:.1f} MiB before compression)...")
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, Path(REPO_ROOT.name) / path.relative_to(REPO_ROOT))
    print(f"Created {output} ({output.stat().st_size / 1024**2:.1f} MiB)")
    print("Upload this ZIP to the root of My Drive; do not upload .venv separately.")


if __name__ == "__main__":
    main()
