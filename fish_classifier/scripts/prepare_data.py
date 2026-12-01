"""Create the fixed class list and leakage-safe train/val/test manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ozfish.data import (  # noqa: E402
    attach_image_paths,
    load_metadata,
    manifest_columns,
    select_species,
)
from ozfish.splitting import (  # noqa: E402
    assert_split_integrity,
    build_hash_cache,
    cross_split_hash_collisions,
    search_grouped_split,
)


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--crops-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data" / "manifests")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "data.json")
    parser.add_argument("--hash-audit", action="store_true")
    parser.add_argument("--allow-metadata-drift", action="store_true")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    metadata_path = args.data_root / "crop_metadata.csv"
    metadata = load_metadata(metadata_path)
    selected, statistics = select_species(
        metadata,
        min_images=int(config["min_images_per_class"]),
        min_deployments=int(config["min_deployments_per_class"]),
    )
    expected_classes = int(config["expected_selected_classes"])
    expected_rows = int(config["expected_selected_rows"])
    if not args.allow_metadata_drift and (
        len(statistics) != expected_classes or len(selected) != expected_rows
    ):
        raise RuntimeError(
            "Metadata differs from the reviewed dataset: "
            f"expected {expected_classes} classes/{expected_rows} rows, "
            f"found {len(statistics)} classes/{len(selected)} rows. "
            "Investigate or pass --allow-metadata-drift and document why."
        )

    selected, crops_dir = attach_image_paths(selected, args.data_root, args.crops_dir)
    missing = selected.loc[~selected["image_exists"], "file_name"]
    if len(missing):
        raise FileNotFoundError(
            f"Only {len(selected) - len(missing):,}/{len(selected):,} selected crops were found "
            f"under {crops_dir}. The repository's 91-image sample is not the training dataset. "
            f"Add/extract the complete crop archive or set --crops-dir. "
            f"Missing examples: {missing.head(3).tolist()}"
        )

    combined, split_details = search_grouped_split(
        selected,
        seed=int(config["seed"]),
        ratios=tuple(config["split_ratios"]),
        trials=int(config["split_search_trials"]),
    )
    integrity = assert_split_integrity(combined)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    statistics.reset_index().to_csv(args.output_dir / "classes.csv", index=False)
    columns = manifest_columns()
    for split in ("train", "val", "test"):
        path = args.output_dir / f"{split}.csv"
        combined.loc[combined["split"] == split, columns].to_csv(path, index=False)

    hash_summary: dict[str, int] = {}
    if args.hash_audit:
        cache = build_hash_cache(
            combined,
            crops_dir,
            args.output_dir / "image_hashes.csv",
        )
        exact = cross_split_hash_collisions(combined, cache, "sha256")
        perceptual = cross_split_hash_collisions(combined, cache, "dhash")
        hash_summary = {
            "cross_split_exact_hash_rows": len(exact),
            "cross_split_dhash_rows_to_review": len(perceptual),
        }
        exact.to_csv(args.output_dir / "cross_split_exact_duplicates.csv", index=False)
        perceptual.to_csv(args.output_dir / "cross_split_dhash_matches.csv", index=False)
        if len(exact):
            raise AssertionError(
                "Exact image bytes occur across splits. See cross_split_exact_duplicates.csv"
            )

    summary = {
        "metadata_path": str(metadata_path.resolve()),
        "metadata_sha256": file_digest(metadata_path),
        "crops_dir": str(crops_dir.resolve()),
        "selected_classes": len(statistics),
        "selected_rows": len(selected),
        "split_search": split_details,
        "integrity": integrity,
        "hash_audit": hash_summary,
    }
    (args.output_dir / "manifest_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
