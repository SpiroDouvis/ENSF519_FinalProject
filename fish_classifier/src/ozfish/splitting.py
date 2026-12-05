"""Leakage-safe grouped splitting and duplicate-image checks."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit


SPLIT_NAMES = ("train", "val", "test")


def _split_score(
    parts: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    labels: list[str],
    target: np.ndarray,
) -> tuple[float, int]:
    total = sum(len(part) for part in parts)
    size_proportions = np.array([len(part) / total for part in parts])
    size_error = float(np.abs(size_proportions - target).sum())

    class_errors: list[float] = []
    missing = 0
    full_counts = pd.concat(parts)["label"].value_counts()
    for label in labels:
        counts = np.array([(part["label"] == label).sum() for part in parts], dtype=float)
        missing += int((counts == 0).sum())
        proportions = counts / float(full_counts[label])
        class_errors.append(float(np.abs(proportions - target).mean()))
    return 1000.0 * missing + 3.0 * size_error + float(np.mean(class_errors)), missing


def search_grouped_split(
    rows: pd.DataFrame,
    seed: int = 519,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    trials: int = 512,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Search metadata-only group splits for balanced class/split proportions."""

    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"Split ratios must sum to one: {ratios}")
    required = {"label", "deployment"}
    missing_columns = required - set(rows.columns)
    if missing_columns:
        raise ValueError(f"Rows are missing columns: {sorted(missing_columns)}")

    labels = sorted(rows["label"].unique().tolist())
    target = np.asarray(ratios, dtype=float)
    best: tuple[float, int, pd.DataFrame, int] | None = None
    held_out_ratio = ratios[1] + ratios[2]
    test_fraction_of_remainder = ratios[2] / held_out_ratio

    for trial in range(trials):
        trial_seed = seed + trial * 2
        first = GroupShuffleSplit(
            n_splits=1, test_size=held_out_ratio, random_state=trial_seed
        )
        train_index, remainder_index = next(
            first.split(rows, groups=rows["deployment"])
        )
        train = rows.iloc[train_index]
        remainder = rows.iloc[remainder_index]
        second = GroupShuffleSplit(
            n_splits=1,
            test_size=test_fraction_of_remainder,
            random_state=trial_seed + 1,
        )
        val_local, test_local = next(
            second.split(remainder, groups=remainder["deployment"])
        )
        val = remainder.iloc[val_local]
        test = remainder.iloc[test_local]
        score, missing = _split_score((train, val, test), labels, target)
        candidate = pd.concat(
            [
                train.assign(split="train"),
                val.assign(split="val"),
                test.assign(split="test"),
            ],
            ignore_index=True,
        )
        if best is None or score < best[0]:
            best = (score, missing, candidate, trial_seed)
        if missing == 0 and score < 0.12:
            break

    if best is None or best[1] > 0:
        raise RuntimeError("Could not find a grouped split containing every class")
    result = best[2].sort_values(["split", "label", "file_name"]).reset_index(drop=True)
    details: dict[str, float | int] = {
        "search_seed": seed,
        "chosen_trial_seed": best[3],
        "trials_considered": trial + 1,
        "score": best[0],
    }
    return result, details


def assert_split_integrity(rows: pd.DataFrame) -> dict[str, object]:
    """Raise on file/group/class leakage and return a concise audit summary."""

    required = {"file_name", "deployment", "label", "split"}
    missing = required - set(rows.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    unknown = set(rows["split"]) - set(SPLIT_NAMES)
    if unknown:
        raise ValueError(f"Unknown splits: {sorted(unknown)}")
    if rows["file_name"].duplicated().any():
        raise AssertionError("A file occurs more than once in the combined manifest")

    group_sets = {
        split: set(rows.loc[rows["split"] == split, "deployment"])
        for split in SPLIT_NAMES
    }
    overlap = (
        (group_sets["train"] & group_sets["val"])
        | (group_sets["train"] & group_sets["test"])
        | (group_sets["val"] & group_sets["test"])
    )
    if overlap:
        raise AssertionError(f"Deployments leak across splits, e.g. {sorted(overlap)[:5]}")

    expected_labels = set(rows["label"])
    missing_labels = {
        split: sorted(expected_labels - set(rows.loc[rows["split"] == split, "label"]))
        for split in SPLIT_NAMES
    }
    if any(missing_labels.values()):
        raise AssertionError(f"Classes missing from splits: {missing_labels}")

    return {
        "rows": {split: int((rows["split"] == split).sum()) for split in SPLIT_NAMES},
        "deployments": {split: len(group_sets[split]) for split in SPLIT_NAMES},
        "classes": len(expected_labels),
        "cross_split_deployment_overlap": 0,
    }


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file for exact cross-split duplicate checks."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def difference_hash(path: Path, hash_size: int = 8) -> str:
    """Return a simple perceptual dHash without adding another dependency."""

    with Image.open(path) as source:
        image = source.convert("L").resize((hash_size + 1, hash_size))
        pixels = np.asarray(image)
    differences = pixels[:, 1:] > pixels[:, :-1]
    value = sum(int(bit) << index for index, bit in enumerate(differences.flat))
    return f"{value:0{hash_size * hash_size // 4}x}"


def build_hash_cache(
    rows: pd.DataFrame,
    crops_dir: str | Path,
    cache_path: str | Path,
) -> pd.DataFrame:
    """Compute exact and perceptual hashes once, with an on-disk cache."""

    crops_dir = Path(crops_dir)
    cache_path = Path(cache_path)
    cached = pd.DataFrame(columns=["file_name", "sha256", "dhash"])
    if cache_path.is_file():
        cached = pd.read_csv(cache_path).drop_duplicates("file_name", keep="last")
    known = set(cached["file_name"])
    additions: list[dict[str, str]] = []
    for row in rows.itertuples(index=False):
        if row.file_name in known:
            continue
        path = crops_dir / row.relative_path
        additions.append(
            {
                "file_name": row.file_name,
                "sha256": file_sha256(path),
                "dhash": difference_hash(path),
            }
        )
    if additions:
        cached = pd.concat([cached, pd.DataFrame(additions)], ignore_index=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cached.to_csv(cache_path, index=False)
    return cached[cached["file_name"].isin(rows["file_name"])].copy()


def cross_split_hash_collisions(
    rows: pd.DataFrame,
    hashes: pd.DataFrame,
    hash_column: str,
) -> pd.DataFrame:
    """Return hashes shared by more than one data partition."""

    merged = rows[["file_name", "split"]].merge(hashes, on="file_name", how="left")
    counts = merged.groupby(hash_column, dropna=False)["split"].nunique()
    collisions = counts[counts > 1].index
    return merged[merged[hash_column].isin(collisions)].sort_values(hash_column)
