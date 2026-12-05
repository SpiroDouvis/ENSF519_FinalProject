from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from ozfish.data import (
    OzFishDataset,
    build_transform,
    parse_crop_filename,
    select_species,
)
from ozfish.experiments import run_experiment
from ozfish.metrics import metrics_from_predictions
from ozfish.models import SimpleCNN
from ozfish.splitting import assert_split_integrity


def test_filename_parser_merges_stereo_deployment() -> None:
    left = parse_crop_filename("A000001_L.avi.5107.806.371.922.448.png")
    right = parse_crop_filename("A000001_R.avi.4902.1388.355.1508.435.png")
    assert left.deployment == right.deployment == "A000001"
    assert left.camera == "L" and right.camera == "R"


def test_filename_parser_rejects_unknown_layout() -> None:
    with pytest.raises(ValueError):
        parse_crop_filename("ordinary_photo.png")


def test_filename_parser_accepts_mpeg() -> None:
    parsed = parse_crop_filename("E000145_L.mpeg.46613.1232.482.1509.667.png")
    assert parsed.deployment == "E000145" and parsed.frame == 46613


def test_dataset_transform_and_model(tmp_path: Path) -> None:
    name = "A000001_L.avi.5107.0.0.20.10.png"
    Image.new("RGB", (20, 10), color=(1, 2, 3)).save(tmp_path / name)
    rows = pd.DataFrame([{"relative_path": name, "label_idx": 0}])
    dataset = OzFishDataset(rows, tmp_path, build_transform(64))
    image, label = dataset[0]
    assert image.shape == (3, 64, 64) and label == 0
    assert SimpleCNN(2)(image.unsqueeze(0)).shape == (1, 2)


def test_metrics_known_case() -> None:
    result = metrics_from_predictions(
        np.array([0, 0, 1, 1]),
        np.array([0, 1, 1, 1]),
        np.array([[0, 1], [1, 0], [1, 0], [1, 0]]),
    )
    assert result["top1_accuracy"] == 0.75
    assert result["balanced_accuracy"] == 0.75
    assert result["top3_accuracy"] == 1.0


def test_split_integrity_detects_group_leakage() -> None:
    rows = pd.DataFrame(
        {
            "file_name": ["a", "b", "c", "d", "e", "f"],
            "deployment": ["shared", "v", "shared", "x", "y", "z"],
            "label": ["a", "b", "a", "b", "a", "b"],
            "split": ["train", "train", "val", "val", "test", "test"],
        }
    )
    with pytest.raises(AssertionError, match="Deployments leak"):
        assert_split_integrity(rows)


def test_cached_run_ignores_dataloader_worker_count(tmp_path: Path) -> None:
    name = "custom_cnn_unweighted"
    seed = 519
    run_dir = tmp_path / "runs" / f"{name}_seed{seed:04d}"
    run_dir.mkdir(parents=True)
    saved_config = {
        "num_workers": 2,
        "architecture": "custom_cnn",
        "imbalance": "none",
        "augment": True,
        "grayscale": False,
        "name": name,
        "seed": seed,
    }
    (run_dir / "config.json").write_text(json.dumps(saved_config), encoding="utf-8")
    (run_dir / "val_summary.json").write_text('{"macro_f1": 0.5}', encoding="utf-8")
    (run_dir / "checkpoint.pt").touch()

    summary = run_experiment(
        name,
        seed,
        tmp_path / "unused_manifests",
        tmp_path / "unused_crops",
        tmp_path / "runs",
        tmp_path,
        {"num_workers": 4},
    )
    assert summary == {"macro_f1": 0.5}
