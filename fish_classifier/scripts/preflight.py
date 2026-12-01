"""Fast synthetic smoke test; it does not require the full OzFish archive."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd
import torch
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ozfish.data import OzFishDataset, build_transform, parse_crop_filename  # noqa: E402
from ozfish.metrics import metrics_from_logits  # noqa: E402
from ozfish.models import SimpleCNN  # noqa: E402


def main() -> None:
    parsed = parse_crop_filename("A000001_L.avi.5107.806.371.922.448.png")
    assert parsed.deployment == "A000001" and parsed.camera == "L" and parsed.frame == 5107

    temporary_root = REPO_ROOT / ".tmp"
    temporary_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temporary_root) as directory:
        root = Path(directory)
        rows = []
        for index in range(4):
            name = f"T00000{index}_L.avi.{100 + index}.0.0.32.24.png"
            Image.new("RGB", (32 + index, 24), color=(20 * index, 80, 120)).save(root / name)
            rows.append({"relative_path": name, "label_idx": index % 2})
        dataset = OzFishDataset(pd.DataFrame(rows), root, build_transform(64, augment=False))
        images = torch.stack([dataset[index][0] for index in range(len(dataset))])
        assert images.shape == (4, 3, 64, 64) and torch.isfinite(images).all()

        model = SimpleCNN(num_classes=2)
        logits = model(images)
        assert logits.shape == (4, 2)
        metrics, predictions, topk = metrics_from_logits(
            torch.tensor([0, 1, 0, 1]).numpy(), logits.detach().numpy()
        )
        assert predictions.shape == (4,) and topk.shape == (4, 2)
        assert 0.0 <= metrics["macro_f1"] <= 1.0

    print("PASS: filename parsing, transforms, Dataset, model forward pass, and metrics")


if __name__ == "__main__":
    main()
