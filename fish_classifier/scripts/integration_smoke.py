"""Exercise the cached experiment runner on a tiny synthetic dataset."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ozfish.experiments import evaluate_test_run, run_experiment  # noqa: E402


def main() -> None:
    root = REPO_ROOT / ".tmp" / "integration_smoke"
    if root.exists():
        shutil.rmtree(root)
    crops = root / "crops"
    manifests = root / "manifests"
    runs = root / "runs"
    crops.mkdir(parents=True)
    manifests.mkdir(parents=True)

    for split_index, split in enumerate(("train", "val", "test")):
        rows = []
        for label_index, label in enumerate(("Genus alpha", "Genus beta")):
            for image_index in range(4):
                name = f"{split}_{label_index}_{image_index}.png"
                image = Image.new("RGB", (48, 36), color=(30, 80, 120))
                ImageDraw.Draw(image).rectangle(
                    (4 + 16 * label_index, 6, 18 + 16 * label_index, 28),
                    fill=(220, 40 + 120 * label_index, 40),
                )
                image.save(crops / name)
                rows.append(
                    {
                        "file_name": name,
                        "relative_path": name,
                        "label": label,
                        "label_idx": label_index,
                        "deployment": f"{split}_{label_index}_{image_index}",
                        "split": split,
                    }
                )
        pd.DataFrame(rows).to_csv(manifests / f"{split}.csv", index=False)

    config = {
        "image_size": 32,
        "batch_size": 4,
        "num_workers": 0,
        "max_epochs": 1,
        "patience": 1,
        "learning_rate": 1e-3,
        "weight_decay": 0.0,
    }
    validation = run_experiment(
        "custom_cnn_unweighted", 519, manifests, crops, runs, REPO_ROOT, config
    )
    test = evaluate_test_run(runs / "custom_cnn_unweighted_seed0519", manifests, crops)
    assert "macro_f1" in validation and "macro_f1" in test
    assert (runs / "custom_cnn_unweighted_seed0519" / "test_predictions.csv").is_file()
    print("PASS: synthetic train, checkpoint, reload, and locked test evaluation")


if __name__ == "__main__":
    main()
