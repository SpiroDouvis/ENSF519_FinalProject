"""High-level experiment runner with cached, traceable artifacts."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch import nn

from .data import build_transform, class_weights, make_loader
from .metrics import per_class_metrics, prediction_frame
from .models import (
    SimpleCNN,
    build_resnet18,
    freeze_resnet_backbone,
    parameter_counts,
    unfreeze_resnet_layer4,
)
from .reproducibility import (
    choose_device,
    environment_snapshot,
    seed_everything,
    write_json,
)
from .training import evaluate_model, fit_stage


# These options affect throughput, not the learned experiment definition.
# Cached models remain scientifically compatible when they differ.
RUNTIME_ONLY_CONFIG_KEYS = {"num_workers"}


def load_manifests(manifests_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load the saved train, val, and test split manifest CSVs from disk."""

    manifests_dir = Path(manifests_dir)
    return {
        split: pd.read_csv(manifests_dir / f"{split}.csv")
        for split in ("train", "val", "test")
    }


def experiment_options(name: str) -> dict[str, Any]:
    """Translate stable experiment names into controlled model choices."""

    if name == "custom_cnn_unweighted":
        return {"architecture": "custom_cnn", "imbalance": "none", "augment": True, "grayscale": False}
    if name == "resnet18_unweighted":
        return {"architecture": "resnet18", "imbalance": "none", "augment": True, "grayscale": False}
    if name == "resnet18_weighted_ce":
        return {"architecture": "resnet18", "imbalance": "weighted_ce", "augment": True, "grayscale": False}
    if name == "resnet18_weighted_sampler":
        return {"architecture": "resnet18", "imbalance": "weighted_sampler", "augment": True, "grayscale": False}
    if name == "resnet18_no_augmentation":
        return {"architecture": "resnet18", "imbalance": "none", "augment": False, "grayscale": False}
    if name == "resnet18_grayscale":
        return {"architecture": "resnet18", "imbalance": "none", "augment": True, "grayscale": True}
    raise ValueError(f"Unknown experiment: {name}")


def _class_names(train: pd.DataFrame) -> list[str]:
    mapping = train[["label_idx", "label"]].drop_duplicates().sort_values("label_idx")
    expected = list(range(len(mapping)))
    if mapping["label_idx"].tolist() != expected:
        raise ValueError("Class indices must be contiguous and start at zero")
    return mapping["label"].tolist()


def _save_evaluation(
    output_dir: Path,
    prefix: str,
    evaluation: dict[str, Any],
    manifest: pd.DataFrame,
    class_names: list[str],
) -> None:
    write_json(output_dir / f"{prefix}_summary.json", evaluation["metrics"])
    predictions = prediction_frame(
        manifest,
        evaluation["y_true"],
        evaluation["y_pred"],
        evaluation["topk"],
        evaluation["logits"],
        class_names,
    )
    predictions.to_csv(output_dir / f"{prefix}_predictions.csv", index=False)
    per_class_metrics(
        evaluation["y_true"], evaluation["y_pred"], class_names
    ).to_csv(output_dir / f"{prefix}_per_class.csv", index=False)


def run_experiment(
    name: str,
    seed: int,
    manifests_dir: str | Path,
    crops_dir: str | Path,
    output_root: str | Path,
    repo_root: str | Path,
    config: dict[str, Any],
    force: bool = False,
) -> dict[str, Any]:
    """Train one named experiment or return its completed cached summary."""

    output_dir = Path(output_root) / f"{name}_seed{seed:04d}"
    completion_file = output_dir / "val_summary.json"
    checkpoint_path = output_dir / "checkpoint.pt"
    saved_config_path = output_dir / "config.json"
    options = experiment_options(name)
    if (
        not force
        and completion_file.is_file()
        and checkpoint_path.is_file()
        and saved_config_path.is_file()
    ):
        saved_config = json.loads(saved_config_path.read_text(encoding="utf-8"))
        expected_items = {**config, **options, "name": name, "seed": seed}
        mismatches = {
            key: (saved_config.get(key), value)
            for key, value in expected_items.items()
            if key not in RUNTIME_ONLY_CONFIG_KEYS and saved_config.get(key) != value
        }
        if not mismatches:
            return json.loads(completion_file.read_text(encoding="utf-8"))
        raise RuntimeError(
            f"Cached run {output_dir.name} used a different configuration: {mismatches}. "
            "Use a new output directory or explicitly rerun with force=True."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    manifests = load_manifests(manifests_dir)
    train, val = manifests["train"], manifests["val"]
    class_names = _class_names(train)
    num_classes = len(class_names)
    seed_everything(seed)
    device = choose_device()

    image_size = int(config.get("image_size", 224))
    train_transform = build_transform(
        image_size,
        augment=options["augment"],
        grayscale=options["grayscale"],
    )
    eval_transform = build_transform(
        image_size, augment=False, grayscale=options["grayscale"]
    )
    loader_options = {
        "crops_dir": crops_dir,
        "batch_size": int(config.get("batch_size", 128)),
        "num_workers": int(config.get("num_workers", 2)),
        "seed": seed,
    }
    train_loader = make_loader(
        train,
        transform=train_transform,
        training=True,
        weighted_sampling=options["imbalance"] == "weighted_sampler",
        **loader_options,
    )
    val_loader = make_loader(
        val,
        transform=eval_transform,
        training=False,
        weighted_sampling=False,
        **loader_options,
    )

    if options["architecture"] == "custom_cnn":
        model = SimpleCNN(num_classes)
    else:
        model = build_resnet18(num_classes, pretrained=True)
    model.to(device)

    weight_tensor = None
    if options["imbalance"] == "weighted_ce":
        weight_tensor = class_weights(train, num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    run_config = {
        **config,
        **options,
        "name": name,
        "seed": seed,
        "class_names": class_names,
        "device": str(device),
    }
    write_json(output_dir / "config.json", run_config)
    write_json(output_dir / "environment.json", environment_snapshot(Path(repo_root)))

    started = time.perf_counter()
    histories: list[pd.DataFrame] = []
    if options["architecture"] == "custom_cnn":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(config.get("learning_rate", 1e-3)),
            weight_decay=float(config.get("weight_decay", 1e-4)),
        )
        result = fit_stage(
            model,
            train_loader,
            val_loader,
            optimizer,
            criterion,
            device,
            epochs=int(config.get("max_epochs", 15)),
            patience=int(config.get("patience", 4)),
            stage_name="from_scratch",
        )
        histories.append(result.history)
    else:
        freeze_resnet_backbone(model)
        head_optimizer = torch.optim.AdamW(
            model.fc.parameters(),
            lr=float(config.get("resnet_head_lr", 1e-3)),
            weight_decay=float(config.get("weight_decay", 1e-4)),
        )
        head = fit_stage(
            model,
            train_loader,
            val_loader,
            head_optimizer,
            criterion,
            device,
            epochs=int(config.get("resnet_head_epochs", 3)),
            patience=max(2, int(config.get("patience", 4))),
            stage_name="frozen_head",
        )
        histories.append(head.history)

        unfreeze_resnet_layer4(model)
        fine_optimizer = torch.optim.AdamW(
            [
                {
                    "params": model.layer4.parameters(),
                    "lr": float(config.get("resnet_backbone_lr", 1e-4)),
                },
                {
                    "params": model.fc.parameters(),
                    "lr": float(config.get("resnet_head_lr", 1e-3)),
                },
            ],
            weight_decay=float(config.get("weight_decay", 1e-4)),
        )
        fine = fit_stage(
            model,
            train_loader,
            val_loader,
            fine_optimizer,
            criterion,
            device,
            epochs=int(config.get("resnet_finetune_epochs", 10)),
            patience=int(config.get("patience", 4)),
            stage_name="fine_tune_layer4",
        )
        histories.append(fine.history)
        if head.best_metric > fine.best_metric:
            model.load_state_dict(head.best_state)

    training_seconds = time.perf_counter() - started
    history = pd.concat(histories, ignore_index=True)
    history.insert(0, "global_epoch", range(1, len(history) + 1))
    history.to_csv(output_dir / "history.csv", index=False)

    validation = evaluate_model(model, val_loader, device, criterion)
    validation["metrics"].update(
        {
            "training_seconds": training_seconds,
            **parameter_counts(model),
            "epochs_completed": len(history),
        }
    )
    _save_evaluation(output_dir, "val", validation, val, class_names)
    torch.save(
        {
            "model_state": model.state_dict(),
            "experiment": name,
            "seed": seed,
            "class_names": class_names,
            "config": run_config,
            "validation_metrics": validation["metrics"],
        },
        checkpoint_path,
    )
    return validation["metrics"]


def evaluate_test_run(
    run_dir: str | Path,
    manifests_dir: str | Path,
    crops_dir: str | Path,
) -> dict[str, Any]:
    """Evaluate a locked checkpoint on test once and cache the predictions."""

    run_dir = Path(run_dir)
    summary_path = run_dir / "test_summary.json"
    if summary_path.is_file():
        return json.loads(summary_path.read_text(encoding="utf-8"))

    checkpoint = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    options = experiment_options(checkpoint["experiment"])
    class_names = checkpoint["class_names"]
    if options["architecture"] == "custom_cnn":
        model = SimpleCNN(len(class_names))
    else:
        model = build_resnet18(len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state"])
    device = choose_device()
    model.to(device)

    test = load_manifests(manifests_dir)["test"]
    transform = build_transform(
        int(config.get("image_size", 224)),
        augment=False,
        grayscale=options["grayscale"],
    )
    loader = make_loader(
        test,
        crops_dir,
        transform,
        batch_size=int(config.get("batch_size", 128)),
        num_workers=int(config.get("num_workers", 2)),
        seed=int(checkpoint["seed"]),
        training=False,
    )
    evaluation = evaluate_model(model, loader, device, nn.CrossEntropyLoss())
    _save_evaluation(run_dir, "test", evaluation, test, class_names)
    return evaluation["metrics"]
