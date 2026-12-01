"""Mixed-precision training, early stopping, and model evaluation."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from .metrics import metrics_from_logits


@dataclass
class StageResult:
    history: pd.DataFrame
    best_metric: float
    best_state: dict[str, torch.Tensor]
    epochs_completed: int


def _grad_scaler(use_amp: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=use_amp)


def _autocast(device: torch.device, enabled: bool):
    try:
        return torch.amp.autocast(device_type=device.type, enabled=enabled)
    except AttributeError:
        return torch.cuda.amp.autocast(enabled=enabled)


@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module | None = None,
) -> dict[str, Any]:
    """Evaluate in manifest order and retain logits for traceable metrics."""

    model.eval()
    logits_batches: list[torch.Tensor] = []
    label_batches: list[torch.Tensor] = []
    total_loss = 0.0
    total_examples = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=device.type == "cuda")
        labels = labels.to(device, non_blocking=device.type == "cuda")
        logits = model(images)
        if criterion is not None:
            total_loss += float(criterion(logits, labels).item()) * labels.numel()
        total_examples += labels.numel()
        logits_batches.append(logits.detach().cpu())
        label_batches.append(labels.detach().cpu())

    logits_array = torch.cat(logits_batches).numpy()
    labels_array = torch.cat(label_batches).numpy()
    metrics, predictions, topk = metrics_from_logits(labels_array, logits_array)
    metrics["loss"] = total_loss / total_examples if criterion is not None else float("nan")
    return {
        "metrics": metrics,
        "y_true": labels_array,
        "y_pred": predictions,
        "topk": topk,
        "logits": logits_array,
    }


def fit_stage(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epochs: int,
    patience: int,
    stage_name: str,
    use_amp: bool = True,
) -> StageResult:
    """Train one stage and restore the state with best validation macro F1."""

    use_amp = bool(use_amp and device.type == "cuda")
    scaler = _grad_scaler(use_amp)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs)
    )
    best_metric = -float("inf")
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    history: list[dict[str, float | int | str]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_start = time.perf_counter()
        loss_sum = 0.0
        examples = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item()) * labels.numel()
            examples += labels.numel()

        scheduler.step()
        elapsed = time.perf_counter() - epoch_start
        validation = evaluate_model(model, val_loader, device, criterion)
        metric = float(validation["metrics"]["macro_f1"])
        row: dict[str, float | int | str] = {
            "stage": stage_name,
            "stage_epoch": epoch,
            "train_loss": loss_sum / max(examples, 1),
            "epoch_seconds": elapsed,
            "images_per_second": examples / max(elapsed, 1e-9),
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        row.update({f"val_{key}": value for key, value in validation["metrics"].items()})
        history.append(row)

        if metric > best_metric + 1e-6:
            best_metric = metric
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    model.load_state_dict(best_state)
    return StageResult(
        history=pd.DataFrame(history),
        best_metric=best_metric,
        best_state=best_state,
        epochs_completed=len(history),
    )
