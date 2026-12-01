"""Classification metrics and prediction-table helpers."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
)


def metrics_from_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    topk_indices: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute the common metrics used by every model and baseline."""

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    result = {
        "top1_accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
    }
    if topk_indices is not None:
        result["top3_accuracy"] = float(
            np.mean([truth in candidates for truth, candidates in zip(y_true, topk_indices)])
        )
    return result


def metrics_from_logits(
    y_true: np.ndarray,
    logits: np.ndarray,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Compute metrics plus top-1/top-3 predictions from model logits."""

    y_pred = logits.argmax(axis=1)
    k = min(3, logits.shape[1])
    topk = np.argsort(logits, axis=1)[:, -k:][:, ::-1]
    return metrics_from_predictions(y_true, y_pred, topk), y_pred, topk


def per_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str],
) -> pd.DataFrame:
    """Return class-level precision/recall/F1/support in stable class order."""

    labels = np.arange(len(class_names))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    return pd.DataFrame(
        {
            "label_idx": labels,
            "label": list(class_names),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    )


def baseline_predictions(
    y_true: np.ndarray,
    num_classes: int,
    kind: str,
    train_labels: np.ndarray,
    seed: int = 519,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate majority or uniform-random top-1/top-3 predictions."""

    if kind == "majority":
        majority = int(np.bincount(train_labels, minlength=num_classes).argmax())
        y_pred = np.full(len(y_true), majority, dtype=int)
        frequency_order = np.argsort(
            np.bincount(train_labels, minlength=num_classes)
        )[::-1]
        top3 = np.tile(frequency_order[: min(3, num_classes)], (len(y_true), 1))
    elif kind == "random":
        rng = np.random.default_rng(seed)
        y_pred = rng.integers(0, num_classes, size=len(y_true))
        top3 = np.stack(
            [rng.choice(num_classes, size=min(3, num_classes), replace=False) for _ in y_true]
        )
    else:
        raise ValueError(f"Unknown baseline: {kind}")
    return y_pred, top3


def prediction_frame(
    manifest: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    topk_indices: np.ndarray,
    logits: np.ndarray,
    class_names: Sequence[str],
) -> pd.DataFrame:
    """Create the traceable per-image output saved for figures and auditing."""

    probabilities = _softmax(logits)
    output = manifest[["file_name", "label", "label_idx", "deployment"]].copy()
    output["y_true"] = y_true
    output["y_pred"] = y_pred
    output["predicted_label"] = [class_names[index] for index in y_pred]
    output["confidence"] = probabilities.max(axis=1)
    output["correct"] = y_true == y_pred
    for rank in range(topk_indices.shape[1]):
        output[f"top{rank + 1}_label"] = [
            class_names[index] for index in topk_indices[:, rank]
        ]
    return output


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)
