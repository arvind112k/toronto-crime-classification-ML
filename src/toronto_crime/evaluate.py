"""Model evaluation and calibration metrics for Toronto Crime Classification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)


def multiclass_brier_score(y_true_idx: np.ndarray, y_proba: np.ndarray) -> float:
    """Compute multi-class Brier score (mean squared error of predicted probabilities)."""
    n_classes = y_proba.shape[1]
    one_hot = np.eye(n_classes)[y_true_idx]
    return float(np.mean(np.sum((y_proba - one_hot) ** 2, axis=1)))


def evaluate_predictions(
    y_true: Any,
    y_pred: Any,
    labels: list[str],
    y_proba: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute accuracy, macro/weighted F1, per-class metrics, and calibration metrics."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(
        f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    )

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    metrics: dict[str, Any] = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "classification_report": report_dict,
        "classification_report_text": report_text,
        "confusion_matrix": cm.tolist(),
        "labels": labels,
    }

    if y_proba is not None:
        label_to_idx = {lbl: idx for idx, lbl in enumerate(labels)}
        y_true_idx = np.array([label_to_idx[str(lbl)] for lbl in y_true])
        metrics["log_loss"] = float(log_loss(y_true_idx, y_proba, labels=list(range(len(labels)))))
        metrics["brier_score"] = multiclass_brier_score(y_true_idx, y_proba)

    return metrics


def save_metrics(metrics: dict[str, Any], output_path: str | Path) -> Path:
    """Save evaluation metrics dictionary as JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {k: v for k, v in metrics.items() if k != "classification_report_text"}
    path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    return path


def save_confusion_matrix_plot(
    cm: list[list[int]] | np.ndarray,
    labels: list[str],
    output_path: str | Path,
    title: str = "Confusion Matrix",
) -> Path:
    """Render and save a confusion matrix heatmap."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        np.asarray(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path
