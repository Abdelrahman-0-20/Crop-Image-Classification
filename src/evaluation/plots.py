"""Matplotlib report plots: confusion matrix, training curves, per-class F1.

All functions write PNG files (Agg backend — no display required) and return
the path they wrote.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")  # headless rendering

import matplotlib.pyplot as plt  # noqa: E402  (must follow the Agg switch)
import numpy as np  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

__all__ = ["plot_confusion_matrix", "plot_training_curves", "plot_per_class_f1"]


def _save(fig: plt.Figure, out_path: Path | str) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
    out_path: Path | str,
) -> Path:
    """Render an annotated confusion-matrix heatmap to ``out_path`` (PNG)."""
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    size = max(8.0, 0.45 * len(class_names) + 3.0)
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=range(len(class_names)),
        yticks=range(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True class",
        xlabel="Predicted class",
        title="Confusion matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    threshold = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = int(cm[i, j])
            if value:
                ax.text(
                    j, i, str(value),
                    ha="center", va="center",
                    color="white" if value > threshold else "black",
                    fontsize=7,
                )
    return _save(fig, out_path)


def plot_training_curves(
    history: Sequence[dict[str, Any]],
    out_path: Path | str,
) -> Path:
    """Plot loss and accuracy / macro-F1 against epoch (two subplots).

    Args:
        history: Per-epoch records as produced by ``train_model``.
        out_path: Destination PNG path.
    """
    if not history:
        raise ValueError("history is empty — nothing to plot")
    epochs = [r["epoch"] for r in history]
    train_loss = [r["train_loss"] for r in history]
    val_loss = [r["val_loss"] for r in history]
    val_acc = [r["val_accuracy"] for r in history]
    val_f1 = [r["val_macro_f1"] for r in history]

    fig, (ax_loss, ax_metrics) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax_loss.plot(epochs, train_loss, marker="o", label="train_loss")
    ax_loss.plot(epochs, val_loss, marker="o", label="val_loss")
    ax_loss.set(title="Loss vs epoch", xlabel="epoch", ylabel="loss")
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)

    ax_metrics.plot(epochs, val_acc, marker="o", label="val_accuracy")
    ax_metrics.plot(epochs, val_f1, marker="o", label="val_macro_f1")
    ax_metrics.set(
        title="Accuracy / macro-F1 vs epoch",
        xlabel="epoch",
        ylabel="score",
        ylim=(0.0, 1.0),
    )
    ax_metrics.legend()
    ax_metrics.grid(alpha=0.3)

    return _save(fig, out_path)


def plot_per_class_f1(report: dict[str, Any], out_path: Path | str) -> Path:
    """Plot per-class F1 scores as a sorted horizontal bar chart.

    Args:
        report: Metrics dict (with ``per_class``) from ``compute_report``.
        out_path: Destination PNG path.
    """
    per_class = report.get("per_class")
    if not per_class:
        raise ValueError("report has no 'per_class' entries — nothing to plot")
    items = sorted(per_class.items(), key=lambda kv: kv[1]["f1"])
    names = [name for name, _ in items]
    scores = [stats["f1"] for _, stats in items]

    fig, ax = plt.subplots(figsize=(9, max(4.0, 0.32 * len(names) + 1.5)))
    ax.barh(names, scores, color="steelblue")
    ax.set(
        title="Per-class F1 (sorted)",
        xlabel="F1 score",
        xlim=(0.0, 1.0),
    )
    ax.grid(axis="x", alpha=0.3)
    for i, score in enumerate(scores):
        ax.text(min(score + 0.01, 0.99), i, f"{score:.2f}", va="center", fontsize=7)
    return _save(fig, out_path)
