"""Classification metrics and report artefacts.

``evaluate(model, loader, device, class_names)`` returns::

    {
      "accuracy": float,
      "macro_f1": float,
      "per_class": {class_name: {"precision", "recall", "f1", "support"}, ...},
    }

``evaluate_and_save`` persists the report and the standard plots to
``REPORTS_DIR``: ``classification_report.json``, ``confusion_matrix.png``,
``training_curves.png`` and ``per_class_f1.png``.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import REPORTS_DIR

__all__ = [
    "collect_predictions",
    "compute_report",
    "evaluate",
    "save_classification_report",
    "evaluate_and_save",
]


def collect_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
    device: str | torch.device,
) -> tuple[list[int], list[int]]:
    """Run ``model`` over ``loader`` and collect ``(y_true, y_pred)`` label lists.

    The model is switched to eval mode and gradients are disabled.
    """
    dev = torch.device(device) if isinstance(device, str) else device
    model = model.to(dev)
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="evaluate", leave=False, unit="batch"):
            images = images.to(dev, non_blocking=True)
            outputs = model(images)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(outputs.argmax(dim=1).cpu().tolist())
    return y_true, y_pred


def compute_report(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Compute overall and per-class metrics from label lists.

    Args:
        y_true: Ground-truth label indices.
        y_pred: Predicted label indices (same length as ``y_true``).
        class_names: Class names ordered by label index.

    Returns:
        Dict with ``accuracy``, ``macro_f1`` and ``per_class`` precision /
        recall / f1 / support for every class (support 0 kept for completeness).

    Raises:
        ValueError: If the label lists are empty or length-mismatched.
    """
    if len(y_true) == 0:
        raise ValueError("Cannot compute metrics: y_true is empty")
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"y_true ({len(y_true)}) and y_pred ({len(y_pred)}) lengths differ"
        )
    labels = list(range(len(class_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    per_class = {
        name: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, name in enumerate(class_names)
    }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "per_class": per_class,
    }


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: str | torch.device,
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Evaluate ``model`` on ``loader``; return accuracy / macro_f1 / per_class."""
    y_true, y_pred = collect_predictions(model, loader, device)
    return compute_report(y_true, y_pred, class_names)


def save_classification_report(
    report: dict[str, Any],
    reports_dir: Path | str = REPORTS_DIR,
    filename: str = "classification_report.json",
) -> Path:
    """Write ``report`` as JSON into ``reports_dir`` and return the file path."""
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / filename
    payload = dict(report)
    payload.setdefault("generated_at", datetime.now(timezone.utc).isoformat())
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return path


def evaluate_and_save(
    model: torch.nn.Module,
    loader: DataLoader,
    device: str | torch.device,
    class_names: Sequence[str],
    reports_dir: Path | str = REPORTS_DIR,
    history: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate and persist the standard report artefacts.

    Writes to ``reports_dir``:
      * ``classification_report.json`` — the returned metrics dict,
      * ``confusion_matrix.png`` — annotated heatmap,
      * ``per_class_f1.png`` — sorted horizontal bar chart,
      * ``training_curves.png`` — loss / accuracy / macro_f1 vs epoch
        (only when ``history`` is provided).

    Returns:
        The metrics dict from :func:`evaluate`.
    """
    from src.evaluation import plots  # local import keeps module deps one-way

    y_true, y_pred = collect_predictions(model, loader, device)
    report = compute_report(y_true, y_pred, class_names)

    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    save_classification_report(report, reports_dir)
    plots.plot_confusion_matrix(y_true, y_pred, class_names, reports_dir / "confusion_matrix.png")
    plots.plot_per_class_f1(report, reports_dir / "per_class_f1.png")
    if history is not None:
        plots.plot_training_curves(history, reports_dir / "training_curves.png")
    return report
