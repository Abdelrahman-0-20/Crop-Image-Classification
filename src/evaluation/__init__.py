"""Evaluation package: metrics computation and report/plot artefacts."""

from src.evaluation.metrics import (
    collect_predictions,
    compute_report,
    evaluate,
    evaluate_and_save,
    save_classification_report,
)
from src.evaluation.plots import (
    plot_confusion_matrix,
    plot_per_class_f1,
    plot_training_curves,
)

__all__ = [
    "collect_predictions",
    "compute_report",
    "evaluate",
    "evaluate_and_save",
    "save_classification_report",
    "plot_confusion_matrix",
    "plot_per_class_f1",
    "plot_training_curves",
]
