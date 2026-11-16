"""Inference package: load a trained crop classifier checkpoint and predict.

Public API:
    CropClassifier — loads ``artifacts/best_model.pth`` and exposes
    ``predict`` / ``predict_batch`` per ``config.PREDICTION_SCHEMA``.
"""

from __future__ import annotations

from src.inference.predictor import CropClassifier

__all__ = ["CropClassifier"]
