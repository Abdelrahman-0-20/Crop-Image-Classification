"""Tests for src/training/checkpoints.py — schema roundtrip and validation."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from src.training.checkpoints import (
    REQUIRED_CHECKPOINT_KEYS,
    build_checkpoint,
    load_checkpoint,
    save_checkpoint,
    validate_checkpoint,
)

METRICS = {"val_accuracy": 0.875, "val_macro_f1": 0.81}
CLASS_NAMES = ["almond", "wheat", "rice"]


def _tiny_model() -> nn.Module:
    return nn.Sequential(nn.Flatten(), nn.Linear(4, len(CLASS_NAMES)))


def _save(path, model=None, **overrides):
    kwargs = dict(
        arch="resnet18",
        num_classes=len(CLASS_NAMES),
        class_names=CLASS_NAMES,
        image_size=224,
        metrics=METRICS,
        seed=42,
    )
    kwargs.update(overrides)
    return save_checkpoint(path, model or _tiny_model(), **kwargs)


def test_roundtrip_preserves_schema_and_tensors(tmp_path) -> None:
    model = _tiny_model()
    path = _save(tmp_path / "best_model.pth", model)
    payload = load_checkpoint(path)

    assert tuple(payload.keys()) == REQUIRED_CHECKPOINT_KEYS
    assert payload["arch"] == "resnet18"
    assert payload["num_classes"] == 3
    assert payload["class_names"] == CLASS_NAMES
    assert payload["image_size"] == 224
    assert payload["normalize"]["mean"] == [0.485, 0.456, 0.406]
    assert payload["normalize"]["std"] == [0.229, 0.224, 0.225]
    assert payload["metrics"] == METRICS
    assert payload["seed"] == 42
    assert "T" in payload["trained_at"]  # ISO-8601
    assert payload["torch_version"] == str(torch.__version__)

    for key, value in model.state_dict().items():
        assert torch.equal(payload["model_state_dict"][key], value)
    validate_checkpoint(payload)


def test_state_dict_loads_into_model(tmp_path) -> None:
    model = _tiny_model()
    path = _save(tmp_path / "m.pth", model)
    clone = _tiny_model()
    clone.load_state_dict(load_checkpoint(path)["model_state_dict"])
    for a, b in zip(model.parameters(), clone.parameters()):
        assert torch.equal(a, b)


def test_missing_schema_key_raises(tmp_path) -> None:
    import torch as t

    path = tmp_path / "broken.pth"
    payload = build_checkpoint(
        _tiny_model(),
        arch="resnet18",
        num_classes=3,
        class_names=CLASS_NAMES,
        image_size=224,
        metrics=METRICS,
        seed=42,
    )
    del payload["arch"]
    t.save(payload, path)
    with pytest.raises(ValueError, match=r"missing required keys.*'arch'"):
        load_checkpoint(path)


def test_save_rejects_incomplete_metrics(tmp_path) -> None:
    with pytest.raises(ValueError, match="metrics"):
        _save(tmp_path / "m.pth", metrics={"val_accuracy": 1.0})


def test_save_rejects_class_count_mismatch(tmp_path) -> None:
    with pytest.raises(ValueError, match="class_names"):
        _save(tmp_path / "m.pth", num_classes=5)


def test_load_missing_file_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "nope.pth")


def test_validate_checkpoint_raises_on_missing_key() -> None:
    with pytest.raises(ValueError, match="missing required keys"):
        validate_checkpoint({"model_state_dict": {}})
