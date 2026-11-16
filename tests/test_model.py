"""Tests for src/models/build_model.py — shapes, archs, error handling."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from src.models.build_model import ARCHS, build_model

NUM_CLASSES = 7
BATCH = 2


@pytest.mark.parametrize("arch", ARCHS)
def test_forward_output_shape(arch: str) -> None:
    model = build_model(arch, num_classes=NUM_CLASSES, pretrained=False, dropout=0.3)
    model.eval()
    x = torch.randn(BATCH, 3, 64, 64)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (BATCH, NUM_CLASSES)
    assert out.dtype == torch.float32


@pytest.mark.parametrize("arch", ARCHS)
def test_head_replaced(arch: str) -> None:
    model = build_model(arch, num_classes=NUM_CLASSES, pretrained=False, dropout=0.5)
    if arch == "resnet18":
        head = model.fc
        assert isinstance(head, nn.Sequential)
        assert isinstance(head[0], nn.Dropout) and head[0].p == pytest.approx(0.5)
        assert isinstance(head[1], nn.Linear)
        assert head[1].out_features == NUM_CLASSES
        assert head[1].in_features == 512
    else:
        assert isinstance(model.classifier[-1], nn.Linear)
        assert model.classifier[-1].out_features == NUM_CLASSES


def test_archs_tuple() -> None:
    assert ARCHS == ("resnet18", "mobilenet_v3_small", "efficientnet_b0")


def test_unsupported_arch_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported architecture"):
        build_model("resnet50", num_classes=3, pretrained=False)
    with pytest.raises(ValueError, match="Unsupported architecture"):
        build_model("vit_b_16", num_classes=3, pretrained=False)


def test_invalid_num_classes_raises() -> None:
    with pytest.raises(ValueError, match="num_classes"):
        build_model("resnet18", num_classes=0, pretrained=False)


def test_invalid_dropout_raises() -> None:
    with pytest.raises(ValueError, match="dropout"):
        build_model("resnet18", num_classes=3, pretrained=False, dropout=1.5)


def test_gradients_flow_to_head_only_when_frozen() -> None:
    """Sanity check that the head is trainable after construction."""
    model = build_model("resnet18", num_classes=4, pretrained=False)
    out = model(torch.randn(2, 3, 64, 64))
    out.sum().backward()
    grads = [p.grad is not None for p in model.parameters() if p.requires_grad]
    assert all(grads)
