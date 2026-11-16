"""Model factory: build torchvision backbones with a crop-classification head.

Contract: ``build_model(arch, num_classes, pretrained, dropout)`` supports
exactly ``ARCHS`` = ("resnet18", "mobilenet_v3_small", "efficientnet_b0") and
raises ``ValueError`` for anything else. When pretrained ImageNet weights
cannot be downloaded, a ``RuntimeError`` explains how to retry.

No network access happens when ``pretrained=False``.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models

__all__ = ["ARCHS", "build_model"]

#: Architectures supported by :func:`build_model` (order is stable).
ARCHS: tuple[str, ...] = ("resnet18", "mobilenet_v3_small", "efficientnet_b0")

_BUILDERS = {
    "resnet18": models.resnet18,
    "mobilenet_v3_small": models.mobilenet_v3_small,
    "efficientnet_b0": models.efficientnet_b0,
}
_WEIGHT_ENUMS = {
    "resnet18": models.ResNet18_Weights,
    "mobilenet_v3_small": models.MobileNet_V3_Small_Weights,
    "efficientnet_b0": models.EfficientNet_B0_Weights,
}


def build_model(
    arch: str = "resnet18",
    num_classes: int = 30,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> torch.nn.Module:
    """Build a classification model for ``num_classes`` crop classes.

    Head replacement per architecture:
      * ``resnet18``            -> ``fc = Sequential(Dropout, Linear(512, num_classes))``
      * ``mobilenet_v3_small``  -> ``classifier[-1] = Linear(in_features, num_classes)``
      * ``efficientnet_b0``     -> ``classifier[-1] = Linear(in_features, num_classes)``

    Args:
        arch: One of :data:`ARCHS`.
        num_classes: Size of the classifier head (number of crop classes).
        pretrained: Load ImageNet weights for the backbone (may download).
        dropout: Dropout probability used in the classification head.

    Returns:
        The ``torch.nn.Module`` (untrained head) in train mode.

    Raises:
        ValueError: For an unsupported ``arch``, ``num_classes < 1`` or
            ``dropout`` outside ``[0, 1)``.
        RuntimeError: If pretrained weights cannot be downloaded/loaded.
    """
    if arch not in ARCHS:
        raise ValueError(
            f"Unsupported architecture '{arch}'. Supported architectures: {ARCHS}"
        )
    if num_classes < 1:
        raise ValueError(f"num_classes must be >= 1, got {num_classes}")
    if not 0.0 <= dropout < 1.0:
        raise ValueError(f"dropout must be in [0, 1), got {dropout}")

    weights = _WEIGHT_ENUMS[arch].DEFAULT if pretrained else None
    try:
        model = _BUILDERS[arch](weights=weights)
    except Exception as exc:  # noqa: BLE001 — surface any download/load failure
        if not pretrained:
            raise
        raise RuntimeError(
            f"Failed to load pretrained weights for '{arch}': {exc}. "
            "Check your internet connection and retry (the weights are cached "
            "in ~/.cache/torch/hub after the first successful download), or "
            "call build_model(..., pretrained=False) to train from scratch."
        ) from exc

    if arch == "resnet18":
        in_features = model.fc.in_features  # 512 for resnet18
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    else:  # mobilenet_v3_small / efficientnet_b0: classifier is a Sequential
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)

    return model
