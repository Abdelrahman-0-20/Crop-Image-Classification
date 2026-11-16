"""Image transform factories for training and evaluation.

Eval transform contract (shared with the inference side — DO NOT change the
order or the parameters):

    Resize((image_size, image_size)) -> ToTensor() -> Normalize(mean, std)

Training may add augmentation but MUST end with the same ``Normalize()``.
Default ``mean``/``std`` come from :mod:`config` (ImageNet statistics).
"""

from __future__ import annotations

from typing import Sequence

from torchvision import transforms

from config import IMAGENET_MEAN, IMAGENET_STD

__all__ = ["get_train_transform", "get_eval_transform"]


def get_train_transform(
    image_size: int = 224,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> transforms.Compose:
    """Build the augmented training pipeline.

    Pipeline: RandomResizedCrop(image_size, scale=(0.7, 1.0)) ->
    RandomHorizontalFlip -> RandomRotation(15) -> ColorJitter -> ToTensor ->
    Normalize(mean, std).

    Args:
        image_size: Output spatial size (square).
        mean: Per-channel normalisation mean (ImageNet by default).
        std: Per-channel normalisation std (ImageNet by default).

    Returns:
        A ``torchvision.transforms.Compose`` ready for ``CropDataset``.
    """
    if image_size <= 0:
        raise ValueError(f"image_size must be positive, got {image_size}")
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )


def get_eval_transform(
    image_size: int = 224,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> transforms.Compose:
    """Build the deterministic evaluation / inference pipeline.

    Pipeline (contract): ``Resize((image_size, image_size)) -> ToTensor() ->
    Normalize(mean, std)``.

    Args:
        image_size: Output spatial size (square).
        mean: Per-channel normalisation mean (ImageNet by default).
        std: Per-channel normalisation std (ImageNet by default).

    Returns:
        A ``torchvision.transforms.Compose`` with no randomness.
    """
    if image_size <= 0:
        raise ValueError(f"image_size must be positive, got {image_size}")
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )
