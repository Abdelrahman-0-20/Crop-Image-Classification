"""Tests for src/data/transforms.py — eval contract, determinism, shapes."""

from __future__ import annotations

import pytest
import torch
from PIL import Image
from torchvision import transforms

from config import IMAGENET_MEAN, IMAGENET_STD
from src.data.transforms import get_eval_transform, get_train_transform

IMAGE_SIZE = 32
MEAN = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
STD = torch.tensor(IMAGENET_STD).view(3, 1, 1)


def _image() -> Image.Image:
    """Deterministic non-trivial RGB image (uneven size to exercise Resize)."""
    return Image.new("RGB", (23, 17), color=(200, 60, 30))


def test_eval_transform_pipeline_order() -> None:
    t = get_eval_transform(IMAGE_SIZE)
    kinds = [type(step) for step in t.transforms]
    assert kinds == [transforms.Resize, transforms.ToTensor, transforms.Normalize]


def test_eval_transform_deterministic() -> None:
    t = get_eval_transform(IMAGE_SIZE)
    a = t(_image())
    b = t(_image())
    assert torch.equal(a, b), "eval transform must be deterministic"


def test_eval_output_shape_and_dtype() -> None:
    out = get_eval_transform(IMAGE_SIZE)(_image())
    assert isinstance(out, torch.Tensor)
    assert out.dtype == torch.float32
    assert tuple(out.shape) == (3, IMAGE_SIZE, IMAGE_SIZE)


def test_eval_output_matches_normalize_contract() -> None:
    """Output must equal Normalize(ToTensor(Resize(x))) — contract exactness."""
    img = _image()
    out = get_eval_transform(IMAGE_SIZE)(img)

    raw = transforms.ToTensor()(transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))(img))
    expected = (raw - MEAN) / STD
    assert torch.allclose(out, expected, atol=1e-6)

    # sanity: the pre-normalisation tensor stays in [0, 1]
    assert raw.min().item() >= 0.0 and raw.max().item() <= 1.0


def test_train_transform_shape_dtype_and_finite() -> None:
    t = get_train_transform(IMAGE_SIZE)
    out = t(_image())
    assert out.dtype == torch.float32
    assert tuple(out.shape) == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert torch.isfinite(out).all()


def test_train_transform_ends_with_normalize() -> None:
    t = get_train_transform(IMAGE_SIZE)
    assert isinstance(t.transforms[-1], transforms.Normalize)
    assert t.transforms[-1].mean == list(IMAGENET_MEAN)
    assert t.transforms[-1].std == list(IMAGENET_STD)


def test_custom_mean_std_forwarded() -> None:
    t = get_eval_transform(IMAGE_SIZE, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    out = t(_image())
    raw = transforms.ToTensor()(transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))(_image()))
    assert torch.allclose(out, (raw - 0.5) / 0.5, atol=1e-6)


def test_invalid_image_size_raises() -> None:
    with pytest.raises(ValueError, match="image_size"):
        get_eval_transform(0)
    with pytest.raises(ValueError, match="image_size"):
        get_train_transform(-3)
