"""Tests for src/data/dataset.py — tensor shape, dtype and label correctness."""

from __future__ import annotations

import pytest
import torch

from src.data.dataset import CropDataset
from src.data.split import class_to_idx_from
from src.data.transforms import get_eval_transform

IMAGE_SIZE = 32


def _dataset(fake_dataset, file_list):
    class_to_idx = class_to_idx_from(sorted(fake_dataset.class_names))
    return CropDataset(
        fake_dataset.root,
        file_list,
        transform=get_eval_transform(IMAGE_SIZE),
        class_to_idx=class_to_idx,
    )


def test_len_matches_file_list(fake_dataset) -> None:
    files = [f for v in fake_dataset.files.values() for f in v]
    ds = _dataset(fake_dataset, files)
    assert len(ds) == len(files)


def test_sample_shape_dtype_and_label(fake_dataset) -> None:
    class_to_idx = class_to_idx_from(sorted(fake_dataset.class_names))
    target_class = sorted(fake_dataset.class_names)[1]
    rel_path = fake_dataset.files[target_class][0]

    ds = _dataset(fake_dataset, [rel_path])
    image, label = ds[0]

    assert isinstance(image, torch.Tensor)
    assert image.dtype == torch.float32
    assert image.ndim == 3, "must be CHW"
    assert tuple(image.shape) == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert label == class_to_idx[target_class]
    assert isinstance(label, int)


def test_all_labels_correct(fake_dataset) -> None:
    class_to_idx = class_to_idx_from(sorted(fake_dataset.class_names))
    pairs = [
        (rel, class_to_idx[rel.split("/")[0]])
        for rels in fake_dataset.files.values()
        for rel in rels
    ]
    ds = _dataset(fake_dataset, [rel for rel, _ in pairs])
    for idx, (_, expected) in enumerate(pairs):
        _, label = ds[idx]
        assert label == expected


def test_absolute_paths_supported(fake_dataset) -> None:
    rel = fake_dataset.files[fake_dataset.class_names[0]][0]
    abs_path = fake_dataset.root / rel
    ds = _dataset(fake_dataset, [abs_path])
    assert len(ds) == 1


def test_missing_file_raises(fake_dataset) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        _dataset(fake_dataset, ["bean/nope.jpg"])


def test_unknown_class_raises(fake_dataset) -> None:
    bogus = fake_dataset.root / "bean" / "img_000.jpg"
    class_to_idx = {"not-bean": 0}
    with pytest.raises(ValueError, match="not in class_to_idx"):
        CropDataset(fake_dataset.root, [bogus], None, class_to_idx)


def test_empty_file_list_raises(fake_dataset) -> None:
    with pytest.raises(ValueError, match="empty"):
        _dataset(fake_dataset, [])


def test_empty_class_to_idx_raises(fake_dataset) -> None:
    with pytest.raises(ValueError, match="class_to_idx"):
        CropDataset(fake_dataset.root, ["bean/img_000.jpg"], None, {})


def test_missing_root_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        CropDataset(tmp_path / "gone", ["a/b.jpg"], None, {"a": 0})
