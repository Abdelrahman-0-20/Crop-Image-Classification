"""PIL-based crop image dataset.

``CropDataset`` reads individual image files listed in ``file_list`` (paths
relative to ``root``), applies an EXIF-aware transpose, forces RGB and returns
``(tensor, label)`` pairs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

__all__ = ["CropDataset", "IMG_EXTENSIONS", "is_image_file"]


IMG_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png")


def is_image_file(path: Path | str) -> bool:
    """Return True when ``path`` has a supported image extension (case-insensitive)."""
    return Path(path).suffix.lower() in IMG_EXTENSIONS


class CropDataset(Dataset):
    """Folder-of-images dataset returning ``(image_tensor, label)``.

    Args:
        root: Directory the relative file paths are resolved against.
        file_list: Image paths, either relative to ``root`` or absolute.
        transform: Optional torchvision transform applied to the PIL image.
        class_to_idx: Mapping from class (sub-directory) name to label index.
            The index order defines the classifier head order and MUST match
            the ``class_names`` order stored in checkpoints / split.json.

    Raises:
        FileNotFoundError: If ``root`` does not exist.
        ValueError: If ``class_to_idx`` is empty or a listed file is missing.
    """

    def __init__(
        self,
        root: Path | str,
        file_list: Sequence[Path | str],
        transform: Callable | None = None,
        class_to_idx: Mapping[str, int] | None = None,
    ) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset root does not exist: {self.root}")
        if not class_to_idx:
            raise ValueError("class_to_idx must be a non-empty mapping")
        self.class_to_idx: dict[str, int] = dict(class_to_idx)
        self.transform = transform

        self.samples: list[tuple[Path, int]] = []
        for entry in file_list:
            path = Path(entry)
            if not path.is_absolute():
                path = self.root / path
            if not path.is_file():
                raise ValueError(f"Listed image file does not exist: {path}")
            class_name = path.parent.name
            if class_name not in self.class_to_idx:
                raise ValueError(
                    f"Class '{class_name}' (from {path}) is not in class_to_idx "
                    f"({sorted(self.class_to_idx)})"
                )
            self.samples.append((path, self.class_to_idx[class_name]))

        if not self.samples:
            raise ValueError("file_list is empty — no images to serve")

    # -- Dataset protocol ---------------------------------------------------
    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            img = img.convert("RGB")
            if self.transform is not None:
                img = self.transform(img)
        return img, label

    # -- Convenience -------------------------------------------------------
    @property
    def file_list(self) -> list[str]:
        """Image paths as strings (absolute) in dataset order."""
        return [str(p) for p, _ in self.samples]

    def labels(self) -> list[int]:
        """Integer label of every sample, in dataset order."""
        return [label for _, label in self.samples]

    def classes(self) -> list[str]:
        """Class names ordered by label index."""
        idx_to_class = {idx: name for name, idx in self.class_to_idx.items()}
        return [idx_to_class[i] for i in sorted(idx_to_class)]
