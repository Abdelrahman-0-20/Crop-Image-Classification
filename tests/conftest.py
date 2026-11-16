"""Shared pytest fixtures: tiny synthetic image datasets in tmp_path.

The real ``Agricultural-crops`` dataset is NEVER touched by the tests.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
from PIL import Image

# --- bootstrap: make the project root importable (config + src) -------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

IMAGE_EXTS: tuple[str, ...] = (".jpg", ".jpeg", ".png")


@dataclass(frozen=True)
class FakeDataset:
    """Handle for a synthetic image-folder dataset."""

    root: Path
    class_names: list[str]
    files: dict[str, list[str]]  # class name -> relative paths (POSIX)


def make_fake_dataset(
    root: Path | str,
    class_names: tuple[str, ...] = ("bean", "corn", "rice", "wheat"),
    n_per_class: int = 20,
    size: tuple[int, int] = (16, 16),
    corrupt_per_class: dict[str, int] | None = None,
) -> FakeDataset:
    """Create a tiny image-folder dataset and return a :class:`FakeDataset`.

    Images cycle through ``.jpg`` / ``.jpeg`` / ``.png`` and use deterministic
    per-(class, index) colours. ``corrupt_per_class`` adds unreadable files
    (to exercise corrupt-file skipping).
    """
    root = Path(root)
    files: dict[str, list[str]] = {}
    corrupt_per_class = corrupt_per_class or {}
    for c, name in enumerate(class_names):
        class_dir = root / name
        class_dir.mkdir(parents=True, exist_ok=True)
        rel: list[str] = []
        for i in range(n_per_class):
            ext = IMAGE_EXTS[i % len(IMAGE_EXTS)]
            path = class_dir / f"img_{i:03d}{ext}"
            color = ((c * 61 + i * 7) % 256, (c * 29 + i * 13) % 256, (c * 97 + i * 3) % 256)
            Image.new("RGB", size, color=color).save(path)
            rel.append(path.relative_to(root).as_posix())
        for j in range(corrupt_per_class.get(name, 0)):
            path = class_dir / f"corrupt_{j:03d}.jpg"
            path.write_bytes(b"this is not a real image")
        files[name] = rel
    return FakeDataset(root=root, class_names=list(class_names), files=files)


@pytest.fixture
def fake_dataset(tmp_path: Path) -> FakeDataset:
    """4-class x 20-image synthetic dataset (enough for 70/15/15 splits)."""
    return make_fake_dataset(tmp_path / "data")


@pytest.fixture
def dataset_builder():
    """Fixture exposing :func:`make_fake_dataset` for custom shapes."""
    return make_fake_dataset
