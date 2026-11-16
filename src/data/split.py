"""Deterministic stratified train/val/test split builder.

Contract for ``artifacts/split.json``::

    {
      "train": [relpath, ...], "val": [...], "test": [...],   # relative to data_dir
      "class_names": [...], "seed": 42, "generated_at": "<ISO-8601>"
    }

Class order is ``sorted()`` over the sub-directory names of ``data_dir`` and is
therefore fully deterministic. Corrupt images (PIL ``verify()`` fails) are
skipped with a warning.
"""

from __future__ import annotations

import json
import random
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

from src.data.dataset import IMG_EXTENSIONS

__all__ = [
    "build_split",
    "save_split",
    "load_split",
    "SPLIT_KEYS",
    "SPLIT_SPLITS",
]

#: Top-level keys every valid split document must contain.
SPLIT_KEYS: tuple[str, ...] = (
    "train",
    "val",
    "test",
    "class_names",
    "seed",
    "generated_at",
)

#: Names of the three disjoint file lists.
SPLIT_SPLITS: tuple[str, ...] = ("train", "val", "test")


def _split_counts(n: int, train_frac: float, val_frac: float) -> tuple[int, int, int]:
    """Split ``n`` items into (train, val, test) counts matching the fractions.

    Rounding: ``train`` and ``val`` use round-half-up, ``test`` gets the
    remainder so the counts always sum to ``n`` and stay non-negative.
    """
    n_train = min(int(n * train_frac + 0.5), n)
    n_val = min(int(n * val_frac + 0.5), n - n_train)
    n_test = n - n_train - n_val
    return n_train, n_val, n_test


def _scan_class_files(data_dir: Path, class_name: str) -> list[str]:
    """Return sorted relative paths of the readable images of one class.

    Each candidate is opened with PIL ``verify()``; corrupt files are skipped
    with a ``warnings.warn``.
    """
    class_dir = data_dir / class_name
    rel_files: list[str] = []
    candidates = sorted(
        p for p in class_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS
    )
    for path in candidates:
        try:
            with Image.open(path) as img:
                img.verify()
        except Exception as exc:  # noqa: BLE001 — any decode failure means corrupt
            warnings.warn(
                f"Skipping corrupt image '{path}': {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            continue
        rel_files.append(path.relative_to(data_dir).as_posix())
    return rel_files


def build_split(
    data_dir: Path | str,
    seed: int = 42,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    stratify: bool = True,
) -> dict[str, Any]:
    """Build a deterministic stratified train/val/test split.

    Args:
        data_dir: Dataset root containing one sub-directory per class.
        seed: Seed for the deterministic shuffling.
        train_frac: Fraction of images assigned to train.
        val_frac: Fraction of images assigned to validation.
        test_frac: Fraction of images assigned to test.
        stratify: When True (default) the shuffle-split is performed per class
            so every split mirrors the class distribution; when False a single
            global shuffle-split is used.

    Returns:
        Split document following the ``split.json`` contract, with file paths
        relative to ``data_dir`` (POSIX separators).

    Raises:
        FileNotFoundError: If ``data_dir`` does not exist.
        ValueError: If fractions do not sum to 1.0 / are not in (0, 1), if no
            classes or no readable images are found, or if the internal
            no-overlap / full-coverage assertions fail.
    """
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"data_dir does not exist: {data_dir}")

    fracs = (train_frac, val_frac, test_frac)
    if any(f <= 0.0 or f >= 1.0 for f in fracs):
        raise ValueError(f"Fractions must be in (0, 1), got {fracs}")
    if abs(sum(fracs) - 1.0) > 1e-6:
        raise ValueError(f"train/val/test fractions must sum to 1.0, got {sum(fracs)}")

    class_names = sorted(d.name for d in data_dir.iterdir() if d.is_dir())
    if not class_names:
        raise ValueError(f"No class sub-directories found in {data_dir}")

    per_class: dict[str, list[str]] = {}
    for class_name in class_names:
        per_class[class_name] = _scan_class_files(data_dir, class_name)
    all_files = [f for name in class_names for f in per_class[name]]
    if not all_files:
        raise ValueError(f"No readable images found under {data_dir}")

    rng = random.Random(seed)
    split: dict[str, list[str]] = {name: [] for name in SPLIT_SPLITS}

    if stratify:
        for class_name in class_names:
            files = list(per_class[class_name])
            rng.shuffle(files)
            n_train, n_val, _ = _split_counts(len(files), train_frac, val_frac)
            split["train"].extend(files[:n_train])
            split["val"].extend(files[n_train : n_train + n_val])
            split["test"].extend(files[n_train + n_val :])
    else:
        files = list(all_files)
        rng.shuffle(files)
        n_train, n_val, _ = _split_counts(len(files), train_frac, val_frac)
        split["train"] = files[:n_train]
        split["val"] = files[n_train : n_train + n_val]
        split["test"] = files[n_train + n_val :]

    for name in SPLIT_SPLITS:
        split[name].sort()

    # --- invariants: no overlap, full coverage ----------------------------
    train_set, val_set, test_set = (set(split[n]) for n in SPLIT_SPLITS)
    if train_set & val_set or train_set & test_set or val_set & test_set:
        raise ValueError("Split invariant violated: train/val/test overlap detected")
    if train_set | val_set | test_set != set(all_files):
        raise ValueError("Split invariant violated: splits do not cover all images")

    return {
        "train": split["train"],
        "val": split["val"],
        "test": split["test"],
        "class_names": class_names,
        "seed": seed,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def save_split(split: dict[str, Any], path: Path | str) -> Path:
    """Write ``split`` as JSON to ``path`` (parent directories are created).

    Raises:
        ValueError: If ``split`` does not contain every required key.
    """
    missing = [k for k in SPLIT_KEYS if k not in split]
    if missing:
        raise ValueError(f"Split document is missing required keys: {missing}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(split, fh, indent=2)
    return path


def load_split(path: Path | str, data_dir: Path | str | None = None) -> dict[str, Any]:
    """Load and validate a split document.

    Args:
        path: JSON file written by :func:`save_split` (usually ``SPLIT_PATH``).
        data_dir: When given, also verify every listed file exists on disk and
            that ``class_names`` matches the sorted class directory names.

    Returns:
        The split document.

    Raises:
        FileNotFoundError: If the file (or a listed image) is missing.
        ValueError: If the document does not follow the split contract.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        split = json.load(fh)

    missing = [k for k in SPLIT_KEYS if k not in split]
    if missing:
        raise ValueError(f"Split file {path} is missing required keys: {missing}")
    for name in SPLIT_SPLITS:
        if not isinstance(split[name], list) or not all(
            isinstance(x, str) for x in split[name]
        ):
            raise ValueError(f"Split file {path}: '{name}' must be a list of strings")
    if not isinstance(split["class_names"], list) or not all(
        isinstance(x, str) for x in split["class_names"]
    ):
        raise ValueError(f"Split file {path}: 'class_names' must be a list of strings")

    if data_dir is not None:
        data_dir = Path(data_dir)
        disk_classes = sorted(d.name for d in data_dir.iterdir() if d.is_dir())
        if disk_classes != sorted(split["class_names"]):
            raise ValueError(
                f"Split file {path} class_names {sorted(split['class_names'])} do not "
                f"match class directories in {data_dir} {disk_classes}"
            )
        for name in SPLIT_SPLITS:
            for rel in split[name]:
                if not (data_dir / rel).is_file():
                    raise FileNotFoundError(
                        f"Split file {path} references missing image: {data_dir / rel}"
                    )
    return split


def class_to_idx_from(class_names: Sequence[str]) -> dict[str, int]:
    """Map each class name to its classifier index (order of ``class_names``)."""
    return {name: idx for idx, name in enumerate(class_names)}
