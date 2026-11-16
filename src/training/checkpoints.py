"""Checkpoint save/load helpers enforcing the project checkpoint schema.

Schema (see ``config.CHECKPOINT_SCHEMA``) — the ``torch.save`` payload is a
dict with EXACTLY these keys::

    {
      "model_state_dict": <state_dict>,
      "arch": str,
      "num_classes": int,
      "class_names": list[str],
      "image_size": int,
      "normalize": {"mean": [...], "std": [...]},
      "metrics": {"val_accuracy": float, "val_macro_f1": float},
      "trained_at": "<ISO-8601>",
      "torch_version": str,
      "seed": int,
    }

Any deviation raises an informative error.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from config import CHECKPOINT_SCHEMA, IMAGENET_MEAN, IMAGENET_STD

__all__ = [
    "REQUIRED_CHECKPOINT_KEYS",
    "METRIC_KEYS",
    "build_checkpoint",
    "save_checkpoint",
    "load_checkpoint",
    "validate_checkpoint",
]

#: Every key the checkpoint payload must contain, in schema order.
REQUIRED_CHECKPOINT_KEYS: tuple[str, ...] = tuple(CHECKPOINT_SCHEMA.keys())

#: Required keys of the embedded ``metrics`` dict.
METRIC_KEYS: tuple[str, ...] = ("val_accuracy", "val_macro_f1")


def _validate_payload(payload: Mapping[str, Any], source: str) -> None:
    """Raise ``ValueError`` when ``payload`` deviates from the schema."""
    missing = [k for k in REQUIRED_CHECKPOINT_KEYS if k not in payload]
    if missing:
        raise ValueError(
            f"Checkpoint {source} is missing required keys {missing}. "
            f"Required keys per schema: {list(REQUIRED_CHECKPOINT_KEYS)}"
        )
    if not isinstance(payload["class_names"], list) or not all(
        isinstance(c, str) for c in payload["class_names"]
    ):
        raise ValueError(f"Checkpoint {source}: 'class_names' must be list[str]")
    if not isinstance(payload["num_classes"], int) or payload["num_classes"] < 1:
        raise ValueError(f"Checkpoint {source}: 'num_classes' must be a positive int")
    if len(payload["class_names"]) != payload["num_classes"]:
        raise ValueError(
            f"Checkpoint {source}: len(class_names)={len(payload['class_names'])} "
            f"!= num_classes={payload['num_classes']}"
        )
    normalize = payload["normalize"]
    if not isinstance(normalize, Mapping) or not {"mean", "std"} <= set(normalize):
        raise ValueError(
            f"Checkpoint {source}: 'normalize' must be a dict with 'mean' and 'std'"
        )
    metrics = payload["metrics"]
    if not isinstance(metrics, Mapping):
        raise ValueError(f"Checkpoint {source}: 'metrics' must be a dict")
    missing_metrics = [k for k in METRIC_KEYS if k not in metrics]
    if missing_metrics:
        raise ValueError(
            f"Checkpoint {source}: 'metrics' is missing required keys {missing_metrics}"
        )


def build_checkpoint(
    model: nn.Module,
    *,
    arch: str,
    num_classes: int,
    class_names: Sequence[str],
    image_size: int,
    metrics: Mapping[str, Any],
    seed: int,
    normalize: Mapping[str, Any] | None = None,
    trained_at: str | None = None,
) -> dict[str, Any]:
    """Assemble a schema-conformant checkpoint payload (without I/O)."""
    missing_metrics = [k for k in METRIC_KEYS if k not in metrics]
    if missing_metrics:
        raise ValueError(
            f"metrics is missing required keys {missing_metrics}; "
            f"required: {list(METRIC_KEYS)}"
        )
    payload = {
        "model_state_dict": model.state_dict(),
        "arch": arch,
        "num_classes": num_classes,
        "class_names": list(class_names),
        "image_size": image_size,
        "normalize": {
            "mean": list(IMAGENET_MEAN if normalize is None else normalize["mean"]),
            "std": list(IMAGENET_STD if normalize is None else normalize["std"]),
        },
        "metrics": {k: float(metrics[k]) for k in METRIC_KEYS},
        "trained_at": trained_at or datetime.now(timezone.utc).isoformat(),
        "torch_version": str(torch.__version__),
        "seed": seed,
    }
    _validate_payload(payload, source="<in-memory checkpoint>")
    return payload


def save_checkpoint(
    path: Path | str,
    model: nn.Module,
    *,
    arch: str,
    num_classes: int,
    class_names: Sequence[str],
    image_size: int,
    metrics: Mapping[str, Any],
    seed: int,
    normalize: Mapping[str, Any] | None = None,
    trained_at: str | None = None,
) -> Path:
    """Build a schema-conformant checkpoint from ``model`` and save it to ``path``.

    Args:
        path: Destination file (parent directories are created).
        model: The network whose ``state_dict()`` is stored.
        arch: Architecture name (one of ``src.models.ARCHS``).
        num_classes: Number of classes of the classifier head.
        class_names: Class names in classifier index order.
        image_size: Input resolution used for training/eval transforms.
        metrics: Must provide ``val_accuracy`` and ``val_macro_f1`` floats.
        seed: Training seed.
        normalize: Optional ``{"mean": [...], "std": [...]}`` override.
        trained_at: Optional ISO-8601 timestamp (defaults to now, UTC).

    Returns:
        The path the checkpoint was written to.

    Raises:
        ValueError: If the payload deviates from the checkpoint schema.
    """
    payload = build_checkpoint(
        model,
        arch=arch,
        num_classes=num_classes,
        class_names=class_names,
        image_size=image_size,
        metrics=metrics,
        seed=seed,
        normalize=normalize,
        trained_at=trained_at,
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def load_checkpoint(path: Path | str, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a checkpoint and validate it against the schema.

    Args:
        path: Checkpoint file (usually ``config.MODEL_PATH``).
        map_location: Passed to ``torch.load``.

    Returns:
        The checkpoint payload dict.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the payload is missing schema keys or is structurally wrong.
        RuntimeError: If the file cannot be deserialised.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        try:
            payload = torch.load(path, map_location=map_location, weights_only=True)
        except TypeError:  # older torch without weights_only
            payload = torch.load(path, map_location=map_location)
    except (ValueError, RuntimeError, EOFError, OSError) as exc:
        raise RuntimeError(f"Failed to load checkpoint {path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"Checkpoint {path} must contain a dict payload, got {type(payload).__name__}"
        )
    _validate_payload(payload, source=str(path))
    return dict(payload)


def validate_checkpoint(payload: Mapping[str, Any]) -> None:
    """Validate an in-memory checkpoint payload against the schema.

    Raises:
        ValueError: If the payload is missing schema keys or is structurally wrong.
    """
    _validate_payload(payload, source="<payload>")
