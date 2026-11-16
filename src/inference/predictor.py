"""Crop image classifier inference — checkpoint loading and prediction.

This module implements the inference half of the shared contracts defined in
the root ``config`` module:

* ``CHECKPOINT_SCHEMA`` — the ``artifacts/best_model.pth`` dict produced by the
  training pipeline (see ``config.CHECKPOINT_SCHEMA`` for exact keys).
* ``PREDICTION_SCHEMA`` — the dict returned by :meth:`CropClassifier.predict`.
* The eval/inference transform must match training's eval pipeline EXACTLY:
  ``Resize((image_size, image_size)) -> ToTensor() -> Normalize(mean, std)``
  with mean/std read from the checkpoint, applied after ``ImageOps.exif_transpose``
  and ``convert("RGB")``.

Entry points bootstrap ``sys.path`` with the project root before importing
``config`` or ``src`` so this module works standalone too.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Iterable

# Entry-point bootstrap: make the project root importable before config/src.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

import config

if TYPE_CHECKING:  # pragma: no cover - typing only
    from torch.nn import Module

__all__ = ["CropClassifier"]


def _build_model(arch: str, num_classes: int) -> "Module":
    """Build the model architecture through the training-side factory.

    Imported lazily so importing this module stays cheap and does not hard-fail
    while sibling packages are still being developed.
    """
    try:
        from src.models.build_model import build_model
    except ImportError as exc:  # pragma: no cover - depends on sibling package
        raise ImportError(
            "Could not import build_model from src.models.build_model. "
            "Make sure the project's src/models package is present."
        ) from exc
    return build_model(arch=arch, num_classes=num_classes, pretrained=False)


class CropClassifier:
    """Load a trained crop classifier checkpoint and predict crop classes.

    Example
    -------
    >>> clf = CropClassifier()                      # loads config.MODEL_PATH
    >>> clf.predict("some_leaf_photo.jpg")          # doctest: +SKIP
    {'predicted_class': 'wheat', 'confidence': 0.87, 'low_confidence': False,
     'top_k': [{'class': 'wheat', 'confidence': 0.87}, ...]}
    """

    _REQUIRED_KEYS: tuple[str, ...] = tuple(config.CHECKPOINT_SCHEMA.keys())

    def __init__(
        self,
        model_path: str | Path = config.MODEL_PATH,
        device: str = "cpu",
    ) -> None:
        """Load the checkpoint at ``model_path`` onto ``device``.

        Parameters
        ----------
        model_path:
            Path to a ``best_model.pth`` checkpoint following
            ``config.CHECKPOINT_SCHEMA``. Defaults to ``config.MODEL_PATH``.
        device:
            Torch device string (e.g. ``"cpu"``, ``"cuda"``). Honored as given;
            no CUDA availability assumptions are made.

        Raises
        ------
        FileNotFoundError
            If the checkpoint file does not exist.
        ValueError
            If the checkpoint does not follow ``config.CHECKPOINT_SCHEMA``.
        """
        self.model_path = Path(model_path)
        self.device = torch.device(device)

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model checkpoint not found at {self.model_path}. "
                "Train the model first: python scripts/train.py"
            )

        checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
        self._validate_checkpoint(checkpoint)

        self._class_names: list[str] = [str(c) for c in checkpoint["class_names"]]
        self._num_classes: int = int(checkpoint["num_classes"])
        if len(self._class_names) != self._num_classes:
            raise ValueError(
                "Invalid checkpoint: class_names has "
                f"{len(self._class_names)} entries but num_classes is {self._num_classes}."
            )
        self._image_size: int = int(checkpoint["image_size"])
        self._metrics: dict[str, float] = dict(checkpoint["metrics"])
        self._arch: str = str(checkpoint["arch"])
        self._trained_at: str = str(checkpoint["trained_at"])
        self._torch_version: str = str(checkpoint["torch_version"])

        normalize = checkpoint["normalize"]
        try:
            mean = [float(v) for v in normalize["mean"]]
            std = [float(v) for v in normalize["std"]]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "Invalid checkpoint: 'normalize' must be a dict with "
                "'mean' and 'std' float lists (see config.CHECKPOINT_SCHEMA)."
            ) from exc

        # Eval transform — must match training's eval pipeline EXACTLY.
        self._transform = transforms.Compose(
            [
                transforms.Resize((self._image_size, self._image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

        self._model: "Module" = _build_model(self._arch, self._num_classes)
        self._model.load_state_dict(checkpoint["model_state_dict"])
        self._model.to(self.device)
        self._model.eval()

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------
    @property
    def class_names(self) -> list[str]:
        """Class names in classifier-head index order (from the checkpoint)."""
        return list(self._class_names)

    @property
    def metadata(self) -> dict:
        """Model card metadata read from the checkpoint.

        Keys: ``arch``, ``metrics``, ``trained_at``, ``num_classes``,
        ``image_size``, ``torch_version``.
        """
        return {
            "arch": self._arch,
            "metrics": dict(self._metrics),
            "trained_at": self._trained_at,
            "num_classes": self._num_classes,
            "image_size": self._image_size,
            "torch_version": self._torch_version,
        }

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict(
        self,
        image: "Image.Image | str | Path | BinaryIO",
        top_k: int = 5,
    ) -> dict:
        """Predict the crop class of one image.

        Parameters
        ----------
        image:
            A PIL image, a filesystem path (``str``/``Path``), or a file-like
            object (e.g. a Streamlit ``UploadedFile``).
        top_k:
            Number of top predictions to return. The result list has length
            ``min(top_k, num_classes)`` and is sorted by confidence, descending.

        Returns
        -------
        dict
            Exactly the ``config.PREDICTION_SCHEMA`` keys:
            ``predicted_class``, ``confidence`` (float in [0, 1]),
            ``low_confidence`` (True when confidence <
            ``config.LOW_CONFIDENCE_THRESHOLD``) and ``top_k``.
        """
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"top_k must be a positive integer, got {top_k!r}.")

        pil_image = self._load_image(image)
        tensor = self._transform(pil_image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self._model(tensor)
            probabilities = torch.softmax(logits, dim=-1).squeeze(0)

        k = min(top_k, self._num_classes)
        values, indices = torch.topk(probabilities, k=k, sorted=True)
        top: list[dict] = [
            {"class": self._class_names[int(idx)], "confidence": float(val)}
            for val, idx in zip(values.tolist(), indices.tolist())
        ]

        confidence = top[0]["confidence"]
        return {
            "predicted_class": top[0]["class"],
            "confidence": confidence,
            "low_confidence": confidence < config.LOW_CONFIDENCE_THRESHOLD,
            "top_k": top,
        }

    def predict_batch(
        self,
        images: Iterable["Image.Image | str | Path | BinaryIO"],
        top_k: int = 5,
    ) -> list[dict]:
        """Predict crop classes for an iterable of images.

        Returns one ``config.PREDICTION_SCHEMA`` dict per input, in order.
        Invalid inputs raise ``ValueError`` (same rules as :meth:`predict`).
        """
        return [self.predict(image, top_k=top_k) for image in images]

    # ------------------------------------------------------------------
    # Image handling
    # ------------------------------------------------------------------
    @staticmethod
    def _load_image(image: "Image.Image | str | Path | BinaryIO") -> Image.Image:
        """Normalize any accepted input to an RGB PIL image.

        Accepts a PIL image, a file path, or a file-like object. Applies
        ``ImageOps.exif_transpose`` and ``convert("RGB")``. Raises ``ValueError``
        with a clear message for corrupt / non-image input.
        """
        if isinstance(image, Image.Image):
            source: Any = image
        elif isinstance(image, (str, Path)):
            path = Path(image)
            if not path.is_file():
                raise FileNotFoundError(f"Image file not found at {path}")
            source = path
        elif hasattr(image, "read"):
            source = image
        else:
            raise ValueError(
                "Unsupported image input type "
                f"{type(image).__name__!s}; expected a PIL image, a file path, "
                "or a file-like object."
            )

        try:
            if hasattr(source, "seek"):
                try:
                    source.seek(0)  # rewind Streamlit UploadedFile / BytesIO
                except (OSError, ValueError):
                    pass
            pil_image = Image.open(source) if not isinstance(source, Image.Image) else source
            pil_image = ImageOps.exif_transpose(pil_image)
            return pil_image.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError(f"Could not read image input: {exc}") from exc

    # ------------------------------------------------------------------
    # Checkpoint validation
    # ------------------------------------------------------------------
    @classmethod
    def _validate_checkpoint(cls, checkpoint: Any) -> None:
        """Validate that ``checkpoint`` follows ``config.CHECKPOINT_SCHEMA``."""
        if not isinstance(checkpoint, dict):
            raise ValueError(
                "Invalid checkpoint: expected a dict following "
                f"config.CHECKPOINT_SCHEMA, got {type(checkpoint).__name__!s}."
            )
        missing = [key for key in cls._REQUIRED_KEYS if key not in checkpoint]
        if missing:
            raise ValueError(
                f"Invalid checkpoint: missing required keys {missing}. "
                "See config.CHECKPOINT_SCHEMA for the expected layout."
            )
