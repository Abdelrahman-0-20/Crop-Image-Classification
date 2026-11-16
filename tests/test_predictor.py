"""Tests for ``src.inference.predictor.CropClassifier``.

Builds a TINY random checkpoint (2 classes, resnet18, no pretrained weights)
following ``config.CHECKPOINT_SCHEMA``, saves it under a temp directory, and
exercises the full ``config.PREDICTION_SCHEMA`` contract.

The training-side model factory (``src.models.build_model``) is developed in
parallel; these tests skip at module level while it is not yet importable.
"""

from __future__ import annotations

import io
import random
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

# Entry-point bootstrap: make the project root importable (config, src).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

import config
from src.inference import CropClassifier

try:
    from src.models.build_model import build_model
except ModuleNotFoundError as exc:  # sibling package written by another agent
    if exc.name is not None and exc.name.startswith("src.models"):
        pytest.skip(
            f"src.models.build_model not available yet: {exc}",
            allow_module_level=True,
        )
    raise

CLASS_NAMES = ["wheat", "rice"]
ARCH = "resnet18"
IMAGE_SIZE = 224
NUM_CLASSES = 2


@pytest.fixture(scope="session")
def checkpoint_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Save a tiny random checkpoint that follows config.CHECKPOINT_SCHEMA."""
    model = build_model(arch=ARCH, num_classes=NUM_CLASSES, pretrained=False)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "arch": ARCH,
        "num_classes": NUM_CLASSES,
        "class_names": list(CLASS_NAMES),
        "image_size": IMAGE_SIZE,
        "normalize": {
            "mean": list(config.IMAGENET_MEAN),
            "std": list(config.IMAGENET_STD),
        },
        "metrics": {"val_accuracy": 0.5, "val_macro_f1": 0.5},
        "trained_at": "2026-01-01T00:00:00+00:00",
        "torch_version": str(torch.__version__),
        "seed": 42,
    }
    path = tmp_path_factory.mktemp("checkpoint") / "best_model.pth"
    torch.save(checkpoint, path)
    return path


@pytest.fixture(scope="session")
def classifier(checkpoint_path: Path) -> CropClassifier:
    """CropClassifier loaded from the tiny random checkpoint, on CPU."""
    return CropClassifier(model_path=checkpoint_path, device="cpu")


@pytest.fixture(scope="session")
def random_image() -> Image.Image:
    """A random RGB PIL image (reproducible seed)."""
    rng = random.Random(0)
    data = rng.randbytes(320 * 240 * 3)
    return Image.frombytes("RGB", (320, 240), data)


# ---------------------------------------------------------------------------
# Result contract
# ---------------------------------------------------------------------------
def test_predict_matches_prediction_schema(
    classifier: CropClassifier, random_image: Image.Image
) -> None:
    result = classifier.predict(random_image)

    # Exactly the PREDICTION_SCHEMA keys — no more, no fewer.
    assert set(result.keys()) == set(config.PREDICTION_SCHEMA.keys())
    assert set(result.keys()) == {
        "predicted_class",
        "confidence",
        "low_confidence",
        "top_k",
    }

    assert result["predicted_class"] in CLASS_NAMES
    assert 0.0 <= result["confidence"] <= 1.0
    assert isinstance(result["low_confidence"], bool)
    assert result["low_confidence"] == (
        result["confidence"] < config.LOW_CONFIDENCE_THRESHOLD
    )


def test_top_k_length_entries_and_order(
    classifier: CropClassifier, random_image: Image.Image
) -> None:
    result = classifier.predict(random_image, top_k=5)

    # len(top_k) == min(top_k, num_classes) — 5 requested, only 2 classes.
    assert len(result["top_k"]) == min(5, NUM_CLASSES) == 2

    confidences = [entry["confidence"] for entry in result["top_k"]]
    assert confidences == sorted(confidences, reverse=True)  # sorted desc
    for entry in result["top_k"]:
        assert set(entry.keys()) == {"class", "confidence"}
        assert entry["class"] in CLASS_NAMES
        assert 0.0 <= entry["confidence"] <= 1.0

    # Top-1 must agree with the headline prediction.
    assert result["top_k"][0]["class"] == result["predicted_class"]
    assert result["top_k"][0]["confidence"] == pytest.approx(result["confidence"])

    # Names come from the checkpoint, without repetition.
    assert len({entry["class"] for entry in result["top_k"]}) == len(result["top_k"])


def test_top_k_of_one(classifier: CropClassifier, random_image: Image.Image) -> None:
    result = classifier.predict(random_image, top_k=1)
    assert len(result["top_k"]) == 1


def test_invalid_top_k_is_rejected(
    classifier: CropClassifier, random_image: Image.Image
) -> None:
    for bad in (0, -3, 2.5, True):
        with pytest.raises(ValueError):
            classifier.predict(random_image, top_k=bad)


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------
def test_predict_accepts_path_and_file_like(
    classifier: CropClassifier, random_image: Image.Image, tmp_path: Path
) -> None:
    image_path = tmp_path / "sample.png"
    random_image.save(image_path)
    from_path = classifier.predict(image_path, top_k=2)
    assert set(from_path.keys()) == set(config.PREDICTION_SCHEMA.keys())

    buffer = io.BytesIO()
    random_image.save(buffer, format="PNG")
    buffer.seek(0)
    from_stream = classifier.predict(buffer, top_k=2)
    assert set(from_stream.keys()) == set(config.PREDICTION_SCHEMA.keys())
    assert from_stream["predicted_class"] in CLASS_NAMES


def test_corrupt_input_raises_value_error(classifier: CropClassifier, tmp_path: Path) -> None:
    broken = tmp_path / "not_an_image.png"
    broken.write_bytes(b"definitely not a real image")
    with pytest.raises(ValueError):
        classifier.predict(broken)

    with pytest.raises(ValueError):
        classifier.predict(io.BytesIO(b"also not an image"))

    with pytest.raises(ValueError):
        classifier.predict(12345)  # type: ignore[arg-type]


def test_predict_batch_length_and_keys(
    classifier: CropClassifier, random_image: Image.Image
) -> None:
    results = classifier.predict_batch([random_image, random_image, random_image], top_k=2)
    assert len(results) == 3
    for result in results:
        assert set(result.keys()) == set(config.PREDICTION_SCHEMA.keys())
        assert result["predicted_class"] in CLASS_NAMES


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def test_missing_checkpoint_raises_file_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "missing_model.pth"
    with pytest.raises(FileNotFoundError) as excinfo:
        CropClassifier(model_path=missing, device="cpu")
    message = str(excinfo.value)
    assert str(missing) in message
    assert "Train the model first: python scripts/train.py" in message


def test_class_names_and_metadata(classifier: CropClassifier) -> None:
    assert classifier.class_names == CLASS_NAMES

    meta = classifier.metadata
    assert set(meta.keys()) == {
        "arch",
        "metrics",
        "trained_at",
        "num_classes",
        "image_size",
        "torch_version",
    }
    assert meta["arch"] == ARCH
    assert meta["num_classes"] == NUM_CLASSES
    assert meta["image_size"] == IMAGE_SIZE
    assert meta["metrics"]["val_accuracy"] == 0.5
    assert meta["metrics"]["val_macro_f1"] == 0.5
