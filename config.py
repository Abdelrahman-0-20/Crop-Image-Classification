"""
Central configuration and interface contracts for the Crop Image Classification project.

This module is the single source of truth for:
  * file paths (data, artifacts, model checkpoint, reports)
  * data / model / training hyperparameters
  * the EXACT checkpoint schema shared between training (scripts/train.py)
    and inference (src/inference/predictor.py + app/streamlit_app.py)

It is framework-light (no torch import) so every entry point can import it cheaply.
All entry points (scripts/*, app/*) must bootstrap sys.path with the project root
before importing `config` or the `src` package.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "Agricultural-crops"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
LOGS_DIR = ARTIFACTS_DIR / "logs"

MODEL_PATH = ARTIFACTS_DIR / "best_model.pth"
SPLIT_PATH = ARTIFACTS_DIR / "split.json"
RUN_METADATA_PATH = ARTIFACTS_DIR / "run_metadata.json"

for _d in (ARTIFACTS_DIR, REPORTS_DIR, LOGS_DIR):
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except OSError:
        # Read-only filesystem (e.g. some cloud hosts): inference only needs
        # to READ MODEL_PATH, and training is not run there — never crash
        # at import time just because a log directory cannot be created.
        pass


def bootstrap_sys_path() -> Path:
    """Ensure the project root is importable (for `config` and `src.*`).

    Call this at the top of every entry-point script:
        import sys; from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    or simply `from config import bootstrap_sys_path; bootstrap_sys_path()`
    after the path insert. Kept for symmetry / explicitness in entry points.
    """
    root = str(PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    return PROJECT_ROOT


# ---------------------------------------------------------------------------
# Data contract
# ---------------------------------------------------------------------------
CLASS_NAMES: list[str] = []  # populated at runtime from the dataset / checkpoint

# ImageNet statistics — REQUIRED for any torchvision pretrained backbone.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Eval / inference transform contract (val, test, and the Streamlit app MUST match):
#   Resize((image_size, image_size)) -> ToTensor() -> Normalize(IMAGENET_MEAN, IMAGENET_STD)
# Training may use augmentation (RandomResizedCrop, flips, rotation, ColorJitter),
# but must end with the same Normalize().


@dataclass(frozen=True)
class DataConfig:
    data_dir: Path = DATA_DIR
    image_size: int = 224
    batch_size: int = 16
    num_workers: int = 2
    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15  # train + val + test must equal 1.0
    seed: int = 42
    stratify: bool = True


@dataclass(frozen=True)
class ModelConfig:
    arch: str = "resnet18"
    pretrained: bool = True
    dropout: float = 0.3
    supported_archs: tuple[str, ...] = ("resnet18", "mobilenet_v3_small", "efficientnet_b0")


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 20
    lr_head: float = 1e-3        # stage 1: frozen backbone, trained head
    lr_backbone: float = 1e-4    # stage 2: fine-tune all layers
    freeze_epochs: int = 3       # epochs in stage 1 before unfreezing
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    early_stopping_patience: int = 5
    monitor: str = "val_macro_f1"  # metric used for model selection / early stop
    device: str = "auto"           # auto -> cuda if available else cpu


# ---------------------------------------------------------------------------
# Checkpoint schema contract (torch.save dict) — DO NOT deviate.
# Produced by src/training, consumed by src/inference/predictor.py.
# ---------------------------------------------------------------------------
CHECKPOINT_SCHEMA: dict[str, str] = {
    "model_state_dict": "OrderedDict — torch model weights",
    "arch": "str — one of ModelConfig.supported_archs",
    "num_classes": "int",
    "class_names": "list[str] — index order of the classifier head",
    "image_size": "int",
    "normalize": "dict with 'mean': list[float] (len 3) and 'std': list[float] (len 3)",
    "metrics": "dict with at least 'val_accuracy': float and 'val_macro_f1': float",
    "trained_at": "str — ISO-8601 timestamp",
    "torch_version": "str",
    "seed": "int",
}

# Prediction result contract — produced by CropClassifier.predict()
PREDICTION_SCHEMA: dict[str, str] = {
    "predicted_class": "str — argmax class name",
    "confidence": "float — softmax probability of predicted_class in [0, 1]",
    "low_confidence": "bool — True when confidence < LOW_CONFIDENCE_THRESHOLD",
    "top_k": "list[dict] — each {'class': str, 'confidence': float}, sorted desc",
}

LOW_CONFIDENCE_THRESHOLD = 0.50
DEFAULT_TOP_K = 5
