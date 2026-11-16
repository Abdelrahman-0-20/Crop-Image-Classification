"""Two-stage transfer-learning trainer for the crop classifier.

Stage 1 (``freeze_epochs`` epochs): the backbone is frozen
(``requires_grad=False`` everywhere except the classification head) and only
the head is trained with AdamW(lr_head, weight_decay).

Stage 2 (remaining epochs): every parameter is unfrozen and fine-tuned with
AdamW(lr_backbone, weight_decay).

Both stages use CrossEntropyLoss(label_smoothing), a ReduceLROnPlateau
scheduler (factor 0.5, patience 2) stepped on the validation monitor, and
early stopping (patience ``early_stopping_patience``) on ``val_macro_f1`` with
best-weight restore. The best checkpoint is saved to ``MODEL_PATH`` using the
exact schema from :mod:`config`, and every epoch appends one structured JSON
line to ``LOGS_DIR/train_log.jsonl``.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import IMAGENET_MEAN, IMAGENET_STD, LOGS_DIR, MODEL_PATH
from src.evaluation.metrics import compute_report
from src.training.checkpoints import save_checkpoint

__all__ = [
    "seed_everything",
    "resolve_device",
    "train_model",
]

#: Stage labels used in the per-epoch log records.
STAGE_FREEZE = "freeze"
STAGE_FINETUNE = "finetune"


def seed_everything(seed: int) -> None:
    """Seed ``random``, ``numpy``, ``torch`` (and CUDA) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve a device string to a ``torch.device``.

    ``"auto"`` picks CUDA when available, otherwise CPU.

    Raises:
        ValueError: For an empty/unknown device string.
        RuntimeError: If a CUDA device is requested but unavailable.
    """
    device = (device or "auto").strip().lower()
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        return torch.device("cpu")
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Device '{device}' requested but CUDA is not available. "
                "Use --device cpu (or 'auto') instead."
            )
        return torch.device(device)
    raise ValueError(f"Unknown device '{device}' — expected 'auto', 'cpu' or 'cuda[:N]'")


def get_head_module(model: nn.Module) -> nn.Module:
    """Return the classification head module (``fc`` or ``classifier``)."""
    if hasattr(model, "fc") and isinstance(model.fc, nn.Module):
        return model.fc
    if hasattr(model, "classifier") and isinstance(model.classifier, nn.Module):
        return model.classifier
    raise ValueError(
        f"Cannot locate the classification head of {type(model).__name__}: "
        "expected a 'fc' or 'classifier' attribute"
    )


def freeze_backbone(model: nn.Module) -> list[nn.Parameter]:
    """Freeze everything except the head; return the trainable head parameters."""
    head = get_head_module(model)
    head_param_ids = {id(p) for p in head.parameters()}
    for param in model.parameters():
        param.requires_grad = id(param) in head_param_ids
    return [p for p in model.parameters() if p.requires_grad]


def unfreeze_all(model: nn.Module) -> list[nn.Parameter]:
    """Enable gradients on every parameter and return them."""
    for param in model.parameters():
        param.requires_grad = True
    return list(model.parameters())


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: Sequence[str],
    *,
    optimizer: torch.optim.Optimizer | None = None,
    desc: str = "",
) -> dict[str, Any]:
    """Run one pass over ``loader`` and return loss + classification metrics.

    When ``optimizer`` is given the model is trained (and gradients computed),
    otherwise evaluation mode + ``torch.no_grad`` are used.
    """
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_samples = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    grad_ctx = torch.enable_grad() if training else torch.no_grad()
    with grad_ctx:
        for images, labels in tqdm(loader, desc=desc, leave=False, unit="batch"):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                loss.backward()
                optimizer.step()

            batch = labels.size(0)
            total_loss += loss.item() * batch
            total_samples += batch
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(outputs.argmax(dim=1).cpu().tolist())

    if total_samples == 0:
        raise ValueError(f"Data loader '{desc}' yielded no samples")

    report = compute_report(y_true, y_pred, class_names)
    return {
        "loss": total_loss / total_samples,
        "accuracy": report["accuracy"],
        "macro_f1": report["macro_f1"],
    }


def append_train_log(record: dict[str, Any], logs_dir: Path | str = LOGS_DIR) -> Path:
    """Append one structured epoch record as JSONL to ``train_log.jsonl``."""
    logs_dir = Path(logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / "train_log.jsonl"
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    return log_path


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_names: Sequence[str],
    *,
    arch: str = "resnet18",
    epochs: int = 20,
    lr_head: float = 1e-3,
    lr_backbone: float = 1e-4,
    freeze_epochs: int = 3,
    weight_decay: float = 1e-4,
    label_smoothing: float = 0.05,
    early_stopping_patience: int = 5,
    monitor: str = "val_macro_f1",
    device: str = "auto",
    seed: int = 42,
    image_size: int = 224,
    model_path: Path | str = MODEL_PATH,
    logs_dir: Path | str = LOGS_DIR,
    num_classes: int | None = None,
) -> dict[str, Any]:
    """Fine-tune ``model`` in two stages and save the best checkpoint.

    Args:
        model: Freshly built classifier (from ``src.models.build_model``).
        train_loader: Training data loader (images already transformed).
        val_loader: Validation data loader (eval transforms).
        class_names: Class names in classifier index order.
        arch: Architecture name stored in the checkpoint.
        epochs: Total epochs (stage 1 + stage 2).
        lr_head: AdamW learning rate for stage 1 (frozen backbone).
        lr_backbone: AdamW learning rate for stage 2 (full fine-tune).
        freeze_epochs: Number of stage-1 epochs before unfreezing.
        weight_decay: AdamW weight decay (both stages).
        label_smoothing: CrossEntropyLoss label smoothing.
        early_stopping_patience: Epochs without monitor improvement before stop.
        monitor: Metric used for LR scheduling, model selection and early
            stopping (any key of the per-epoch record except ``stage``).
        device: ``"auto"``, ``"cpu"`` or ``"cuda[:N]"``.
        seed: Seed for random / numpy / torch.
        image_size: Input resolution recorded in the checkpoint.
        model_path: Where the best checkpoint is saved.
        logs_dir: Directory receiving ``train_log.jsonl``.
        num_classes: Defaults to ``len(class_names)``.

    Returns:
        History dict with keys ``history`` (list of per-epoch records),
        ``best_epoch``, ``best_metrics``, ``monitor``, ``checkpoint_path``,
        ``stopped_early`` and ``device``.

    Raises:
        ValueError: For inconsistent hyper-parameters / class names.
    """
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if freeze_epochs < 0:
        raise ValueError(f"freeze_epochs must be >= 0, got {freeze_epochs}")
    if lr_head <= 0 or lr_backbone <= 0:
        raise ValueError("lr_head and lr_backbone must be positive")
    if early_stopping_patience < 1:
        raise ValueError("early_stopping_patience must be >= 1")
    num_classes = len(class_names) if num_classes is None else num_classes
    if len(class_names) != num_classes:
        raise ValueError(
            f"len(class_names)={len(class_names)} != num_classes={num_classes}"
        )
    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")

    seed_everything(seed)
    dev = resolve_device(device)
    model = model.to(dev)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    model_path = Path(model_path)
    logs_dir = Path(logs_dir)

    monitor_mode = "min" if "loss" in monitor else "max"
    history: list[dict[str, Any]] = []
    best_value = float("inf") if monitor_mode == "min" else float("-inf")
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    stopped_early = False

    stage: str | None = None
    optimizer: torch.optim.Optimizer | None = None
    scheduler: ReduceLROnPlateau | None = None

    for epoch in range(1, epochs + 1):
        current_stage = (
            STAGE_FREEZE if (freeze_epochs > 0 and epoch <= freeze_epochs) else STAGE_FINETUNE
        )
        if current_stage != stage:  # (re)configure stage: params + optimizer
            stage = current_stage
            if stage == STAGE_FREEZE:
                params = freeze_backbone(model)
                lr = lr_head
            else:
                params = unfreeze_all(model)
                lr = lr_backbone
            optimizer = AdamW(params, lr=lr, weight_decay=weight_decay)
            scheduler = ReduceLROnPlateau(
                optimizer, mode=monitor_mode, factor=0.5, patience=2
            )

        epoch_lr = optimizer.param_groups[0]["lr"]
        start = time.perf_counter()
        train_stats = _run_epoch(
            model, train_loader, criterion, dev, class_names,
            optimizer=optimizer, desc=f"epoch {epoch}/{epochs} [train]",
        )
        val_stats = _run_epoch(
            model, val_loader, criterion, dev, class_names,
            desc=f"epoch {epoch}/{epochs} [val]",
        )
        epoch_seconds = time.perf_counter() - start

        record: dict[str, Any] = {
            "epoch": epoch,
            "lr": float(epoch_lr),
            "train_loss": float(train_stats["loss"]),
            "val_loss": float(val_stats["loss"]),
            "val_accuracy": float(val_stats["accuracy"]),
            "val_macro_f1": float(val_stats["macro_f1"]),
            "epoch_seconds": float(epoch_seconds),
            "stage": stage,
        }
        if monitor not in record or monitor == "stage":
            raise ValueError(
                f"monitor '{monitor}' is not a logged metric; "
                "choose one of 'val_macro_f1', 'val_accuracy', 'val_loss', 'train_loss'"
            )
        history.append(record)
        append_train_log(record, logs_dir)

        scheduler.step(record[monitor])
        improved = (
            record[monitor] < best_value
            if monitor_mode == "min"
            else record[monitor] > best_value
        )
        if improved:
            best_value = float(record[monitor])
            best_epoch = epoch
            best_metrics = {
                "val_accuracy": float(record["val_accuracy"]),
                "val_macro_f1": float(record["val_macro_f1"]),
            }
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            save_checkpoint(
                model_path,
                model,
                arch=arch,
                num_classes=num_classes,
                class_names=list(class_names),
                image_size=image_size,
                metrics=best_metrics,
                seed=seed,
                normalize={"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
            )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= early_stopping_patience:
                stopped_early = True
                break

    if best_state is not None:
        model.load_state_dict(best_state)  # restore best weights

    return {
        "history": history,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "monitor": monitor,
        "checkpoint_path": str(model_path),
        "stopped_early": stopped_early,
        "device": str(dev),
    }
