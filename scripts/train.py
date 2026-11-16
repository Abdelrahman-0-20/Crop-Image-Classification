#!/usr/bin/env python3
"""Train the crop image classifier end-to-end (two-stage transfer learning).

Orchestrates: deterministic split (or reuse of ``artifacts/split.json``),
data loaders, model factory, two-stage fine-tuning, final TEST-set evaluation
of the best checkpoint, report artefacts and ``artifacts/run_metadata.json``.

Usage example::

    .venv/bin/python scripts/train.py --arch resnet18 --epochs 20
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

# --- bootstrap: make the project root importable (config + src) -------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import torchvision  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import config  # noqa: E402
from config import (  # noqa: E402
    DataConfig,
    ModelConfig,
    TrainConfig,
    IMAGENET_MEAN,
    IMAGENET_STD,
    REPORTS_DIR,
    RUN_METADATA_PATH,
    SPLIT_PATH,
)
from src.data.dataset import CropDataset, is_image_file  # noqa: E402
from src.data.split import build_split, class_to_idx_from, load_split, save_split  # noqa: E402
from src.data.transforms import get_eval_transform, get_train_transform  # noqa: E402
from src.evaluation.metrics import evaluate_and_save  # noqa: E402
from src.models.build_model import build_model  # noqa: E402
from src.training.checkpoints import load_checkpoint  # noqa: E402
from src.training.trainer import resolve_device, seed_everything, train_model  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments; defaults come from :mod:`config`."""
    data_cfg = DataConfig()
    model_cfg = ModelConfig()
    train_cfg = TrainConfig()

    parser = argparse.ArgumentParser(
        description="Train the crop image classifier (two-stage fine-tuning)."
    )
    parser.add_argument("--arch", default=model_cfg.arch,
                        choices=list(model_cfg.supported_archs),
                        help=f"Backbone architecture (default: {model_cfg.arch})")
    parser.add_argument("--epochs", type=int, default=train_cfg.epochs,
                        help=f"Total training epochs (default: {train_cfg.epochs})")
    parser.add_argument("--batch-size", type=int, default=data_cfg.batch_size,
                        help=f"DataLoader batch size (default: {data_cfg.batch_size})")
    parser.add_argument("--lr-head", type=float, default=train_cfg.lr_head,
                        help=f"Stage-1 head learning rate (default: {train_cfg.lr_head})")
    parser.add_argument("--lr-backbone", type=float, default=train_cfg.lr_backbone,
                        help=f"Stage-2 fine-tune learning rate (default: {train_cfg.lr_backbone})")
    parser.add_argument("--freeze-epochs", type=int, default=train_cfg.freeze_epochs,
                        help=f"Stage-1 frozen epochs (default: {train_cfg.freeze_epochs})")
    parser.add_argument("--seed", type=int, default=data_cfg.seed,
                        help=f"Random seed (default: {data_cfg.seed})")
    parser.add_argument("--device", default=train_cfg.device,
                        help=f"Device: auto|cpu|cuda[:N] (default: {train_cfg.device})")
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR,
                        help="Dataset root with one sub-directory per class")
    parser.add_argument("--out", type=Path, default=config.MODEL_PATH,
                        help="Output checkpoint path")
    return parser.parse_args(argv)


def _split_is_current(split: dict, data_dir: Path) -> bool:
    """True when ``split`` exactly covers the images currently on disk."""
    listed = {name: set(files) for name, files in
              (("train", split["train"]), ("val", split["val"]), ("test", split["test"]))}
    on_disk: set[str] = set()
    for class_dir in sorted(d for d in data_dir.iterdir() if d.is_dir()):
        for path in class_dir.iterdir():
            if path.is_file() and is_image_file(path):
                on_disk.add(path.relative_to(data_dir).as_posix())
    split_union = listed["train"] | listed["val"] | listed["test"]
    if split_union != on_disk:
        return False
    return not (listed["train"] & listed["val"]
                or listed["train"] & listed["test"]
                or listed["val"] & listed["test"])


def get_or_build_split(data_dir: Path, seed: int, data_cfg: DataConfig) -> dict:
    """Load ``SPLIT_PATH`` when it matches the data, else build + save a new split."""
    if SPLIT_PATH.is_file():
        try:
            split = load_split(SPLIT_PATH, data_dir=data_dir)
            if split["seed"] == seed and _split_is_current(split, data_dir):
                print(f"[split] reusing existing {SPLIT_PATH}")
                return split
            print(f"[split] existing {SPLIT_PATH} is stale (seed/data changed) — rebuilding")
        except (ValueError, FileNotFoundError) as exc:
            print(f"[split] existing {SPLIT_PATH} invalid ({exc}) — rebuilding")
    split = build_split(
        data_dir,
        seed=seed,
        train_frac=data_cfg.train_frac,
        val_frac=data_cfg.val_frac,
        test_frac=data_cfg.test_frac,
        stratify=data_cfg.stratify,
    )
    save_split(split, SPLIT_PATH)
    print(f"[split] wrote {SPLIT_PATH} "
          f"(train={len(split['train'])}, val={len(split['val'])}, test={len(split['test'])})")
    return split


def make_loader(
    dataset: CropDataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> DataLoader:
    """Wrap ``dataset`` in a DataLoader with sensible defaults."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        generator=generator,
    )


def print_summary(metadata: dict, result: dict) -> None:
    """Print the concise final summary table."""
    test = metadata["final_test_metrics"]
    timing = metadata["timing"]
    env = metadata["environment"]

    rows = [
        ("best epoch", str(result["best_epoch"])),
        ("val macro-F1", f"{result['best_metrics'].get('val_macro_f1', float('nan')):.4f}"),
        ("test accuracy", f"{test['accuracy']:.4f}"),
        ("test macro-F1", f"{test['macro_f1']:.4f}"),
        ("checkpoint", metadata["config"]["out"]),
        ("total seconds", f"{timing['total_seconds']:.1f}"),
        ("device", env["device"]),
    ]
    print("\n=== Training summary " + "=" * 38)
    print(f"{'metric':<18}{'value':>40}")
    for name, value in rows:
        print(f"{name:<18}{value:>40}")

    print("\n=== Per-class test F1 " + "=" * 38)
    print(f"{'class':<28}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}")
    for name, stats in test["per_class"].items():
        print(f"{name:<28}{stats['precision']:>10.3f}{stats['recall']:>10.3f}"
              f"{stats['f1']:>10.3f}{stats['support']:>10d}")
    print("=" * 59)


def main(argv: list[str] | None = None) -> int:
    """Run the full training pipeline; return a process exit code."""
    args = parse_args(argv)
    started = time.perf_counter()

    data_cfg = DataConfig()
    model_cfg = ModelConfig()
    train_cfg = TrainConfig()

    seed_everything(args.seed)
    device = resolve_device(args.device)
    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"--data-dir does not exist: {data_dir}")

    # 1. split (reuse when consistent, else rebuild deterministically)
    split = get_or_build_split(data_dir, args.seed, data_cfg)
    class_names: list[str] = list(split["class_names"])
    class_to_idx = class_to_idx_from(class_names)

    # 2. datasets / loaders
    train_ds = CropDataset(
        data_dir, split["train"],
        get_train_transform(data_cfg.image_size, IMAGENET_MEAN, IMAGENET_STD),
        class_to_idx,
    )
    val_ds = CropDataset(
        data_dir, split["val"],
        get_eval_transform(data_cfg.image_size, IMAGENET_MEAN, IMAGENET_STD),
        class_to_idx,
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = make_loader(train_ds, args.batch_size, data_cfg.num_workers,
                               shuffle=True, device=device, generator=generator)
    val_loader = make_loader(val_ds, args.batch_size, data_cfg.num_workers,
                             shuffle=False, device=device)
    print(f"[data] {len(train_ds)} train / {len(val_ds)} val / "
          f"{len(split['test'])} test images, {len(class_names)} classes")

    # 3. model + two-stage training
    model = build_model(
        args.arch,
        num_classes=len(class_names),
        pretrained=model_cfg.pretrained,
        dropout=model_cfg.dropout,
    )
    result = train_model(
        model,
        train_loader,
        val_loader,
        class_names,
        arch=args.arch,
        epochs=args.epochs,
        lr_head=args.lr_head,
        lr_backbone=args.lr_backbone,
        freeze_epochs=args.freeze_epochs,
        weight_decay=train_cfg.weight_decay,
        label_smoothing=train_cfg.label_smoothing,
        early_stopping_patience=train_cfg.early_stopping_patience,
        monitor=train_cfg.monitor,
        device=args.device,
        seed=args.seed,
        image_size=data_cfg.image_size,
        model_path=args.out,
    )

    # 4. final TEST-set evaluation using the best checkpoint
    ckpt = load_checkpoint(args.out, map_location="cpu")
    best_model = build_model(
        ckpt["arch"], num_classes=ckpt["num_classes"], pretrained=False
    )
    best_model.load_state_dict(ckpt["model_state_dict"])
    test_ds = CropDataset(
        data_dir, split["test"],
        get_eval_transform(ckpt["image_size"], ckpt["normalize"]["mean"],
                           ckpt["normalize"]["std"]),
        class_to_idx,
    )
    test_loader = make_loader(test_ds, args.batch_size, data_cfg.num_workers,
                              shuffle=False, device=device)
    final_test_metrics = evaluate_and_save(
        best_model, test_loader, device, class_names,
        reports_dir=REPORTS_DIR, history=result["history"],
    )

    # 5. run metadata
    metadata = {
        "config": {
            "arch": args.arch,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr_head": args.lr_head,
            "lr_backbone": args.lr_backbone,
            "freeze_epochs": args.freeze_epochs,
            "seed": args.seed,
            "device": args.device,
            "data_dir": str(data_dir),
            "out": str(args.out),
            "image_size": data_cfg.image_size,
            "num_classes": len(class_names),
            "class_names": class_names,
            "train_frac": data_cfg.train_frac,
            "val_frac": data_cfg.val_frac,
            "test_frac": data_cfg.test_frac,
            "stratify": data_cfg.stratify,
            "num_workers": data_cfg.num_workers,
            "pretrained": model_cfg.pretrained,
            "dropout": model_cfg.dropout,
            "weight_decay": train_cfg.weight_decay,
            "label_smoothing": train_cfg.label_smoothing,
            "early_stopping_patience": train_cfg.early_stopping_patience,
            "monitor": train_cfg.monitor,
        },
        "history": result["history"],
        "final_test_metrics": final_test_metrics,
        "timing": {"total_seconds": time.perf_counter() - started},
        "environment": {
            "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
            "python": platform.python_version(),
            "device": str(device),
        },
    }
    RUN_METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RUN_METADATA_PATH.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    print(f"[meta] wrote {RUN_METADATA_PATH}")

    print_summary(metadata, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
