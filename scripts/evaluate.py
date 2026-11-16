#!/usr/bin/env python3
"""Evaluate a trained crop classifier checkpoint on the test split.

Loads the checkpoint (architecture + class order + normalisation) and
``artifacts/split.json``, evaluates the TEST split and writes
``artifacts/reports/test_report.json``. Prints a per-class table and the
overall metrics.

Usage example::

    .venv/bin/python scripts/evaluate.py --checkpoint artifacts/best_model.pth
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# --- bootstrap: make the project root importable (config + src) -------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import config  # noqa: E402
from config import DataConfig, REPORTS_DIR, SPLIT_PATH  # noqa: E402
from src.data.dataset import CropDataset  # noqa: E402
from src.data.split import class_to_idx_from, load_split  # noqa: E402
from src.data.transforms import get_eval_transform  # noqa: E402
from src.evaluation.metrics import evaluate  # noqa: E402
from src.models.build_model import build_model  # noqa: E402
from src.training.checkpoints import load_checkpoint  # noqa: E402
from src.training.trainer import resolve_device  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments; defaults come from :mod:`config`."""
    data_cfg = DataConfig()
    parser = argparse.ArgumentParser(
        description="Evaluate a checkpoint on the test split."
    )
    parser.add_argument("--checkpoint", type=Path, default=config.MODEL_PATH,
                        help="Checkpoint file written by scripts/train.py")
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR,
                        help="Dataset root with one sub-directory per class")
    parser.add_argument("--split", type=Path, default=SPLIT_PATH,
                        help="Split document (artifacts/split.json)")
    parser.add_argument("--device", default="auto",
                        help="Device: auto|cpu|cuda[:N] (default: auto)")
    parser.add_argument("--batch-size", type=int, default=data_cfg.batch_size,
                        help=f"DataLoader batch size (default: {data_cfg.batch_size})")
    return parser.parse_args(argv)


def print_report(report: dict) -> None:
    """Print the per-class table and the overall metrics."""
    print(f"{'class':<28}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}")
    for name, stats in report["per_class"].items():
        print(f"{name:<28}{stats['precision']:>10.3f}{stats['recall']:>10.3f}"
              f"{stats['f1']:>10.3f}{stats['support']:>10d}")
    print("-" * 68)
    print(f"{'overall':<28}{'':>10}{'':>10}{report['macro_f1']:>10.3f}"
          f"{sum(s['support'] for s in report['per_class'].values()):>10d}")
    print(f"\naccuracy : {report['accuracy']:.4f}")
    print(f"macro_f1 : {report['macro_f1']:.4f}")


def main(argv: list[str] | None = None) -> int:
    """Evaluate the checkpoint on the test split; return an exit code."""
    args = parse_args(argv)
    started = time.perf_counter()

    device = resolve_device(args.device)
    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"--data-dir does not exist: {data_dir}")

    # 1. checkpoint (architecture + class order + normalisation contract)
    ckpt = load_checkpoint(args.checkpoint, map_location="cpu")
    class_names: list[str] = list(ckpt["class_names"])
    class_to_idx = class_to_idx_from(class_names)

    # 2. split
    split = load_split(args.split, data_dir=data_dir)

    # 3. dataset / loader with the checkpoint's eval transform contract
    test_ds = CropDataset(
        data_dir,
        split["test"],
        get_eval_transform(
            ckpt["image_size"],
            ckpt["normalize"]["mean"],
            ckpt["normalize"]["std"],
        ),
        class_to_idx,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=DataConfig().num_workers,
        pin_memory=device.type == "cuda",
    )
    print(f"[data] {len(test_ds)} test images, {len(class_names)} classes, "
          f"device={device}")

    # 4. model + evaluation
    model = build_model(ckpt["arch"], num_classes=ckpt["num_classes"], pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    report = evaluate(model, test_loader, device, class_names)

    # 5. artefacts
    reports_dir = Path(REPORTS_DIR)
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "test_report.json"
    payload = dict(report)
    payload["generated_at"] = datetime.now(timezone.utc).isoformat()
    payload["checkpoint"] = str(args.checkpoint)
    payload["split"] = str(args.split)
    payload["num_test_samples"] = len(test_ds)
    payload["timing_seconds"] = time.perf_counter() - started
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"[report] wrote {report_path}")

    print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
