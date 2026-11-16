"""Data loading utilities: datasets, transforms and deterministic splits.

Sub-modules
-----------
- ``src.data.dataset``  : ``CropDataset`` (PIL-based image folder dataset).
- ``src.data.transforms``: train / eval transform factories honouring the
  project-wide eval transform contract (see ``config``).
- ``src.data.split``    : stratified train/val/test split builder and the
  ``split.json`` save/load helpers.
"""

from src.data.dataset import CropDataset
from src.data.split import build_split, load_split, save_split
from src.data.transforms import get_eval_transform, get_train_transform

__all__ = [
    "CropDataset",
    "build_split",
    "load_split",
    "save_split",
    "get_eval_transform",
    "get_train_transform",
]
