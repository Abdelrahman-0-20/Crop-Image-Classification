"""Tests for src/data/split.py — leakage, stratification, determinism."""

from __future__ import annotations

from collections import Counter

import pytest

from src.data.split import SPLIT_KEYS, build_split, load_split, save_split


def _per_class_counts(paths: list[str]) -> dict[str, int]:
    return Counter(p.split("/")[0] for p in paths)


def test_no_leakage_and_full_coverage(fake_dataset) -> None:
    split = build_split(fake_dataset.root, seed=42)
    train, val, test = set(split["train"]), set(split["val"]), set(split["test"])

    assert not train & val, "train/val leakage"
    assert not train & test, "train/test leakage"
    assert not val & test, "val/test leakage"

    all_files = {f for files in fake_dataset.files.values() for f in files}
    assert train | val | test == all_files, "splits must cover every image"
    assert split["class_names"] == sorted(fake_dataset.class_names)


def test_stratification_counts(fake_dataset) -> None:
    n_per_class = 20
    split = build_split(
        fake_dataset.root, seed=42,
        train_frac=0.70, val_frac=0.15, test_frac=0.15, stratify=True,
    )
    for name in ("train", "val", "test"):
        counts = _per_class_counts(split[name])
        assert set(counts) == set(fake_dataset.class_names), f"{name} misses classes"
        # identical n_per_class -> identical per-class counts = stratified
        assert len(set(counts.values())) == 1, f"{name} not stratified: {counts}"

    # exact round-half-up counts for n=20: 14 / 3 / 3
    assert _per_class_counts(split["train"]) == {c: 14 for c in fake_dataset.class_names}
    assert _per_class_counts(split["val"]) == {c: 3 for c in fake_dataset.class_names}
    assert _per_class_counts(split["test"]) == {c: 3 for c in fake_dataset.class_names}


def test_deterministic_given_seed(fake_dataset) -> None:
    a = build_split(fake_dataset.root, seed=42)
    b = build_split(fake_dataset.root, seed=42)
    for key in ("train", "val", "test", "class_names", "seed"):
        assert a[key] == b[key], f"'{key}' differs between identical-seed runs"

    c = build_split(fake_dataset.root, seed=1234)
    assert c["train"] != a["train"], "different seeds should reshuffle"


def test_non_stratified_split(fake_dataset) -> None:
    total = sum(len(v) for v in fake_dataset.files.values())
    split = build_split(fake_dataset.root, seed=7, stratify=False)
    train, val, test = set(split["train"]), set(split["val"]), set(split["test"])
    assert not (train & val or train & test or val & test)
    assert train | val | test == {f for v in fake_dataset.files.values() for f in v}
    assert len(split["train"]) == int(total * 0.70 + 0.5)
    assert len(split["val"]) == int(total * 0.15 + 0.5)
    assert len(split["test"]) == total - len(split["train"]) - len(split["val"])


def test_save_load_roundtrip(fake_dataset, tmp_path) -> None:
    split = build_split(fake_dataset.root, seed=42)
    path = save_split(split, tmp_path / "artifacts" / "split.json")
    loaded = load_split(path, data_dir=fake_dataset.root)
    for key in SPLIT_KEYS:
        assert loaded[key] == split[key]
    # JSON stores lists, not tuples
    assert isinstance(loaded["train"], list)


def test_corrupt_images_skipped_with_warning(dataset_builder, tmp_path) -> None:
    ds = dataset_builder(
        tmp_path / "data",
        class_names=("a", "b", "c"),
        n_per_class=10,
        corrupt_per_class={"b": 2},
    )
    with pytest.warns(RuntimeWarning):
        split = build_split(ds.root, seed=1)
    listed = set(split["train"]) | set(split["val"]) | set(split["test"])
    assert listed == {f for v in ds.files.values() for f in v}
    assert not any("corrupt" in p for p in listed), "corrupt files must be excluded"
    assert split["class_names"] == ["a", "b", "c"]


def test_invalid_fractions_raise(fake_dataset, tmp_path) -> None:
    with pytest.raises(ValueError, match="sum to 1.0"):
        build_split(fake_dataset.root, train_frac=0.7, val_frac=0.2, test_frac=0.2)
    with pytest.raises(ValueError, match=r"must be in \(0, 1\)"):
        build_split(fake_dataset.root, train_frac=1.0, val_frac=0.0, test_frac=0.0)


def test_missing_data_dir_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        build_split(tmp_path / "does-not-exist")


def test_load_split_missing_file_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_split(tmp_path / "nope.json")


def test_load_split_missing_keys_raises(tmp_path) -> None:
    import json

    path = tmp_path / "split.json"
    path.write_text(json.dumps({"train": [], "val": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required keys"):
        load_split(path)
