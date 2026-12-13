#!/usr/bin/env python3
"""Unit and integration tests for the 5-class German Waste DataLoader (EDM-52)."""

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataloader import (
    DEFAULT_MAPPING_PATH,
    DEFAULT_TEST_MANIFEST,
    DEFAULT_TRAIN_AUG_MANIFEST,
    DEFAULT_TRAIN_MANIFEST,
    DEFAULT_VAL_MANIFEST,
    DEFAULT_WEIGHTS_PATH,
    WasteDataset,
    create_dataloaders,
    load_class_weight_tensor,
    load_german_classes,
)

CANONICAL_CLASSES = ["GELBER_SACK", "PAPIER", "RESTMUELL", "BIOABFALL", "ALTGLAS"]


@pytest.fixture()
def synthetic_dataset_env(tmp_path: Path) -> Dict[str, Path]:
    """Create isolated synthetic RGB, RGBA, and Grayscale images plus train/val/test manifests."""
    images_dir = tmp_path / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    colors = [
        (235, 180, 15),   # GELBER_SACK
        (30, 80, 210),    # PAPIER
        (60, 60, 65),     # RESTMUELL
        (110, 75, 60),    # BIOABFALL
        (25, 130, 60),    # ALTGLAS
    ]

    def write_manifest(split_name: str, samples_per_class: int) -> Path:
        manifest_path = tmp_path / f"{split_name}_manifest.csv"
        fieldnames = [
            "image_id",
            "filepath",
            "source_dataset",
            "original_label",
            "german_class",
            "width",
            "height",
            "bbox_used",
            "md5_hash",
            "split",
        ]
        rows: List[Dict[str, str]] = []
        for class_idx, label in enumerate(CANONICAL_CLASSES):
            for item_idx in range(samples_per_class):
                img_id = f"{split_name}_{label.lower()}_{item_idx}"
                img_path = images_dir / f"{img_id}.png"
                # Mix RGB, RGBA, and Grayscale images to test safe 3-channel conversion
                if item_idx % 3 == 1:
                    img = Image.new("RGBA", (64, 48), (*colors[class_idx], 180))
                elif item_idx % 3 == 2:
                    img = Image.new("L", (64, 48), 120 + class_idx * 20)
                else:
                    img = Image.new("RGB", (64, 48), colors[class_idx])
                img.save(img_path)

                rows.append(
                    {
                        "image_id": img_id,
                        "filepath": str(img_path),
                        "source_dataset": "synthetic",
                        "original_label": label.lower(),
                        "german_class": label,
                        "width": "64",
                        "height": "48",
                        "bbox_used": "",
                        "md5_hash": f"hash_{img_id}",
                        "split": split_name,
                    }
                )

        with manifest_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return manifest_path

    return {
        "root": tmp_path,
        "train": write_manifest("train", samples_per_class=4),
        "val": write_manifest("val", samples_per_class=2),
        "test": write_manifest("test", samples_per_class=2),
    }


def test_canonical_class_order_and_weight_alignment() -> None:
    classes = load_german_classes(DEFAULT_MAPPING_PATH)
    assert classes == CANONICAL_CLASSES

    with DEFAULT_WEIGHTS_PATH.open(encoding="utf-8") as source:
        payload = json.load(source)

    eff_tensor = load_class_weight_tensor(DEFAULT_WEIGHTS_PATH, classes=classes, strategy="effective_number")
    inv_tensor = load_class_weight_tensor(DEFAULT_WEIGHTS_PATH, classes=classes, strategy="inverse")

    assert eff_tensor.shape == (5,)
    assert eff_tensor.dtype == torch.float32
    assert torch.all(eff_tensor > 0)

    for idx, label in enumerate(CANONICAL_CLASSES):
        assert eff_tensor[idx].item() == pytest.approx(
            payload["effective_number_weights_normalized_mean_1"][label], rel=1e-6
        )
        assert inv_tensor[idx].item() == pytest.approx(
            payload["inverse_class_weights"][label], rel=1e-6
        )


def test_batch_tensor_contract_shape_dtype_and_normalization(synthetic_dataset_env: Dict[str, Path]) -> None:
    bundle = create_dataloaders(
        train_manifest=synthetic_dataset_env["train"],
        val_manifest=synthetic_dataset_env["val"],
        test_manifest=synthetic_dataset_env["test"],
        root_dir=synthetic_dataset_env["root"],
        batch_size=8,
        num_workers=0,
        augment_train=True,
        seed=42,
        verify_files=True,
    )

    for loader in (bundle.train, bundle.val, bundle.test):
        images, targets = next(iter(loader))
        assert images.shape == (8, 3, 224, 224)
        assert images.dtype == torch.float32
        assert torch.isfinite(images).all()
        # ImageNet normalization keeps pixel values well inside [-3.0, 3.0]
        assert images.min().item() >= -3.0
        assert images.max().item() <= 3.0

        assert targets.shape == (8,)
        assert targets.dtype == torch.int64
        assert targets.min().item() >= 0
        assert targets.max().item() <= 4


def test_forbids_augmentation_on_val_and_test(synthetic_dataset_env: Dict[str, Path]) -> None:
    with pytest.raises(ValueError, match="forbidden"):
        WasteDataset(synthetic_dataset_env["val"], split="val", augment=True)

    with pytest.raises(ValueError, match="forbidden"):
        WasteDataset(synthetic_dataset_env["test"], split="test", augment=True)


def test_val_and_test_are_deterministic_while_train_augments(synthetic_dataset_env: Dict[str, Path]) -> None:
    val_ds = WasteDataset(synthetic_dataset_env["val"], split="val", augment=False)
    x1, y1 = val_ds[0]
    x2, y2 = val_ds[0]
    assert torch.equal(x1, x2)
    assert y1.item() == y2.item()

    train_clean = WasteDataset(synthetic_dataset_env["train"], split="train", augment=False)
    train_aug = WasteDataset(synthetic_dataset_env["train"], split="train", augment=True, seed=42)
    x_clean, y_clean = train_clean[0]
    x_aug, y_aug = train_aug[0]
    assert y_clean.item() == y_aug.item()
    assert not torch.equal(x_clean, x_aug)


def test_reproducibility_with_fixed_seed_and_workers(synthetic_dataset_env: Dict[str, Path]) -> None:
    kwargs = dict(
        train_manifest=synthetic_dataset_env["train"],
        val_manifest=synthetic_dataset_env["val"],
        test_manifest=synthetic_dataset_env["test"],
        root_dir=synthetic_dataset_env["root"],
        batch_size=5,
        num_workers=2,
        augment_train=True,
        use_weighted_sampler=True,
        seed=42,
    )
    bundle_a = create_dataloaders(**kwargs)
    bundle_b = create_dataloaders(**kwargs)

    batches_a = list(bundle_a.train)
    batches_b = list(bundle_b.train)
    assert len(batches_a) == len(batches_b)
    for (xa, ya), (xb, yb) in zip(batches_a, batches_b):
        assert torch.equal(ya, yb)
        assert torch.allclose(xa, xb)


def test_rejects_corrupt_manifest_or_missing_image_file(
    synthetic_dataset_env: Dict[str, Path], tmp_path: Path
) -> None:
    # 1. Split mismatch inside manifest
    with pytest.raises(ValueError, match="Split mismatch"):
        WasteDataset(synthetic_dataset_env["val"], split="train", augment=False)

    # 2. Missing file on disk when verify_files=True
    bad_manifest = tmp_path / "missing_file_manifest.csv"
    bad_manifest.write_text(
        "image_id,filepath,german_class,md5_hash,split\n"
        "bad_1,non_existent_image.jpg,PAPIER,abc123,train\n",
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="Missing image file"):
        WasteDataset(bad_manifest, split="train", verify_files=True)


@pytest.mark.skipif(
    not (DEFAULT_TRAIN_MANIFEST.is_file() and DEFAULT_VAL_MANIFEST.is_file() and DEFAULT_TEST_MANIFEST.is_file()),
    reason="Processed manifests not present in environment",
)
def test_real_manifests_zero_leakage_and_first_batch_smoke() -> None:
    bundle = create_dataloaders(
        train_manifest=DEFAULT_TRAIN_MANIFEST,
        val_manifest=DEFAULT_VAL_MANIFEST,
        test_manifest=DEFAULT_TEST_MANIFEST,
        batch_size=8,
        num_workers=0,
        augment_train=True,
        seed=42,
        verify_files=True,
    )

    train_ds: WasteDataset = bundle.train.dataset  # type: ignore[assignment]
    val_ds: WasteDataset = bundle.val.dataset      # type: ignore[assignment]
    test_ds: WasteDataset = bundle.test.dataset    # type: ignore[assignment]

    assert len(train_ds) + len(val_ds) + len(test_ds) == 17189

    # Zero MD5 hash overlap across splits
    train_hashes = set(train_ds.md5_hashes)
    val_hashes = set(val_ds.md5_hashes)
    test_hashes = set(test_ds.md5_hashes)
    assert train_hashes.isdisjoint(val_hashes)
    assert train_hashes.isdisjoint(test_hashes)
    assert val_hashes.isdisjoint(test_hashes)

    # Smoke-test first batch of train, val, and test
    for loader in (bundle.train, bundle.val, bundle.test):
        xb, yb = next(iter(loader))
        assert xb.shape == (8, 3, 224, 224)
        assert yb.shape == (8,)

    # Also verify offline-augmented manifest loads cleanly without double augmentation
    if DEFAULT_TRAIN_AUG_MANIFEST.is_file():
        aug_ds = WasteDataset(DEFAULT_TRAIN_AUG_MANIFEST, split="train", augment=False, verify_files=False)
        assert len(aug_ds) == 19071
        x_aug, y_aug = aug_ds[-1]
        assert x_aug.shape == (3, 224, 224)
        assert 0 <= y_aug.item() <= 4
