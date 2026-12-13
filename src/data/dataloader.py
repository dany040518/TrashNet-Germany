#!/usr/bin/env python3
"""PyTorch Dataset and DataLoader factory for the 5-class German Waste Classifier (EDM-52)."""

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

if __package__:
    from .augment import get_eval_transforms, get_train_transforms, load_class_weights
    from .preprocess import DEFAULT_SIZE, preprocess_image
else:
    from augment import get_eval_transforms, get_train_transforms, load_class_weights
    from preprocess import DEFAULT_SIZE, preprocess_image


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MAPPING_PATH = ROOT / "config" / "label_mapping.json"
DEFAULT_WEIGHTS_PATH = ROOT / "data" / "processed" / "class_weights.json"
DEFAULT_TRAIN_MANIFEST = ROOT / "data" / "processed" / "train_manifest.csv"
DEFAULT_TRAIN_AUG_MANIFEST = ROOT / "data" / "processed" / "train_augmented_manifest.csv"
DEFAULT_VAL_MANIFEST = ROOT / "data" / "processed" / "val_manifest.csv"
DEFAULT_TEST_MANIFEST = ROOT / "data" / "processed" / "test_manifest.csv"

REQUIRED_MANIFEST_COLUMNS = {
    "image_id",
    "filepath",
    "german_class",
    "md5_hash",
    "split",
}


def load_german_classes(mapping_path: Path = DEFAULT_MAPPING_PATH) -> List[str]:
    """Load the canonical 5 German waste stream names in fixed index order."""
    with Path(mapping_path).open(encoding="utf-8") as source:
        payload = json.load(source)
    classes = list(payload["german_classes"])
    if len(classes) != 5:
        raise ValueError(f"Expected 5 German classes, got {len(classes)}: {classes}")
    return classes


def build_label_index(classes: Sequence[str]) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Return bidirectional class_to_idx and idx_to_class mappings."""
    class_to_idx = {label: idx for idx, label in enumerate(classes)}
    idx_to_class = {idx: label for idx, label in enumerate(classes)}
    return class_to_idx, idx_to_class


def load_class_weight_tensor(
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    classes: Optional[Sequence[str]] = None,
    strategy: str = "effective_number",
) -> torch.Tensor:
    """Load class weights aligned with `classes` as a float32 tensor of shape (5,)."""
    ordered_classes = list(classes) if classes is not None else load_german_classes()
    with Path(weights_path).open(encoding="utf-8") as source:
        payload = json.load(source)

    key_map = {
        "effective_number": "effective_number_weights_normalized_mean_1",
        "inverse": "inverse_class_weights",
    }
    if strategy not in key_map:
        raise ValueError(f"Unsupported weight strategy '{strategy}'. Choose from {list(key_map)}.")

    raw_weights = payload.get(key_map[strategy], {})
    values: List[float] = []
    for label in ordered_classes:
        weight = raw_weights.get(label)
        if weight is None:
            raise ValueError(f"Missing or null weight for class '{label}' in {weights_path}.")
        values.append(float(weight))
    return torch.tensor(values, dtype=torch.float32)


def seed_worker(worker_id: int) -> None:
    """Seed Python and NumPy RNGs deterministically inside each DataLoader worker."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class WasteDataset(Dataset):
    """PyTorch Dataset backed by a verified split manifest CSV."""

    def __init__(
        self,
        manifest_path: Union[str, Path],
        split: str,
        classes: Optional[Sequence[str]] = None,
        root_dir: Path = ROOT,
        image_size: int = DEFAULT_SIZE,
        resize_mode: str = "bilinear",
        augment: bool = False,
        seed: int = 42,
        class_weights: Optional[Mapping[str, float]] = None,
        verify_files: bool = False,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.split = split.strip().casefold()
        self.root_dir = Path(root_dir)
        self.image_size = int(image_size)
        self.resize_mode = resize_mode
        self.augment = bool(augment)
        self.seed = int(seed)
        self.class_weights = dict(class_weights) if class_weights else {}

        if self.split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split '{split}'. Expected 'train', 'val', or 'test'.")
        if self.augment and self.split != "train":
            raise ValueError(
                f"Data augmentation is forbidden for '{self.split}' split (prevents evaluation skew)."
            )

        self.classes = list(classes) if classes is not None else load_german_classes()
        self.class_to_idx, self.idx_to_class = build_label_index(self.classes)
        self.records = self._load_and_validate_manifest(verify_files=verify_files)
        self._eval_transform = get_eval_transforms(size=self.image_size)

    def _resolve_path(self, raw_filepath: str) -> Path:
        path = Path(raw_filepath)
        return path.resolve() if path.is_absolute() else (self.root_dir / path).resolve()

    def _load_and_validate_manifest(self, verify_files: bool) -> List[Dict[str, str]]:
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")

        with self.manifest_path.open(encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source)
            fieldnames = set(reader.fieldnames or [])
            missing_cols = REQUIRED_MANIFEST_COLUMNS - fieldnames
            if missing_cols:
                raise ValueError(f"Manifest {self.manifest_path} missing columns: {sorted(missing_cols)}")
            rows = list(reader)

        if not rows:
            raise ValueError(f"Manifest {self.manifest_path} is empty (0 rows).")

        validated: List[Dict[str, str]] = []
        for idx, row in enumerate(rows):
            row_split = row["split"].strip().casefold()
            if row_split != self.split:
                raise ValueError(
                    f"Split mismatch at row {idx} in {self.manifest_path}: "
                    f"expected '{self.split}', got '{row['split']}'."
                )
            label = row["german_class"].strip()
            if label not in self.class_to_idx:
                raise ValueError(f"Unknown german_class '{label}' at row {idx} in {self.manifest_path}.")

            resolved = self._resolve_path(row["filepath"])
            if verify_files and not resolved.is_file():
                raise FileNotFoundError(f"Missing image file at row {idx}: {resolved}")

            record = dict(row)
            record["_resolved_path"] = str(resolved)
            validated.append(record)

        return validated

    @property
    def labels(self) -> List[int]:
        """Return integer class indices for every sample in dataset order."""
        return [self.class_to_idx[row["german_class"]] for row in self.records]

    @property
    def md5_hashes(self) -> List[str]:
        """Return MD5 hashes for leakage auditing across splits."""
        return [row["md5_hash"] for row in self.records]

    def class_counts(self) -> Dict[str, int]:
        """Return sample count per canonical German waste class."""
        counts = {label: 0 for label in self.classes}
        for row in self.records:
            counts[row["german_class"]] += 1
        return counts

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.records[index]
        label_name = row["german_class"]
        label_idx = self.class_to_idx[label_name]
        image_path = Path(row["_resolved_path"])

        with Image.open(image_path) as opened:
            if self.augment:
                transform = get_train_transforms(
                    seed=self.seed + index,
                    class_name=label_name,
                    class_weights=self.class_weights,
                    size=self.image_size,
                )
                transformed = transform(opened)
            else:
                transformed = self._eval_transform(opened)

        chw_array = preprocess_image(
            transformed,
            size=self.image_size,
            resize_mode=self.resize_mode,
        )
        image_tensor = torch.from_numpy(np.ascontiguousarray(chw_array))
        target_tensor = torch.tensor(label_idx, dtype=torch.long)
        return image_tensor, target_tensor


@dataclass(frozen=True)
class DataLoaderBundle:
    """Container holding train, val, and test DataLoaders plus class metadata."""

    train: DataLoader
    val: DataLoader
    test: DataLoader
    classes: List[str]
    class_to_idx: Dict[str, int]
    class_weights: torch.Tensor


def build_weighted_sampler(dataset: WasteDataset, seed: int = 42) -> WeightedRandomSampler:
    """Build a deterministic inverse-frequency WeightedRandomSampler for imbalanced training."""
    counts = dataset.class_counts()
    sample_weights = [1.0 / max(1, counts[row["german_class"]]) for row in dataset.records]
    generator = torch.Generator()
    generator.manual_seed(seed)
    return WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
        generator=generator,
    )


def create_dataloaders(
    train_manifest: Path = DEFAULT_TRAIN_MANIFEST,
    val_manifest: Path = DEFAULT_VAL_MANIFEST,
    test_manifest: Path = DEFAULT_TEST_MANIFEST,
    mapping_path: Path = DEFAULT_MAPPING_PATH,
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    root_dir: Path = ROOT,
    batch_size: int = 32,
    num_workers: int = 2,
    image_size: int = DEFAULT_SIZE,
    resize_mode: str = "bilinear",
    augment_train: bool = True,
    use_weighted_sampler: bool = False,
    weight_strategy: str = "effective_number",
    seed: int = 42,
    pin_memory: Optional[bool] = None,
    verify_files: bool = False,
) -> DataLoaderBundle:
    """Create reproducible PyTorch DataLoaders for train, val, and test splits."""
    classes = load_german_classes(mapping_path)
    weight_dict = load_class_weights(weights_path)
    weight_tensor = load_class_weight_tensor(
        weights_path=weights_path,
        classes=classes,
        strategy=weight_strategy,
    )

    train_dataset = WasteDataset(
        manifest_path=train_manifest,
        split="train",
        classes=classes,
        root_dir=root_dir,
        image_size=image_size,
        resize_mode=resize_mode,
        augment=augment_train,
        seed=seed,
        class_weights=weight_dict,
        verify_files=verify_files,
    )
    val_dataset = WasteDataset(
        manifest_path=val_manifest,
        split="val",
        classes=classes,
        root_dir=root_dir,
        image_size=image_size,
        resize_mode=resize_mode,
        augment=False,
        seed=seed,
        verify_files=verify_files,
    )
    test_dataset = WasteDataset(
        manifest_path=test_manifest,
        split="test",
        classes=classes,
        root_dir=root_dir,
        image_size=image_size,
        resize_mode=resize_mode,
        augment=False,
        seed=seed,
        verify_files=verify_files,
    )

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    sampler = build_weighted_sampler(train_dataset, seed=seed) if use_weighted_sampler else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=train_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
    )

    return DataLoaderBundle(
        train=train_loader,
        val=val_loader,
        test=test_loader,
        classes=classes,
        class_to_idx=train_dataset.class_to_idx,
        class_weights=weight_tensor,
    )


if __name__ == "__main__":
    bundle = create_dataloaders(batch_size=16, num_workers=0, verify_files=True)
    xb, yb = next(iter(bundle.train))
    print(f"Classes: {bundle.classes}")
    print(f"Class weights tensor: {bundle.class_weights.tolist()}")
    print(f"Sizes -> train: {len(bundle.train.dataset)}, val: {len(bundle.val.dataset)}, test: {len(bundle.test.dataset)}")
    print(f"Sample batch -> X: {tuple(xb.shape)} {xb.dtype}, y: {tuple(yb.shape)} {yb.dtype}")
