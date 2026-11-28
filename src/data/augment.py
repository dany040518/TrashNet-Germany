#!/usr/bin/env python3
"""Training-only image augmentation and a deterministic five-class sample grid."""

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence

import matplotlib
from PIL import Image, ImageEnhance, ImageOps

matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __package__:
    from .preprocess import denormalize_image, preprocess_image, to_rgb
else:
    from preprocess import denormalize_image, preprocess_image, to_rgb

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN_MANIFEST = ROOT / "data" / "processed" / "train_manifest.csv"
DEFAULT_AUGMENTED_MANIFEST = (
    ROOT / "data" / "processed" / "train_augmented_manifest.csv"
)
DEFAULT_WEIGHTS = ROOT / "data" / "processed" / "class_weights.json"
DEFAULT_MAPPING = ROOT / "config" / "label_mapping.json"
DEFAULT_GRID = ROOT / "docs" / "images" / "augmentation_grid.png"
REQUIRED_FIELDS = {
    "image_id",
    "filepath",
    "german_class",
    "split",
}
RESAMPLING = getattr(Image, "Resampling", Image)
BICUBIC = RESAMPLING.BICUBIC
LANCZOS = RESAMPLING.LANCZOS
IMAGENET_MEAN_COLOR = tuple(
    int(round(value * 255)) for value in (0.485, 0.456, 0.406)
)


class TrainTransform:
    """Random resized crop, rotation, flip, and photometric augmentation."""

    def __init__(
        self,
        seed: Optional[int] = None,
        class_name: Optional[str] = None,
        class_weights: Optional[Mapping[str, float]] = None,
        size: int = 224,
    ) -> None:
        self.rng = random.Random(seed)
        self.class_name = class_name
        self.class_weights = class_weights or {}
        self.size = size
        weight = self.class_weights.get(class_name or "")
        self.minority = class_name == "BIOABFALL" or (
            weight is not None and weight > 1.0
        )

    def _random_resized_crop(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        scale = self.rng.uniform(0.8, 1.0)
        side_scale = math.sqrt(scale)
        crop_width = max(1, min(width, round(width * side_scale)))
        crop_height = max(1, min(height, round(height * side_scale)))
        left = self.rng.randint(0, width - crop_width)
        top = self.rng.randint(0, height - crop_height)
        crop = image.crop(
            (left, top, left + crop_width, top + crop_height)
        )
        return crop.resize((width, height), resample=LANCZOS)

    def _color_jitter(self, image: Image.Image, strength: float) -> Image.Image:
        operations = [
            (ImageEnhance.Brightness, self.rng.uniform(1 - strength, 1 + strength)),
            (ImageEnhance.Contrast, self.rng.uniform(1 - strength, 1 + strength)),
            (ImageEnhance.Color, self.rng.uniform(1 - strength, 1 + strength)),
        ]
        self.rng.shuffle(operations)
        for enhancer, factor in operations:
            image = enhancer(image).enhance(factor)
        return image

    def __call__(self, source: Image.Image) -> Image.Image:
        image = to_rgb(source)
        image = self._random_resized_crop(image)
        angle = self.rng.uniform(-20.0, 20.0)
        image = image.rotate(
            angle,
            resample=BICUBIC,
            expand=False,
            fillcolor=IMAGENET_MEAN_COLOR,
        )
        if self.rng.random() < 0.5:
            image = ImageOps.mirror(image)
        image = self._color_jitter(image, 0.2)
        if self.minority:
            image = self._color_jitter(image, 0.12)
        return image.resize((self.size, self.size), resample=LANCZOS)


class EvalTransform:
    """Deterministic RGB conversion and resize; no stochastic operations."""

    def __init__(self, size: int = 224) -> None:
        self.size = size

    def __call__(self, source: Image.Image) -> Image.Image:
        image = to_rgb(source)
        return image.resize((self.size, self.size), resample=LANCZOS)


def get_train_transforms(
    seed: Optional[int] = None,
    class_name: Optional[str] = None,
    class_weights: Optional[Mapping[str, float]] = None,
    size: int = 224,
) -> Callable[[Image.Image], Image.Image]:
    """Return stochastic transforms for train data only.

    BIOABFALL always receives an additional photometric jitter. Other classes
    with a computed weight above 1.0 also receive the extra jitter.
    """
    return TrainTransform(
        seed=seed,
        class_name=class_name,
        class_weights=class_weights,
        size=size,
    )


def get_eval_transforms(size: int = 224) -> Callable[[Image.Image], Image.Image]:
    """Return deterministic RGB resize transforms for validation/test data."""
    return EvalTransform(size=size)


def load_class_weights(path: Path) -> Dict[str, float]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as source:
        payload = json.load(source)
    weights = payload.get("effective_number_weights_normalized_mean_1", {})
    if not weights:
        weights = payload.get("inverse_class_weights", {})
    return {
        label: float(weight)
        for label, weight in weights.items()
        if weight is not None
    }


def read_training_rows(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        print(
            "WARNING: train manifest is missing; grid will show empty placeholders: {}".format(
                path
            ),
            file=sys.stderr,
        )
        return []
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        missing = REQUIRED_FIELDS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                "Training manifest is missing required columns: {}".format(
                    sorted(missing)
                )
            )
        rows = list(reader)
    invalid_splits = sorted(
        {
            row["split"].strip().casefold()
            for row in rows
            if row["split"].strip().casefold() not in {"train", "training"}
        }
    )
    if invalid_splits:
        raise ValueError(
            "Refusing to augment non-training splits: {}".format(invalid_splits)
        )
    return rows


def _visualize(image: Image.Image) -> object:
    processed = preprocess_image(image, size=224)
    return denormalize_image(processed)


def create_augmentation_grid(
    rows: Sequence[Dict[str, str]],
    classes: Sequence[str],
    class_weights: Mapping[str, float],
    output_path: Path,
    seed: int = 42,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(
        len(classes), 5, figsize=(15, max(9, len(classes) * 2.6))
    )
    column_titles = ("Original", "Augmentation 1", "Augmentation 2", "Augmentation 3", "Augmentation 4")
    for column, title in enumerate(column_titles):
        axes[0, column].set_title(title, fontsize=10)

    for class_index, label in enumerate(classes):
        class_rows = sorted(
            (row for row in rows if row["german_class"] == label),
            key=lambda row: row["image_id"],
        )
        sample = None
        for row in class_rows:
            path = Path(row["filepath"])
            image_path = path.resolve() if path.is_absolute() else (ROOT / path).resolve()
            if image_path.is_file():
                sample = (row, image_path)
                break
        for axis in axes[class_index]:
            axis.axis("off")
        axes[class_index, 0].set_ylabel(label, rotation=0, labelpad=65, va="center")
        if sample is None:
            for axis in axes[class_index]:
                axis.text(
                    0.5,
                    0.5,
                    "No train sample",
                    ha="center",
                    va="center",
                    transform=axis.transAxes,
                    fontsize=9,
                )
            continue

        row, image_path = sample
        with Image.open(image_path) as source:
            original = to_rgb(source)
        axes[class_index, 0].imshow(_visualize(original))
        for version in range(4):
            transform = get_train_transforms(
                seed=seed + class_index * 100 + version,
                class_name=label,
                class_weights=class_weights,
            )
            axes[class_index, version + 1].imshow(
                _visualize(transform(original))
            )
    figure.suptitle("Training-only augmentation examples", fontsize=15)
    figure.tight_layout(rect=(0.04, 0, 1, 0.97))
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", type=Path)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--output", type=Path, default=DEFAULT_GRID)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    with args.mapping.open(encoding="utf-8") as source:
        classes = json.load(source)["german_classes"]
    train_manifest = args.train_manifest
    if train_manifest is None:
        train_manifest = (
            DEFAULT_AUGMENTED_MANIFEST
            if DEFAULT_AUGMENTED_MANIFEST.is_file()
            else DEFAULT_TRAIN_MANIFEST
        )
    rows = read_training_rows(train_manifest)
    weights = load_class_weights(args.weights)
    create_augmentation_grid(rows, classes, weights, args.output, seed=args.seed)
    print("Training rows available: {}".format(len(rows)))
    print("Minority augmentation weighting loaded: {}".format(bool(weights)))
    print("Augmentation grid saved: {}".format(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
