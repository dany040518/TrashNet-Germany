"""Build and cache colour and HOG features for a directory-labelled dataset.

The expected layout is one sub-directory per class, for example the TrashNet
``dataset-resized`` folder::

    dataset-resized/
        cardboard/ *.jpg
        glass/     *.jpg
        ...

Run from the repository root::

    python -m src.features.build_features \
        --data-dir data/EDA/raw/trashnet/dataset-resized \
        --output data/processed/trashnet_features.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.features.color import (
    color_feature_dimension,
    extract_color_features,
    load_rgb,
)
from src.features.hog import hog_feature_dimension, hog_features

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# TrashNet material classes -> German disposal stream. Bioabfall is absent from
# TrashNet, so this mapping yields four streams, not the five-way business
# target. Keep it explicit instead of silently inventing a fifth class.
BIN_MAP = {
    "glass": "Altglas",
    "paper": "Papier",
    "cardboard": "Papier",
    "plastic": "Gelber Sack",
    "metal": "Gelber Sack",
    "trash": "Restmüll",
}


def discover_images(data_dir: str | Path) -> tuple[list[Path], np.ndarray, list[str]]:
    """Return image paths, integer labels and sorted class names."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"dataset directory not found: {data_dir}")

    class_dirs = sorted(
        path
        for path in data_dir.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    if not class_dirs:
        raise ValueError(f"no class sub-directories found in {data_dir}")

    paths: list[Path] = []
    labels: list[int] = []
    for label, class_dir in enumerate(class_dirs):
        for path in sorted(class_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                paths.append(path)
                labels.append(label)

    if not paths:
        raise ValueError(f"no images found in {data_dir}")
    return paths, np.asarray(labels, dtype=np.int64), [p.name for p in class_dirs]


def build_features(
    paths: list[Path],
    image_size: tuple[int, int],
    color_bins: int,
    joint_bins: int,
    orientations: int,
    cell_size: int,
    block_cells: int,
    use_mask: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract colour and HOG features for every image, preserving order."""
    color_rows = np.empty(
        (len(paths), color_feature_dimension(color_bins, joint_bins)),
        dtype=np.float32,
    )
    hog_rows = np.empty(
        (
            len(paths),
            hog_feature_dimension(
                image_size, orientations, cell_size, block_cells
            ),
        ),
        dtype=np.float32,
    )
    for index, path in enumerate(tqdm(paths, desc="extracting features", unit="img")):
        rgb = load_rgb(path)
        color_rows[index] = extract_color_features(
            rgb, bins=color_bins, joint_bins=joint_bins, use_mask=use_mask
        )
        hog_rows[index] = hog_features(
            rgb,
            size=image_size,
            orientations=orientations,
            cell_size=cell_size,
            block_cells=block_cells,
        )
    return color_rows, hog_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/EDA/raw/trashnet/dataset-resized"),
        help="directory with one sub-directory per class",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/trashnet_features.npz"),
        help="destination .npz feature cache",
    )
    parser.add_argument("--image-size", type=int, default=128, help="HOG input size")
    parser.add_argument("--color-bins", type=int, default=32, help="bins per HSV channel")
    parser.add_argument("--joint-bins", type=int, default=16, help="bins per hue/saturation axis")
    parser.add_argument("--orientations", type=int, default=9, help="HOG orientation bins")
    parser.add_argument("--cell-size", type=int, default=16, help="HOG cell size in pixels")
    parser.add_argument("--block-cells", type=int, default=2, help="cells per HOG block side")
    parser.add_argument(
        "--no-mask",
        action="store_true",
        help="include near-white background pixels in colour histograms",
    )
    args = parser.parse_args()

    paths, labels, classes = discover_images(args.data_dir)
    image_size = (args.image_size, args.image_size)
    color_rows, hog_rows = build_features(
        paths,
        image_size=image_size,
        color_bins=args.color_bins,
        joint_bins=args.joint_bins,
        orientations=args.orientations,
        cell_size=args.cell_size,
        block_cells=args.block_cells,
        use_mask=not args.no_mask,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        X_color=color_rows,
        X_hog=hog_rows,
        y=labels,
        paths=np.asarray([str(path) for path in paths]),
        classes=np.asarray(classes),
        metadata=np.asarray(
            json.dumps(
                {
                    "data_dir": str(args.data_dir),
                    "image_size": image_size,
                    "color_bins": args.color_bins,
                    "joint_bins": args.joint_bins,
                    "orientations": args.orientations,
                    "cell_size": args.cell_size,
                    "block_cells": args.block_cells,
                    "use_mask": not args.no_mask,
                    "color_dim": int(color_rows.shape[1]),
                    "hog_dim": int(hog_rows.shape[1]),
                }
            )
        ),
    )

    print(f"images: {len(paths)}")
    for class_name, count in zip(classes, np.bincount(labels, minlength=len(classes))):
        print(f"  {class_name:<10} {count:>5}")
    print(f"colour features: {color_rows.shape[1]}")
    print(f"HOG features:    {hog_rows.shape[1]}")
    print(f"saved:           {args.output}")


if __name__ == "__main__":
    main()
