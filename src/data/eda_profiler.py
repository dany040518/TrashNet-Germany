#!/usr/bin/env python3
"""Catalogue and audit locally available waste-image datasets."""

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image, UnidentifiedImageError


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SPLIT_NAMES = {"train", "training", "test", "testing", "valid", "validation"}


def image_files(root: Path) -> List[Path]:
    """Return supported image files below root in deterministic order."""
    if not root.is_dir():
        return []
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def taco_categories(annotation_path: Path) -> List[str]:
    if not annotation_path.is_file():
        return []
    with annotation_path.open(encoding="utf-8") as source:
        annotations = json.load(source)
    return sorted(
        str(category.get("name", ""))
        for category in annotations.get("categories", [])
        if category.get("name")
    )


def class_for_image(path: Path, dataset_root: Path) -> str:
    """Use the nearest non-split directory as a folder-label class."""
    relative_parts = path.relative_to(dataset_root).parts[:-1]
    for part in reversed(relative_parts):
        if part.lower() not in SPLIT_NAMES:
            return part
    return "unlabelled"


def resolution_summary(values: Sequence[int]) -> Dict[str, Optional[float]]:
    if not values:
        return {"min": None, "median": None, "max": None}
    return {
        "min": min(values),
        "median": statistics.median(values),
        "max": max(values),
    }


def inspect_dimensions(paths: Iterable[Path]) -> Tuple[List[int], List[int], List[str]]:
    widths: List[int] = []
    heights: List[int] = []
    formats = set()
    for path in paths:
        try:
            with Image.open(path) as image:
                width, height = image.size
                widths.append(width)
                heights.append(height)
                if image.format:
                    formats.add(image.format.lower())
        except (OSError, UnidentifiedImageError):
            continue
    return widths, heights, sorted(formats)


def catalogue_dataset(name: str, root: Path) -> Dict[str, object]:
    paths = image_files(root)
    widths, heights, formats = inspect_dimensions(paths)
    is_taco = name == "taco"
    annotation = (
        "COCO bounding boxes and segmentation"
        if is_taco
        else "single-label image classification (class directories)"
    )
    categories = (
        taco_categories(root / "annotations.json")
        if is_taco
        else sorted({class_for_image(path, root) for path in paths})
    )
    pixel_counts = [width * height for width, height in zip(widths, heights)]
    return {
        "dataset": name,
        "path": str(root),
        "image_count": len(paths),
        "classes_original": categories,
        "class_count": len(categories),
        "formats": formats,
        "resolution_width_px": resolution_summary(widths),
        "resolution_height_px": resolution_summary(heights),
        "resolution_pixels": resolution_summary(pixel_counts),
        "annotation_type": annotation,
    }


def write_catalogue(records: List[Dict[str, object]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "dataset_catalogue.json"
    csv_path = output_dir / "dataset_catalogue.csv"
    with json_path.open("w", encoding="utf-8") as output:
        json.dump(records, output, indent=2, ensure_ascii=False)
        output.write("\n")

    fields = [
        "dataset",
        "path",
        "image_count",
        "classes_original",
        "class_count",
        "formats",
        "resolution_width_px",
        "resolution_height_px",
        "resolution_pixels",
        "annotation_type",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = dict(record)
            for key in ("classes_original", "formats"):
                row[key] = json.dumps(row[key], ensure_ascii=False)
            for key in (
                "resolution_width_px",
                "resolution_height_px",
                "resolution_pixels",
            ):
                row[key] = json.dumps(row[key])
            writer.writerow(row)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Catalogue and audit TACO, TrashNet, and Kaggle waste images."
    )
    parser.add_argument(
        "--mode",
        choices=("all", "catalogue", "audit"),
        default="all",
        help="Run the full EDA, only the catalogue, or metadata/data-quality audit.",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("docs/results"))
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    records = [
        catalogue_dataset(name, args.data_dir / name)
        for name in ("taco", "trashnet", "kaggle")
    ]
    write_catalogue(records, args.output_dir)
    print("Dataset catalogue:")
    print(json.dumps(records, indent=2, ensure_ascii=False))
    if args.mode == "audit":
        print("Audit mode will be generated in the data-quality audit stage.")
    elif args.mode == "all":
        print("Distribution and quality outputs will be generated in subsequent stages.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
