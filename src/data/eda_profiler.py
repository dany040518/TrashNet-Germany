#!/usr/bin/env python3
"""Catalogue and audit locally available waste-image datasets."""

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
import numpy as np
from PIL import Image, ImageStat, UnidentifiedImageError

matplotlib.use("Agg")
import matplotlib.pyplot as plt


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


def class_distribution(name: str, root: Path) -> Dict[str, int]:
    if name == "taco" and (root / "annotations.json").is_file():
        with (root / "annotations.json").open(encoding="utf-8") as source:
            data = json.load(source)
        category_names = {
            category["id"]: category["name"]
            for category in data.get("categories", [])
            if "id" in category and "name" in category
        }
        counts = Counter(
            category_names[annotation["category_id"]]
            for annotation in data.get("annotations", [])
            if annotation.get("category_id") in category_names
        )
        return dict(sorted(counts.items()))

    return dict(
        sorted(
            Counter(
                class_for_image(path, root)
                for path in image_files(root)
            ).items()
        )
    )


def image_properties(name: str, root: Path) -> List[Dict[str, object]]:
    properties: List[Dict[str, object]] = []
    for path in image_files(root):
        try:
            with Image.open(path) as source:
                image = source.convert("L")
                image.thumbnail((256, 256))
                pixels = np.asarray(image, dtype=np.float32)
                width, height = source.size
                border = np.concatenate(
                    (
                        pixels[0, :],
                        pixels[-1, :],
                        pixels[:, 0],
                        pixels[:, -1],
                    )
                )
                properties.append(
                    {
                        "dataset": name,
                        "path": str(path),
                        "width": width,
                        "height": height,
                        "aspect_ratio": width / height,
                        "mean_luminance": float(pixels.mean()),
                        "background_variance": float(np.var(border)),
                    }
                )
        except (OSError, UnidentifiedImageError, ValueError):
            continue
    return properties


def plot_class_distributions(
    distributions: Dict[str, Dict[str, int]], image_path: Path
) -> None:
    image_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(3, 1, figsize=(15, 14), constrained_layout=True)
    for axis, (name, counts) in zip(axes, distributions.items()):
        if counts:
            labels = list(counts)
            axis.bar(labels, list(counts.values()), color="#4472C4")
            axis.tick_params(axis="x", labelrotation=55, labelsize=8)
            axis.set_ylabel("Count")
        else:
            axis.text(
                0.5,
                0.5,
                "No local images or annotations available",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
            axis.set_xticks([])
        axis.set_title(name.upper())
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("Original class distribution by dataset", fontsize=16)
    figure.savefig(image_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_image_properties(properties: List[Dict[str, object]], image_path: Path) -> None:
    image_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    if properties:
        datasets = sorted({str(row["dataset"]) for row in properties})
        colors = dict(zip(datasets, plt.get_cmap("tab10").colors))
        for dataset in datasets:
            selected = [row for row in properties if row["dataset"] == dataset]
            axes[0, 0].scatter(
                [row["width"] for row in selected],
                [row["height"] for row in selected],
                s=12,
                alpha=0.55,
                label=dataset,
                color=colors[dataset],
            )
            axes[0, 1].hist(
                [row["aspect_ratio"] for row in selected],
                bins=30,
                alpha=0.45,
                label=dataset,
                color=colors[dataset],
            )
            axes[1, 0].hist(
                [row["mean_luminance"] for row in selected],
                bins=30,
                alpha=0.45,
                label=dataset,
                color=colors[dataset],
            )
            axes[1, 1].hist(
                [row["background_variance"] for row in selected],
                bins=30,
                alpha=0.45,
                label=dataset,
                color=colors[dataset],
            )
        axes[0, 0].legend()
        for axis in (axes[0, 1], axes[1, 0], axes[1, 1]):
            axis.legend()
    else:
        for axis in axes.flat:
            axis.text(
                0.5,
                0.5,
                "No valid local images available",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
    axes[0, 0].set(title="Image dimensions", xlabel="Width (px)", ylabel="Height (px)")
    axes[0, 1].set(title="Aspect ratio", xlabel="Width / height", ylabel="Images")
    axes[1, 0].set(title="Mean luminance", xlabel="Grayscale (0-255)", ylabel="Images")
    axes[1, 1].set(
        title="Background variance (border pixels)",
        xlabel="Luminance variance",
        ylabel="Images",
    )
    for axis in axes.flat:
        axis.grid(alpha=0.2)
    figure.suptitle("Image properties by dataset", fontsize=15)
    figure.savefig(image_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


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
    if args.mode in ("all", "audit"):
        distributions = {
            name: class_distribution(name, args.data_dir / name)
            for name in ("taco", "trashnet", "kaggle")
        }
        properties = [
            row
            for name in ("taco", "trashnet", "kaggle")
            for row in image_properties(name, args.data_dir / name)
        ]
        plot_class_distributions(
            distributions, Path("docs/images/eda_raw_class_distribution.png")
        )
        plot_image_properties(properties, Path("docs/images/eda_image_properties.png"))
        print("Class distribution:")
        print(json.dumps(distributions, indent=2, ensure_ascii=False))
        print("Valid image properties analyzed: {}".format(len(properties)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
