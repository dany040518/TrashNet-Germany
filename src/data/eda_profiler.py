#!/usr/bin/env python3
"""Catalogue and audit locally available waste-image datasets."""

import argparse
import csv
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import matplotlib
import numpy as np
from PIL import Image, ImageStat, UnidentifiedImageError

matplotlib.use("Agg")
import matplotlib.pyplot as plt


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SPLIT_NAMES = {"train", "training", "test", "testing", "valid", "validation"}
LANCZOS = getattr(getattr(Image, "Resampling", Image), "LANCZOS")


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


def image_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def difference_hash(path: Path) -> Optional[int]:
    try:
        with Image.open(path) as source:
            pixels = np.asarray(
                source.convert("L").resize((9, 8), LANCZOS),
                dtype=np.uint8,
            )
        comparisons = pixels[:, 1:] > pixels[:, :-1]
        result = 0
        for bit in comparisons.flat:
            result = (result << 1) | int(bit)
        return result
    except (OSError, UnidentifiedImageError, ValueError):
        return None


def near_duplicate_pairs(
    paths: Sequence[Path], max_distance: int = 5, max_bucket_size: int = 250
) -> Tuple[List[Dict[str, object]], int]:
    """Find close dHash pairs using disjoint locality-sensitive hash chunks."""
    hashes = {path: difference_hash(path) for path in paths}
    buckets: Dict[Tuple[int, int], List[Path]] = {}
    chunk_count = max_distance + 1
    chunk_width = 64 // chunk_count
    for path, value in hashes.items():
        if value is None:
            continue
        for chunk_index in range(chunk_count):
            shift = 64 - chunk_width * (chunk_index + 1)
            chunk_value = (value >> shift) & ((1 << chunk_width) - 1)
            buckets.setdefault((chunk_index, chunk_value), []).append(path)

    candidates: Set[Tuple[Path, Path]] = set()
    skipped_buckets = 0
    for bucket_paths in buckets.values():
        if len(bucket_paths) > max_bucket_size:
            skipped_buckets += 1
            continue
        for index, first in enumerate(bucket_paths):
            for second in bucket_paths[index + 1 :]:
                candidates.add(tuple(sorted((first, second))))

    pairs = []
    for first, second in sorted(candidates):
        first_hash = hashes[first]
        second_hash = hashes[second]
        if first_hash is None or second_hash is None:
            continue
        distance = (first_hash ^ second_hash).bit_count()
        if distance <= max_distance:
            pairs.append(
                {
                    "image_1": str(first),
                    "image_2": str(second),
                    "dhash_hamming_distance": distance,
                }
            )
    return pairs, skipped_buckets


def taco_multi_object_audit(annotation_path: Path) -> Dict[str, object]:
    if not annotation_path.is_file():
        return {
            "images_with_multiple_annotations": [],
            "images_with_multiple_categories": [],
            "overlapping_bounding_boxes": [],
        }
    with annotation_path.open(encoding="utf-8") as source:
        data = json.load(source)
    categories = {
        category["id"]: category["name"]
        for category in data.get("categories", [])
        if "id" in category and "name" in category
    }
    image_names = {
        image["id"]: image.get("file_name", str(image["id"]))
        for image in data.get("images", [])
        if "id" in image
    }
    by_image: Dict[object, List[Dict[str, object]]] = {}
    for annotation in data.get("annotations", []):
        if "image_id" in annotation:
            by_image.setdefault(annotation["image_id"], []).append(annotation)

    multiple_annotations = []
    multiple_categories = []
    overlaps = []
    for image_id, annotations in by_image.items():
        category_ids = {item.get("category_id") for item in annotations}
        image_entry = {
            "image_id": image_id,
            "file_name": image_names.get(image_id, str(image_id)),
            "annotation_count": len(annotations),
            "categories": sorted(
                {
                    categories[category_id]
                    for category_id in category_ids
                    if category_id in categories
                }
            ),
        }
        if len(annotations) > 1:
            multiple_annotations.append(image_entry)
        if len(category_ids) > 1:
            multiple_categories.append(image_entry)
        for first_index, first in enumerate(annotations):
            first_box = first.get("bbox")
            if not isinstance(first_box, list) or len(first_box) < 4:
                continue
            for second in annotations[first_index + 1 :]:
                second_box = second.get("bbox")
                if not isinstance(second_box, list) or len(second_box) < 4:
                    continue
                x1 = max(first_box[0], second_box[0])
                y1 = max(first_box[1], second_box[1])
                x2 = min(first_box[0] + first_box[2], second_box[0] + second_box[2])
                y2 = min(first_box[1] + first_box[3], second_box[1] + second_box[3])
                intersection = max(0, x2 - x1) * max(0, y2 - y1)
                union = (
                    first_box[2] * first_box[3]
                    + second_box[2] * second_box[3]
                    - intersection
                )
                iou = intersection / union if union > 0 else 0
                if iou > 0:
                    overlaps.append(
                        {
                            "image_id": image_id,
                            "file_name": image_names.get(image_id, str(image_id)),
                            "annotation_ids": [
                                first.get("id"),
                                second.get("id"),
                            ],
                            "category_names": [
                                categories.get(first.get("category_id"), "unknown"),
                                categories.get(second.get("category_id"), "unknown"),
                            ],
                            "intersection_over_union": round(iou, 6),
                        }
                    )
    return {
        "images_with_multiple_annotations": multiple_annotations,
        "images_with_multiple_categories": multiple_categories,
        "overlapping_bounding_boxes": overlaps,
    }


def data_quality_audit(
    data_dir: Path,
    output_path: Path,
    properties: Sequence[Dict[str, object]],
) -> Dict[str, object]:
    files = [
        (name, path)
        for name in ("taco", "trashnet", "kaggle")
        for path in image_files(data_dir / name)
    ]
    corrupt = []
    exact_hashes: Dict[str, List[str]] = {}
    for name, path in files:
        try:
            with Image.open(path) as image:
                image.verify()
        except (OSError, UnidentifiedImageError, ValueError, SyntaxError) as error:
            corrupt.append(
                {"dataset": name, "path": str(path), "error": str(error)}
            )
        try:
            exact_hashes.setdefault(image_digest(path), []).append(str(path))
        except OSError as error:
            corrupt.append(
                {"dataset": name, "path": str(path), "error": str(error)}
            )

    duplicate_groups = [
        {"sha256": digest, "paths": paths}
        for digest, paths in exact_hashes.items()
        if len(paths) > 1
    ]
    unique_content_paths = [Path(paths[0]) for paths in exact_hashes.values()]
    pairs, skipped_buckets = near_duplicate_pairs(unique_content_paths)
    extreme_lighting = [
        {
            "dataset": row["dataset"],
            "path": row["path"],
            "mean_luminance": round(float(row["mean_luminance"]), 3),
            "condition": (
                "underexposed"
                if float(row["mean_luminance"]) < 15
                else "overexposed"
            ),
        }
        for row in properties
        if float(row["mean_luminance"]) < 15
        or float(row["mean_luminance"]) > 240
    ]
    high_background_variance = [
        {
            "dataset": row["dataset"],
            "path": row["path"],
            "background_variance": round(float(row["background_variance"]), 3),
        }
        for row in properties
        if float(row["background_variance"]) > 2500
    ]
    taco_audit = taco_multi_object_audit(data_dir / "taco" / "annotations.json")
    audit = {
        "image_count": len(files),
        "thresholds": {
            "near_duplicate_dhash_hamming_distance_max": 5,
            "near_duplicate_lsh_bucket_size_max": 250,
            "taco_bbox_overlap_iou_min_exclusive": 0,
            "extreme_lighting_mean_luminance": {"under": 15, "over": 240},
            "high_background_variance_border_pixels_min_exclusive": 2500,
        },
        "corrupt_or_unreadable_files": corrupt,
        "exact_duplicate_groups": duplicate_groups,
        "near_duplicate_pairs": pairs,
        "near_duplicate_candidate_buckets_skipped": skipped_buckets,
        "extreme_lighting_images": extreme_lighting,
        "high_background_variance_images": high_background_variance,
        "taco_multi_object": taco_audit,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output:
        json.dump(audit, output, indent=2, ensure_ascii=False)
        output.write("\n")
    return audit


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
        audit = data_quality_audit(
            args.data_dir, args.output_dir / "data_quality_audit.json", properties
        )
        print(
            "Quality audit: {} corrupt, {} exact duplicate groups, {} near-duplicate pairs".format(
                len(audit["corrupt_or_unreadable_files"]),
                len(audit["exact_duplicate_groups"]),
                len(audit["near_duplicate_pairs"]),
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
