#!/usr/bin/env python3
"""Merge mapped, readable source images into a deterministic image manifest."""

import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from PIL import Image, UnidentifiedImageError


ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = ROOT / "data" / "raw"
OUTPUT_PATH = ROOT / "data" / "processed" / "merged_manifest.csv"
MAPPING_PATH = ROOT / "config" / "label_mapping.json"
AUDIT_PATH = ROOT / "docs" / "results" / "data_quality_audit.json"
DATASETS = ("taco", "trashnet", "kaggle")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SPLIT_NAMES = {"train", "training", "test", "testing", "valid", "validation"}
FIELDNAMES = [
    "image_id",
    "filepath",
    "source_dataset",
    "original_label",
    "german_class",
    "width",
    "height",
    "bbox_used",
    "md5_hash",
]


def normalized_label(label: str) -> str:
    return label.strip().casefold()


def mapping_for(config: Dict[str, object], source: str, label: str) -> Dict[str, object]:
    sources = config["sources"]
    source_config = sources[source]
    labels = source_config["labels"]
    for configured_label, rule in labels.items():
        if normalized_label(configured_label) == normalized_label(label):
            return rule
    return {"action": config.get("unknown_label_action", "DROP")}


def image_files(root: Path) -> List[Path]:
    if not root.is_dir():
        return []
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def folder_label(path: Path, dataset_root: Path) -> str:
    for component in reversed(path.relative_to(dataset_root).parts[:-1]):
        if component.casefold() not in SPLIT_NAMES:
            return component
    return "unlabelled"


def safe_taco_path(images_root: Path, file_name: str) -> Optional[Path]:
    relative = PurePosixPath(file_name.replace("\\", "/"))
    if relative.is_absolute() or ".." in relative.parts:
        return None
    candidate = images_root.joinpath(*relative.parts).resolve()
    root = images_root.resolve()
    if candidate != root and root not in candidate.parents:
        return None
    return candidate


def path_from_audit(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def eda_duplicate_exclusions(current_files: Sequence[Path]) -> Tuple[Set[Path], bool]:
    """Return all but one path in each EDA exact/near-duplicate component."""
    if not AUDIT_PATH.is_file():
        return set(), False
    with AUDIT_PATH.open(encoding="utf-8") as source:
        audit = json.load(source)
    current = {path.resolve() for path in current_files}
    parent = {path: path for path in current}

    def find(path: Path) -> Path:
        while parent[path] != path:
            parent[path] = parent[parent[path]]
            path = parent[path]
        return path

    def union(first: Path, second: Path) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parent[max(first_root, second_root)] = min(first_root, second_root)

    def connect(values: Iterable[str]) -> None:
        members = sorted(
            {path_from_audit(value) for value in values} & current
        )
        for member in members[1:]:
            union(members[0], member)

    for group in audit.get("exact_duplicate_groups", []):
        connect(group.get("paths", []))
    for pair in audit.get("near_duplicate_pairs", []):
        connect([pair.get("image_1", ""), pair.get("image_2", "")])

    components: Dict[Path, List[Path]] = {}
    for path in current:
        components.setdefault(find(path), []).append(path)
    excluded = set()
    for members in components.values():
        if len(members) > 1:
            excluded.update(sorted(members)[1:])

    audit_is_stale = audit.get("image_count") != len(current_files)
    return excluded, audit_is_stale


def verify_image(path: Path) -> Optional[Tuple[int, int]]:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
        if width <= 0 or height <= 0:
            return None
        return width, height
    except (
        OSError,
        UnidentifiedImageError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError,
    ):
        return None


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def annotation_sort_id(value: object) -> Tuple[int, object]:
    if isinstance(value, int):
        return 0, value
    return 1, str(value)


def taco_candidates(
    taco_root: Path, config: Dict[str, object], skipped: Counter
) -> List[Dict[str, object]]:
    annotations_path = taco_root / "annotations.json"
    if not annotations_path.is_file():
        print(
            "WARNING: TACO annotations are missing at {}; skipping TACO.".format(
                annotations_path.relative_to(ROOT)
            ),
            file=sys.stderr,
        )
        return []
    with annotations_path.open(encoding="utf-8") as source:
        data = json.load(source)
    categories = {
        category["id"]: category["name"]
        for category in data.get("categories", [])
        if "id" in category and "name" in category
    }
    image_records = {
        image["id"]: image
        for image in data.get("images", [])
        if "id" in image and image.get("file_name")
    }
    annotations_by_image: Dict[object, List[Dict[str, object]]] = {}
    for annotation in data.get("annotations", []):
        if "image_id" in annotation:
            annotations_by_image.setdefault(annotation["image_id"], []).append(
                annotation
            )

    candidates = []
    images_root = taco_root / "images"
    for image_id in sorted(image_records, key=annotation_sort_id):
        image_record = image_records[image_id]
        path = safe_taco_path(images_root, image_record["file_name"])
        if path is None:
            skipped["unsafe_taco_path"] += 1
            continue
        mapped = []
        for annotation in annotations_by_image.get(image_id, []):
            category_name = categories.get(annotation.get("category_id"))
            bbox = annotation.get("bbox")
            if not category_name or not isinstance(bbox, list) or len(bbox) != 4:
                continue
            rule = mapping_for(config, "taco", category_name)
            if rule.get("action") != "MAP":
                skipped[str(rule.get("action", "DROP")).lower()] += 1
                continue
            try:
                x, y, width, height = (float(value) for value in bbox)
            except (TypeError, ValueError):
                continue
            if width <= 0 or height <= 0:
                continue
            mapped.append(
                {
                    "annotation_id": annotation.get("id"),
                    "label": category_name,
                    "german_class": rule["german_class"],
                    "bbox": [x, y, width, height],
                    "area": width * height,
                }
            )
        if not mapped:
            skipped["taco_no_mapped_annotation"] += 1
            continue
        selected = sorted(
            mapped,
            key=lambda item: (
                -item["area"],
                annotation_sort_id(item["annotation_id"]),
                item["label"].casefold(),
            ),
        )[0]
        candidates.append(
            {
                "source": "taco",
                "path": path,
                "original_label": selected["label"],
                "german_class": selected["german_class"],
                "bbox": selected["bbox"],
                "image_id": image_id,
            }
        )
    return candidates


def folder_candidates(
    source: str, dataset_root: Path, config: Dict[str, object], skipped: Counter
) -> List[Dict[str, object]]:
    candidates = []
    for path in image_files(dataset_root):
        label = folder_label(path, dataset_root)
        rule = mapping_for(config, source, label)
        action = str(rule.get("action", "DROP")).lower()
        if action != "map":
            skipped[action] += 1
            continue
        candidates.append(
            {
                "source": source,
                "path": path,
                "original_label": label,
                "german_class": rule["german_class"],
                "bbox": None,
            }
        )
    return candidates


def crop_taco_image(path: Path, bbox: Sequence[float], destination: Path) -> Optional[Tuple[int, int]]:
    try:
        with Image.open(path) as image:
            width, height = image.size
            x, y, box_width, box_height = bbox
            left = max(0, min(width, math.floor(x)))
            top = max(0, min(height, math.floor(y)))
            right = max(0, min(width, math.ceil(x + box_width)))
            bottom = max(0, min(height, math.ceil(y + box_height)))
            if right <= left or bottom <= top:
                return None
            crop = image.crop((left, top, right, bottom))
            if crop.mode not in {"1", "L", "LA", "P", "RGB", "RGBA"}:
                crop = crop.convert("RGB")
            destination.parent.mkdir(parents=True, exist_ok=True)
            crop.save(destination, format="PNG", optimize=False)
            return right - left, bottom - top
    except (
        OSError,
        UnidentifiedImageError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError,
    ):
        return None


def stable_image_id(source: str, path: Path) -> str:
    relative = path.resolve().relative_to(ROOT).as_posix()
    digest = hashlib.sha256(
        "{}:{}".format(source, relative).encode("utf-8")
    ).hexdigest()
    return "{}_{}".format(source, digest[:16])


def merge() -> int:
    with MAPPING_PATH.open(encoding="utf-8") as source:
        config = json.load(source)

    current_files = [
        path
        for dataset in DATASETS
        for path in image_files(RAW_ROOT / dataset)
    ]
    for dataset in DATASETS:
        dataset_root = RAW_ROOT / dataset
        if not dataset_root.is_dir() or not image_files(dataset_root):
            print(
                "WARNING: {} has no local image files under {}; it will be skipped.".format(
                    dataset, dataset_root.relative_to(ROOT)
                ),
                file=sys.stderr,
            )

    audit_excluded, audit_is_stale = eda_duplicate_exclusions(current_files)
    if not AUDIT_PATH.is_file():
        print(
            "WARNING: EDA quality audit is missing; only exact MD5 duplicates will be filtered.",
            file=sys.stderr,
        )
    elif audit_is_stale:
        print(
            "WARNING: EDA audit image count differs from current data; refresh it with src/data/eda_profiler.py.",
            file=sys.stderr,
        )

    skipped: Counter = Counter()
    candidates = taco_candidates(RAW_ROOT / "taco", config, skipped)
    for dataset in ("trashnet", "kaggle"):
        candidates.extend(
            folder_candidates(dataset, RAW_ROOT / dataset, config, skipped)
        )
    candidates.sort(
        key=lambda item: (
            DATASETS.index(item["source"]),
            item["path"].as_posix(),
            str(item.get("original_label", "")).casefold(),
        )
    )

    seen_md5: Dict[str, Path] = {}
    rows = []
    for candidate in candidates:
        path = candidate["path"].resolve()
        if path in audit_excluded:
            skipped["eda_duplicate"] += 1
            continue
        dimensions = verify_image(path)
        if dimensions is None:
            skipped["corrupt_or_unreadable"] += 1
            continue
        try:
            md5_hash = file_md5(path)
        except OSError:
            skipped["unreadable_hash"] += 1
            continue
        if md5_hash in seen_md5:
            skipped["exact_duplicate_md5"] += 1
            continue
        seen_md5[md5_hash] = path

        source = candidate["source"]
        image_id = stable_image_id(source, path)
        bbox = candidate["bbox"]
        filepath = path
        bbox_used = ""
        if source == "taco" and bbox is not None:
            crop_path = ROOT / "data" / "processed" / "taco_crops" / (
                image_id + ".png"
            )
            crop_dimensions = crop_taco_image(path, bbox, crop_path)
            if crop_dimensions is None:
                skipped["invalid_taco_crop"] += 1
                continue
            filepath = crop_path
            dimensions = crop_dimensions
            bbox_used = json.dumps(bbox, separators=(",", ":"))

        rows.append(
            {
                "image_id": image_id,
                "filepath": filepath.relative_to(ROOT).as_posix(),
                "source_dataset": source,
                "original_label": candidate["original_label"],
                "german_class": candidate["german_class"],
                "width": dimensions[0],
                "height": dimensions[1],
                "bbox_used": bbox_used,
                "md5_hash": md5_hash,
            }
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    print("Merged manifest: {}".format(OUTPUT_PATH.relative_to(ROOT)))
    print("Included images: {}".format(len(rows)))
    print(
        "Included by class: {}".format(
            json.dumps(
                dict(sorted(Counter(row["german_class"] for row in rows).items())),
                ensure_ascii=False,
            )
        )
    )
    print(
        "Skipped: {}".format(
            json.dumps(dict(sorted(skipped.items())), ensure_ascii=False)
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(merge())
