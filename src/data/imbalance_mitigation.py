#!/usr/bin/env python3
"""Compute class weights and optionally augment a verified training manifest."""

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageEnhance, ImageOps


ROOT = Path(__file__).resolve().parents[2]
RESAMPLING = getattr(Image, "Resampling", Image)
BICUBIC = RESAMPLING.BICUBIC
DEFAULT_MANIFEST = ROOT / "data" / "processed" / "merged_manifest.csv"
DEFAULT_TRAIN_MANIFEST = ROOT / "data" / "processed" / "train_manifest.csv"
DEFAULT_AUGMENTED_MANIFEST = (
    ROOT / "data" / "processed" / "train_augmented_manifest.csv"
)
DEFAULT_WEIGHTS = ROOT / "data" / "processed" / "class_weights.json"
DEFAULT_MAPPING = ROOT / "config" / "label_mapping.json"
DEFAULT_REPORT = ROOT / "docs" / "imbalance_report.md"
MITIGATION_START = "<!-- IMBALANCE MITIGATION START -->"
MITIGATION_END = "<!-- IMBALANCE MITIGATION END -->"
MANIFEST_FIELDS = [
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
AUGMENTATION_OPERATIONS = (
    "horizontal_flip",
    "rotate_minus_8",
    "rotate_plus_8",
    "brightness_0.9",
    "brightness_1.1",
    "contrast_0.9",
    "contrast_1.1",
    "color_0.9",
    "color_1.1",
)


def load_rows(path: Path, require_split: bool = False) -> Tuple[List[Dict[str, str]], List[str]]:
    if not path.is_file():
        raise FileNotFoundError("Manifest does not exist: {}".format(path))
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or []
        missing = set(MANIFEST_FIELDS) - set(fields)
        if missing:
            raise ValueError(
                "Manifest is missing required columns: {}".format(sorted(missing))
            )
        if require_split and "split" not in fields:
            raise ValueError(
                "Training-only input must have a 'split' column with every value set to train/training."
            )
        rows = list(reader)
    if require_split:
        non_training = [
            row.get("split", "").strip().casefold()
            for row in rows
            if row.get("split", "").strip().casefold() not in {"train", "training"}
        ]
        if non_training:
            raise ValueError(
                "Refusing oversampling: training manifest contains non-training split values."
            )
    return rows, fields


def count_classes(rows: Sequence[Dict[str, str]], classes: Sequence[str]) -> Dict[str, int]:
    counts = {label: 0 for label in classes}
    for row in rows:
        label = row["german_class"]
        if label not in counts:
            raise ValueError("Unknown German class in manifest: {}".format(label))
        counts[label] += 1
    return counts


def class_weight_payload(
    counts: Dict[str, int], beta: float, scope: str, training_split_verified: bool
) -> Dict[str, object]:
    total = sum(counts.values())
    class_count = len(counts)
    inverse_weights: Dict[str, Optional[float]] = {}
    effective_raw: Dict[str, Optional[float]] = {}
    for label, count in counts.items():
        if total == 0 or count == 0 or class_count == 0:
            inverse_weights[label] = None
            effective_raw[label] = None
        else:
            inverse_weights[label] = total / (class_count * count)
            effective_raw[label] = (1.0 - beta) / (1.0 - beta**count)

    positive_effective = [
        weight for weight in effective_raw.values() if weight is not None
    ]
    effective_mean = (
        sum(positive_effective) / len(positive_effective)
        if positive_effective
        else None
    )
    effective_weights = {
        label: (
            round(weight / effective_mean, 10)
            if weight is not None and effective_mean
            else None
        )
        for label, weight in effective_raw.items()
    }
    return {
        "mapping_version": None,
        "manifest_scope": scope,
        "training_split_verified": training_split_verified,
        "total_samples": total,
        "num_classes": class_count,
        "beta": beta,
        "counts": counts,
        "inverse_class_weights": {
            label: (
                round(weight, 10) if weight is not None else None
            )
            for label, weight in inverse_weights.items()
        },
        "effective_number_weights_normalized_mean_1": effective_weights,
        "formulas": {
            "inverse_class_weight": "N / (K * N_c)",
            "effective_number_raw_weight": "(1 - beta) / (1 - beta ** N_c)",
            "effective_number_normalization": "divide by mean over classes with N_c > 0",
        },
        "notes": [
            "Weights are null for classes with no examples; weights cannot replace missing class data.",
            (
                "Weights were computed from an unsplit manifest and are not train-only; "
                "recompute from a verified training manifest before model fitting."
                if not training_split_verified
                else "Weights use only rows in the verified training manifest."
            ),
        ],
    }


def resolve_image_path(value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def augment_image(source_path: Path, destination: Path, operation: str) -> Tuple[int, int]:
    with Image.open(source_path) as source:
        image = source.convert("RGB")
    if operation == "horizontal_flip":
        image = ImageOps.mirror(image)
    elif operation == "rotate_minus_8":
        image = image.rotate(-8, resample=BICUBIC)
    elif operation == "rotate_plus_8":
        image = image.rotate(8, resample=BICUBIC)
    elif operation.startswith("brightness_"):
        image = ImageEnhance.Brightness(image).enhance(float(operation.split("_")[1]))
    elif operation.startswith("contrast_"):
        image = ImageEnhance.Contrast(image).enhance(float(operation.split("_")[1]))
    elif operation.startswith("color_"):
        image = ImageEnhance.Color(image).enhance(float(operation.split("_")[1]))
    else:
        raise ValueError("Unknown augmentation operation: {}".format(operation))
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, format="PNG", optimize=False)
    return image.size


def make_training_augmentations(
    rows: Sequence[Dict[str, str]],
    classes: Sequence[str],
    target_ratio: float,
    max_augment_per_image: int,
    seed: int,
    output_path: Path,
) -> Dict[str, object]:
    counts = count_classes(rows, classes)
    majority = max(counts.values(), default=0)
    requested_target = math.ceil(majority * target_ratio)
    result_rows = [dict(row, split="train") for row in rows]
    generated_by_class = {label: 0 for label in classes}
    capped_targets: Dict[str, int] = {}
    unseeded_classes = []

    for label in classes:
        class_rows = sorted(
            (row for row in rows if row["german_class"] == label),
            key=lambda row: row["image_id"],
        )
        count = len(class_rows)
        if count == 0:
            if requested_target > 0:
                unseeded_classes.append(label)
            capped_targets[label] = 0
            continue
        capacity = count * (1 + max_augment_per_image)
        target = min(requested_target, capacity)
        capped_targets[label] = target
        needed = max(0, target - count)
        generated_for_image = {row["image_id"]: 0 for row in class_rows}
        generated = 0
        while generated < needed:
            progress = False
            for base_row in class_rows:
                image_id = base_row["image_id"]
                if generated_for_image[image_id] >= max_augment_per_image:
                    continue
                source_path = resolve_image_path(base_row["filepath"])
                if not source_path.is_file():
                    raise FileNotFoundError(
                        "Training image is missing: {}".format(source_path)
                    )
                variant_number = generated_for_image[image_id] + 1
                operation_index = (seed + generated + variant_number - 1) % len(
                    AUGMENTATION_OPERATIONS
                )
                operation = AUGMENTATION_OPERATIONS[operation_index]
                augmented_id = "{}_aug{:04d}".format(image_id, variant_number)
                relative_path = Path("data") / "processed" / "augmented" / label / (
                    augmented_id + ".png"
                )
                destination = ROOT / relative_path
                width, height = augment_image(source_path, destination, operation)
                augmented_row = dict(base_row)
                augmented_row.update(
                    {
                        "image_id": augmented_id,
                        "filepath": relative_path.as_posix(),
                        "width": width,
                        "height": height,
                        "split": "train",
                    }
                )
                result_rows.append(augmented_row)
                generated_for_image[image_id] += 1
                generated += 1
                progress = True
                if generated >= needed:
                    break
            if not progress:
                break
        generated_by_class[label] = generated

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = MANIFEST_FIELDS + ["split"]
    with output_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(result_rows)
    final_counts = count_classes(result_rows, classes)
    return {
        "requested_target_per_class": requested_target,
        "target_count_by_class": capped_targets,
        "generated_by_class": generated_by_class,
        "final_training_counts": final_counts,
        "unseeded_classes": unseeded_classes,
        "max_augmentations_per_original": max_augment_per_image,
        "total_augmented_rows": sum(generated_by_class.values()),
        "manifest": output_path,
    }


def mitigation_report_section(
    payload: Dict[str, object],
    augmentation: Optional[Dict[str, object]],
    target_ratio: float,
    max_augment_per_image: int,
    train_manifest: Path,
) -> str:
    counts = payload["counts"]
    inverse = payload["inverse_class_weights"]
    effective = payload["effective_number_weights_normalized_mean_1"]
    table = (
        "| Class | Train/manifest count | Inverse-frequency weight | Effective-number weight |\n"
        "|---|---:|---:|---:|\n"
    )
    table += "".join(
        "| `{}` | {} | {} | {} |\n".format(
            label,
            counts[label],
            (
                "{:.6f}".format(inverse[label])
                if inverse[label] is not None
                else "not estimable"
            ),
            (
                "{:.6f}".format(effective[label])
                if effective[label] is not None
                else "not estimable"
            ),
        )
        for label in counts
    )
    if augmentation is None:
        augmentation_summary = (
            "No augmentation was generated. The required train-only input "
            "`{}` is not present. Create this partition after a leakage-safe "
            "split, include a `split` column containing only `train`/`training`, "
            "then rerun the mitigation script. Validation and test records are "
            "never read by this augmentation stage."
        ).format(display_path(train_manifest))
    else:
        augmentation_summary = (
            "Training-only input: `{}` (verified `split=train`). Requested target "
            "was `ceil(largest_train_class × {:.3f})`, capped so each original "
            "contributes at most {} augmented variants. Generated {} variants; "
            "final training counts: `{}`. Classes with no seed examples: `{}`."
        ).format(
            display_path(train_manifest),
            target_ratio,
            max_augment_per_image,
            augmentation["total_augmented_rows"],
            json.dumps(augmentation["final_training_counts"], ensure_ascii=False),
            json.dumps(augmentation["unseeded_classes"], ensure_ascii=False),
        )
    weight_note = (
        "Weights are marked train-only only when calculated from the verified "
        "training manifest. If calculated from the unsplit merged manifest, "
        "they are provisional and must be recomputed after splitting."
    )
    return (
        "{}\n\n"
        "## Mitigation: weights and train-only augmentation\n\n"
        "Class-weight formulas and machine-readable values are in "
        "`data/processed/class_weights.json`.\n\n"
        "{}\n\n"
        "{}\n\n"
        "Effective-number weighting uses `E_n = (1 - beta^n) / (1 - beta)` and "
        "raw weight `(1 - beta) / (1 - beta^n)` with beta `{:.6f}`; weights are "
        "normalized to mean 1 over classes with samples. Inverse-frequency "
        "weights use `N / (K × N_c)`. A class with zero examples receives no "
        "weight (`null`); acquire/review examples rather than fabricating a "
        "class by duplication. {} The augmentation output, when generated, is "
        "a separate `train_augmented_manifest.csv`; image variants use "
        "deterministic flips, small rotations, brightness, contrast, or color "
        "changes, with no change to validation/test data.\n"
    ).format(
        MITIGATION_START,
        table,
        augmentation_summary,
        payload["beta"],
        weight_note,
    ) + MITIGATION_END


def update_report(report_path: Path, section: str) -> None:
    if not report_path.is_file():
        raise FileNotFoundError(
            "Run src/data/analyze_imbalance.py first to create {}".format(report_path)
        )
    original = report_path.read_text(encoding="utf-8")
    start = original.find(MITIGATION_START)
    end = original.find(MITIGATION_END)
    if start >= 0 and end >= start:
        end += len(MITIGATION_END)
        updated = original[:start].rstrip() + "\n\n" + section + "\n" + original[end:].lstrip()
    else:
        updated = original.rstrip() + "\n\n" + section + "\n"
    report_path.write_text(updated, encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute class weights and optionally augment training-only data."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--train-manifest", type=Path, default=DEFAULT_TRAIN_MANIFEST)
    parser.add_argument(
        "--augmented-manifest", type=Path, default=DEFAULT_AUGMENTED_MANIFEST
    )
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--beta", type=float, default=0.999)
    parser.add_argument("--target-ratio", type=float, default=0.5)
    parser.add_argument("--max-augment-per-image", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if not 0 <= args.beta < 1:
        parser.error("--beta must be in [0, 1)")
    if not 0 < args.target_ratio <= 1:
        parser.error("--target-ratio must be in (0, 1]")
    if args.max_augment_per_image < 0:
        parser.error("--max-augment-per-image must be >= 0")
    if args.train_manifest.resolve() == args.augmented_manifest.resolve():
        parser.error("Training and augmented manifests must be different files")

    with args.mapping.open(encoding="utf-8") as source:
        mapping = json.load(source)
    classes = mapping["german_classes"]
    training_split_verified = args.train_manifest.is_file()
    scope = "verified_training_manifest" if training_split_verified else "full_merged_manifest_not_train_only"
    source_manifest = args.train_manifest if training_split_verified else args.manifest
    rows, _ = load_rows(source_manifest, require_split=training_split_verified)
    if training_split_verified:
        print(
            "Using verified train-only rows from {}".format(args.train_manifest),
            file=sys.stderr,
        )
    else:
        print(
            "WARNING: no train-only manifest found; weights use the unsplit merged manifest and are provisional.",
            file=sys.stderr,
        )
    counts = count_classes(rows, classes)
    payload = class_weight_payload(
        counts, args.beta, scope, training_split_verified
    )
    payload["mapping_version"] = mapping["mapping_version"]
    payload["manifest"] = display_path(source_manifest)

    augmentation: Optional[Dict[str, object]] = None
    if training_split_verified:
        if args.train_manifest.resolve() != args.manifest.resolve():
            augmentation = make_training_augmentations(
                rows,
                classes,
                args.target_ratio,
                args.max_augment_per_image,
                args.seed,
                args.augmented_manifest,
            )
        else:
            raise ValueError(
                "Train-only manifest must be a separate post-split file, not the full merged manifest."
            )
    else:
        print(
            "WARNING: targeted augmentation skipped until a split-verified training manifest is provided.",
            file=sys.stderr,
        )

    args.weights.parent.mkdir(parents=True, exist_ok=True)
    args.weights.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    update_report(
        args.report,
        mitigation_report_section(
            payload,
            augmentation,
            args.target_ratio,
            args.max_augment_per_image,
            args.train_manifest,
        ),
    )
    print("Class counts: {}".format(json.dumps(counts, ensure_ascii=False)))
    print(
        "Inverse class weights: {}".format(
            json.dumps(payload["inverse_class_weights"], ensure_ascii=False)
        )
    )
    print(
        "Effective-number weights: {}".format(
            json.dumps(
                payload["effective_number_weights_normalized_mean_1"],
                ensure_ascii=False,
            )
        )
    )
    print(
        "Training split verified: {}".format(training_split_verified)
    )
    if augmentation is not None:
        print(
            "Augmentation: requested target {}, generated {}, final counts {}".format(
                augmentation["requested_target_per_class"],
                augmentation["total_augmented_rows"],
                json.dumps(augmentation["final_training_counts"], ensure_ascii=False),
            )
        )
    else:
        print("Augmentation: skipped (no verified train-only manifest)")
    print("Weights: {}".format(args.weights))
    print("Report updated: {}".format(args.report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
