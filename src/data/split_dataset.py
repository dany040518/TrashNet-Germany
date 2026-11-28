#!/usr/bin/env python3
"""Create deterministic, class-stratified train/validation/test manifests."""

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "data" / "processed" / "merged_manifest.csv"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "processed"
MAPPING_PATH = ROOT / "config" / "label_mapping.json"
RANDOM_SEED = 42
SPLITS = (("train", 0.70), ("val", 0.15), ("test", 0.15))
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


def read_manifest(path: Path) -> Tuple[List[Dict[str, str]], List[str]]:
    if not path.is_file():
        raise FileNotFoundError("Merged manifest does not exist: {}".format(path))
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or []
        missing = set(MANIFEST_FIELDS) - set(fields)
        if missing:
            raise ValueError(
                "Merged manifest is missing columns: {}".format(sorted(missing))
            )
        return list(reader), fields


def allocate_group_counts(group_count: int) -> Dict[str, int]:
    """Use largest-remainder apportionment, keeping all splits represented if feasible."""
    quotas = [group_count * ratio for _, ratio in SPLITS]
    allocated = [math.floor(quota) for quota in quotas]
    remainder = group_count - sum(allocated)
    remainder_order = sorted(
        range(len(SPLITS)),
        key=lambda index: (-(quotas[index] - allocated[index]), index),
    )
    for index in remainder_order[:remainder]:
        allocated[index] += 1

    if group_count >= len(SPLITS):
        while any(count == 0 for count in allocated):
            empty_index = allocated.index(0)
            donor_candidates = [
                index for index, count in enumerate(allocated) if count > 1
            ]
            if not donor_candidates:
                break
            donor_index = max(
                donor_candidates,
                key=lambda index: (allocated[index] - quotas[index], allocated[index], -index),
            )
            allocated[donor_index] -= 1
            allocated[empty_index] += 1
    return {name: allocated[index] for index, (name, _) in enumerate(SPLITS)}


def split_groups(
    rows: Sequence[Dict[str, str]], classes: Sequence[str]
) -> Tuple[Dict[str, List[Dict[str, str]]], Dict[str, int]]:
    groups_by_class: Dict[str, Dict[str, List[Dict[str, str]]]] = {
        label: defaultdict(list) for label in classes
    }
    for row in rows:
        label = row["german_class"]
        if label not in groups_by_class:
            raise ValueError("Unexpected german_class in manifest: {}".format(label))
        digest = row.get("md5_hash", "").strip().casefold()
        if not digest:
            raise ValueError(
                "Every manifest row must have md5_hash for leakage-safe splitting."
            )
        groups_by_class[label][digest].append(row)

    # A content hash assigned two labels cannot be safely stratified.
    hash_labels: Dict[str, set] = defaultdict(set)
    for label, groups in groups_by_class.items():
        for digest in groups:
            hash_labels[digest].add(label)
    conflicts = {
        digest: sorted(labels)
        for digest, labels in hash_labels.items()
        if len(labels) > 1
    }
    if conflicts:
        raise ValueError(
            "Identical MD5 content has conflicting German labels: {}".format(
                json.dumps(conflicts, ensure_ascii=False)
            )
        )

    split_rows: Dict[str, List[Dict[str, str]]] = {
        name: [] for name, _ in SPLITS
    }
    small_classes: Dict[str, int] = {}
    for class_index, label in enumerate(classes):
        digests = sorted(groups_by_class[label])
        if 0 < len(digests) < len(SPLITS):
            small_classes[label] = len(digests)
        random.Random(RANDOM_SEED + class_index).shuffle(digests)
        counts = allocate_group_counts(len(digests))
        offset = 0
        for split_name, _ in SPLITS:
            split_digests = digests[offset : offset + counts[split_name]]
            offset += counts[split_name]
            for digest in split_digests:
                split_rows[split_name].extend(groups_by_class[label][digest])
    return split_rows, small_classes


def verify_no_leakage(split_rows: Dict[str, Sequence[Dict[str, str]]]) -> None:
    hashes = {
        split: {
            row["md5_hash"].strip().casefold()
            for row in rows
            if row.get("md5_hash", "").strip()
        }
        for split, rows in split_rows.items()
    }
    split_names = list(hashes)
    for index, first in enumerate(split_names):
        for second in split_names[index + 1 :]:
            overlap = hashes[first] & hashes[second]
            if overlap:
                raise ValueError(
                    "MD5 leakage between {} and {}: {}".format(
                        first, second, sorted(overlap)
                    )
                )


def write_split(path: Path, fields: Sequence[str], rows: Sequence[Dict[str, str]], split: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    output_fields = list(fields)
    if "split" not in output_fields:
        output_fields.append("split")
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=output_fields, lineterminator="\n")
        writer.writeheader()
        for row in sorted(
            rows,
            key=lambda item: (
                item["german_class"],
                item["md5_hash"].casefold(),
                item["image_id"],
            ),
        ):
            result = dict(row)
            result["split"] = split
            writer.writerow(result)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    with MAPPING_PATH.open(encoding="utf-8") as source:
        mapping = json.load(source)
    classes = mapping["german_classes"]
    rows, fields = read_manifest(args.manifest)
    split_rows, small_classes = split_groups(rows, classes)
    verify_no_leakage(split_rows)

    for split_name, _ in SPLITS:
        write_split(
            args.output_dir / "{}_manifest.csv".format(split_name),
            fields,
            split_rows[split_name],
            split_name,
        )

    if not rows:
        print("WARNING: merged manifest has no records; writing empty split manifests.")
    if small_classes:
        print(
            "WARNING: classes with fewer than three unique MD5 groups cannot appear in all three splits: {}".format(
                json.dumps(small_classes, ensure_ascii=False)
            )
        )

    print("Random seed: {}".format(RANDOM_SEED))
    print("Split ratios: train=70%, val=15%, test=15% (stratified by class)")
    print("Class counts by split:")
    print("class,train,val,test")
    for label in classes:
        values = [
            sum(row["german_class"] == label for row in split_rows[name])
            for name, _ in SPLITS
        ]
        print("{},{},{},{}".format(label, *values))
    print(
        "Split sizes: {}".format(
            json.dumps(
                {name: len(split_rows[name]) for name, _ in SPLITS},
                ensure_ascii=False,
            )
        )
    )
    print("MD5 leakage check: passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
