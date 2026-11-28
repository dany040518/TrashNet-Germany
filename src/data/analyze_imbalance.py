#!/usr/bin/env python3
"""Summarize mapped class distribution and generate an imbalance report."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "data" / "processed" / "merged_manifest.csv"
DEFAULT_MAPPING = ROOT / "config" / "label_mapping.json"
DEFAULT_REPORT = ROOT / "docs" / "imbalance_report.md"
DEFAULT_PLOT = ROOT / "docs" / "images" / "post_mapping_class_distribution.png"
SOURCES = ("taco", "trashnet", "kaggle")
EXPECTED_COLUMNS = {
    "image_id",
    "filepath",
    "source_dataset",
    "original_label",
    "german_class",
    "width",
    "height",
    "bbox_used",
    "md5_hash",
}


def load_manifest(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError("Merged manifest does not exist: {}".format(path))
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or not EXPECTED_COLUMNS.issubset(
            set(reader.fieldnames)
        ):
            raise ValueError(
                "Manifest is missing required columns: {}".format(
                    sorted(EXPECTED_COLUMNS - set(reader.fieldnames or []))
                )
            )
        return list(reader)


def calculate_distribution(
    rows: Sequence[Dict[str, str]], classes: Sequence[str]
) -> Dict[str, object]:
    totals = Counter()
    by_source = {
        source: Counter()
        for source in SOURCES
    }
    for row in rows:
        target = row["german_class"]
        source = row["source_dataset"].casefold()
        if target not in classes:
            raise ValueError("Unknown German class in manifest: {}".format(target))
        if source not in by_source:
            raise ValueError("Unknown source dataset in manifest: {}".format(source))
        totals[target] += 1
        by_source[source][target] += 1

    total = sum(totals.values())
    counts = {label: totals[label] for label in classes}
    minimum = min(counts.values()) if counts else 0
    maximum = max(counts.values()) if counts else 0
    ir: Optional[float] = (
        float(maximum) / minimum if minimum > 0 else None
    )
    percentages = {
        label: (100.0 * counts[label] / total if total else 0.0)
        for label in classes
    }
    sources = {
        source: {label: by_source[source][label] for label in classes}
        for source in SOURCES
    }
    return {
        "total": total,
        "counts": counts,
        "percentages": percentages,
        "by_source": sources,
        "imbalance_ratio": ir,
        "minimum_count": minimum,
        "maximum_count": maximum,
    }


def save_plot(distribution: Dict[str, object], classes: Sequence[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = distribution["counts"]
    by_source = distribution["by_source"]
    figure, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    x_positions = list(range(len(classes)))
    colors = {"taco": "#4472C4", "trashnet": "#ED7D31", "kaggle": "#70AD47"}

    axes[0].bar(x_positions, [counts[label] for label in classes], color="#4472C4")
    axes[0].set_xticks(x_positions, classes, rotation=35, ha="right")
    axes[0].set_ylabel("Images")
    axes[0].set_title("Mapped examples by German class")

    bottom = [0] * len(classes)
    for source in SOURCES:
        values = [by_source[source][label] for label in classes]
        axes[1].bar(
            x_positions,
            values,
            bottom=bottom,
            label=source,
            color=colors[source],
        )
        bottom = [previous + value for previous, value in zip(bottom, values)]
    axes[1].set_xticks(x_positions, classes, rotation=35, ha="right")
    axes[1].set_ylabel("Images")
    axes[1].set_title("Source contribution by German class")
    axes[1].legend(title="Source dataset")

    if distribution["total"] == 0:
        for axis in axes:
            axis.text(
                0.5,
                0.5,
                "No mapped records available",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("Post-mapping class distribution", fontsize=15)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def build_report(
    distribution: Dict[str, object],
    classes: Sequence[str],
    manifest_path: Path,
) -> str:
    counts = distribution["counts"]
    percentages = distribution["percentages"]
    by_source = distribution["by_source"]
    total = distribution["total"]
    ir = distribution["imbalance_ratio"]
    header = (
        "| German class | Count | Share (%) | TACO | TrashNet | Kaggle |\n"
        "|---|---:|---:|---:|---:|---:|\n"
    )
    table_rows = "".join(
        "| `{}` | {} | {:.2f} | {} | {} | {} |\n".format(
            label,
            counts[label],
            percentages[label],
            by_source["taco"][label],
            by_source["trashnet"][label],
            by_source["kaggle"][label],
        )
        for label in classes
    )
    source_totals = {
        source: sum(by_source[source].values()) for source in SOURCES
    }
    try:
        manifest_name = manifest_path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        manifest_name = manifest_path.as_posix()
    bio_count = counts.get("BIOABFALL", 0)
    if total == 0:
        diagnosis = (
            "The local manifest is empty, so the empirical imbalance ratio and "
            "BIOABFALL scarcity cannot be estimated from examples. BIOABFALL has "
            "0 mapped records (0.00% of the current manifest); this reflects "
            "missing local data, not a measured upstream class prevalence."
        )
        ir_text = "undefined (no observations; the minimum class count is zero)"
        bio_text = "Not quantifiable until mapped records are available."
    elif ir is None:
        diagnosis = (
            "At least one target class has no mapped records. The imbalance ratio "
            "is undefined (division by zero), and the missing class needs new "
            "labelled data rather than oversampling."
        )
        ir_text = "undefined (at least one class count is zero)"
        bio_text = (
            "{} records ({:.2f}%); target absence cannot be corrected by "
            "oversampling when the class has no seed examples."
        ).format(bio_count, percentages["BIOABFALL"])
    else:
        diagnosis = (
            "All five classes have examples. The largest-to-smallest class count "
            "ratio is {:.3f}; assess per-source and per-group splits before "
            "choosing a training-only mitigation target."
        ).format(ir)
        ir_text = "{:.3f}".format(ir)
        max_count = distribution["maximum_count"]
        bio_text = (
            "{} records ({:.2f}%); {:.2f}% of the largest class count."
        ).format(
            bio_count,
            percentages["BIOABFALL"],
            (100.0 * bio_count / max_count if max_count else 0.0),
        )

    return (
        "# Post-mapping class distribution and imbalance\n\n"
        "Generated from `{}` by `python3 src/data/analyze_imbalance.py`.\n"
        "Mapping decisions are defined in [`label_mapping_rules.md`](label_mapping_rules.md); "
        "only `MAP` labels enter this manifest.\n\n"
        "## Distribution\n\n"
        "Total mapped images: **{}**. The IR is defined as "
        "`N_max / N_min` over the five target classes; it is undefined when "
        "`N_min = 0`.\n\n"
        "{}{}"
        "\nSource totals: TACO **{}**, TrashNet **{}**, Kaggle **{}**.\n\n"
        "![Post-mapping German class distribution](images/post_mapping_class_distribution.png)\n\n"
        "## Imbalance diagnosis\n\n"
        "- **Imbalance ratio:** {}\n"
        "- **BIOABFALL:** {}\n"
        "- **Assessment:** {}\n\n"
        "A zero count is a data-coverage gap, not a valid basis for a finite IR. "
        "Class weights cannot create missing visual examples. Any oversampling "
        "or augmentation must be applied only after a leakage-safe train/validation/test "
        "split and only to training records; see the mitigation section added by "
        "`src/data/imbalance_mitigation.py`.\n"
    ).format(
        manifest_name,
        total,
        header,
        table_rows,
        source_totals["taco"],
        source_totals["trashnet"],
        source_totals["kaggle"],
        ir_text,
        bio_text,
        diagnosis,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze mapped German-class distribution and imbalance."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--plot", type=Path, default=DEFAULT_PLOT)
    args = parser.parse_args(argv)

    with args.mapping.open(encoding="utf-8") as source:
        mapping = json.load(source)
    classes = mapping["german_classes"]
    rows = load_manifest(args.manifest)
    distribution = calculate_distribution(rows, classes)
    save_plot(distribution, classes, args.plot)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        build_report(distribution, classes, args.manifest), encoding="utf-8"
    )
    print("Mapped image count: {}".format(distribution["total"]))
    print(
        "Class counts: {}".format(
            json.dumps(distribution["counts"], ensure_ascii=False)
        )
    )
    print(
        "Class percentages: {}".format(
            json.dumps(
                {
                    label: round(value, 4)
                    for label, value in distribution["percentages"].items()
                },
                ensure_ascii=False,
            )
        )
    )
    print(
        "Source totals: {}".format(
            json.dumps(
                {
                    source: sum(values.values())
                    for source, values in distribution["by_source"].items()
                },
                ensure_ascii=False,
            )
        )
    )
    print("Imbalance ratio: {}".format(distribution["imbalance_ratio"]))
    print("Report: {}".format(args.report))
    print("Plot: {}".format(args.plot))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
