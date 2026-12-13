"""Train and evaluate traditional-ML baselines on cached image features.

Reads the ``.npz`` file produced by :mod:`src.features.build_features`, builds
three feature sets (colour, HOG, colour + HOG), and compares several classifiers
with a stratified train/test split and stratified k-fold cross-validation on the
training portion. The held-out test set is used once, at the end.

Run from the repository root::

    python -m src.models.train_baselines \
        --features data/processed/trashnet_features.npz \
        --reports-dir reports
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from src.features.build_features import BIN_MAP

FEATURE_SETS = {
    "colour": ("X_color",),
    "hog": ("X_hog",),
    "colour+hog": ("X_color", "X_hog"),
}


def make_estimators(seed: int) -> dict[str, object]:
    """Fresh, untuned estimators that cover different decision boundaries."""
    scaled = lambda classifier: Pipeline(
        [("scaler", StandardScaler()), ("classifier", classifier)]
    )
    return {
        "Dummy (majority class)": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": scaled(
            LogisticRegression(
                C=1.0,
                max_iter=3000,
                class_weight="balanced",
                n_jobs=-1,
                random_state=seed,
            )
        ),
        "Linear SVM": scaled(
            LinearSVC(
                C=0.01,
                dual="auto",
                class_weight="balanced",
                max_iter=20000,
                random_state=seed,
            )
        ),
        "RBF SVM": scaled(
            SVC(
                C=10.0,
                gamma="scale",
                class_weight="balanced",
                cache_size=1000,
                random_state=seed,
            )
        ),
        # Colour histograms are already L1-normalised and HOG blocks L2-normalised,
        # so cosine distance works on the raw vectors without standardisation.
        "kNN (k=5, cosine)": KNeighborsClassifier(
            n_neighbors=5, weights="distance", metric="cosine", n_jobs=-1
        ),
        "Extra trees (300)": ExtraTreesClassifier(
            n_estimators=300,
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed,
        ),
    }


def load_features(path: Path) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, dict]:
    """Load a feature cache and its metadata."""
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in ("X_color", "X_hog")}
        labels = data["y"]
        classes = data["classes"]
        paths = data["paths"]
        metadata = json.loads(str(data["metadata"]))
    return (
        arrays,
        labels,
        classes,
        {"paths": paths, **metadata},
    )


def remap_to_bins(
    labels: np.ndarray, classes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Collapse material classes into German disposal streams."""
    missing = [name for name in classes if name not in BIN_MAP]
    if missing:
        raise ValueError(f"no bin mapping for classes: {missing}")
    bin_names = sorted({BIN_MAP[str(name)] for name in classes})
    lookup = {name: index for index, name in enumerate(bin_names)}
    mapped = np.asarray(
        [lookup[BIN_MAP[str(classes[label])]] for label in labels], dtype=np.int64
    )
    return mapped, np.asarray(bin_names)


def format_float(value: float) -> str:
    return f"{value:.3f}"


def markdown_table(frame: pd.DataFrame) -> str:
    """Render a small DataFrame as a GitHub-flavoured Markdown table."""
    headers = list(frame.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for _, row in frame.iterrows():
        cells = [
            format_float(value) if isinstance(value, (float, np.floating)) else str(value)
            for value in row
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features",
        type=Path,
        default=Path("data/processed/trashnet_features.npz"),
        help="feature cache produced by src.features.build_features",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("reports"),
        help="directory for the results table, figure and predictions",
    )
    parser.add_argument(
        "--target",
        choices=("material", "bin"),
        default="material",
        help="predict TrashNet materials (6 classes) or German bins (4 classes)",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    arrays, labels, classes, metadata = load_features(args.features)
    if args.target == "bin":
        labels, classes = remap_to_bins(labels, classes)

    paths = metadata["paths"]
    indices = np.arange(len(labels))
    train_index, test_index = train_test_split(
        indices,
        test_size=args.test_size,
        stratify=labels,
        random_state=args.seed,
    )
    cross_validation = StratifiedKFold(
        n_splits=args.folds, shuffle=True, random_state=args.seed
    )

    rows: list[dict[str, object]] = []
    predictions: dict[tuple[str, str], np.ndarray] = {}
    for feature_set, keys in FEATURE_SETS.items():
        matrix = np.hstack([arrays[key] for key in keys]).astype(np.float32)
        x_train, x_test = matrix[train_index], matrix[test_index]
        y_train, y_test = labels[train_index], labels[test_index]

        for name, estimator in make_estimators(args.seed).items():
            scores = cross_validate(
                estimator,
                x_train,
                y_train,
                cv=cross_validation,
                scoring={"macro_f1": "f1_macro", "accuracy": "accuracy"},
                error_score="raise",
            )
            started = time.perf_counter()
            estimator.fit(x_train, y_train)
            train_seconds = time.perf_counter() - started
            y_pred = estimator.predict(x_test)

            per_class_recall = recall_score(
                y_test, y_pred, labels=np.arange(len(classes)), average=None
            )
            rows.append(
                {
                    "feature_set": feature_set,
                    "model": name,
                    "n_features": matrix.shape[1],
                    "cv_macro_f1": scores["test_macro_f1"].mean(),
                    "cv_macro_f1_std": scores["test_macro_f1"].std(),
                    "cv_accuracy": scores["test_accuracy"].mean(),
                    "test_macro_f1": f1_score(y_test, y_pred, average="macro"),
                    "test_accuracy": accuracy_score(y_test, y_pred),
                    "min_class_recall": per_class_recall.min(),
                    **{
                        f"recall_{class_name}": value
                        for class_name, value in zip(classes, per_class_recall)
                    },
                    "train_seconds": train_seconds,
                }
            )
            predictions[(feature_set, name)] = y_pred
            print(
                f"{feature_set:<11} {name:<24} "
                f"CV macro-F1={rows[-1]['cv_macro_f1']:.3f} "
                f"test macro-F1={rows[-1]['test_macro_f1']:.3f} "
                f"({train_seconds:.1f}s)"
            )

    results = pd.DataFrame(rows).sort_values(
        ["cv_macro_f1", "test_macro_f1"], ascending=False
    )
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.reports_dir / "baseline_results.csv", index=False)

    best_feature_set = str(results.iloc[0]["feature_set"])
    best_model = str(results.iloc[0]["model"])
    best_predictions = predictions[(best_feature_set, best_model)]

    figure_dir = args.reports_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    best_slug = (
        best_feature_set.replace("+", "_") + "_" + best_model.split(" ")[0].lower()
    )
    figure_path = figure_dir / f"confusion_matrix_{best_slug}.png"
    figure, axis = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        labels[test_index],
        best_predictions,
        display_labels=classes,
        cmap="Blues",
        values_format="d",
        ax=axis,
    )
    axis.set_title(f"{best_feature_set}, {best_model}")
    axis.tick_params(axis="x", rotation=45)
    figure.tight_layout()
    figure.savefig(figure_path, dpi=150)
    plt.close(figure)

    prediction_frame = pd.DataFrame(
        {
            "path": paths[test_index],
            "true": [classes[label] for label in labels[test_index]],
            "predicted": [classes[label] for label in best_predictions],
        }
    )
    prediction_frame.to_csv(
        args.reports_dir / "baseline_test_predictions.csv", index=False
    )

    table_columns = [
        "feature_set",
        "model",
        "n_features",
        "cv_macro_f1",
        "cv_macro_f1_std",
        "cv_accuracy",
        "test_macro_f1",
        "test_accuracy",
        "min_class_recall",
        "train_seconds",
    ]
    recall_columns = ["feature_set", "model"] + [
        f"recall_{class_name}" for class_name in classes
    ]
    class_counts = {
        str(class_name): int((labels == index).sum())
        for index, class_name in enumerate(classes)
    }
    report_lines = [
        "# Traditional-ML baseline results",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "## Data",
        "",
        f"- Source feature cache: `{args.features.as_posix()}`",
        f"- Target: `{args.target}` ({len(classes)} classes)",
        f"- Images: {len(labels)}",
        f"- Held-out test set: {len(test_index)} images "
        f"({int(args.test_size * 100)}%, stratified, seed {args.seed})",
        "",
        "| Class | Images |",
        "|---|---:|",
    ]
    report_lines += [f"| {name} | {count} |" for name, count in class_counts.items()]
    report_lines += [
        "",
        "## Protocol",
        "",
        f"- {args.folds}-fold stratified cross-validation on the training split; "
        "the test split is used once, after model fitting.",
        "- `StandardScaler` is fitted inside each CV fold for logistic regression "
        "and both SVMs.",
        "- kNN and extra trees use the raw, already-normalised colour/HOG vectors.",
        "- `class_weight='balanced'` is used for the classifiers that support it.",
        "- Hyper-parameters are fixed, not tuned: these are baselines, not the "
        "final models.",
        "- Primary metric: macro F1 (all classes weighted equally).",
        "",
        "## Features",
        "",
        f"- Colour: {metadata['color_dim']} dimensions "
        f"({metadata['color_bins']} bins per HSV channel, "
        f"{metadata['joint_bins']}x{metadata['joint_bins']} joint hue-saturation, "
        "9 colour moments; near-white background masked).",
        f"- HOG: {metadata['hog_dim']} dimensions "
        f"({metadata['image_size'][0]}x{metadata['image_size'][1]} grayscale, "
        f"{metadata['orientations']} orientations, "
        f"{metadata['cell_size']}x{metadata['cell_size']} cells, "
        f"{metadata['block_cells']}x{metadata['block_cells']} blocks, L2-Hys).",
        "",
        "## Results (sorted by cross-validated macro F1)",
        "",
        markdown_table(results[table_columns].round(3)),
        "",
        "## Per-class recall on the test set",
        "",
        markdown_table(results[recall_columns].round(3)),
        "",
        "## Best baseline confusion matrix",
        "",
        f"`{best_feature_set}` + `{best_model}` "
        f"(CV macro F1 {results.iloc[0]['cv_macro_f1']:.3f}, "
        f"test macro F1 {results.iloc[0]['test_macro_f1']:.3f}):",
        "",
        f"![Confusion matrix]({figure_path.relative_to(args.reports_dir).as_posix()})",
        "",
        "## Limitations to state in the report",
        "",
        "- TrashNet uses a controlled studio background, so these scores are an "
        "upper bound for real smartphone photos with clutter.",
        "- TrashNet has no Bioabfall class; `material` covers six materials and "
        "`bin` collapses them to four streams. A five-way German baseline needs "
        "the Kaggle organic class.",
        "- A random image split may overstate performance if near-duplicate photos "
        "of the same object exist; check perceptual hashes before publishing.",
        "- Fixed hyper-parameters keep the comparison fair but leave performance on "
        "the table; tune only inside cross-validation.",
    ]
    (args.reports_dir / "baseline_results.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    print(f"\nSaved table:  {args.reports_dir / 'baseline_results.csv'}")
    print(f"Saved report: {args.reports_dir / 'baseline_results.md'}")
    print(f"Saved figure: {figure_path}")


if __name__ == "__main__":
    main()
