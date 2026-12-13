"""OpenCV fallback for the baseline comparison.

The canonical implementation is :mod:`src.models.train_baselines`, which uses
scikit-learn. On some managed Windows machines, Smart App Control blocks the
unsigned compiled extensions shipped inside the scikit-learn wheels. This
script reproduces the same protocol with OpenCV's ``ml`` module, which is
already a project dependency, so the baselines can still be measured.

Supported models: majority-class dummy, cosine kNN, linear SVM, RBF SVM and a
random forest. Metrics, splits and outputs match the scikit-learn script.

Run from the repository root::

    python -m src.models.train_baselines_opencv \
        --features data/processed/trashnet_features.npz \
        --reports-dir reports
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.features.build_features import BIN_MAP

FEATURE_SETS = {
    "colour": ("X_color",),
    "hog": ("X_hog",),
    "colour+hog": ("X_color", "X_hog"),
}


def stratified_split(
    labels: np.ndarray, test_size: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce an 80/20 stratified train/test split with NumPy only."""
    generator = np.random.default_rng(seed)
    test_indices: list[int] = []
    train_indices: list[int] = []
    for label in np.unique(labels):
        indices = generator.permutation(np.flatnonzero(labels == label))
        n_test = max(1, int(round(len(indices) * test_size)))
        test_indices.extend(indices[:n_test])
        train_indices.extend(indices[n_test:])
    return (
        np.sort(np.asarray(train_indices)),
        np.sort(np.asarray(test_indices)),
    )


def stratified_folds(labels: np.ndarray, folds: int, seed: int) -> list[np.ndarray]:
    """Return fold assignments that keep the class ratio in every fold."""
    generator = np.random.default_rng(seed)
    assignment = np.empty(len(labels), dtype=np.int64)
    for label in np.unique(labels):
        indices = generator.permutation(np.flatnonzero(labels == label))
        assignment[indices] = np.arange(len(indices)) % folds
    return [np.flatnonzero(assignment == fold) for fold in range(folds)]


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int
) -> dict[str, object]:
    """Accuracy, macro F1, per-class recall and the confusion matrix."""
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(confusion, (y_true, y_pred), 1)

    recalls = []
    f1_scores = []
    for label in range(n_classes):
        true_positive = confusion[label, label]
        support = confusion[label].sum()
        predicted = confusion[:, label].sum()
        recall = true_positive / support if support else 0.0
        precision = true_positive / predicted if predicted else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        recalls.append(recall)
        f1_scores.append(f1)

    return {
        "accuracy": float(np.trace(confusion) / confusion.sum()),
        "macro_f1": float(np.mean(f1_scores)),
        "per_class_recall": np.asarray(recalls),
        "confusion": confusion,
    }


def standardise(
    x_train: np.ndarray, x_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale == 0.0] = 1.0
    return (
        np.ascontiguousarray((x_train - mean) / scale, dtype=np.float32),
        np.ascontiguousarray((x_test - mean) / scale, dtype=np.float32),
    )


def cosine_knn_predict(
    x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, k: int = 5
) -> np.ndarray:
    """kNN with cosine similarity and distance-weighted voting."""
    train_norm = np.linalg.norm(x_train, axis=1, keepdims=True)
    test_norm = np.linalg.norm(x_test, axis=1, keepdims=True)
    similarities = (x_test / np.maximum(test_norm, 1e-8)) @ (
        x_train / np.maximum(train_norm, 1e-8)
    ).T

    neighbours = np.argpartition(-similarities, k - 1, axis=1)[:, :k]
    predictions = np.empty(len(x_test), dtype=np.int64)
    for row, indices in enumerate(neighbours):
        weights = similarities[row, indices]
        labels = y_train[indices]
        votes = np.bincount(labels, weights=weights, minlength=y_train.max() + 1)
        predictions[row] = int(np.argmax(votes))
    return predictions


def balanced_weights(labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Class weights inversely proportional to class frequency."""
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    return (len(labels) / (n_classes * counts)).astype(np.float32)


def train_svm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    kernel: int,
    c_value: float,
    gamma: float,
    class_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    model = cv2.ml.SVM_create()
    model.setType(cv2.ml.SVM_C_SVC)
    model.setKernel(kernel)
    model.setC(c_value)
    model.setGamma(gamma)
    if class_weights is not None:
        model.setClassWeights(np.ascontiguousarray(class_weights, dtype=np.float32))
    model.setTermCriteria(
        (
            cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS,
            5000,
            1e-4,
        )
    )
    started = time.perf_counter()
    model.train(x_train, cv2.ml.ROW_SAMPLE, y_train)
    elapsed = time.perf_counter() - started
    _, prediction = model.predict(x_test)
    return prediction.ravel().astype(np.int64), elapsed


def train_random_forest(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    n_trees: int,
    seed: int,
) -> tuple[np.ndarray, float]:
    model = cv2.ml.RTrees_create()
    model.setTermCriteria(
        (
            cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS,
            n_trees,
            0.0,
        )
    )
    model.setActiveVarCount(max(1, int(np.sqrt(x_train.shape[1]))))
    model.setMaxDepth(25)
    model.setMinSampleCount(2)
    model.setCalculateVarImportance(False)
    model.setUseSurrogates(False)
    model.setCVFolds(0)
    cv2.setRNGSeed(seed)
    started = time.perf_counter()
    model.train(x_train, cv2.ml.ROW_SAMPLE, y_train)
    elapsed = time.perf_counter() - started
    _, prediction = model.predict(x_test)
    return prediction.ravel().astype(np.int64), elapsed


def format_float(value: float) -> str:
    return f"{value:.3f}"


def markdown_table(frame: pd.DataFrame) -> str:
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
    )
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--target", choices=("material", "bin"), default="material")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trees", type=int, default=200)
    args = parser.parse_args()

    with np.load(args.features, allow_pickle=False) as data:
        arrays = {key: data[key] for key in ("X_color", "X_hog")}
        labels = data["y"].astype(np.int32)
        classes = [str(name) for name in data["classes"]]
        paths = data["paths"]
        metadata = json.loads(str(data["metadata"]))

    if args.target == "bin":
        missing = [name for name in classes if name not in BIN_MAP]
        if missing:
            raise ValueError(f"no bin mapping for classes: {missing}")
        material_names = np.asarray(classes)[labels]
        classes = sorted({BIN_MAP[name] for name in classes})
        lookup = {name: index for index, name in enumerate(classes)}
        labels = np.asarray(
            [lookup[BIN_MAP[name]] for name in material_names], dtype=np.int32
        )

    n_classes = len(classes)
    train_index, test_index = stratified_split(labels, args.test_size, args.seed)
    folds = stratified_folds(labels[train_index], args.folds, args.seed)

    rows: list[dict[str, object]] = []
    predictions: dict[tuple[str, str], np.ndarray] = {}
    for feature_set, keys in FEATURE_SETS.items():
        matrix = np.ascontiguousarray(
            np.hstack([arrays[key] for key in keys]), dtype=np.float32
        )
        x_train, x_test = matrix[train_index], matrix[test_index]
        y_train, y_test = labels[train_index], labels[test_index]
        scaled_train, scaled_test = standardise(x_train, x_test)
        gamma = 1.0 / max(1, matrix.shape[1])

        def evaluate(
            name: str,
            fit_predict: Callable[
                [np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, float]
            ],
        ) -> None:
            fold_f1_scores = []
            fold_accuracies = []
            for fold in folds:
                # ``fold`` indexes the training split, not the full matrix.
                fold_train = np.setdiff1d(np.arange(len(train_index)), fold)
                fold_test = fold
                y_fold_pred, _ = fit_predict(
                    x_train[fold_train], y_train[fold_train], x_train[fold_test]
                )
                fold_metrics = classification_metrics(
                    y_train[fold_test], y_fold_pred, n_classes
                )
                fold_f1_scores.append(fold_metrics["macro_f1"])
                fold_accuracies.append(fold_metrics["accuracy"])

            y_pred, train_seconds = fit_predict(x_train, y_train, x_test)
            metrics = classification_metrics(y_test, y_pred, n_classes)
            per_class_recall = metrics["per_class_recall"]
            rows.append(
                {
                    "feature_set": feature_set,
                    "model": name,
                    "n_features": matrix.shape[1],
                    "cv_macro_f1": float(np.mean(fold_f1_scores)),
                    "cv_macro_f1_std": float(np.std(fold_f1_scores)),
                    "cv_accuracy": float(np.mean(fold_accuracies)),
                    "test_macro_f1": metrics["macro_f1"],
                    "test_accuracy": metrics["accuracy"],
                    "min_class_recall": float(per_class_recall.min()),
                    **{
                        f"recall_{class_name}": float(value)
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

        majority = np.bincount(y_train, minlength=n_classes).argmax()

        def dummy_predict(
            train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray
        ) -> tuple[np.ndarray, float]:
            return np.full(len(test_x), majority, dtype=np.int64), 0.0

        def svm_predict(
            kernel: int, c_value: float
        ) -> Callable[
            [np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, float]
        ]:
            def fit_predict(
                train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray
            ) -> tuple[np.ndarray, float]:
                scaled_train, scaled_test = standardise(train_x, test_x)
                return train_svm(
                    scaled_train,
                    train_y,
                    scaled_test,
                    kernel,
                    c_value,
                    gamma,
                    class_weights=balanced_weights(train_y, n_classes),
                )

            return fit_predict

        evaluate("Dummy (majority class)", dummy_predict)
        evaluate(
            "kNN (k=5, cosine)",
            lambda a, b, c: (cosine_knn_predict(a, b, c, k=5), 0.0),
        )
        evaluate("Linear SVM", svm_predict(cv2.ml.SVM_LINEAR, 0.01))
        evaluate("RBF SVM", svm_predict(cv2.ml.SVM_RBF, 10.0))
        evaluate(
            f"Random forest ({args.trees})",
            lambda a, b, c: train_random_forest(
                a, b, c, n_trees=args.trees, seed=args.seed
            ),
        )

    results = pd.DataFrame(rows).sort_values(
        ["cv_macro_f1", "test_macro_f1"], ascending=False
    )
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.reports_dir / "baseline_results.csv", index=False)

    best = results.iloc[0]
    best_predictions = predictions[
        (str(best["feature_set"]), str(best["model"]))
    ]
    figure_dir = args.reports_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    slug = str(best["feature_set"]).replace("+", "_") + "_" + str(
        best["model"]
    ).split(" ")[0].lower()
    figure_path = figure_dir / f"confusion_matrix_{slug}.png"

    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(confusion, (labels[test_index], best_predictions), 1)
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(confusion, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(n_classes),
        yticks=np.arange(n_classes),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="True class",
        xlabel="Predicted class",
        title=f"{best['feature_set']}, {best['model']}",
    )
    axis.tick_params(axis="x", rotation=45)
    for row in range(n_classes):
        for column in range(n_classes):
            axis.text(
                column,
                row,
                str(confusion[row, column]),
                ha="center",
                va="center",
                color="white" if confusion[row, column] > confusion.max() / 2 else "black",
            )
    figure.tight_layout()
    figure.savefig(figure_path, dpi=150)
    plt.close(figure)

    pd.DataFrame(
        {
            "path": paths[test_index],
            "true": [classes[label] for label in labels[test_index]],
            "predicted": [classes[label] for label in best_predictions],
        }
    ).to_csv(args.reports_dir / "baseline_test_predictions.csv", index=False)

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
        class_name: int((labels == index).sum())
        for index, class_name in enumerate(classes)
    }
    report_lines = [
        "# Traditional-ML baseline results",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        f"> Backend: OpenCV {cv2.__version__} `ml` (fallback). The canonical "
        "scikit-learn script is `src/models/train_baselines.py`; it produces the "
        "same protocol on machines where scikit-learn's compiled extensions are "
        "allowed.",
        "",
        "## Data",
        "",
        f"- Source feature cache: `{args.features.as_posix()}`",
        f"- Target: `{args.target}` ({n_classes} classes)",
        f"- Images: {len(labels)}",
        f"- Held-out test set: {len(test_index)} images "
        f"({int(args.test_size * 100)}%, stratified, seed {args.seed})",
        "",
        "| Class | Images |",
        "|---|---:|",
    ]
    report_lines += [
        f"| {name} | {count} |" for name, count in class_counts.items()
    ]
    report_lines += [
        "",
        "## Protocol",
        "",
        f"- {args.folds}-fold stratified cross-validation on the training split; "
        "the test split is used once, after model fitting.",
        "- SVMs standardise features with the training-fold mean and standard "
        "deviation; kNN and the random forest use the raw normalised vectors.",
        "- Hyper-parameters are fixed, not tuned: these are baselines, not the "
        "final models.",
        "- Primary metric: macro F1 (all classes weighted equally).",
        "- kNN uses cosine similarity with distance-weighted votes (k=5).",
        f"- The random forest uses {args.trees} trees, depth <= 25, "
        "sqrt(features) per split; OpenCV does not expose class weights, so the "
        "imbalance is not corrected there.",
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
        f"`{best['feature_set']}` + `{best['model']}` "
        f"(CV macro F1 {best['cv_macro_f1']:.3f}, "
        f"test macro F1 {best['test_macro_f1']:.3f}):",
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
        "- Fixed hyper-parameters keep the comparison fair but leave performance "
        "on the table; tune only inside cross-validation.",
    ]
    (args.reports_dir / "baseline_results.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    print(f"\nSaved table:  {args.reports_dir / 'baseline_results.csv'}")
    print(f"Saved report: {args.reports_dir / 'baseline_results.md'}")
    print(f"Saved figure: {figure_path}")


if __name__ == "__main__":
    main()
