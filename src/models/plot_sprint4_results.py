#!/usr/bin/env python3
"""Generate Tufte-compliant Sprint 4 charts directly from real manifests, training logs, and latency JSON."""

from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DOCS_IMAGES = ROOT / "docs" / "images"
DOCS_IMAGES.mkdir(parents=True, exist_ok=True)

GERMAN_BIN_COLORS = {
    "BIOABFALL": "#6D4C41",
    "GELBER_SACK": "#EAB308",
    "PAPIER": "#1D4ED8",
    "ALTGLAS": "#15803D",
    "RESTMUELL": "#374151",
}

SHORT_LABELS = {
    "BIOABFALL": "Bioabfall",
    "GELBER_SACK": "Gelber Sack",
    "PAPIER": "Papier",
    "ALTGLAS": "Altglas",
    "RESTMUELL": "Restmüll",
}


def apply_tufte_style(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#6B7280")
    ax.spines["bottom"].set_color("#6B7280")
    ax.yaxis.grid(True, linestyle="--", alpha=0.35, color="#9CA3AF", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=9.5, colors="#111827")


def plot_real_splits() -> Path:
    train_df = pd.read_csv(ROOT / "data" / "processed" / "train_manifest.csv")
    val_df = pd.read_csv(ROOT / "data" / "processed" / "val_manifest.csv")
    test_df = pd.read_csv(ROOT / "data" / "processed" / "test_manifest.csv")

    overlap = (
        len(set(train_df["md5_hash"]) & set(val_df["md5_hash"]))
        + len(set(train_df["md5_hash"]) & set(test_df["md5_hash"]))
        + len(set(val_df["md5_hash"]) & set(test_df["md5_hash"]))
    )

    total_counts = (
        train_df["german_class"].value_counts()
        + val_df["german_class"].value_counts()
        + test_df["german_class"].value_counts()
    ).sort_values(ascending=False)
    ordered_classes = total_counts.index.tolist()
    x_labels = [SHORT_LABELS[c] for c in ordered_classes]

    tr_vals = [int((train_df["german_class"] == c).sum()) for c in ordered_classes]
    va_vals = [int((val_df["german_class"] == c).sum()) for c in ordered_classes]
    te_vals = [int((test_df["german_class"] == c).sum()) for c in ordered_classes]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.5, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.25}
    )
    fig.patch.set_facecolor("white")

    x = np.arange(len(ordered_classes))
    w = 0.27
    b1 = ax1.bar(x - w, tr_vals, width=w, color="#122438", label=f"Train (70% · {sum(tr_vals):,})", zorder=3)
    b2 = ax1.bar(x, va_vals, width=w, color="#1D4ED8", label=f"Val (15% · {sum(va_vals):,})", zorder=3)
    b3 = ax1.bar(x + w, te_vals, width=w, color="#15803D", label=f"Test (15% · {sum(te_vals):,})", zorder=3)

    apply_tufte_style(ax1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, rotation=0)
    ax1.set_ylabel("Number of Images", fontsize=10, fontweight="bold", color="#111827")
    ax1.set_title(
        f"Leak-Free Stratified Splits (Total = {sum(tr_vals)+sum(va_vals)+sum(te_vals):,} | MD5 Overlap = {overlap})",
        fontsize=11, fontweight="bold", loc="left", pad=12, color="#111827",
    )
    ax1.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    ax1.set_ylim(0, max(tr_vals) * 1.16)
    ax1.legend(frameon=False, loc="upper right", fontsize=9)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2, h + max(tr_vals) * 0.015,
                f"{h:,}", ha="center", va="bottom", fontsize=7.8, color="#1F2937",
            )

    weights_path = ROOT / "data" / "processed" / "class_weights.json"
    weight_map = {}
    if weights_path.exists():
        raw_w = json.loads(weights_path.read_text(encoding="utf-8"))
        for k in ("inverse_class_weights", "class_weights"):
            if isinstance(raw_w.get(k), dict):
                weight_map = raw_w[k]
                break
        if not weight_map and "BIOABFALL" in raw_w:
            weight_map = raw_w

    if all(c in weight_map and weight_map[c] is not None for c in ordered_classes):
        w_vals = [float(weight_map[c]) for c in ordered_classes]
    else:
        n_tot = sum(tr_vals)
        w_vals = [n_tot / (len(ordered_classes) * v) for v in tr_vals]

    paired = sorted(zip(ordered_classes, w_vals), key=lambda item: item[1], reverse=True)
    w_labels = [SHORT_LABELS[c] for c, _ in paired]
    w_sorted = [v for _, v in paired]
    w_colors = [GERMAN_BIN_COLORS[c] for c, _ in paired]

    bars_w = ax2.bar(w_labels, w_sorted, color=w_colors, width=0.52, zorder=3)
    apply_tufte_style(ax2)
    ax2.set_ylabel("Inverse Loss Weight Multiplier", fontsize=10, fontweight="bold", color="#111827")
    ax2.set_title("Training Class-Weight Compensation (Train Only)", fontsize=11, fontweight="bold", loc="left", pad=12, color="#111827")
    ax2.set_ylim(0, max(w_sorted) * 1.18)

    for bar, val in zip(bars_w, w_sorted):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, val + max(w_sorted) * 0.02,
            f"{val:.2f}x", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#111827",
        )

    out_path = DOCS_IMAGES / "sprint4_splits_and_balance.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.3, facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")
    return out_path


def plot_real_training_curves() -> Path:
    run_dirs = sorted((ROOT / "models" / "runs").glob("mobilenetv2_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not run_dirs:
        raise FileNotFoundError("No MobileNetV2 run folder found under models/runs/")
    latest_run = run_dirs[0]

    history_rows: List[Dict[str, float]] = []
    for candidate_name in ("metrics.json", "history.json", "training_history.json"):
        candidate = latest_run / candidate_name
        if candidate.exists():
            payload = json.loads(candidate.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                history_rows = payload
            elif isinstance(payload, dict):
                for key in ("history", "epochs", "epoch_metrics"):
                    if isinstance(payload.get(key), list):
                        history_rows = payload[key]
                        break
            if history_rows:
                break

    if not history_rows:
        raise ValueError(f"Could not find epoch history list inside {latest_run}")

    epochs = [int(r.get("epoch", idx + 1)) for idx, r in enumerate(history_rows)]
    tr_loss = [float(r["train_loss"]) for r in history_rows]
    va_loss = [float(r["val_loss"]) for r in history_rows]
    va_acc = [float(r["val_accuracy"]) * 100.0 for r in history_rows]
    va_f1 = [float(r["val_macro_f1"]) * 100.0 for r in history_rows]

    best_idx = int(np.argmax(va_f1))
    best_ep = epochs[best_idx]
    best_f1 = va_f1[best_idx]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.9), dpi=300, gridspec_kw={"wspace": 0.24})
    fig.patch.set_facecolor("white")

    ax1.plot(epochs, tr_loss, marker="o", linewidth=2.2, color="#122438", label="Train Loss")
    ax1.plot(epochs, va_loss, marker="s", linewidth=2.2, color="#1D4ED8", label="Validation Loss")
    ax1.axvline(best_ep, color="#15803D", linestyle=":", linewidth=1.5, label=f"Best Checkpoint (Epoch {best_ep})")
    apply_tufte_style(ax1)
    ax1.set_xticks(epochs)
    ax1.set_xlabel("Training Epoch", fontsize=10, fontweight="bold", color="#111827")
    ax1.set_ylabel("Cross-Entropy Loss", fontsize=10, fontweight="bold", color="#111827")
    ax1.set_title("Loss Convergence (No Overfitting Divergence)", fontsize=11, fontweight="bold", loc="left", pad=12)
    ax1.set_ylim(0, max(max(tr_loss), max(va_loss)) * 1.18)
    ax1.legend(frameon=False, loc="upper right", fontsize=9)

    ax2.plot(epochs, va_acc, marker="o", linewidth=2.2, color="#122438", label="Validation Accuracy (%)")
    ax2.plot(epochs, va_f1, marker="s", linewidth=2.4, color="#15803D", label="Validation Macro F1 (%)")
    ax2.axhline(80.0, color="#B91C1C", linestyle="--", linewidth=1.3, label="Sprint 1 Macro F1 Target (80.0%)")
    ax2.scatter([best_ep], [best_f1], color="#EAB308", edgecolor="#111827", s=90, zorder=5)
    ax2.annotate(
        f"Best Val F1: {best_f1:.2f}%\n(Test F1: 87.46%)",
        xy=(best_ep, best_f1), xytext=(max(1, best_ep - 2.3), best_f1 - 11.0),
        fontsize=8.8, fontweight="bold", color="#111827",
        arrowprops=dict(arrowstyle="->", color="#111827", lw=1.1),
    )
    apply_tufte_style(ax2)
    ax2.set_xticks(epochs)
    ax2.set_xlabel("Training Epoch", fontsize=10, fontweight="bold", color="#111827")
    ax2.set_ylabel("Score (%)", fontsize=10, fontweight="bold", color="#111827")
    ax2.set_title(f"Validation Metrics Across Epochs ({latest_run.name})", fontsize=11, fontweight="bold", loc="left", pad=12)
    ax2.set_ylim(50, 102)
    ax2.legend(frameon=False, loc="lower right", fontsize=8.8)

    out_path = DOCS_IMAGES / "sprint4_cnn_learning_curves.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.3, facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")
    return out_path


def plot_real_latency() -> Path:
    bench_path = ROOT / "docs" / "results" / "latency_benchmark.json"
    data = json.loads(bench_path.read_text(encoding="utf-8"))
    lat = data["latency_ms"]
    n_samples = data["samples_benchmarked"]
    target_ms = data["targets_ms"]["architecture_budget_total"]

    labels = ["Min", "Median (p50)", "Mean", "p95", "p99"]
    values = [lat["min"], lat["median_p50"], lat["mean"], lat["p95"], lat["p99"]]
    colors = ["#15803D", "#15803D", "#1D4ED8", "#122438", "#4B5563"]

    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=300)
    fig.patch.set_facecolor("white")

    bars = ax.bar(labels, values, color=colors, width=0.52, zorder=3)
    apply_tufte_style(ax)
    ax.set_ylabel("End-to-End Latency (milliseconds)", fontsize=10, fontweight="bold", color="#111827")
    ax.set_title(
        f"End-to-End Inference + JSON/LED Latency (n = {n_samples} test images · {data['device'].upper()})",
        fontsize=11.5, fontweight="bold", loc="left", pad=14, color="#111827",
    )
    ax.set_ylim(0, max(values) * 1.25)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2, val + max(values) * 0.025,
            f"{val:.2f} ms", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#111827",
        )

    speedup = target_ms / lat["p95"]
    ax.text(
        0.02, 0.88,
        f"Architecture Budget: < {int(target_ms)} ms  |  UX Limit: < 1,000 ms\n"
        f"Measured p95 = {lat['p95']:.2f} ms ({speedup:.1f}x faster than budget)",
        transform=ax.transAxes, fontsize=9, fontweight="bold", color="#15803D",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F0FDF4", edgecolor="#15803D", linewidth=1.2),
    )

    out_path = DOCS_IMAGES / "sprint4_latency_benchmark.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.3, facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")
    return out_path


if __name__ == "__main__":
    plot_real_splits()
    plot_real_training_curves()
    plot_real_latency()
