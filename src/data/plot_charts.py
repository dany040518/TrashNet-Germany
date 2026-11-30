import json
from pathlib import Path
from collections import Counter
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# Paleta oficial de canecas de reciclaje en Alemania (Mülltrennung)
GERMAN_BIN_COLORS = {
    "BIOABFALL": "#6D4C41",    # Marrón (Braune Biotonne)
    "PAPIER": "#1D4ED8",       # Azul (Blaue Papiertonne)
    "GELBER_SACK": "#EAB308",  # Amarillo (Gelber Sack / Gelbe Tonne)
    "RESTMUELL": "#374151",    # Gris oscuro (Restmülltonne)
    "ALTGLAS": "#15803D",      # Verde botella (Altglascontainer)
}

GERMAN_BIN_SHORT_LABELS = {
    "BIOABFALL": "Bioabfall\n(Organic)",
    "PAPIER": "Papier\n(Paper)",
    "GELBER_SACK": "Gelber Sack\n(Packaging)",
    "RESTMUELL": "Restmüll\n(Residual)",
    "ALTGLAS": "Altglas\n(Glass)",
}

SOURCE_COLORS = {
    "kaggle": "#558B2F",    # Verde oliva
    "trashnet": "#00796B",  # Verde azulado (Teal)
    "taco": "#2E7D32",      # Verde bosque
}


def apply_vertical_tufte_style(ax):
    """Estilo limpio para barras verticales: sin bordes extra, grilla horizontal tenue y eje Y formateado."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#9CA3AF")
    ax.spines["bottom"].set_color("#9CA3AF")
    ax.yaxis.grid(True, linestyle="--", alpha=0.35, color="#9CA3AF", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", rotation=0, labelsize=9.5, colors="#1F2937")
    ax.tick_params(axis="y", labelsize=9.5, colors="#1F2937")
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_ylabel("Number of Images", fontsize=10, fontweight="bold", color="#374151", labelpad=8)


def plot_post_mapping_distribution(manifest_path="data/processed/merged_manifest.csv",
                                   out_path="docs/images/post_mapping_class_distribution.png"):
    """Cuadrícula 2x2 de gráficos de barras verticales normales (Small Multiples)."""
    df = pd.read_csv(manifest_path)
    total = len(df)

    class_counts = df["german_class"].value_counts()
    ordered_classes = class_counts.index.tolist()
    total_vals = class_counts.values.tolist()
    ir = max(total_vals) / min(total_vals) if total_vals and min(total_vals) > 0 else 0
    x_labels = [GERMAN_BIN_SHORT_LABELS.get(c, c) for c in ordered_classes]

    # Proporción áurea ~1.55 (15.5 x 10.0) en cuadrícula 2x2
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=300)
    plt.subplots_adjust(wspace=0.22, hspace=0.36)

    # Panel [0, 0]: Total Unificado (colores oficiales de canecas alemanas)
    ax0 = axes[0, 0]
    colors_total = [GERMAN_BIN_COLORS.get(c, "#2E7D32") for c in ordered_classes]
    bars0 = ax0.bar(x_labels, total_vals, color=colors_total, width=0.52, zorder=3)
    apply_vertical_tufte_style(ax0)
    ax0.set_title(f"A. Total Unified Dataset (N = {total:,} | IR = {ir:.1f}x)",
                  fontsize=11.5, fontweight="bold", loc="left", pad=12, color="#111827")
    max0 = max(total_vals)
    ax0.set_ylim(0, max0 * 1.18)
    for bar, val in zip(bars0, total_vals):
        pct = (val / total) * 100
        ax0.text(
            bar.get_x() + bar.get_width() / 2,
            val + max0 * 0.02,
            f"{val:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#1F2937",
        )

    # Paneles [0, 1], [1, 0], [1, 1]: Desglose vertical por dataset fuente
    source_panels = [
        (axes[0, 1], "kaggle", "B. Kaggle Waste Source"),
        (axes[1, 0], "trashnet", "C. TrashNet Source"),
        (axes[1, 1], "taco", "D. TACO Source (COCO Crops)"),
    ]

    for ax, src_key, panel_title in source_panels:
        sub = df[df["source_dataset"] == src_key]
        src_total = len(sub)
        counts_s = [int((sub["german_class"] == c).sum()) for c in ordered_classes]
        bars_s = ax.bar(x_labels, counts_s, color=SOURCE_COLORS[src_key], width=0.52, zorder=3)
        apply_vertical_tufte_style(ax)
        ax.set_title(f"{panel_title} (n = {src_total:,})",
                     fontsize=11.5, fontweight="bold", loc="left", pad=12, color="#111827")
        max_s = max(counts_s) if max(counts_s) > 0 else 1
        ax.set_ylim(0, max_s * 1.20)
        for bar, val, tot_c in zip(bars_s, counts_s, total_vals):
            share_bin = (val / tot_c * 100) if tot_c > 0 else 0
            label_txt = f"{val:,}\n({share_bin:.0f}%)" if val > 0 else "0"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + max_s * 0.022,
                label_txt,
                ha="center",
                va="bottom",
                fontsize=8.8,
                color="#1F2937",
            )

    fig.suptitle(
        "German Recycling Stream Distribution & Source Breakdown (Mapping v1.1.0)",
        fontsize=14,
        fontweight="bold",
        y=0.97,
        color="#111827",
    )
    fig.text(
        0.5, 0.01,
        "Note: Classes are ordered descending by total dataset frequency. Percentages in panels B–D indicate each source's share within that German bin.",
        ha="center", fontsize=9, style="italic", color="#4B5563"
    )

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.3, facecolor="white")
    plt.close(fig)
    print(f"Saved 2x2 vertical bar chart: {out_path}")


if __name__ == "__main__":
    plot_post_mapping_distribution()
