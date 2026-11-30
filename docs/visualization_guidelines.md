# Project Data Visualization Guidelines (Tufte Aesthetics)

All charts generated in `src/` and `notebooks/` for **Smart German Waste Classifier** must comply with these mandatory rules:

1. **Vertical vs. Horizontal Bar Orientation (Zero Diagonal Labels):**
   - **Default to Vertical Bar Charts (`ax.bar`)** whenever there are **$\le 6$ categories** with short horizontal labels (such as the 5 German recycling bins), ensuring explicit vertical Y-axis labels (`Number of Images`, `F1-Score`, etc.) and `rotation=0` on the X-axis.
   - **Switch to Horizontal Bar Charts (`ax.barh`)** only when there are **$> 6$ categories** or long class names (such as the 60 raw TACO categories) so labels remain 100% horizontal and readable without tilting.
2. **No Stacked Bar Charts (`bottom=` / `left=`):** Never stack categories on top of each other. Use **2×2 Vertical Small Multiples**, **Grouped Vertical Bars**, or **Annotated Heatmaps** so every bar starts from a true zero baseline.
3. **Strict Descending Order:** Categorical distributions must always be ordered from highest to lowest frequency (`largest on left/top`).
4. **No Pie Charts, Donut Charts, or 3D Effects:** Area and angle comparisons distort perception (*Lie Factor != 1*).
5. **Domain-Aligned & Linear Color Palettes:**
   - German Bins: `BIOABFALL` (`#6D4C41` Brown), `PAPIER` (`#1D4ED8` Blue), `GELBER_SACK` (`#EAB308` Yellow), `RESTMUELL` (`#374151` Dark Grey), `ALTGLAS` (`#15803D` Green).
   - Continuous scales (e.g., confusion matrices, heatmaps): Use single-hue linear brightness/saturation gradients; never use rainbow colormaps (`jet`, `hsv`).
6. **High Data-Ink Ratio & Clean Margins:** Remove top and right spines, use subtle dashed gridlines (`alpha <= 0.35`), place direct numeric labels above bars, maintain an aspect ratio close to `1.6` (golden ratio), and export with `bbox_inches="tight", pad_inches=0.3` at `300 DPI`.
