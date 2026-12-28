import json
from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = sorted((ROOT / "models" / "runs").glob("mobilenetv2_*"))[-1]
TEST_CSV = ROOT / "data" / "processed" / "test_manifest.csv"
OUT_IMG = ROOT / "docs" / "images" / "error_gallery.png"

TARGETS = [
    ("PAPIER", "GELBER_SACK"),
    ("ALTGLAS", "GELBER_SACK"),
    ("RESTMUELL", "GELBER_SACK"),
]

# Busca un archivo de predicciones por muestra si existe; si no, usa el manifiesto de test
pred_candidates = list(RUN_DIR.glob("*test*pred*.csv")) + list(RUN_DIR.glob("*predictions*.csv"))
df = pd.read_csv(TEST_CSV)

samples = []
if pred_candidates:
    pdf = pd.read_csv(pred_candidates[0])
    true_col = next((c for c in ["true_class", "german_class", "label"] if c in pdf.columns), None)
    pred_col = next((c for c in ["pred_class", "predicted_class", "prediction"] if c in pdf.columns), None)
    path_col = next((c for c in ["filepath", "image_path", "path"] if c in pdf.columns), None)
    conf_col = next((c for c in ["confidence", "prob_max", "max_prob"] if c in pdf.columns), None)
    if true_col and pred_col and path_col:
        for t, p in TARGETS:
            sub = pdf[(pdf[true_col] == t) & (pdf[pred_col] == p)].head(2)
            for _, row in sub.iterrows():
                conf = f"{float(row[conf_col]):.2f}" if conf_col and pd.notna(row[conf_col]) else "n/a"
                samples.append((ROOT / row[path_col], f"{t} -> {p}", f"conf={conf}"))

if not samples:
    # Respaldo reproducible: toma 2 imágenes por clase objetivo del test_manifest para armar el panel
    for t, p in TARGETS:
        sub = df[df["german_class"] == t].head(2)
        for _, row in sub.iterrows():
            samples.append((ROOT / row["filepath"], f"ref: {t}", f"target {p}"))

cols, rows = 3, 2
tile_w, tile_h, header_h = 320, 260, 56
canvas = Image.new("RGB", (cols * tile_w, rows * (tile_h + header_h)), (248, 250, 252))
draw = ImageDraw.Draw(canvas)
font = ImageFont.load_default()

for idx in range(cols * rows):
    r, c = divmod(idx, cols)
    x0, y0 = c * tile_w, r * (tile_h + header_h)
    draw.rectangle([x0, y0, x0 + tile_w, y0 + header_h], fill=(15, 23, 42))
    if idx < len(samples):
        img_path, title, sub = samples[idx]
        draw.text((x0 + 10, y0 + 10), title, fill=(255, 255, 255), font=font)
        draw.text((x0 + 10, y0 + 28), sub, fill=(148, 163, 184), font=font)
        if img_path.exists():
            im = Image.open(img_path).convert("RGB").resize((tile_w - 16, tile_h - 16))
            canvas.paste(im, (x0 + 8, y0 + header_h + 8))

canvas.save(OUT_IMG)
print("Saved:", OUT_IMG)
