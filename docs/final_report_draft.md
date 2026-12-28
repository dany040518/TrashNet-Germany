# Final Evaluation Results and Model Performance Report

> **Status:** Draft pending user research & design integration and final sign-off.

## 1. Data Governance & Traceability
- **Catalog:** `merged_manifest.csv` v1.1.0 with **17,189** leak-free images mapped across five German waste streams (`BIOABFALL`, `GELBER_SACK`, `PAPIER`, `ALTGLAS`, `RESTMUELL`).
- **Splits (70/15/15):** 12,032 train / 2,579 validation / 2,578 test with zero MD5 hash overlaps across splits.
- **Class Imbalance:** Strong skew (`BIOABFALL` ~78.3% / 13,454 vs. `RESTMUELL` ~1.3% / 218). Training with `MobileNetV2` used **19,071** rows from the augmented training manifest; validation and test remained unaugmented.

## 2. Final Results & Error Analysis
- **Headline (`mobilenetv2_seed42_20261213_122138`):** Test Macro F1 = **0.8746** (vs. 0.80 target, **+0.0746**), best validation Macro F1 = **0.8808**, test accuracy = **97.52%** (`2,514 / 2,578`).
- **Classical Baseline Reference:** 0.675 test Macro F1 / 88.7% accuracy (36.4% lowest recall on `RESTMUELL`); side-by-side confusion-matrix parity remains pending if not yet exported on the exact same `n = 2,578` split.
- **Per-Class & Failure Modes:** `BIOABFALL` (0.9990 F1), `GELBER_SACK` (0.9118), `PAPIER` (0.9030), `ALTGLAS` (0.8516), `RESTMUELL` (0.7077, `n = 33`, ~3.03% per sample). `GELBER_SACK` acts as the main error sink (`PAPIER -> GELBER_SACK`: 12, `ALTGLAS -> GELBER_SACK`: 11, `RESTMUELL -> GELBER_SACK`: 8). See `docs/error_analysis.md`.

## 3. System and IoT Integration
- **Scope:** Software LED demo and report (not a hardware deployment).
- **Fallback & Schema:** Dual-gate `UNSURE` policy (`confidence < 0.70` or top-2 margin `< 0.15`), validated against `iot/message_schema.py` and rendered via `iot/led_simulator.py`.
- **Latency:** Recorded CUDA benchmark p95 = **9.15 ms** (100 samples, `docs/results/latency_benchmark.json`) vs. 500 ms target; does not by itself validate full capture-to-LED hardware latency.

## 4. User Research and Design
<!-- TODO: Insert user research findings, personas, usability results, and design decisions. -->

## 5. Limitations and Future Work
- Small minority-class support (`RESTMUELL` `n = 33` in test) creates high recall variance.
- Cluttered or cropped `TACO` samples remain harder than centered single-object photos.
- Future work: expand minority and ambiguous samples, tune `UNSURE` thresholds on real camera feeds, and run end-to-end capture-to-LED timing tests.

## 6. Final Review and Submission
- Pending final cross-check once the user research/design section and `README.md` visuals are merged.
