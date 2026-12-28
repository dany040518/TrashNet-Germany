# Error Pattern Analysis — MobileNetV2 (EDM-83 / EDM-85)

- **Run:** `mobilenetv2_seed42_20261213_122138` (best epoch: 6, seed 42)
- **Test set:** 2578 leak-free images (0 MD5 overlap across train/val/test)
- **Headline metrics:** Accuracy = **97.52%** | Macro F1 = **0.8746**

![MobileNetV2 Test Confusion Matrix](images/mobilenetv2_confusion_matrix_test.png)

## 1. Per-Class Test Performance
| Class | Support | Precision | Recall | F1-Score | Top Confusion |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `GELBER_SACK` | 295 | 0.8954 | 0.9288 | 0.9118 | ALTGLAS (10) |
| `PAPIER` | 154 | 0.9310 | 0.8766 | 0.9030 | GELBER_SACK (12) |
| `RESTMUELL` | 33 | 0.7188 | 0.6970 | 0.7077 | GELBER_SACK (8) |
| `BIOABFALL` | 2018 | 0.9990 | 0.9990 | 0.9990 | GELBER_SACK (1) |
| `ALTGLAS` | 78 | 0.8571 | 0.8462 | 0.8516 | GELBER_SACK (11) |

## 2. Most Frequent Confusion Pairs
- **PAPIER → GELBER_SACK:** 12 cases
- **ALTGLAS → GELBER_SACK:** 11 cases
- **GELBER_SACK → ALTGLAS:** 10 cases
- **RESTMUELL → GELBER_SACK:** 8 cases
- **GELBER_SACK → PAPIER:** 7 cases
- **PAPIER → RESTMUELL:** 5 cases

## 3. Key Diagnostic Observations
- **Severe class imbalance drives error asymmetry:** `BIOABFALL` dominates the dataset (~78.3% overall, 2,018 test images) and achieves near-perfect separation (2,016/2,018 correct). `RESTMUELL` has the smallest support (33 test images) and the lowest recall (69.7%).
- **`GELBER_SACK` acts as the main error sink:** The majority of misclassifications from `PAPIER` (12), `ALTGLAS` (11), and `RESTMUELL` (8) are predicted as `GELBER_SACK`, consistent with visual overlap across packaging, transparent/reflective items, and cluttered scenes.
- **Hard domain cases (TACO crops):** In the inference demo (`src/models/predict.py`), cropped multi-object TACO samples (`RESTMUELL` and `ALTGLAS`) were misclassified as `GELBER_SACK` with high confidence, illustrating that small cluttered crops are harder than centered single-object photos.
- **Operational safeguard:** Low-confidence or narrow-margin predictions are routed to `UNSURE` by the fallback policy rather than forcing an incorrect bin assignment.

#### 4. Target Comparison & Statistical Sensitivity (EDM-84)
* **Macro F1 vs. target:** `0.8746` test Macro F1 vs. `0.80` project target (**+0.0746**).
* **Small-support caveat:** `RESTMUELL` has only `33` test samples (~1 shift ≈ 3.03% recall), so per-class recall on minority streams carries higher variance than `BIOABFALL` (`n = 2,018`).
* **Dataset scope note:** Keep the leak-free catalog total (**17,189** images; `BIOABFALL` ~78.3%, `RESTMUELL` ~1.3%) distinct from augmented training manifest row counts used during `MobileNetV2` training.

#### 5. Focused Error Breakdown & Baseline Parity (EDM-83 / EDM-85)
* **Baseline parity:** Include the classical ML baseline confusion matrix/metrics on the exact same `n = 2,578` test split once exported; do not backfill missing cells.
* **Composite packaging:** Multi-material wrappers (e.g., foil/plastic laminates or paper-lined cartons) shift toward `GELBER_SACK` or `PAPIER`.
* **Transparent plastic vs. glass:** Clear PET and `ALTGLAS` share specular highlights and bottle silhouettes, driving `ALTGLAS` ↔ `GELBER_SACK` confusion.
* **Soiled/contaminated paper:** Grease or food residue reduces `PAPIER` recall and pushes borderline cases toward `GELBER_SACK` or `RESTMUELL`.

#### 6. Visual Gallery Placeholder (EDM-86)
* *Pending gallery artifact:* Link the annotated misclassification grid here once generated (prioritizing `PAPIER → GELBER_SACK`, `ALTGLAS → GELBER_SACK`, and `RESTMUELL → GELBER_SACK`).

#### 7. Prioritized Recommendations (EDM-87)
* **Data:** Collect additional `RESTMUELL` and `ALTGLAS` samples and audit cluttered/cropped `TACO` backgrounds.
* **Calibration & fallback:** Tune confidence and top-2 margin thresholds for `UNSURE` routing on ambiguous/soiled items.
* **Scope & hardware:** Keep edge/IoT claims tied to measured latency budgets and documented fallback behavior.
