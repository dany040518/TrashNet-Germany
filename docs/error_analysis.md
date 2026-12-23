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

