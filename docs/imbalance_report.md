# Post-mapping class distribution and imbalance

Generated from `data/processed/merged_manifest.csv` by `python3 src/data/analyze_imbalance.py`.
Mapping decisions are defined in [`label_mapping_rules.md`](label_mapping_rules.md); only `MAP` labels enter this manifest.

## Distribution

Total mapped images: **17189**. The IR is defined as `N_max / N_min` over the five target classes; it is undefined when `N_min = 0`.

| German class | Count | Share (%) | TACO | TrashNet | Kaggle |
|---|---:|---:|---:|---:|---:|
| `GELBER_SACK` | 1969 | 11.46 | 1152 | 817 | 0 |
| `PAPIER` | 1026 | 5.97 | 136 | 890 | 0 |
| `RESTMUELL` | 218 | 1.27 | 86 | 132 | 0 |
| `BIOABFALL` | 13454 | 78.27 | 2 | 0 | 13452 |
| `ALTGLAS` | 522 | 3.04 | 57 | 465 | 0 |

Source totals: TACO **1433**, TrashNet **2304**, Kaggle **13452**.

![Post-mapping German class distribution](images/post_mapping_class_distribution.png)

## Imbalance diagnosis

- **Imbalance ratio:** 61.716
- **BIOABFALL:** 13454 records (78.27%); 100.00% of the largest class count.
- **Assessment:** All five classes have examples. The largest-to-smallest class count ratio is 61.716; assess per-source and per-group splits before choosing a training-only mitigation target.

A zero count is a data-coverage gap, not a valid basis for a finite IR. Class weights cannot create missing visual examples. Any oversampling or augmentation must be applied only after a leakage-safe train/validation/test split and only to training records; see the mitigation section added by `src/data/imbalance_mitigation.py`.

<!-- IMBALANCE MITIGATION START -->

## Mitigation: weights and train-only augmentation

Class-weight formulas and machine-readable values are in `data/processed/class_weights.json`.

| Class | Train/manifest count | Inverse-frequency weight | Effective-number weight |
|---|---:|---:|---:|
| `GELBER_SACK` | 1378 | 1.746299 | 0.456601 |
| `PAPIER` | 718 | 3.351532 | 0.666564 |
| `RESTMUELL` | 152 | 15.831579 | 2.421227 |
| `BIOABFALL` | 9418 | 0.255511 | 0.341607 |
| `ALTGLAS` | 366 | 6.574863 | 1.114001 |


Training-only input: `data/processed/train_manifest.csv` (verified `split=train`). Requested target was `ceil(largest_train_class × 0.500)`, capped so each original contributes at most 3 augmented variants. Generated 7039 variants; final training counts: `{"GELBER_SACK": 4709, "PAPIER": 2872, "RESTMUELL": 608, "BIOABFALL": 9418, "ALTGLAS": 1464}`. Classes with no seed examples: `[]`.

Effective-number weighting uses `E_n = (1 - beta^n) / (1 - beta)` and raw weight `(1 - beta) / (1 - beta^n)` with beta `0.999000`; weights are normalized to mean 1 over classes with samples. Inverse-frequency weights use `N / (K × N_c)`. A class with zero examples receives no weight (`null`); acquire/review examples rather than fabricating a class by duplication. Weights are marked train-only only when calculated from the verified training manifest. If calculated from the unsplit merged manifest, they are provisional and must be recomputed after splitting. The augmentation output, when generated, is a separate `train_augmented_manifest.csv`; image variants use deterministic flips, small rotations, brightness, contrast, or color changes, with no change to validation/test data.
<!-- IMBALANCE MITIGATION END -->
