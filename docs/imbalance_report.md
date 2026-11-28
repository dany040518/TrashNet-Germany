# Post-mapping class distribution and imbalance

Generated from `data/processed/merged_manifest.csv` by `python3 src/data/analyze_imbalance.py`.
Mapping decisions are defined in [`label_mapping_rules.md`](label_mapping_rules.md); only `MAP` labels enter this manifest.

## Distribution

Total mapped images: **0**. The IR is defined as `N_max / N_min` over the five target classes; it is undefined when `N_min = 0`.

| German class | Count | Share (%) | TACO | TrashNet | Kaggle |
|---|---:|---:|---:|---:|---:|
| `GELBER_SACK` | 0 | 0.00 | 0 | 0 | 0 |
| `PAPIER` | 0 | 0.00 | 0 | 0 | 0 |
| `RESTMUELL` | 0 | 0.00 | 0 | 0 | 0 |
| `BIOABFALL` | 0 | 0.00 | 0 | 0 | 0 |
| `ALTGLAS` | 0 | 0.00 | 0 | 0 | 0 |

Source totals: TACO **0**, TrashNet **0**, Kaggle **0**.

![Post-mapping German class distribution](images/post_mapping_class_distribution.png)

## Imbalance diagnosis

- **Imbalance ratio:** undefined (no observations; the minimum class count is zero)
- **BIOABFALL:** Not quantifiable until mapped records are available.
- **Assessment:** The local manifest is empty, so the empirical imbalance ratio and BIOABFALL scarcity cannot be estimated from examples. BIOABFALL has 0 mapped records (0.00% of the current manifest); this reflects missing local data, not a measured upstream class prevalence.

A zero count is a data-coverage gap, not a valid basis for a finite IR. Class weights cannot create missing visual examples. Any oversampling or augmentation must be applied only after a leakage-safe train/validation/test split and only to training records; see the mitigation section added by `src/data/imbalance_mitigation.py`.

<!-- IMBALANCE MITIGATION START -->

## Mitigation: weights and train-only augmentation

Class-weight formulas and machine-readable values are in `data/processed/class_weights.json`.

| Class | Train/manifest count | Inverse-frequency weight | Effective-number weight |
|---|---:|---:|---:|
| `GELBER_SACK` | 0 | not estimable | not estimable |
| `PAPIER` | 0 | not estimable | not estimable |
| `RESTMUELL` | 0 | not estimable | not estimable |
| `BIOABFALL` | 0 | not estimable | not estimable |
| `ALTGLAS` | 0 | not estimable | not estimable |


Training-only input: `data/processed/train_manifest.csv` (verified `split=train`). Requested target was `ceil(largest_train_class × 0.500)`, capped so each original contributes at most 3 augmented variants. Generated 0 variants; final training counts: `{"GELBER_SACK": 0, "PAPIER": 0, "RESTMUELL": 0, "BIOABFALL": 0, "ALTGLAS": 0}`. Classes with no seed examples: `["GELBER_SACK", "PAPIER", "RESTMUELL", "BIOABFALL", "ALTGLAS"]`.

Effective-number weighting uses `E_n = (1 - beta^n) / (1 - beta)` and raw weight `(1 - beta) / (1 - beta^n)` with beta `0.999000`; weights are normalized to mean 1 over classes with samples. Inverse-frequency weights use `N / (K × N_c)`. A class with zero examples receives no weight (`null`); acquire/review examples rather than fabricating a class by duplication. Weights are marked train-only only when calculated from the verified training manifest. If calculated from the unsplit merged manifest, they are provisional and must be recomputed after splitting. The augmentation output, when generated, is a separate `train_augmented_manifest.csv`; image variants use deterministic flips, small rotations, brightness, contrast, or color changes, with no change to validation/test data.
<!-- IMBALANCE MITIGATION END -->
