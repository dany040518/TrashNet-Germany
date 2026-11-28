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
