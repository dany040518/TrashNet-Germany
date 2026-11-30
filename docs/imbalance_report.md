# Active v1.1.0 class distribution and imbalance

The active statistics below are computed from
[`data/processed/merged_manifest.csv`](../data/processed/merged_manifest.csv)
and the split manifests. The mapping methodology and archived comparison are
documented in [`label_mapping_rules.md`](label_mapping_rules.md).

## Mapped distribution

The active manifest contains **17,189 images**: 1,433 TACO, 2,304 TrashNet,
and 13,452 Kaggle.

| German class | Count | Share | TACO | TrashNet | Kaggle |
|---|---:|---:|---:|---:|---:|
| `BIOABFALL` | 13,454 | 78.27% | 2 | 0 | 13,452 |
| `GELBER_SACK` | 1,969 | 11.46% | 1,152 | 817 | 0 |
| `PAPIER` | 1,026 | 5.97% | 136 | 890 | 0 |
| `ALTGLAS` | 522 | 3.04% | 57 | 465 | 0 |
| `RESTMUELL` | 218 | 1.27% | 86 | 132 | 0 |
| **Total** | **17,189** | **100.01%*** | **1,433** | **2,304** | **13,452** |

*Shares are independently rounded to two decimal places.

![Active v1.1.0 post-mapping class distribution](images/post_mapping_class_distribution.png)

The imbalance ratio is `N_max / N_min = 13,454 / 218 = 61.72`. `BIOABFALL`
remains the largest class, almost entirely from Kaggle's broad `O` category.
The reduced ratio relative to v1.0.0 results from the additional
TACO/TrashNet labels in v1.1.0, especially packaging and TrashNet residual
proxies; it does not remove source-label limitations.

## Split manifests and training weights

The stratified split counts are:

| Manifest | Rows | `GELBER_SACK` | `PAPIER` | `RESTMUELL` | `BIOABFALL` | `ALTGLAS` |
|---|---:|---:|---:|---:|---:|---:|
| Train | 12,032 | 1,378 | 718 | 152 | 9,418 | 366 |
| Validation | 2,579 | 296 | 154 | 33 | 2,018 | 78 |
| Test | 2,578 | 295 | 154 | 33 | 2,018 | 78 |
| **Total** | **17,189** | **1,969** | **1,026** | **218** | **13,454** | **522** |

The active `class_weights.json` is version `1.1.0` and uses only the verified
12,032-row training manifest. Inverse-frequency weights use
`N / (K × N_c)`; effective-number weights use beta `0.999` and are normalized
to mean 1 over the five classes.

| Class | Train count | Inverse-frequency weight | Effective-number weight |
|---|---:|---:|---:|
| `GELBER_SACK` | 1,378 | 1.7462989840 | 0.4566012906 |
| `PAPIER` | 718 | 3.3515320334 | 0.6665637495 |
| `RESTMUELL` | 152 | 15.8315789474 | 2.4212270710 |
| `BIOABFALL` | 9,418 | 0.2555107241 | 0.3416071812 |
| `ALTGLAS` | 366 | 6.5748633880 | 1.1140007077 |

Weights compensate for the observed training frequencies; they cannot correct
the semantic noise introduced by broad material-level source labels.

## Archived v1.0.0 vs. active v1.1.0

| Metric | v1.0.0 archived | v1.1.0 active |
|---|---:|---:|
| `BIOABFALL` | 13,457 (89.62%) | 13,454 (78.27%) |
| `GELBER_SACK` | 372 (2.48%) | 1,969 (11.46%) |
| `PAPIER` | 952 (6.34%) | 1,026 (5.97%) |
| `ALTGLAS` | 72 (0.48%) | 522 (3.04%) |
| `RESTMUELL` | 163 (1.09%) | 218 (1.27%) |
| **Merged total** | **15,016** | **17,189** |
| **Imbalance ratio** | **186.90** | **61.72** |
| Train / validation / test | 10,510 / 2,254 / 2,252 | 12,032 / 2,579 / 2,578 |

The v1.0.0 values are preserved in
[`data/archive/v1_0_0_strict_mapping/`](../data/archive/v1_0_0_strict_mapping/).
The active v1.1.0 figures above use only files in `data/processed/`.
