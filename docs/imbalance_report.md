# Final mapped class distribution and imbalance

The completed distribution is computed from
[`data/processed/merged_manifest.csv`](../data/processed/merged_manifest.csv)
after applying the rules in [`label_mapping_rules.md`](label_mapping_rules.md).
The manifest contains 15,016 mapped images from the three sources.

## Distribution

| German class | Count | Share | TACO | TrashNet | Kaggle |
|---|---:|---:|---:|---:|---:|
| `BIOABFALL` | 13,457 | 89.62% | 5 | 0 | 13,452 |
| `PAPIER` | 952 | 6.34% | 62 | 890 | 0 |
| `GELBER_SACK` | 372 | 2.48% | 372 | 0 | 0 |
| `RESTMUELL` | 163 | 1.09% | 163 | 0 | 0 |
| `ALTGLAS` | 72 | 0.48% | 72 | 0 | 0 |
| **Total** | **15,016** | **100.01%*** | **674** | **890** | **13,452** |

*Displayed shares are independently rounded to two decimal places.

![Final post-mapping German class distribution](images/post_mapping_class_distribution.png)

The imbalance ratio is `N_max / N_min = 13,457 / 72 = 186.90`. `BIOABFALL`
dominates because the Kaggle `O` source class contributes 13,452 examples and
is used as a broad organic proxy. This source-label limitation is documented
in the mapping rules; the distribution does not imply that every image is
accepted in every municipality's bio-waste collection.

## Training weights

The weights in
[`data/processed/class_weights.json`](../data/processed/class_weights.json)
were calculated from the verified 10,510-row training split, not from
validation or test data. Inverse-frequency weights use
`N / (K × N_c)`; effective-number weights use beta `0.999` and are normalized
to mean 1 across classes.

| Class | Train count | Inverse-frequency weight | Effective-number weight |
|---|---:|---:|---:|
| `GELBER_SACK` | 260 | 8.0846153846 | 0.5869219775 |
| `PAPIER` | 666 | 3.1561561562 | 0.2763784971 |
| `RESTMUELL` | 114 | 18.4385964912 | 1.2471478041 |
| `BIOABFALL` | 9,420 | 0.2231422505 | 0.1344445729 |
| `ALTGLAS` | 50 | 42.0400000000 | 2.7551071484 |

## Train-only oversampling and augmentation

The original training split contains 10,510 images. Deterministic
train-only oversampling adds 3,270 augmented variants, producing **13,780
training images**. No validation or test rows are included in this operation.
The cap of three generated variants per original bounds each minority class;
the largest class remains unchanged.

| Class | Original train rows | Final train rows |
|---|---:|---:|
| `GELBER_SACK` | 260 | 1,040 |
| `PAPIER` | 666 | 2,664 |
| `RESTMUELL` | 114 | 456 |
| `BIOABFALL` | 9,420 | 9,420 |
| `ALTGLAS` | 50 | 200 |
| **Total** | **10,510** | **13,780** |

The augmentation examples are shown in
[`augmentation_grid.png`](images/augmentation_grid.png). Validation and test
data remain unchanged and use deterministic evaluation transforms.
