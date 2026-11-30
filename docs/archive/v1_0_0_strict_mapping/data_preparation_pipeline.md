# Data preparation pipeline (EDM-48, EDM-50, EDM-51, EDM-54)

The completed pipeline applies the versioned German-stream mapping, creates
the merged dataset and leakage-checked split manifests, computes
training-only class weights, and generates capped training augmentations.
Run each stage from the repository root after installing `requirements.txt`
and placing the source datasets under `data/raw/` as described in
[`data/README.md`](../data/README.md):

```bash
python3 src/data/eda_profiler.py
python3 src/data/merge_datasets.py
python3 src/data/split_dataset.py
python3 src/data/imbalance_mitigation.py
python3 src/data/augment.py
```

The EDA figures and the augmentation sample grid in `docs/images/` are the
generated deliverable figures referenced below.

## Mapping and merged manifest

`src/data/merge_datasets.py` applies
[`config/label_mapping.json`](../config/label_mapping.json). It verifies
readable images, filters exact duplicates by MD5, and excludes labels that are
ambiguous or outside the five target classes. TACO processing selects the
largest mapped COCO bounding box per photograph (stable annotation-ID and
category tie-break), clips it to image bounds, and writes an object crop.
`bbox_used` preserves the annotation box; an image without a mapped TACO
annotation is excluded.

The resulting `data/processed/merged_manifest.csv` contains **15,016
unambiguous images**: 674 TACO, 890 TrashNet, and 13,452 Kaggle. The final
class distribution and applied label rationale are in
[`imbalance_report.md`](imbalance_report.md) and
[`label_mapping_rules.md`](label_mapping_rules.md).

## Preprocessing and leakage-safe splits

`src/data/preprocess.py` converts grayscale, palette, and alpha images to RGB
(transparent pixels are composited onto white), resizes to 224×224 with
bilinear interpolation, and returns float32 CHW data normalized with
ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation
`[0.229, 0.224, 0.225]`. The default resize stretches to the target shape;
`resize_mode="letterbox"` preserves aspect ratio and fills unused pixels with
the ImageNet mean color. `denormalize_image()` reverses normalization for
visualization. This implementation uses Pillow and NumPy, without
`torchvision`.

`src/data/split_dataset.py` creates stratified 70/15/15 train, validation, and
test manifests with `RANDOM_SEED = 42`. Rows sharing an MD5 remain in one
split; conflicting class labels for identical MD5s cause an error. The
pairwise leakage check completed successfully:

| Manifest | Rows |
|---|---:|
| `train_manifest.csv` | 10,510 |
| `val_manifest.csv` | 2,254 |
| `test_manifest.csv` | 2,252 |
| **Total** | **15,016** |

**MD5 leakage check: passed.** The percentages are approximate where small
per-class integer counts require deterministic largest-remainder rounding.

## Class weights and training-only augmentation

`src/data/imbalance_mitigation.py` computes inverse-frequency and
effective-number weights from the verified training manifest only. It
generates a separate `train_augmented_manifest.csv` and deterministic image
variants, capped at three variants per original. The result contains **13,780
training images** (10,510 original training images and 3,270 augmented
variants). Validation and test rows are never used as augmentation inputs.
Classes with fewer samples are capped by the number of available originals;
the largest class remains at its original 9,420 training examples.

`src/data/augment.py` builds the visual sample grid from the training
manifest. It applies random resized crop (area scale 0.8–1.0), rotation
within ±20°, horizontal flip with probability 0.5, and brightness, contrast,
and saturation jitter. Evaluation transforms are deterministic and do not
augment. The deliverable grid is linked directly here:

![Training-only augmentation examples](images/augmentation_grid.png)

The machine-readable weights are in
[`data/processed/class_weights.json`](../data/processed/class_weights.json);
class distribution, exact weight values, and final per-class training counts
are in [`imbalance_report.md`](imbalance_report.md).
