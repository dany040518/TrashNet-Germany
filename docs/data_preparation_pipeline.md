# Data preparation pipeline (EDM-48, EDM-54)

Run from the repository root after installing `requirements.txt` and
downloading the sources using [`data/README.md`](../data/README.md):

```bash
python3 src/data/merge_datasets.py && \
python3 src/data/split_dataset.py && \
python3 src/data/imbalance_mitigation.py && \
python3 src/data/augment.py
```

The pipeline is restartable and preserves source files. It writes the mapped
manifest, class-stratified split manifests, train-only mitigation artifacts,
and the augmentation sample grid. `data/raw/`, generated image variants, and
the derived `train_augmented_manifest.csv` are ignored by Git; the merged
manifest, three split manifests, and class-weight JSON are versioned.

## 3.2 Mapping and merged manifest

`src/data/merge_datasets.py` applies the versioned rules in
[`config/label_mapping.json`](../config/label_mapping.json). It verifies images,
filters corrupt files and exact MD5 duplicates, and excludes duplicate groups
reported in the EDA audit. Unknown labels default to `DROP`; only mapping
entries marked `MAP` enter `data/processed/merged_manifest.csv`.

For TACO, the merger selects the largest mapped COCO bounding box in each
photograph (stable annotation-ID/category tie-break), clips it to image bounds,
and writes an object crop. `bbox_used` records the COCO box. This avoids
assigning a scene-level label to several objects. Ambiguous multi-object
scenes without mapped annotations are omitted.

## 3.1.1 Preprocessing

`src/data/preprocess.py` converts grayscale, palette, and alpha images to RGB
(transparent pixels are composited onto white), resizes to 224×224 with
bilinear interpolation, and returns float32 CHW data normalized with ImageNet
mean `[0.485, 0.456, 0.406]` and standard deviation
`[0.229, 0.224, 0.225]`. The default bilinear resize stretches to the target
shape. Pass `resize_mode="letterbox"` to preserve aspect ratio and fill unused
pixels with the ImageNet mean color. `denormalize_image()` reverses the
normalization for visualization. This implementation uses Pillow and NumPy
directly; it does not require `torchvision`.

## 3.1.2 Splits and leakage control

`src/data/split_dataset.py` writes `train_manifest.csv`, `val_manifest.csv`,
and `test_manifest.csv` at 70/15/15 with `RANDOM_SEED = 42`, stratified by
German class. Rows sharing an MD5 are kept in the same split; identical MD5s
with conflicting class labels cause a clear error. A pairwise MD5 intersection
check runs before files are written. For a class with fewer than three unique
images, all three splits cannot contain that class; the script warns rather
than inventing records. Small-class allocations use deterministic
largest-remainder rounding, so exact percentages are only possible when the
integer class counts permit them.

## 3.2.4 Weights and minority handling

`src/data/imbalance_mitigation.py` computes inverse-frequency weights
`N / (K × N_c)` and effective-number weights from the verified training
manifest. It uses `train_manifest.csv` only when that file has a `split` column
containing exclusively `train`/`training`. It refuses to oversample data that
contains validation or test rows. A class with no seed examples receives a
null weight and cannot be augmented into existence.

The mitigation script writes a separate `train_augmented_manifest.csv` and
deterministic image variants for minority classes, capped per original image.
Only rows from the training partition are used. `augment.py` prefers that
oversampled training manifest when it exists; otherwise it uses the regular
training manifest. Effective-number weights above 1.0 activate an extra
photometric jitter, and `BIOABFALL` receives that extra jitter explicitly.
Validation and test use `get_eval_transforms()` only.

## 3.1.3 Training-only augmentation and sample grid

`get_train_transforms()` applies a random resized crop with area scale 0.8–1.0,
rotation in ±20°, horizontal flip with probability 0.5, and brightness,
contrast, and saturation jitter. `get_eval_transforms()` is deterministic and
does not apply augmentation. The sample grid at
[`docs/images/augmentation_grid.png`](images/augmentation_grid.png) shows one
training original and four seeded transformations for each German class. If a
class has no local training example, its row is explicitly marked as empty;
the grid is not a claim that such examples exist.

The current checkout has no raw dataset images, so the generated manifests are
empty and the grid contains placeholders. Download data and rerun the command
above before treating class counts, weights, or augmentation examples as
empirical results.
