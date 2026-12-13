# Data preparation pipeline: active mapping v1.1.0

The active pipeline applies
[`config/label_mapping.json`](../config/label_mapping.json) version `1.1.0`,
creates the merged manifest and leakage-checked split manifests, and computes
training-only class weights. The archived v1.0.0 mapping and results remain
under [`docs/archive/v1_0_0_strict_mapping/`](archive/v1_0_0_strict_mapping/)
and [`data/archive/v1_0_0_strict_mapping/`](../data/archive/v1_0_0_strict_mapping/).

Run the stages from the repository root after installing `requirements.txt`
and placing source datasets under `data/raw/` as described in
[`data/README.md`](../data/README.md):

```bash
python3 src/data/eda_profiler.py
python3 src/data/merge_datasets.py
python3 src/data/split_dataset.py
python3 src/data/imbalance_mitigation.py
python3 src/data/augment.py
```

## Mapping and active manifest

`src/data/merge_datasets.py` applies the explicit TACO category rules and
complete six-class TrashNet mapping. TACO multi-object photographs are
assigned using the largest mapped COCO bounding box, with annotation-ID and
category tie-breaks. The clipped crop is stored with `bbox_used`; images with
no mapped TACO annotation are excluded. Exact source categories, German
collection rationale, and the v1.0.0 methodology comparison are in
[`label_mapping_rules.md`](label_mapping_rules.md).

The active merged manifest contains **17,189 images**:

| Source | Images |
|---|---:|
| TACO | 1,433 |
| TrashNet | 2,304 |
| Kaggle | 13,452 |
| **Total** | **17,189** |

This is 2,173 more examples than the archived v1.0.0 manifest (15,016):
TACO contributes 759 additional examples, TrashNet 1,414, and Kaggle is
unchanged. The expanded source-label proxies lower the class imbalance ratio
from 186.90 to 61.72; their material/packaging limitations remain documented
in the active mapping rules.

## Preprocessing and split manifests

`src/data/preprocess.py` converts grayscale, palette, and alpha images to RGB
(transparent pixels are composited onto white), resizes to 224×224 with
bilinear interpolation, and returns float32 CHW data normalized with
ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation
`[0.229, 0.224, 0.225]`. `resize_mode="letterbox"` preserves aspect ratio and
fills unused pixels with the ImageNet mean color. This implementation uses
Pillow and NumPy, without `torchvision`.

`src/data/split_dataset.py` creates stratified 70/15/15 manifests with
`RANDOM_SEED = 42`. Rows sharing an MD5 remain in one split; identical MD5s
with conflicting class labels cause an error. The active manifests contain:

| Manifest | Rows |
|---|---:|
| `train_manifest.csv` | 12,032 |
| `val_manifest.csv` | 2,579 |
| `test_manifest.csv` | 2,578 |
| **Total** | **17,189** |

The pairwise MD5 intersection check is **passed** (zero shared hashes across
train, validation, and test). The exact per-class split counts are in
[`imbalance_report.md`](imbalance_report.md).

## Training-only weights and augmentation

`src/data/imbalance_mitigation.py` computes inverse-frequency weights
`N / (K × N_c)` and effective-number weights with beta `0.999`, normalized to
mean 1, from the verified 12,032-row training manifest only. The active values
are recorded in [`data/processed/class_weights.json`](../data/processed/class_weights.json).
They do not use validation or test rows.

The mitigation script also supports capped training-only oversampling and
augmentation; its variants are separate from the three active split
manifests. `src/data/augment.py` creates the visual grid using random resized
crop, rotation, horizontal flip, and photometric jitter. Evaluation
transforms are deterministic. The existing active sample grid is linked
directly and was not regenerated for this documentation update:

![Active training augmentation examples](images/augmentation_grid.png)

The active v1.1.0 class distribution, split counts, and weights are in
[`imbalance_report.md`](imbalance_report.md). Archived v1.0.0 metrics remain
available in the archive and are compared there and in
[`label_mapping_rules.md`](label_mapping_rules.md).

---

## PyTorch DataLoader & Unit Tests (`EDM-52`)

The training-ready PyTorch pipeline is implemented in `src/data/dataloader.py` and verified by `tests/test_dataloader.py`:

* **Canonical class order (`config/label_mapping.json`):** `0: GELBER_SACK`, `1: PAPIER`, `2: RESTMUELL`, `3: BIOABFALL`, `4: ALTGLAS`.
* **Tensor contract:** `(B, 3, 224, 224)` `torch.float32` (ImageNet-normalized RGB) and `(B,)` `torch.int64` targets.
* **Leakage & augmentation guards:** `WasteDataset` enforces `split` consistency, forbids stochastic augmentation on `val`/`test`, and aligns `class_weights.json` (`effective_number` or `inverse`) as a `torch.FloatTensor`.
* **Run unit and manifest integration tests:**
  ```bash
  python3 -m pytest -v tests/test_dataloader.py
