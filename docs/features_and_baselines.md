# Feature extraction and traditional-ML baselines

This document explains the "Feature extraction (HOG / colour histograms) and
baseline ML classifiers" work: what the terms mean, which choices this
repository makes, how to reproduce the results, and how to read them.

## 1. What feature extraction means

A classifier such as kNN or an SVM cannot learn useful structure directly from
raw pixels. A 512 x 384 RGB image is 589,824 correlated numbers, most of them
background, and Euclidean distances between such vectors are dominated by
irrelevant variation (lighting, position, camera).

**Feature extraction** converts each image into a much shorter vector that
summarises properties known to be useful:

```text
image (512 x 384 x 3)  ->  feature vector (361 or 1,764 numbers)  ->  classifier
```

The features are *hand-designed*; nothing is learned at this stage. The
classifier then learns a decision boundary in that vector space. This is the
classical alternative to a CNN, which learns its own features end-to-end.

**Why do baselines at all?**

- They are fast and cheap, so you can iterate on data quality first.
- They give a floor: a CNN that cannot beat logistic regression on colour
  histograms is not adding value.
- They are interpretable: a confusion matrix on colour/HOG features tells you
  whether the classes are separable at all, or whether the labels are noisy.
- They expose shortcuts. On TrashNet, colour alone is unusually strong because
  every photo shares the same studio background; that is a finding worth
  reporting, not hiding.

Feature extraction and the baseline comparison are separate deliverables, but
they are run as one pipeline: **extract once, cache, train many models**.

## 2. Colour-histogram features

Implemented in [`src/features/color.py`](../src/features/color.py).

A colour histogram counts how many pixels fall into each colour bin. It throws
away *where* the pixels are, keeping only *which colours are present*. The
histogram is L1-normalised, so it sums to one and does not depend on image
size.

The descriptor has three parts:

| Part | Bins | Dimensions | What it captures |
|---|---:|---:|---|
| Per-channel HSV histogram | 32 per channel | 96 | Overall hue, saturation and brightness distribution |
| Joint hue-saturation histogram | 16 x 16 | 256 | Which hue/saturation combinations occur together |
| HSV moments (mean, std, skew) | 3 per channel | 9 | Average colour, spread and asymmetry |
| **Total** | | **361** | |

Choices and why:

- **HSV instead of RGB.** Hue is closer to "what colour a human sees" and is
  less entangled with brightness. Saturation separates vivid packaging from
  pale paper/cardboard; value captures dark vs light materials.
- **Joint histogram.** A separate hue histogram and saturation histogram lose
  the pairing (e.g. a specific green at a specific saturation). The 2-D
  histogram keeps it.
- **Moments.** They are a compact, low-variance summary that is often more
  robust than a long histogram when images are few.
- **Background masking.** TrashNet objects sit on a light background. By
  default, pixels that are both bright and almost grey are excluded, so the
  histogram describes the object rather than the backdrop. If the mask would
  remove more than 95% of the image, the full image is used instead.

Limitations to state explicitly:

- Colour histograms are **spatially blind**: a green bottle and a green label
  produce similar features.
- They are sensitive to white balance and lighting; a real smartphone photo
  will not match the studio distribution.
- White or transparent objects (paper, clear glass) can be partly removed by
  the background mask. Check mask coverage on a few examples.

The descriptor is not used raw for distance-based models that assume
standardised inputs; the training script applies `StandardScaler` for the
SVMs (see section 4).

## 3. HOG features

Implemented in [`src/features/hog.py`](../src/features/hog.py).

HOG (Histogram of Oriented Gradients) describes **shape and edges**. It is the
classic pedestrian-detection descriptor and works well when objects have
characteristic outlines.

The pipeline for one image:

1. Convert to grayscale (colour is deliberately discarded).
2. Resize to 128 x 128 pixels.
3. Compute horizontal and vertical gradients; each pixel gets a gradient
   magnitude and an orientation in [0, 180°).
4. Divide the image into 16 x 16 pixel **cells**. In each cell, build a
   9-bin histogram of gradient orientations, weighted by magnitude.
5. Group neighbouring cells into 2 x 2 **blocks** (32 x 32 pixels) and
   L2-Hys-normalise each block. Normalisation makes the descriptor less
   sensitive to contrast and lighting.
6. Concatenate all block vectors.

With these defaults: 8 x 8 cells, 7 x 7 blocks, 4 cells per block, 9
orientations:

```text
7 * 7 * 2 * 2 * 9 = 1,764 features
```

What HOG is good at: bottles, cans, jars, boxes and sheets of paper have
different outlines and edge statistics. What it is bad at: crushed or folded
items, objects photographed from unusual angles, and materials that differ in
colour but not shape (paper vs. cardboard). On TrashNet, HOG alone is expected
to be weaker than colour, because many classes differ mainly in material
appearance.

The implementation is NumPy-only. `scikit-image`'s `hog` is the reference
implementation, but no Python 3.15 wheel was available on the development
machine. The parameters match the usual `skimage.feature.hog` setup.

## 4. Combining the two

The combined descriptor is simply the concatenation:

```text
colour (361) + HOG (1,764) = 2,125 features
```

The two blocks are on different scales, so the SVM pipeline standardises the
concatenated vector. kNN and the random forest use the raw vectors because the
histograms are already normalised and HOG blocks are L2-normalised.

Fusion is not guaranteed to beat colour alone. If HOG adds mostly noise, the
combined score can be lower; that is a legitimate result to report. It also
depends on the classifier and its regularisation.

## 5. Baseline classifiers and evaluation protocol

Canonical implementation: [`src/models/train_baselines.py`](../src/models/train_baselines.py)
(scikit-learn). A fallback with the same protocol is
[`src/models/train_baselines_opencv.py`](../src/models/train_baselines_opencv.py)
(OpenCV `ml`); see section 8 for why it exists.

Models:

| Model | Why it is in the comparison |
|---|---|
| Majority-class dummy | Absolute floor; shows whether a model learned anything |
| Logistic regression | Linear, calibrated, interpretable coefficients |
| Linear SVM | Strong high-dimensional linear baseline |
| RBF SVM | Non-linear kernel baseline; usually the strongest classical model |
| kNN (k=5, cosine) | Instance-based reference; cosine suits histograms |
| Extra trees / random forest | Non-linear, handles mixed feature scales, no scaling needed |

Protocol:

1. **Split** the 2,527 images into 80% train / 20% test, stratified by class,
   seed 42.
2. **Cross-validate** only on the training split: 5-fold stratified CV.
   Report mean and standard deviation of macro F1.
3. **Fit preprocessing inside each fold.** `StandardScaler` is part of the
   pipeline, so the mean and standard deviation of the test fold never leak
   into training.
4. **Class imbalance.** `class_weight='balanced'` for models that support it.
   The smallest class (`trash`, 137 images) otherwise gets ignored.
5. **Fit once on the full training split**, predict the held-out test set, and
   report the test metrics. The test set is not used to choose a model or
   hyper-parameter.
6. **Select the reported best model by CV macro F1**, not by test score.
7. Save the confusion matrix of the best model and the test predictions for
   error analysis.

Hyper-parameters are deliberately fixed rather than tuned. These are
*baselines*: the point is a fair, reproducible floor, not the best possible
classical model. Tuning belongs in a later experiment and must happen inside
cross-validation.

Primary metric: **macro F1**. It weights all classes equally, so the large
`paper` class cannot hide a model that fails on `trash`. Accuracy and per-class
recall are reported alongside it. This matches the success criteria in
[`business_understanding.md`](business_understanding.md).

### Which label space?

TrashNet has six material classes. The business target is five German
disposal streams, but TrashNet has **no Bioabfall class**, so it cannot supply
a five-way target on its own. The mapping is:

| TrashNet material | German stream |
|---|---|
| `glass` | Altglas |
| `paper`, `cardboard` | Papier |
| `plastic`, `metal` | Gelber Sack |
| `trash` | Restmüll |

That collapses six materials into **four** streams. The main baseline therefore
predicts the six **materials**, which is the cleanest evaluation of the
features. The `--target bin` option repeats the experiment on the four
streams; on TrashNet the group sizes are Altglas 501, Gelber Sack 892, Papier
997 and Restmüll 137. A five-way model requires the Kaggle organic class or
additional Bioabfall data.

## 6. How to run

From the repository root (dependencies from `requirements.txt`):

```bash
# 1. Extract and cache colour + HOG features (~4 minutes for 2,527 images)
python -m src.features.build_features \
    --data-dir data/EDA/raw/trashnet/dataset-resized \
    --output data/processed/trashnet_features.npz

# 2. Train and evaluate the baselines
python -m src.models.train_baselines \
    --features data/processed/trashnet_features.npz \
    --reports-dir reports
```

If scikit-learn's compiled extensions are blocked (see section 8), use:

```bash
python -m src.models.train_baselines_opencv \
    --features data/processed/trashnet_features.npz \
    --reports-dir reports
```

Useful options:

- `--target bin` evaluates the four German streams instead of six materials.
- `--folds 5`, `--test-size 0.2`, `--seed 42` control the protocol.
- `--no-mask` keeps the near-white background in the colour histograms; useful
  as an ablation.
- `--image-size 96 --cell-size 8` changes the HOG resolution.

Outputs:

```text
data/processed/trashnet_features.npz   cached features + parameters + paths
reports/baseline_results.csv           one row per feature set and model
reports/baseline_results.md            human-readable table + protocol
reports/baseline_test_predictions.csv  best model, test set only
reports/figures/confusion_matrix_*.png best model confusion matrix
```

The cache stores the extraction parameters and image paths, so a result can be
traced back to the exact descriptor configuration.

## 7. Results and how to read them

The generated table lives in
[`reports/baseline_results.md`](../reports/baseline_results.md); the raw numbers
are in [`reports/baseline_results.csv`](../reports/baseline_results.csv).

Headline results (six material classes, 2,527 images, 80/20 split, 5-fold CV):

| Features | Model | CV macro F1 | Test macro F1 | Test accuracy | Lowest class recall |
|---|---|---:|---:|---:|---|
| colour (361) | Random forest (300) | **0.778 ± 0.015** | 0.718 | 0.768 | 0.296 (trash) |
| colour (361) | RBF SVM | 0.751 ± 0.020 | **0.769** | 0.784 | 0.630 (trash) |
| colour+HOG (2,125) | RBF SVM | 0.731 ± 0.025 | 0.753 | 0.768 | 0.593 (trash) |
| colour+HOG (2,125) | Linear SVM | 0.699 ± 0.025 | 0.667 | 0.689 | 0.481 (trash) |
| colour (361) | Linear SVM | 0.675 ± 0.010 | 0.670 | 0.695 | 0.488 (metal) |
| HOG (1,764) | RBF SVM | 0.625 ± 0.025 | 0.646 | 0.663 | 0.407 (trash) |
| any | Majority-class dummy | 0.063 | 0.064 | 0.236 | 0.000 |

What this says:

- **Colour is the strongest single descriptor on TrashNet.** The best colour
  model reaches 0.75–0.78 CV macro F1; HOG alone only reaches 0.51–0.63. The
  studio background and material colours make the task unusually colour-driven.
- **Colour + HOG does not beat colour alone here.** HOG adds 1,764 dimensions
  and some shape information, but with fixed hyper-parameters the extra
  dimensions mostly add noise. A tuned or PCA-reduced fusion might close the
  gap; do not assume fusion always helps.
- **Random forest wins on CV but is less stable on the test set.** Its CV score
  is 0.778 but the test score is 0.718 and `trash` recall is only 0.296. The
  colour RBF SVM has a lower CV score (0.751) but a higher test score (0.769)
  and much better `trash` recall (0.630). Report the CV-selected model, then
  discuss this gap; do not silently pick the model that looks best on test.
- **The 0.80 macro-F1 target is not reached by hand-crafted features.** That is
  the expected outcome and the main argument for the CNN stage. It also shows
  that the target is not trivial.
- **Per-class recall is the weak point.** Several models fall below the 0.70
  per-class recall target, especially `trash` (137 images) and `metal`. This is
  where class weighting, oversampling or a better model matters.
- **Observed errors on the CV-selected model's test set** (117 of 505 images):
  metal -> glass (12), metal -> paper (11), glass -> metal (9), trash -> glass
  (9), plastic -> paper (9), glass -> plastic (8). The dominant confusion is
  between reflective materials (glass, metal, plastic), not paper vs.
  cardboard. Colour histograms see similar grey/green highlights; HOG does not
  fix it. This is exactly the error the German mapping cares about, because
  glass, metal and plastic must be separated into Altglas vs. Gelber Sack.

When reading the table, ask:

- **Is the model above the dummy?** If not, the features or the split are
  broken.
- **CV vs. test.** A large gap means overfitting or an unlucky split. With
  ~500 test images, a few points of difference are noise.
- **Macro F1 vs. accuracy.** Accuracy is inflated by `paper` (594 images);
  macro F1 is the honest number.
- **Per-class recall.** Low recall for `trash` is expected: only 137 images,
  and the class is a catch-all.
- **Confusion pairs.** In this run the dominant confusions are
  metal ↔ glass and plastic ↔ paper/glass (similar shape, highlights or pale
  colour), plus paper ↔ cardboard (same material family). Report these
  explicitly; they are also the errors that matter for the German bin mapping
  (Papier vs. Gelber Sack).
- **Feature comparison.** If colour beats HOG by a wide margin, the dataset is
  solving the task mostly by material appearance and background consistency.
  That is a warning for real-world deployment and a strong motivation for the
  robustness test on TACO.

A baseline around 0.72–0.78 macro F1 is realistic for hand-crafted features on
TrashNet, with the caveat that the CV-selected random forest dropped to 0.718
on the test split. It is below the project's 0.80 target, which is exactly why
a CNN comes next: the baseline establishes how much of the target is reachable
without learned features.

## 8. Environment note: Smart App Control and scikit-learn

On the Windows development machine used for this work, **Smart App Control**
blocks several unsigned compiled extensions shipped in scikit-learn and SciPy
wheels (`_cyutility`, `sparsefuncs_fast`, `_group_columns`, ...). The error is:

```text
ImportError: DLL load failed while importing ...:
An Application Control policy has blocked this file.
```

This is an OS security policy, not a code bug. Consequences:

- `src/models/train_baselines.py` is the canonical, standard implementation and
  will work on a normal machine, in CI, or in Colab.
- `src/models/train_baselines_opencv.py` reproduces the protocol with OpenCV's
  `ml` module (OpenCV is already a dependency) and is what produced the
  committed results on this machine.
- `scikit-image` has no Python 3.15 wheel, so HOG is implemented directly in
  NumPy.

To use scikit-learn locally, either turn Smart App Control off (Windows
Security → App & browser control; note that re-enabling may require a reset),
run the canonical script on another machine/CI, or keep using the OpenCV
fallback.

## 9. Deliverable checklist

| Deliverable | Where |
|---|---|
| Colour histogram features | `src/features/color.py` |
| HOG feature extraction | `src/features/hog.py` |
| Cached feature matrices | `src/features/build_features.py` → `data/processed/trashnet_features.npz` |
| Train baseline classifiers | `src/models/train_baselines.py` (canonical), `src/models/train_baselines_opencv.py` (fallback) |
| Baseline results table | `reports/baseline_results.md` and `.csv` |
| Confusion matrix / error analysis | `reports/figures/` and `reports/baseline_test_predictions.csv` |

## 10. Common mistakes to avoid

- **Leaking the test set.** Fit scalers, select features and tune parameters on
  training folds only. Never look at the test set to choose a model.
- **Scaling before splitting.** The scaler must be inside the CV pipeline.
- **Near-duplicate images across splits.** TrashNet can contain several photos
  of the same object. If that is a concern, group by perceptual hash and split
  by group; report which protocol was used.
- **Reporting accuracy only.** With a 594 vs. 137 class ratio, accuracy hides
  failure on the smallest class.
- **Tuning on the test set.** Use CV for selection; touch the test set once.
- **Claiming five German classes from TrashNet.** There is no Bioabfall class;
  the material-to-bin mapping yields four streams.
- **Assuming studio results transfer.** TrashNet photos share a plain
  background. Evaluate on TACO or a small phone-photo set before claiming
  real-world performance.
- **Forgetting the feature parameters.** Always record bins, image size, cell
  size, orientations and masking; the cache metadata does this automatically.
