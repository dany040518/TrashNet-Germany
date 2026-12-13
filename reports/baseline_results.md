# Traditional-ML baseline results

Generated: 2026-12-13 20:11 UTC

## Data

- Source feature cache: `data/processed/trashnet_features.npz`
- Target: `material` (6 classes)
- Images: 2527
- Held-out test set: 506 images (20%, stratified, seed 42)

| Class | Images |
|---|---:|
| cardboard | 403 |
| glass | 501 |
| metal | 410 |
| paper | 594 |
| plastic | 482 |
| trash | 137 |

## Protocol

- 5-fold stratified cross-validation on the training split; the test split is used once, after model fitting.
- `StandardScaler` is fitted inside each CV fold for logistic regression and both SVMs.
- kNN and extra trees use the raw, already-normalised colour/HOG vectors.
- `class_weight='balanced'` is used for the classifiers that support it.
- Hyper-parameters are fixed, not tuned: these are baselines, not the final models.
- Primary metric: macro F1 (all classes weighted equally).

## Features

- Colour: 361 dimensions (32 bins per HSV channel, 16x16 joint hue-saturation, 9 colour moments; near-white background masked).
- HOG: 1764 dimensions (128x128 grayscale, 9 orientations, 16x16 cells, 2x2 blocks, L2-Hys).

## Results (sorted by cross-validated macro F1)

| feature_set | model | n_features | cv_macro_f1 | cv_macro_f1_std | cv_accuracy | test_macro_f1 | test_accuracy | min_class_recall | train_seconds |
|---|---|---|---|---|---|---|---|---|---|
| colour | Extra trees (300) | 361 | 0.818 | 0.014 | 0.831 | 0.840 | 0.844 | 0.741 | 0.491 |
| colour | RBF SVM | 361 | 0.754 | 0.024 | 0.767 | 0.771 | 0.767 | 0.732 | 0.328 |
| colour+hog | RBF SVM | 2125 | 0.718 | 0.021 | 0.749 | 0.731 | 0.751 | 0.481 | 3.866 |
| colour+hog | Extra trees (300) | 2125 | 0.683 | 0.012 | 0.718 | 0.719 | 0.751 | 0.370 | 3.103 |
| colour | Linear SVM | 361 | 0.677 | 0.016 | 0.700 | 0.676 | 0.694 | 0.580 | 1.041 |
| colour+hog | Logistic regression | 2125 | 0.674 | 0.010 | 0.697 | 0.719 | 0.721 | 0.620 | 0.588 |
| colour | Logistic regression | 361 | 0.657 | 0.028 | 0.679 | 0.670 | 0.686 | 0.600 | 0.177 |
| colour+hog | Linear SVM | 2125 | 0.655 | 0.011 | 0.683 | 0.708 | 0.719 | 0.619 | 7.187 |
| colour | kNN (k=5, cosine) | 361 | 0.614 | 0.013 | 0.648 | 0.641 | 0.650 | 0.439 | 0.001 |
| hog | RBF SVM | 1764 | 0.602 | 0.019 | 0.636 | 0.645 | 0.664 | 0.407 | 6.312 |
| colour+hog | kNN (k=5, cosine) | 2125 | 0.572 | 0.028 | 0.599 | 0.647 | 0.662 | 0.481 | 0.002 |
| hog | Extra trees (300) | 1764 | 0.561 | 0.017 | 0.601 | 0.613 | 0.644 | 0.296 | 1.080 |
| hog | kNN (k=5, cosine) | 1764 | 0.504 | 0.027 | 0.544 | 0.557 | 0.571 | 0.333 | 0.008 |
| hog | Logistic regression | 1764 | 0.480 | 0.023 | 0.500 | 0.529 | 0.518 | 0.450 | 0.548 |
| hog | Linear SVM | 1764 | 0.469 | 0.023 | 0.492 | 0.522 | 0.522 | 0.433 | 21.010 |
| colour | Dummy (majority class) | 361 | 0.063 | 0.000 | 0.235 | 0.063 | 0.235 | 0.000 | 0.000 |
| hog | Dummy (majority class) | 1764 | 0.063 | 0.000 | 0.235 | 0.063 | 0.235 | 0.000 | 0.000 |
| colour+hog | Dummy (majority class) | 2125 | 0.063 | 0.000 | 0.235 | 0.063 | 0.235 | 0.000 | 0.000 |

## Per-class recall on the test set

| feature_set | model | recall_cardboard | recall_glass | recall_metal | recall_paper | recall_plastic | recall_trash |
|---|---|---|---|---|---|---|---|
| colour | Extra trees (300) | 0.901 | 0.820 | 0.780 | 0.941 | 0.784 | 0.741 |
| colour | RBF SVM | 0.877 | 0.740 | 0.756 | 0.748 | 0.732 | 0.778 |
| colour+hog | RBF SVM | 0.827 | 0.700 | 0.732 | 0.899 | 0.649 | 0.481 |
| colour+hog | Extra trees (300) | 0.765 | 0.750 | 0.683 | 0.950 | 0.660 | 0.370 |
| colour | Linear SVM | 0.889 | 0.580 | 0.585 | 0.723 | 0.670 | 0.815 |
| colour+hog | Logistic regression | 0.852 | 0.620 | 0.671 | 0.832 | 0.629 | 0.704 |
| colour | Logistic regression | 0.778 | 0.600 | 0.634 | 0.723 | 0.680 | 0.741 |
| colour+hog | Linear SVM | 0.852 | 0.640 | 0.646 | 0.840 | 0.619 | 0.667 |
| colour | kNN (k=5, cosine) | 0.741 | 0.560 | 0.439 | 0.840 | 0.639 | 0.556 |
| hog | RBF SVM | 0.704 | 0.620 | 0.610 | 0.832 | 0.588 | 0.407 |
| colour+hog | kNN (k=5, cosine) | 0.716 | 0.550 | 0.524 | 0.832 | 0.691 | 0.481 |
| hog | Extra trees (300) | 0.667 | 0.700 | 0.500 | 0.849 | 0.536 | 0.296 |
| hog | kNN (k=5, cosine) | 0.827 | 0.550 | 0.427 | 0.588 | 0.546 | 0.333 |
| hog | Logistic regression | 0.481 | 0.450 | 0.500 | 0.647 | 0.454 | 0.593 |
| hog | Linear SVM | 0.506 | 0.450 | 0.488 | 0.681 | 0.433 | 0.556 |
| colour | Dummy (majority class) | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 |
| hog | Dummy (majority class) | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 |
| colour+hog | Dummy (majority class) | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 |

## Best baseline confusion matrix

`colour` + `Extra trees (300)` (CV macro F1 0.818, test macro F1 0.840):

![Confusion matrix](figures/confusion_matrix_colour_extra.png)

## Limitations to state in the report

- TrashNet uses a controlled studio background, so these scores are an upper bound for real smartphone photos with clutter.
- TrashNet has no Bioabfall class; `material` covers six materials and `bin` collapses them to four streams. A five-way German baseline needs the Kaggle organic class.
- A random image split may overstate performance if near-duplicate photos of the same object exist; check perceptual hashes before publishing.
- Fixed hyper-parameters keep the comparison fair but leave performance on the table; tune only inside cross-validation.
