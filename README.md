# TrashNet-Germany
## Datasets
1. TACO Dataset:  https://github.com/pedropro/TACO or https://datasetninja.com/taco
- Content: Images captured in real-world environments (streets, indoor spaces, and natural settings), featuring instance-level segmentation annotations of waste.
- Project Application: Essential for waste detection, classification, segmentation, and image retrieval tasks. Since it contains real-world images with complex and noisy backgrounds, it allows us to evaluate the model's robustness under realistic conditions.
2. TrashNet Dataset: https://github.com/garythung/trashnet
- Content: 2,527 images categorized into six classes: glass, paper, cardboard, plastic, metal, and trash. All images were photographed against a plain, light-colored background.
- Project Application: Facilitates the manual extraction of features required by traditional machine learning methods (such as kNN and SVM), since these algorithms cannot directly process raw images without appropriate preprocessing.

3. Waste Classification Dataset (Kaggle): https://www.kaggle.com/datasets/techsash/waste-classification-data
- Content: More than 25,000 photographic images divided into two main categories: organic waste and recyclable materials.
- Project Application: Provides the large volume of data needed to reduce the risk of project failure due to insufficient or unsuitable data (not having enough data or not having the right data).

## Completed data preparation

The active [`config/label_mapping.json`](config/label_mapping.json) is
**v1.1.0** and maps 17,189 images to the five German waste streams: TACO
(1,433), TrashNet (2,304), and Kaggle (13,452). The stratified manifests
contain 12,032 training, 2,579 validation, and 2,578 test images; the
pairwise **MD5 leakage check passed**. The active class imbalance ratio is
61.72. Training-only class weights are calculated from the verified training
split.

### Iterative mapping and visualization correction

The v1.0.0 audit found exact-name mismatches between generic TACO mapping
labels and COCO categories, plus overly restrictive TrashNet exclusions.
Version 1.1.0 maps all 60 TACO category names and all six TrashNet labels as
documented proxies: the merged dataset grew from 15,016 to 17,189 images,
`ALTGLAS` from 72 to 522, and `GELBER_SACK` from 372 to 1,969; the imbalance
ratio fell from 186.9× to 61.7×. The
[visualization guidelines](docs/visualization_guidelines.md) document the
Tufte-inspired corrections and German-bin color palette.

![Final v1.1.0 post-mapping distribution](docs/images/post_mapping_class_distribution.png)

The v1.0.0 strict mapping and its 15,016-image results are preserved in
[`data/archive/v1_0_0_strict_mapping/`](data/archive/v1_0_0_strict_mapping/)
and [`docs/archive/v1_0_0_strict_mapping/`](docs/archive/v1_0_0_strict_mapping/).
Version 1.1.0 explicitly covers all 60 TACO COCO categories and maps all six
TrashNet labels using source-label proxies; the resulting coverage and
methodological tradeoffs are documented in the
[mapping rules](docs/label_mapping_rules.md) and
[imbalance report](docs/imbalance_report.md). See the
[data-preparation pipeline](docs/data_preparation_pipeline.md) for commands
and split details.

Run the pipeline from the repository root after installing `requirements.txt`
and preparing source data according to [`data/README.md`](data/README.md):

```bash
python3 src/data/eda_profiler.py
python3 src/data/merge_datasets.py
python3 src/data/split_dataset.py
python3 src/data/imbalance_mitigation.py
python3 src/data/augment.py
```

The training-only transformations are illustrated by the existing sample
grid:

![Training-only augmentation examples](docs/images/augmentation_grid.png)

## Model evaluation (EDM-93)

The v1.1.0 dataset contains 17,189 images across five German waste streams.
The stratified 70/15/15 split has 12,032 train, 2,579 validation, and 2,578
test images; pairwise MD5 checks found no overlap. The dataset is imbalanced:
BIOABFALL is 78.27% (13,454 images) and RESTMUELL is 1.27% (218 images).
See the [split methodology](docs/data_preparation_pipeline.md) and
[class distribution](docs/imbalance_report.md).

The pretrained MobileNetV2 run (seed 42) achieved **0.8746 test Macro F1**
and **97.52% test accuracy** on 2,578 images. RESTMUELL F1 was 0.7077
(33 test images), versus BIOABFALL F1 of 0.9990 (2,018 test images).
Training used 19,071 rows from the augmented training manifest; validation
and test used the original held-out splits. See the
[run summary](models/runs/mobilenetv2_seed42_20261213_122138/summary.json),
[classification report](models/runs/mobilenetv2_seed42_20261213_122138/test_classification_report.json),
and [confusion matrix](models/runs/mobilenetv2_seed42_20261213_122138/test_confusion_matrix.csv).
These results do not establish superiority over a classical baseline; no
comparable classical-baseline result is documented here.

The IoT deliverable is minimal (report and offline LED demo only, not a
hardware deployment). The recorded CUDA benchmark p95 is 9.15 ms for 100
samples; it does not by itself validate the full capture-to-LED latency
target. See [`docs/results/latency_benchmark.json`](docs/results/latency_benchmark.json)
and the [offline LED demo](docs/adr_002_hardware_simulation.md).

## Branching Strategy

- `main`: stable, reviewed project baseline.
- `dev`: integration branch for completed and reviewed work.
- `EDM-<id>-<short-slug>`: short-lived branches created from `dev` for Jira-tracked tasks (for example, `EDM-19-1-1-4-configure-jira-board-and-definition-of-done`). Merge completed work back into `dev`; promote stable releases from `dev` to `main`.

Use commit messages in the format `EDM-<id> <imperative description>` (for example, `EDM-19 1.1.4 Configure Jira board and Definition of Done`) so commits are associated with the corresponding Jira issue. Do not put a colon after the issue key.

The Jira Scrum board workflow is `To Do` → `In Progress` → `Done`. A ticket can move to `Done` only after its development activity is visible in Jira and its Pull Request targeting `dev` has been reviewed and approved on GitHub. See the [Jira board governance and Definition of Done](docs/definition_of_done.md).

---

## Sprint 4 Modeling, Inference & IoT LED Integration (EDM-71 to EDM-75)

- **Training & Experiment Tracking (`EDM-71`, `EDM-72`):** `python3 src/models/train_cnn.py --epochs 8 --batch-size 32 --num-workers 2` (logs runs under `models/runs/`).
- **Inference, LED Simulation & Latency (`EDM-73`, `EDM-74`, `EDM-75`):** `python3 src/models/predict.py --demo-samples 5 --benchmark --benchmark-samples 100` (dual-gate fallback `confidence >= 0.70` and `margin >= 0.15` -> `UNSURE`, p95 latency = `9.15 ms` vs. `500 ms` target in `docs/results/latency_benchmark.json`).
