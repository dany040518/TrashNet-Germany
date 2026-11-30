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

The completed data pipeline maps **15,016** unambiguous images from TACO
(674), TrashNet (890), and Kaggle (13,452) to the five German waste streams.
The stratified manifests contain 10,510 training, 2,254 validation, and 2,252
test images; **MD5 leakage check: passed**. Training-only oversampling and
augmentation produce 13,780 training images, while validation and test remain
unchanged. See the [EDA report](docs/eda_report.md),
[label-mapping rules](docs/label_mapping_rules.md),
[imbalance report](docs/imbalance_report.md), and
[data-preparation pipeline](docs/data_preparation_pipeline.md) for audited
details and technical rationale.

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

## Branching Strategy

- `main`: stable, reviewed project baseline.
- `dev`: integration branch for completed and reviewed work.
- `EDM-<id>-<short-slug>`: short-lived branches created from `dev` for Jira-tracked tasks (for example, `EDM-19-1-1-4-configure-jira-board-and-definition-of-done`). Merge completed work back into `dev`; promote stable releases from `dev` to `main`.

Use commit messages in the format `EDM-<id> <imperative description>` (for example, `EDM-19 1.1.4 Configure Jira board and Definition of Done`) so commits are associated with the corresponding Jira issue. Do not put a colon after the issue key.

The Jira Scrum board workflow is `To Do` → `In Progress` → `Done`. A ticket can move to `Done` only after its development activity is visible in Jira and its Pull Request targeting `dev` has been reviewed and approved on GitHub. See the [Jira board governance and Definition of Done](docs/definition_of_done.md).
