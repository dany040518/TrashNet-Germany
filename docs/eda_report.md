# EDA: TACO, TrashNet, and Waste Classification Data

This report covers EDM-31 subtasks 2.1.1–2.1.4. The profiler scans
`data/raw/{taco,trashnet,kaggle}` and can be rerun from the repository root with:

```bash
python3 src/data/eda_profiler.py
```

Use `--mode catalogue` to refresh only the catalogue, or `--mode audit` to
refresh the catalogue, image-property figures, and quality audit. Raw datasets
are ignored by Git and are not included in this repository.

## 2.1.1 Dataset catalogue

The local checkout was inspected on the task branch and **contains no
downloaded images or annotation files under `data/raw/`**. The generated
catalogue therefore reports zero locally observed images, no observed classes
or formats, and null resolution statistics. These zeros describe this local
checkout, not the upstream dataset sizes.

| Dataset | Local image count | Annotation / label structure | Upstream reference in `data/README.md` |
|---|---:|---|---:|
| TACO | 0 | COCO JSON; object boxes and segmentation | ~1,500 images, 60 categories |
| TrashNet | 0 | One class directory per image | 2,527 images, 6 classes |
| Waste Classification Data (Kaggle) | 0 | Split and class directories (`TRAIN`/`TEST`, `O`/`R`) | ~25,077 images, 2 classes |

Observed formats, original classes, and width, height, and pixel-count
resolution summaries are recorded per dataset in
[`dataset_catalogue.csv`](results/dataset_catalogue.csv) and
[`dataset_catalogue.json`](results/dataset_catalogue.json). The catalogue
distinguishes TACO's object-level COCO annotations from folder-based
single-label classification. Image dimensions and formats are measured from
readable local files; absent or unreadable measurements are not imputed.

## 2.1.2 Class distribution and image properties

The original-label distribution is shown in
![Class distribution by source](images/eda_raw_class_distribution.png).
Image dimensions, aspect ratio, mean grayscale luminance, and border-pixel
variance (a coarse background variation proxy) are shown in
![Image properties by source](images/eda_image_properties.png).

Both figures currently display the no-local-data state. Class counts are based
on TACO annotation category occurrences and on image counts in the class
directories for TrashNet/Kaggle. Luminance uses a 0–255 grayscale scale;
border variance is not a semantic background segmentation and should be
interpreted as a heuristic.

## 2.1.3 Data quality

[`data_quality_audit.json`](results/data_quality_audit.json) contains integrity,
exact SHA-256 duplicate, perceptual near-duplicate, TACO multi-object, lighting,
and border-variance findings. With no local assets, all finding lists are
empty. **This is not evidence that the upstream datasets are free of quality
issues.**

The automated checks use these initial heuristics:

| Check | Rule |
|---|---|
| Corrupt/unreadable file | Pillow `Image.verify()` fails |
| Near duplicate | Difference-hash Hamming distance ≤ 5; locality-sensitive candidate buckets above 250 entries are skipped and counted |
| TACO multi-object | More than one annotation per image; multiple-category images reported separately |
| TACO overlapping boxes | Bounding-box intersection-over-union > 0 |
| Extreme lighting | Mean grayscale luminance < 15 or > 240 |
| High border variation | Border-pixel luminance variance > 2,500 |

These are triage signals, not exclusion decisions; thresholds should be
reviewed after inspecting actual examples.

## 2.1.4 Initial German label-mapping feasibility

The following is a provisional mapping for dataset screening, not an
authoritative disposal recommendation. Packaging status, cleanliness, and
municipal rules can change the correct bin.

| German target | TrashNet | Kaggle | TACO | Initial feasibility |
|---|---|---|---|---|
| `GELBER_SACK` | `plastic`, `metal` (material only; packaging unverified) | `R` is too broad | Plastic packaging, cans, foil/composites where labels support them | Partial; verify packaging |
| `PAPIER` | `paper`, `cardboard` (cleanliness unknown) | `R` is too broad | Paper/cardboard labels; verify cleanliness | Partial |
| `RESTMUELL` | `trash` is mixed/ambiguous | No reliable direct class | Cigarette butts, hygiene/dirty items and selected non-recyclables; inspect labels | Weak; manual review needed |
| `BIOABFALL` | **No organic class** | `O` (broad organic; weak proxy) | Food waste/scraps where present | Available only through Kaggle + TACO; validate what is accepted locally |
| `ALTGLAS` | `glass` (object may not be packaging) | `R` is too broad | Glass bottles/jars | Partial; packaging and glass type matter |

TrashNet alone cannot provide `BIOABFALL`. Kaggle's `O` class supplies organic
examples but is broader than accepted household bio-waste, while TACO can
contribute object-level food-waste labels and real-world context. Together they
cover the missing organic signal better than TrashNet alone, but they do not
remove the need for item-level validation. Kaggle's `R` class must not be
treated as a five-way label; it cannot distinguish yellow-bag packaging,
paper, and glass.

## Reproducibility and next data-dependent step

Install the requirements and follow the credential instructions in
[`data/README.md`](../data/README.md) to download the datasets. Then rerun the
profiler and notebook. Record upstream versions/checksums and review mapping
examples before producing training labels; no raw-data findings or mapping
quality estimates can be claimed until those files are present.
