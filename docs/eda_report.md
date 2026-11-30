# EDA: TACO, TrashNet, and Waste Classification Data

This report records the completed empirical review of the three local source
datasets for EDM-31. The catalogue contains 1,500 TACO images across 60
categories, 2,528 TrashNet images across 6 categories, and 25,077 Kaggle images
across the `O` and `R` classes. The inventory totals 29,105 image files; the
quality audit identified one corrupt image, leaving **29,104 valid images
analyzed**.

The catalogue and audit are available in
[`dataset_catalogue.json`](results/dataset_catalogue.json) and
[`data_quality_audit.json`](results/data_quality_audit.json). The profiler is
reproducible from the repository root with:

```bash
python3 src/data/eda_profiler.py
```

## Dataset catalogue

| Dataset | Catalogued image files | Original classes | Label structure |
|---|---:|---:|---|
| TACO | 1,500 | 60 | COCO object boxes and segmentation |
| TrashNet | 2,528 | 6 | Single-label class directories |
| Kaggle Waste Classification Data | 25,077 | 2 (`O`, `R`) | Single-label class directories |
| **Total before corrupt-file exclusion** | **29,105** | — | One corrupt file excluded; 29,104 valid images analyzed |

The generated catalogue records formats and width, height, and pixel-count
summaries. TACO provides varied real-world scenes and object-level labels;
TrashNet contributes six clean-background material categories; Kaggle
contributes the largest image volume, with broad organic/recyclable labels.
These differences are reflected in the source-specific mapping policy rather
than treated as equivalent labels.

## Original-label distribution: before and after visualization correction

**Antes — original v1.0.0 figure**

![Raw Class Distribution v1.0.0](archive/v1_0_0_strict_mapping/images/eda_raw_class_distribution.png)

**Después — corrected active figure**

![Raw Class Distribution v1.1.0](images/eda_raw_class_distribution.png)

Both charts show original source-label frequencies before German-stream
mapping. Kaggle's two broad classes dominate by volume; TACO's 60 categories
and TrashNet's six material categories are smaller and semantically
different. The values describe source coverage, not the final five-class
training distribution.

## Iterative visualization error detection and correction

The v1.0.0 review found that 100%-stacked bars normalized every source to the
same total height, distorting the real differences in source volume and
removing a meaningful absolute-count scale from a zero baseline. Diagonal
`rotation=45` labels reduced readability; cropped margins clipped labels,
and overlapping legends obscured plotted values.

The active visualizations follow
[`visualization_guidelines.md`](visualization_guidelines.md) and Edward
Tufte's emphasis on a high data-ink ratio: five-bin comparisons use 2×2
vertical *Small Multiples*, an explicit `Number of Images` Y-axis, a zero
baseline, and horizontal bin labels. The 60 TACO categories use horizontal
bars ordered from most to fewest so their names remain horizontal. The
German-bin palette uses `BIOABFALL` `#6D4C41`, `GELBER_SACK` `#EAB308`,
`PAPIER` `#1D4ED8`, `ALTGLAS` `#15803D`, and `RESTMUELL` `#374151`.

![Image properties by source](images/eda_image_properties.png)

The image-property figure compares width, height, aspect ratio, grayscale
luminance, and border-pixel variance. TACO has high-resolution, varied
real-world scenes; TrashNet images are consistently 512×384; Kaggle has a
wide range of image sizes. Luminance uses a 0–255 grayscale scale, while
border variance is a coarse visual-background proxy rather than semantic
segmentation.

## Data-quality audit

The audit scanned 29,105 image files and found:

| Finding | Result |
|---|---:|
| Corrupt/unreadable files | 1 |
| Exact duplicate groups | 329 |
| Duplicate files filtered by MD5 during preparation | 624 |
| Near-duplicate pairs detected | 8,205 |
| TACO images with multiple annotations | 890 |
| TACO images with multiple categories | 831 |
| TACO overlapping bounding-box pairs | 1,305 |
| Extreme-lighting images | 1,185 |
| High-border-variance images | 8,712 |

Near duplicates are detected using difference-hash distance at most 5 and are
quality signals distinct from exact MD5 duplicate filtering. The image-quality
thresholds and individual paths are recorded in the JSON audit. Multi-object
TACO scenes are handled at object level in preparation rather than being
assigned a whole-scene label from an arbitrary annotation.

## German waste-stream interpretation

The empirical source labels were interpreted conservatively against German
collection streams. Packaging status is required for `GELBER_SACK`; only
packaging bottles and jars qualify as `ALTGLAS`, not drinking glasses,
ceramics, or porcelain; `PAPIER` is limited to clean, dry paper/cardboard; and
local acceptance rules apply to `BIOABFALL`. Explicit non-recyclable household
items map to `RESTMUELL`, while labels that do not establish material,
packaging use, or cleanliness are withheld or dropped. The complete applied
rules are documented in [`label_mapping_rules.md`](label_mapping_rules.md).
