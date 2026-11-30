# Applied label-mapping rules for the five German waste streams

The completed mapping is version `1.0.0` in
[`config/label_mapping.json`](../config/label_mapping.json). The target classes
are `GELBER_SACK`, `PAPIER`, `RESTMUELL`, `BIOABFALL`, and `ALTGLAS`. Only
entries with action `MAP` enter the merged manifest. `AMBIGUOUS` entries are
withheld because the source label does not establish a reliable German
collection stream; `DROP` entries do not represent one of the five target
classes. Unknown labels default to `DROP`.

## Mapping applied from the configuration

| Source | Original label(s) | Action and German target | Applied interpretation |
|---|---|---|---|
| TACO | `Aluminium foil`, `Aluminium blister pack`, `Can`, `Plastic bottle`, `Plastic container`, `Plastic film`, `Plastic bag - wrapper`, `Plastic lid` | `MAP → GELBER_SACK` | Empty packaging and packaging components only; deposit guarantees and non-packaging material are not inferred. |
| TACO | `Paper`, `Paper bag`, `Cardboard`, `Corrugated carton`, `Toilet tube` | `MAP → PAPIER` | Clean, dry paper/paperboard; coated or soiled items are not inferred to be recyclable paper. |
| TACO | `Glass bottle`, `Glass jar` | `MAP → ALTGLAS` | Empty packaging bottles/jars only. |
| TACO | `Food waste` | `MAP → BIOABFALL` | Food scraps, subject to local bio-waste collection rules. |
| TACO | `Cigarette butt`, `Cigarette`, `Tissues`, `Diaper`, `Ceramic`, `Porcelain` | `MAP → RESTMUELL` | Explicit residual/hygiene waste or small household ceramics/porcelain, not packaging glass. |
| TACO | `Bottle`, `Bottle cap`, `Blister pack`, `Paper cup`, `Pizza box`, `Broken glass`, `Garbage bag`, `Scrap metal` | `AMBIGUOUS` | The material, packaging use, cleanliness, or applicable glass type is not established by the label. |
| TACO | `Unlabeled litter`, `Other`, `Plastic utensils`, `Battery`, `Electronic device`, `Shoe`, `Socks` | `DROP` | Unidentifiable/catch-all items, non-packaging plastic, or separate collection streams outside these five classes. |
| TrashNet | `paper`, `cardboard` | `MAP → PAPIER` | Provisional material mapping; visibly soiled and composite items are excluded. |
| TrashNet | `glass`, `plastic`, `metal` | `AMBIGUOUS` | Material alone does not establish packaging use or packaging-glass suitability. |
| TrashNet | `trash` | `DROP` | Mixed catch-all class has no single defensible stream. |
| Kaggle | `O` | `MAP → BIOABFALL` | Broad organic label used as weak-proxy supervision; it does not guarantee local household-bin acceptance. |
| Kaggle | `R` | `DROP` | “Recyclable” does not distinguish yellow-bag packaging, paper, and glass. |

These are conservative image-label rules, not a universal disposal guarantee.
Germany's yellow bag/bin is principally for packaging; packaging-glass
collection does not include drinking glasses, crystal, ceramics, or porcelain;
paper recycling depends on cleanliness; and bio-waste acceptance varies by
municipality. These distinctions prevent visually similar but legally
different materials from receiving the same target label.

## Preparation outcomes

The preparation results retained **15,016 unambiguous mapped images**:

| Source | Retained images |
|---|---:|
| TACO | 674 |
| TrashNet | 890 |
| Kaggle | 13,452 |
| **Total** | **15,016** |

The processing record reports 1,652 ambiguous-label exclusions, 14,254
drop-label exclusions, and 812 TACO images with no mapped annotation. These
are source-label and TACO image-level filtering outcomes, respectively; they
are not mutually exclusive partitions of the 29,104 valid source images.
Exact duplicates are filtered separately during preparation.

## TACO multi-object photographs

TACO annotations are object-level. For each photograph, preparation considers
only annotations whose categories have a `MAP` rule, selects the largest
COCO bounding-box area, then breaks ties by ascending annotation ID and
category name. The selected box is clipped to image bounds and stored as an
object crop; `bbox_used` records the annotation box. The photograph is not
assigned a whole-scene label, and an image without a mapped annotation is
excluded. This yields one deterministic example per source image.

## German guidance references

- [Umweltbundesamt: waste separation](https://www.umweltbundesamt.de/themen/abfall-ressourcen/abfallentsorgung/muelltrennung)
- [Umweltbundesamt: waste glass](https://www.umweltbundesamt.de/themen/abfall-ressourcen/abfallwirtschaft/abfallarten/altglas)
- [Umweltbundesamt: bio-waste](https://www.umweltbundesamt.de/themen/abfall-ressourcen/abfallwirtschaft/abfallarten/bioabfall)

The configured mapping and source metadata remain auditable through the
`source_dataset`, `original_label`, and mapping-version fields in the
manifests.
