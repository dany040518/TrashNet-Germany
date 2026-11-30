# Active label mapping: v1.1.0

The active mapping is version `1.1.0` in
[`config/label_mapping.json`](../config/label_mapping.json). Its TACO keys are
the exact 60 category names in the COCO catalogue; its TrashNet rules cover all
six class-directory labels. The target classes remain `GELBER_SACK`,
`PAPIER`, `RESTMUELL`, `BIOABFALL`, and `ALTGLAS`. `MAP` entries enter the
merged manifest, `AMBIGUOUS` entries are withheld, and `DROP` entries are
excluded. Unknown labels default to `DROP`.

## TACO COCO categories

| Action / target | Exact category names | Interpretation |
|---|---|---|
| `MAP → GELBER_SACK` (32) | `Aluminium blister pack`; `Aluminium foil`; `Carded blister pack`; `Clear plastic bottle`; `Crisp packet`; `Disposable food container`; `Disposable plastic cup`; `Drink can`; `Drink carton`; `Foam cup`; `Foam food container`; `Food Can`; `Meal carton`; `Metal bottle cap`; `Metal lid`; `Other plastic`; `Other plastic bottle`; `Other plastic container`; `Other plastic cup`; `Other plastic wrapper`; `Plastic bottle cap`; `Plastic film`; `Plastic lid`; `Plastic straw`; `Plastified paper bag`; `Polypropylene bag`; `Pop tab`; `Single-use carrier bag`; `Six pack rings`; `Spread tub`; `Squeezable tube`; `Styrofoam piece` | Packaging and packaging components, including composite beverage cartons; non-packaging objects are not assigned to this stream. |
| `MAP → PAPIER` (9) | `Corrugated carton`; `Egg carton`; `Magazine paper`; `Normal paper`; `Other carton`; `Paper bag`; `Paper straw`; `Toilet tube`; `Wrapping paper` | Paper and clean paperboard. |
| `MAP → ALTGLAS` (2) | `Glass bottle`; `Glass jar` | Empty container-glass packaging. |
| `MAP → BIOABFALL` (1) | `Food waste` | Organic food scraps; local acceptance rules apply. |
| `MAP → RESTMUELL` (8) | `Cigarette`; `Garbage bag`; `Glass cup`; `Plastic glooves`; `Plastic utensils`; `Rope & strings`; `Tissues`; `Tupperware` | Residual, hygiene, or durable non-packaging household items. A drinking glass is not container glass. |
| `AMBIGUOUS` (3) | `Broken glass`; `Paper cup`; `Pizza box` | The image label does not resolve glass type, cup coating, or food contamination. |
| `DROP` (5) | `Aerosol`; `Battery`; `Scrap metal`; `Shoe`; `Unlabeled litter` | Hazardous or separate collection, non-packaging scrap, textile, or unidentified material outside the five classes. |

These groups account for all 60 names in the active TACO configuration.
Category spellings, actions, and conditions are defined by the JSON
configuration.

## TrashNet and Kaggle labels

| Source label | Action / target | Interpretation |
|---|---|---|
| TrashNet `paper`, `cardboard` | `MAP → PAPIER` | Clean paper and cardboard. |
| TrashNet `glass` | `MAP → ALTGLAS` | Container-glass proxy for bottles/jars; drinking glass and ceramics are gated as `UNSURE` at inference. |
| TrashNet `plastic`, `metal` | `MAP → GELBER_SACK` | Packaging proxies (plastic containers/bottles and metal cans); source labels do not establish packaging use for every item. |
| TrashNet `trash` | `MAP → RESTMUELL` | General residual-waste proxy. |
| Kaggle `O` | `MAP → BIOABFALL` | Broad organic kitchen/garden-waste supervision. |
| Kaggle `R` | `DROP` | The broad recyclable super-class does not distinguish the target streams. |

The active TrashNet rules make material-level class mappings that v1.0.0
withheld as ambiguous or dropped. These are dataset-label proxies, not a
universal disposal guarantee. German yellow collection is principally for
packaging; container-glass collection excludes drinking glasses, crystal,
ceramics, and porcelain; and local rules govern bio-waste acceptance.

## Iterative Error Detection & Mapping Evolution (v1.0.0 → v1.1.0)

The archived policy and outputs remain preserved under
[`docs/archive/v1_0_0_strict_mapping/`](archive/v1_0_0_strict_mapping/) and
[`data/archive/v1_0_0_strict_mapping/`](../data/archive/v1_0_0_strict_mapping/).
The following comparison uses the archived and active mapping configurations
and manifests:

The v1.0.0 audit exposed two concrete limitations:

1. **TACO COCO category-name mismatch.** The mapping used generic names such
   as `Can`, `Plastic bottle`, `Paper`, and `Cardboard`, while COCO
   `annotations.json` uses names such as `Drink can`, `Clear plastic bottle`,
   `Normal paper`, and `Corrugated carton`. Since unmatched labels defaulted
   to `DROP`, more than 2,600 valid annotations were incorrectly excluded.
   Version 1.1.0 explicitly configures all 60 exact COCO category names.
2. **Overly restrictive TrashNet exclusions.** Version 1.0.0 marked
   `glass`, `plastic`, and `metal` as `AMBIGUOUS`. This left `ALTGLAS` with
   only 72 images overall (11 in test) and contributed to an extreme
   `186.9×` imbalance ratio. Version 1.1.0 maps these classes to
   `ALTGLAS`/`GELBER_SACK` using explicit material-level proxy conditions;
   inference retains an `UNSURE` gate for non-container glass.

| Measure | v1.0.0 strict (archived) | v1.1.0 expanded (active) | Change |
|---|---:|---:|---:|
| TACO categories explicitly configured | 37 of 60; unmapped names defaulted to `DROP` | 60 of 60 | +23 explicitly defined |
| TACO mapped categories | 22 | 52 | +30 |
| TrashNet mapped classes | 2 of 6 | 6 of 6 | +4 |
| Mapped images, TACO | 674 | 1,433 | +759 |
| Mapped images, TrashNet | 890 | 2,304 | +1,414 |
| Mapped images, Kaggle | 13,452 | 13,452 | 0 |
| **Merged manifest total** | **15,016** | **17,189** | **+2,173 (+14.47%)** |
| `ALTGLAS` images | 72 | 522 | +450 |
| `GELBER_SACK` images | 372 | 1,969 | +1,597 |
| `ALTGLAS` test images | 11 | 78 | +67 |
| Imbalance ratio | 186.9× | 61.7× | −125.2 ratio points (67.0%) |

Methodologically, v1.0.0 mapped only clearly identified packaging/material
categories, retained paper/cardboard from TrashNet, and treated its glass,
plastic, and metal labels as ambiguous while dropping `trash`. Version 1.1.0
maps all 60 TACO categories explicitly, expands packaging and residual
categories, and maps all six TrashNet class labels using material-level
proxies. Kaggle's `O` → `BIOABFALL` and `R` → `DROP` policy is unchanged.
The expanded policy increases coverage but relies on broader source
supervision; the source caveats above remain part of the active label
interpretation.

The active manifest contains 17,189 examples: 1,433 TACO, 2,304 TrashNet,
and 13,452 Kaggle. Per-class active counts and split/weight results are in
[`imbalance_report.md`](imbalance_report.md). TACO multi-object photographs
use the largest mapped COCO bounding box, with annotation-ID and category
tie-breaks; the clipped object crop is stored with `bbox_used` for auditability.

## German guidance

- [Umweltbundesamt: waste separation](https://www.umweltbundesamt.de/themen/abfall-ressourcen/abfallentsorgung/muelltrennung)
- [Umweltbundesamt: waste glass](https://www.umweltbundesamt.de/themen/abfall-ressourcen/abfallwirtschaft/abfallarten/altglas)
- [Umweltbundesamt: bio-waste](https://www.umweltbundesamt.de/themen/abfall-ressourcen/abfallwirtschaft/abfallarten/bioabfall)
