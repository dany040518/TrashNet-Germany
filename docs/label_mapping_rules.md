# Label mapping rules for the five German waste streams

The versioned machine-readable mapping is
[`config/label_mapping.json`](../config/label_mapping.json). Its target labels
are exactly `GELBER_SACK`, `PAPIER`, `RESTMUELL`, `BIOABFALL`, and `ALTGLAS`.
Only `MAP` entries are eligible for the merged manifest. `AMBIGUOUS` entries
are withheld for item-level review; `DROP` entries are excluded. Unknown source
labels default to `DROP`, so changes in upstream taxonomies cannot silently
acquire a guessed label.

## Rules by source

| Source label | Action / target | Rule and limitation |
|---|---|---|
| TACO empty packaging foil, cans, plastic bottles/containers/film/wrappers/lids | `MAP → GELBER_SACK` | Packaging only; non-packaging plastic/metal and deposit-specific decisions are not inferred from material alone. |
| TACO clean paper, paper bags, cardboard, corrugated carton, toilet tube | `MAP → PAPIER` | Clean/dry paperboard only; composite or soiled examples need review. |
| TACO glass bottles/jars | `MAP → ALTGLAS` | Packaging glass only. Drinking glasses, crystal, ceramics and porcelain are not `ALTGLAS`. |
| TACO food waste | `MAP → BIOABFALL` | Local municipality acceptance applies. |
| TACO cigarette waste, used tissues, diapers, small ceramic/porcelain household waste | `MAP → RESTMUELL` | Distinct from batteries, electronics, and other separately collected special streams. |
| TrashNet `paper`, `cardboard` | `MAP → PAPIER` | Provisional source-level material mapping; exclude visibly soiled/composite examples. |
| TrashNet `glass`, `plastic`, `metal` | `AMBIGUOUS` | Folder labels do not establish packaging use or accepted glass type; do not infer `ALTGLAS` or `GELBER_SACK` from material alone. |
| TrashNet `trash` | `DROP` | A mixed class cannot support one reliable stream label. |
| Kaggle `O` | `MAP → BIOABFALL` (weak proxy) | Broad “Organic” supervision; not a guarantee of accepted household bio-waste. |
| Kaggle `R` | `DROP` | “Recyclable” cannot separate yellow-bag packaging, paper, and glass. |

`Ceramic` and `Porcelain` are assigned to `RESTMUELL` only for small household
items; they must never be treated as packaging glass. Batteries and electrical
devices are dropped because their dedicated collection streams are outside this
five-class task. Unidentified litter, catch-all objects, and objects whose
composition cannot be resolved are dropped or marked ambiguous rather than
forced into `RESTMUELL`.

## TACO multi-object photographs

TACO provides object annotations, so the merger does not assign a photograph's
whole-scene label from a random object. It considers annotations whose category
has a `MAP` rule, selects the largest bounding-box area, then breaks ties by
annotation ID and category name. It clips that box to the image and writes a
deterministic object crop; `bbox_used` records the original COCO box. If no
mapped annotation exists, the image is excluded. This creates one training
example per source image and avoids counting the same multi-object scene as
several independent photographs.

## German disposal context

These are conservative dataset-label rules, not a universal municipal disposal
guarantee. Packaging and local collection guidance matter: the yellow bag/bin
is principally for packaging, and packaging-glass collection is not for
ceramics, porcelain, drinking glasses, or crystal. Local bio-waste acceptance
also varies. Review borderline samples and consult the municipality's
instructions before deployment. Background references:

- [Umweltbundesamt: waste separation](https://www.umweltbundesamt.de/themen/abfall-ressourcen/abfallentsorgung/muelltrennung)
- [Umweltbundesamt: waste glass](https://www.umweltbundesamt.de/themen/abfall-ressourcen/abfallwirtschaft/abfallarten/altglas)
- [Umweltbundesamt: bio-waste](https://www.umweltbundesamt.de/themen/abfall-ressourcen/abfallwirtschaft/abfallarten/bioabfall)

The UBA guidance and local municipal rules take precedence over this mapping.
Preserve `source_dataset`, `original_label`, and the mapping version in derived
data so that provisional labels remain auditable.
