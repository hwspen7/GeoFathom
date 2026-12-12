# Incremental urban building reconstruction

This workflow fixes the inference/assembly path exposed by Urban48. It remains
development-only and does not claim an accuracy increase before real GPU
validation. Existing model weights, original prediction bundles, original
coverage failures, reports, and test splits remain unchanged.

## Run on the existing Windows checkout

Activate the regular `geofathom` environment at the repository root. Model work
uses the existing `geofathom-pix2poly` and `geofathom-sampolybuild` environments.
It reuses the sealed Urban48 UniBuild predictions and pinned local weights.

```powershell
git pull --ff-only

# Print physical grids, planned tile counts and completed scene passes. No GPU.
python tooling/building_extraction/building_urban_upgrade.py plan

# Eight fixed representative scenes, with resumable raw tile/scene caches.
python tooling/building_extraction/building_urban48.py upgrade --authorized --vectors

# Reconstruct and evaluate cached predictions after a geometry/report change.
python tooling/building_extraction/building_urban_upgrade.py evaluate --vectors

# Full48 is a separate explicit step after reviewing the pilot report.
python tooling/building_extraction/building_urban48.py upgrade --scope full --authorized --vectors
```

The default pilot includes Somerville residential, Lowell dense, Devens
industrial, Longwood hospital, Back Bay traditional, Logan transport, Gillette
sports and Worcester background. Selection is fixed before prediction and does
not depend on model success. A pilot report is not a full validation result.
The full command reuses pilot scene passes; neither command automatically
launches the legacy 4096/8192 large-scene stress suite.

Output is under `data/building-urban48-upgrade/`: sealed plans, content-addressed
raw tiles, stitched scene grids, routed ROI grids, and separate versioned
evaluations. The final stdout identifies the exact `report.json`. With
`--vectors`, each sample also has native/WGS84 polygons, GeoTIFFs and geometry
CSV under that evaluation's `vectors/` directory.

## Implemented capabilities

| Capability | Implementation | Evidence still needed |
| --- | --- | --- |
| SAM scale/capacity | Overlapping physical-scale tiles, 1024 input windows, explicit 512-instance per-tile cap, lower official polygon threshold, isolated batches of up to 16 tiles | Real proposal counts, saturation, recall, memory and time |
| Physical multiscale | Detail target 0.30m plus image-derived context GSD; actual effective GSD and enlargement clamp recorded | Area-stratified controlled comparison |
| Global identities | Shared streaming overlap graph for both neural models, mutual-best links and disjoint core ownership | Seam-specific remaining errors |
| Instance separation | Supported multiple instance seeds, conflict-graph split/merge guards | Dense-scene false splits/merges |
| Precise boundaries | Semantic/image-gradient boundary band with connectivity, hole and collision guards | Strict-IoU gains without background regressions |
| Courtyard reconstruction | Enclosed low-building evidence, roof ring and independent model hole/image contrast; explicit native Polygon interiors | Courtyard precision/recall and shadow errors |
| Large complex roofs | Image-derived coarse context field of view plus complete-object corroboration and bounded foreground changes | Longwood, airport and stadium object integrity |
| Risk second pass | Structural disagreement/boundary priority, at most 8 ROIs and 25% summed ROI pixels per scene; 0.20m target | Quality versus extra inference cost |
| Performance | Content-addressed tiles/scenes/ROIs, lazy model load and bounded SAM batches | Cold/warm wall time on the actual GPU |
| Vector quality | Optional guarded orthogonal/TLS outlines, exact raster-cell support, interior rings and nonoverlap audit | Positional accuracy against independent truth |
| Reference quality | Original scores plus separate shift sensitivity, fragmented-reference counts and source-date/type inventories | Manual imagery/reference review |

The SAM cap is applied in the runner hook **after** upstream `infer_auto.py`
sets its 100-instance default. Legacy predictor calls retain their original
settings. Edge and ROI inputs are padded to 1024 square before the official
resize, preserving scale and aspect ratio. Resizing and stitching never use
reference masks. An empty instance output on a strongly semantic-positive
scene stops remaining GPU work after preserving the diagnostic prediction.

The risk priority is not a calibrated probability. The evaluation separately
fits region-held-out correctness models for IoU 0.50 and 0.75. No confidence
cutoff automatically deletes buildings. SAM ROI predictions undergo the same
whole-object collision/topology checks as other proposals.

## Cache and evaluation contracts

Raw tiles are keyed by model/checkpoint, inference code, RGB bytes, source-valid
mask and shape. Complete scenes additionally bind physical scale, tiling,
stitching and optional guidance. Pilot/full selection is absent from these
keys. Reports bind label/dataset identity and reconstruction/scoring code.
Every reuse checks the receipt and array checksum; corruption raises an error
instead of silently training or rerunning against different inputs. A process
interruption can lose an unfinished batch, not previously committed tiles.

Changing fusion, courtyard thresholds, vector export or scoring runs evaluation
again without invalidating neural tiles. Changing an inference dependency
invalidates affected predictions. Editing a dataset requires a newly frozen
dataset and matching validated prediction manifests; existing frozen datasets
must never be edited in place. Source-identical raw tile entries can still be
reused in that new study.

Semantic guidance is optional (`--guided` in the direct runner). It skips only
low-semantic windows and retains periodic sentinel windows. It is off by
default because a semantic false negative must not silently remove model
coverage. Guided and unguided scene caches have different identities.

Each evaluation includes the original consensus, existing `coverage_only`
baseline, tiled Pix, tiled SAM, multiscale, reconstruction and risk-refined
ablations. The development screen compares new policies against the stronger
`coverage_only` baseline, preserving physical area bins, complete/visible
scores, regional macro averages, background errors, split/merge diagnostics
and courtyard outcomes. No automatic promotion, test scoring or reported
global generalization is performed.

The chip reconstruction path retains its explicit 16,777,216-pixel resampled
grid budget. Complete upgraded fusion for the separate 8192 scenes now uses
the disk-backed path described in [large-scene reconstruction and validation](BUILDING_URBAN_DEEP.md).
Its synthetic 8192 regression establishes streaming behavior; real pretrained
large-scene accuracy remains a separate operator GPU measurement.

## Local regression checks

```powershell
python -m pytest -q tests/geospatial_vision/test_building_upgrade.py tests/geospatial_vision/test_building_external.py tests/geospatial_vision/test_building_mosaic.py tests/geospatial_vision/test_building_scale_adaptive.py tests/geospatial_vision/test_building_urban_geometry.py tests/geospatial_vision/test_building_urban_fusion.py tests/geospatial_vision/test_building_urban20.py tests/geospatial_vision/test_building_urban48.py tests/geospatial_vision/test_building_urban96.py
```

Synthetic regression checks establish behavior and cache integrity. Actual
pretrained model accuracy and GPU throughput require the pilot/full commands
with the operator's existing imagery and checkpoints.


## Bounded local diagnostics (Smoke / Quick)

```powershell
python tooling/building_extraction/building_urban_upgrade.py plan --scope smoke
python tooling/building_extraction/building_urban48.py upgrade --scope smoke --authorized
python tooling/building_extraction/building_urban_upgrade.py plan --scope quick
python tooling/building_extraction/building_urban48.py upgrade --scope quick --authorized --vectors
python tooling/building_extraction/building_urban_upgrade.py evaluate --scope quick --vectors
```

Smoke uses a local Longwood hospital crop; Quick adds Lowell dense, Devens
industrial and Worcester background crops. Each crop covers up to 120 m
per side and 512 native pixels per side. A fixed 3x3 candidate lattice and
frozen UniBuild semantic support select positive-site crops without labels;
the background crop is fixed at center. The plan records exact windows and
caps the basic neural tile count at 24/96. Risk second-pass inference is
disabled in these two diagnostic scopes. Raw tiles and scene crops have
verified cache identities; Smoke's crop is reused in Quick. Pilot/Full
continue unchanged. Cropped old model predictions are local baselines, not
a claim of equivalent full-scene context. The original reference identities
are preserved and clipped references remain subject to complete-only
metrics. Reports are explicitly roi_diagnostic_only, never pass development
screens or enter policy sweep/router fitting/independent acceptance. Actual
wall time requires operator measurement.


## Collapse diagnosis and adaptive reconstruction

The original smoke crop remains reproducible. Re-evaluate its existing neural
cache with the new source-health and fallback logic (no model execution):

```powershell
python tooling/building_extraction/building_urban_upgrade.py evaluate --scope smoke --vectors
```

The report preserves raw Pix, SAM and context scores and legacy multiscale
ablation. Reconstruction quarantines severe disagreement with strong semantic
foreground/background evidence, chooses a viable instance anchor, guards
foreground and existing holes, and evaluates a separate conservative
`guarded` candidate against the legacy coverage baseline. These heuristics
are not truth-based model selection or calibrated accuracy guarantees.
They can abstain incorrectly when the semantic model is wrong.

For a controlled Pix-only scale ablation on the same crop (SAM and context
cache identities remain unchanged):

```powershell
python tooling/building_extraction/building_urban_upgrade.py plan --scope smoke --pix-detail-gsd 0.44
python tooling/building_extraction/building_urban_upgrade.py all --scope smoke --pix-detail-gsd 0.44 --authorized --vectors
```

For complete-object and courtyard diagnostics:

```powershell
python tooling/building_extraction/building_urban_upgrade.py plan --scope smoke --roi-profile complete
python tooling/building_extraction/building_urban_upgrade.py all --scope smoke --roi-profile complete --authorized --vectors
python tooling/building_extraction/building_urban_upgrade.py plan --scope smoke --roi-profile courtyard
python tooling/building_extraction/building_urban_upgrade.py all --scope smoke --roi-profile courtyard --authorized --vectors
```

The complete profile requires at least three complete 15m² reference objects
per positive ROI, and the courtyard profile requires at least one enclosed,
observed reference hole. Crops are selected from frozen labels before new
predictions, not by score; the original label IDs and ROI provenance are
preserved. These intentionally reference-stratified diagnostics are never
eligible for full-scene screening, policy selection or router training.
The legacy profile preserves the original Longwood crop and cache.


## Object-level competition and cache-only replay

```powershell
python tooling/building_extraction/building_urban_object_study.py --vectors
```

The entry point preflights all previously measured Smoke caches (Longwood
0.30m and 0.44m, complete-reference and courtyard crops), then evaluates
new policies without running any neural model. It prints one aggregate
report path. Two Longwood scales are the same crop, not independent samples.

The stable legacy coverage partition remains the incumbent. Complete local
overlap components are compared by symmetric one-to-one assignment, strong
semantic evidence, image edges and independent family agreement. Pix scales
count once; SAM and UniBuild each count once. Unsupported splits/merges,
cut/unknown objects, courtyard filling, excessive loss, oversized conflicts
and near-tied incompatible proposals are rejected. The legacy reconstructed
and guarded variants remain separate ablations. Object competition, boundary
and courtyard results are scored independently; optional exports contain the
object-courtyard diagnostic candidate, not a promoted default.

To compare the two already cached scales on the same footprint, use
`evaluate --plan PLAN --alternate-plan OTHER_PLAN`. For new development
runs `--pix-scale-policy native` uses the source GSD for detail while
context remains roof-extent-adaptive. This is an experimental scale policy,
not a guarantee that native is optimal for every object. Existing fixed
scale plans and raw neural cache identities are unchanged.

The local candidate is intentionally conservative and bounded. Reference
labels never enter object competition. Its surrogate scores are not
calibrated accuracy. Full48 and independent geographic acceptance still
require real measured evidence; no candidate is automatically promoted.


## Strong-neighborhood reconstruction and verified courtyard diagnostics

Replay the exact original cohort (including the legacy courtyard crop) with
`python tooling/building_extraction/building_urban_object_study.py --vectors`. No neural worker
is invoked. New candidates are `local_reconstruction`, `local_boundary`,
and `local_courtyard`. The last candidate is exported alongside the previous
object-courtyard candidate under `vectors/sample-*/local-courtyard`.

The local method proposes strong source-to-incumbent subgroups rather than
skipping transitive multi-model components. Every actual overlap is closed
over the live incumbent before a transaction. Oversized source groups are
decomposed into complete single proposals, with strict pixel/object/operation
budgets. Cross-family corroborated seeds can generate a new watershed
partition; local edge/semantic energy searches generate new boundaries.
Hole proposals use per-object, family-deduplicated votes and reject shadow-like
evidence without two independent families. No real labels enter reconstruction.

The earlier courtyard selector used a different background-connectivity
definition from urban scoring. New `--roi-profile courtyard` uses the same
eight-connected background convention and verifies that the reference
inventory is nonzero under the actual metric before GPU work. The old
`courtyard-legacy` option is solely for reproducibility. Plan the new cohort
before running it; a different crop necessarily requires new inference.

```powershell
python tooling/building_extraction/building_urban_upgrade.py plan --scope smoke --roi-profile courtyard --pix-scale-policy adaptive
```

Adaptive detail uses native GSD and robust semantic roof-span estimates,
with a maximum twofold coarsening. Coarse context incorporates the upper tail
and largest roof; model-family evidence, not the number of scales, determines
local identity support. These are experimental routing heuristics, not
trained scale-selection probabilities.

Large disk fusion supports explicit `--object-reconstruction` on
`building_urban_deep.py large`; keep the original route otherwise.
It uses bounded complete-object halos and the existing stitching layer.
The local disk fusion lives in a separate module; existing raw and stitched
neural prediction identities are unchanged. Risk-stage receipts may change
with routing code; existing raw tiles remain reusable.
Do not run a real large GPU experiment until local accuracy and independent
qualification support it.
