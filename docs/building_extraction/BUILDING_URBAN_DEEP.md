# Large-scene reconstruction and evidence-driven validation

This extends the incremental Urban48 workflow with a disk-backed complete
fusion path. It does not turn synthetic tests into a pretrained GPU accuracy
claim, and it does not certify unseen-region performance without real data.

## What changed

| Previous gap | Implementation | Remaining empirical evidence |
| --- | --- | --- |
| No new real GPU accuracy report | Source/checkpoint-bound CUDA kernel probes plus an evidence aggregator for measured Urban48 and independent reports | Run on the operator GPU with the actual weights and imagery |
| 8192 fusion stopped at a 16M resampled grid | Windowed warped reads, disk instance rasters, all three models, multiscale global identities, bounded whole-object halos, global risk ROIs, final fusion and vector export | Real pretrained large-scene accuracy/time/VRAM |
| Mostly heuristic routing | Region-held-out logistic failure model, shared inference descriptors, balanced groups and distribution-shift abstention | Fit/validate on new pilot predictions; unsupported fits retain an explicit fallback |
| Roof shadows mistaken for courtyards | Multiplicative illumination/chromaticity checks; shadow-like holes require two corroborating instance views | Courtyard precision and shadow errors on reviewed references |
| Untested scale/geometry thresholds | Nine predeclared geometry policies per measured GSD plan, immutable cached measurements and region-held-out selection | Measure additional GSDs when comparing scales |
| No geographic final validation | Frozen weights/settings/router/code, actual footprint exclusion buffer, all-development-split checks, reviewed source provenance and fixed regional comparisons | Supply and score genuinely new reviewed regions |

## Windows: inspect and run the 8192 scene

From the repository root in the `geofathom` environment:

```powershell
git pull --ff-only

# Read the already downloaded Logan source; print workloads without GPU work.
python tooling/building_extraction/building_urban_deep.py large-plan

# Explicit complete large-scene run; resumes verified model tiles/stages.
python tooling/building_extraction/building_urban_deep.py large --authorized --vectors
```

The default source is the original frozen
`data/building-urban48-results/large-stream/transport-logan/source/image.tif`.
Use `--source PATH` for another georeferenced uint8 RGB source. No imagery is
downloaded implicitly. Three original pinned checkpoint identities and the
existing isolated model environments are reused. UniBuild runs in
`geofathom-dino`, Pix in `geofathom-pix2poly`, SAM in
`geofathom-sampolybuild`.

`--semantic PATH` can reuse an existing UniBuild probability raster only when
its adjacent sealed manifest binds the same source and checkpoint. With no
such argument, the semantic model is also computed with persistent tile
cache. Source masks/overviews/auxiliary sidecars are part of stage identity.

The coarse context GSD is adapted from a bounded semantic overview and roof
extent. This is an image-only rule, fixed before seeing reference labels.
The plan prints a lower-bound context workload before semantic inference;
the actual derived target is printed and sealed afterward.

Output under `data/building-urban-deep/` separates raw tiles, neural stages,
risk routes, risk rasters and versioned final runs. The final stdout gives the
exact `manifest.json`. Optional `--features PATH` scores the matched public
GeoJSON references using the existing bandwise evaluator, for both tiled Pix
and fused instances. Those mixed-vintage references remain development
diagnostics.

## Memory and identity contracts

The disk path accepts up to 268,435,456 scene pixels and 16,384 tiled inference
windows within explicit streaming/scratch budgets. An 8192 source is not
rejected by the chip workflow's 16,777,216-resampled-pixel limit. Source RGB,
model masks and the resampled scene are never loaded as full-scene arrays.
Scratch demand is checked before global assembly; up to 8 GiB is explicitly
allowed for a stage when free disk permits it. The disk workflow explicitly
bounds the shared GDAL block cache to 64 MiB rather than a host-RAM percentage.

Each fusion window includes the complete source-object boxes needed by its
requested tile, within a 4,194,304-pixel local refinement budget. It does not
recursively chase every neighboring roof in an expanded halo. A source object
exceeding the local refinement budget retains the primary model's observed
support and is reported as a conservative deferral. This is **not** a claim
that every arbitrarily large single building receives full local refinement.
The complete scene still produces a global connected native instance raster.

Known global identities may have two disconnected visible arms inside a local
window. Their existing ID is preserved until the final global connected pass,
rather than prematurely treating the arms as two buildings. Vector export
checks exact native cells, interior rings and connected support. Its explicit
per-object contour window allowance is 16,777,216 pixels; outward expansion
and altered support remain forbidden.

Counts in overlapping reconstruction diagnostics are processing events, not
unique recovered-building counts. The final instance/vector outputs supply
unique geometry. Large warm runs verify artifacts and reuse the previous
measurement; an old cold duration is not presented as a new warm benchmark.

## Train and activate structural failure routing

First generate an upgraded pilot report; copy the exact evaluation directory
printed by that run:

```powershell
python tooling/building_extraction/building_urban48.py upgrade --authorized --vectors

python tooling/building_extraction/building_urban_deep.py fit-router `
  --evaluation data/building-urban48-upgrade/evaluations/EVALUATION_ID `
  --output data/building-risk-router.json

python tooling/building_extraction/building_urban_upgrade.py all --authorized --vectors `
  --router data/building-risk-router.json
```

The fitting target is the **pre-routing Pix object's** one-to-one correctness
at IoU 0.75. Reference labels provide targets only. The same sixteen
prediction/physical features are used for fitting and large/chip routing.
Four source regions and both correctness outcomes are required. Each region
is held out in turn; the learned ranker must beat a group-balanced prior in
Brier score and chance AUC before it is used. Out-of-distribution objects
retain an explicit heuristic fallback. The output is a development-supported
probability estimate, not independently calibrated confidence.

Chip routing retains its eight-ROI/25%-summed-pixel allowance. Large routing
uses one global budget of 25% summed native ROI pixels and at most 64 regions,
not a fresh budget for every overlapping fusion window. Crop/unknown-cut
proposals and ownership conflicts are rejected whole. Pass the trained router
to the large path with `--router data/building-risk-router.json`.

## Controlled threshold and scale study

```powershell
# Use the sealed plan path printed by the upgraded pilot.
python tooling/building_extraction/building_urban_deep.py sweep `
  --plans data/building-urban48-upgrade/plans/PLAN_ID.json `
  --output data/building-threshold-study
```

This performs no neural inference. It compares context IoU guards
0.68/0.72/0.80 and minimum courtyard areas 2/4/8 m² on identical cached
predictions and reviewed eligible pixels. Positive scenes use complete-core
F1@0.75; empty-reference scenes use observed background correctness. Scores
are balanced by region, and each reported policy-choice fold excludes its
evaluated region from selection. The final development-selected policy is
saved as `selection.json`.

Pass multiple `--plans` from separately measured detail GSDs to compare scales.
Their dataset and fixed scene inventory must match. Generating a genuinely
new GSD can require new GPU inference; changing only geometry thresholds does
not. Effective GSD and enlargement clamps remain recorded. Test scenes are
rejected by the sweep. Apply the chosen settings to a large run with
`--policy data/building-threshold-study/selection.json`.

## Real CUDA evidence and acceptance report

```powershell
python tooling/building_extraction/building_urban_deep.py probes --authorized `
  --output data/building-gpu-evidence-run1

python tooling/building_extraction/building_urban_deep.py acceptance `
  --evaluation data/building-urban48-upgrade/evaluations/EVALUATION_ID `
  --probe-directory data/building-gpu-evidence-run1 `
  --output data/building-evidence.json
```

Each isolated model environment measures a real source crop using the pinned
weights. The profiler records observed CUDA kernel events, device/runtime,
peak allocator memory, source window and output digest. SAM is profiled in
its actual child process. Missing CUDA/CUPTI evidence cannot pass by advertising
a provider name or running a CPU fallback. Probe timing includes the declared
model-load/warmup scope and is not an end-to-end throughput benchmark. Use a
fresh output directory for a new hardware-evidence attempt.

The aggregator requires matching source/checkpoint identities. It separately
reports whether complete48 and independent geographic evidence exists. A pilot
or synthetic test cannot satisfy those checks. `complete_evidence` means all
required evidence is present, not that a quality target or deployment gate has
been met. No command automatically promotes a model.

## Freeze and score independent geographic regions

Prepare a new immutable instance-labeled dataset using the existing dataset
tools and a real source audit. At least two test regions must be outside all
development train/validation/test source footprints, region/group identities
and acquisition hashes. The default exclusion buffer is 1000 projected metres
in EPSG:6933. This engineering buffer is not a survey-distance claim.

```powershell
python tooling/building_extraction/building_urban_deep.py freeze-independent `
  --holdout data/independent-building-regions/dataset.json `
  --source-audit data/independent-building-regions/source-audit.json `
  --policy data/building-threshold-study/selection.json `
  --router data/building-risk-router.json `
  --output data/building-independent-protocol.json

python tooling/building_extraction/building_urban_deep.py independent --authorized --vectors `
  --holdout data/independent-building-regions/dataset.json `
  --protocol data/building-independent-protocol.json `
  --output data/building-independent-results
```

The audit accounts for every test group with `source`, `acquisition`,
`label_source`, `license`, `training_overlap_review` and explicit
`status: reviewed_disjoint`. Supply that status only after an actual review;
the software does not establish pretraining independence from a filename.
Source masks and auxiliary sidecars are frozen with the test inventory.

Weights, code/scoring dependencies, GSD policy, geometry thresholds and router
are fixed before evaluation. Code or inventory changes are rejected on reuse.
The output-directory ledger prevents substituting another protocol while
resuming that result. It is not a global registry across intentionally new
output directories; do not retune against an already inspected test set.

The final report contains fixed tiled-Pix and reconstructed comparisons by
region, a paired region bootstrap interval, source-review status and no
automatic winner. Two or a few regions can yield unstable intervals. The
audit remains operator-reviewed, not independently certified. Pass this report
to `acceptance --independent-report PATH` to account for that evidence.

## Regression checks

```powershell
python -m pytest -q tests/geospatial_vision/test_building_deep.py tests/geospatial_vision/test_building_upgrade.py

$env:GEOFATHOM_8192_RECONSTRUCTION = '1'
python -m pytest -q tests/geospatial_vision/test_building_deep.py -k real_8192
Remove-Item Env:GEOFATHOM_8192_RECONSTRUCTION
```

The explicit 8192 regression writes real disk rasters and checks the complete
fusion path, oversized connected arms, courtyard holes, unknown masks and
native vector support. Its predictors/reference fields are synthetic. It
proves the streaming engineering behavior, not pretrained accuracy.
