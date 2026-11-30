# Building extraction recovery, cache-first

Do not update files while the previous GPU job is running. After it completes,
retain the original `data/building-proposal-learning` directory unchanged.

```powershell
conda activate geofathom-dino
python -u scripts/building_native_recovery.py --trained data/building-proposal-learning/trained --output data/building-native-recovery-audit --audit-only
```

This reads the original cached proposals and reports actual individual/union
performance, original learned raw/corrected outputs, native candidate oracle
and size-specific ceiling on the original 387-reference validation split. It
does not fit a new neural network. Remove `--audit-only` and use a fresh output
directory to evaluate a small CPU quality model trained on the independent
training groups. No checkpoint is overwritten or deployed. Its training-weighted
scores are not calibrated probabilities; validation selects a working threshold.

The historical three legacy models can be added to the same training cache
without rerunning SAM3, HiSup or PolyWorld:

```powershell
python -u scripts/building_legacy_capture.py all --authorized
```

This step performs NEW inference on the training/validation chips for the
missing legacy families using exact previously reviewed weights and existing
environments. It is optional until the audit shows an actual need. It is
resumable. The original network is scored on its original families even after
legacy cache addition. If a checkpoint or environment is missing, stop at the
reported blocker rather than installing arbitrary dependencies.

For a no-inference comparison of the old and new families on the existing
frozen Massachusetts ROIs:

```powershell
$baseline = "data/building-urban48-upgrade/four-model-studies/71bed99f234188b8afa2a758e846a1993d6a3a1294ebc740ebf1bde9d94425f9/report.json"
$plan = "data/building-urban48-upgrade/plans/$((Get-Content $baseline -Raw | ConvertFrom-Json).parent_plan).json"
python -u scripts/building_frozen_recovery.py --baseline-report $baseline --plan $plan --report data/building-native-frozen-comparison.json
```

This compares both directions of the previously validated consensus and fixed
fusion policies, adds independent semantic proposals at small seed sizes, and
tests cross-family intersection/union recovery. It does not tune against
Massachusetts labels. No inference claim is made for unobserved structures,
off-nadir footprints, or unavailable models. A validation improvement is not a
held-out test result. Production promotion is deliberately not automatic.

## Independent dense recovery

The existing native DINO checkpoint can be evaluated without fitting:

```powershell
python -u scripts/building_native_dense.py validate --output data/native-dense-validation --authorized
```

The native vote/watershed decoder adds a separately measured instance recovery
path. An optional `improve` action warm-starts from the prior checkpoint with a
bounded pixel-space/object-IoU objective; no new checkpoint is saved unless
validation improves over the existing native decoders without degrading F1@50.
This is not a claim that warm-start training is necessary or will succeed.

The frozen comparison now also includes peer-supported instance partition
recovery and native boundary graph cuts. It keeps all original hypotheses.
Quality ranking persists numeric tree data only after a same-validation
improvement; it is never automatically deployed. Existing proof of accuracy is
not transferable to untested sensors or geographic regions.

The independent research APIs do not imply the web production worker has
adopted them. Medium-resolution MRPolyBuild requires its original sensor domain;
LOFT requires real roof/offset outputs and a separate ground-footprint protocol.
Do not infer perspective correction from image translation against reference labels.

## Unified actual imagery workflow

`scripts/building_unified_aoi.py` uses the existing local conda environments,
reviewed model checkpoints, sealed AOI predictions and native recovery chain
shared with the frozen study. It exports GeoTIFF/GeoJSON/CSV for GIS import.
The runtime manifest uses the existing expert batch fields. It executes the
selected experts, preserves completed caches, reports blocked experts, and
requires explicit --allow-partial before exporting a subset. It never installs
dependencies. The current in-memory route has a 1,048,576-pixel limit; the
existing disk streaming workflow remains the large-scene route.

For example, with a reviewed runtime manifest:
```powershell
python -u scripts/building_unified_aoi.py --source data/real-aoi/columbus/columbus-1024.tif --work data/unified-aoi-cache --output data/unified-aoi-result --runtime data/building-expert-runtime.json --authorized
```
Do not run this example unless the image and runtime manifest actually exist.
Observed outlines and oblique ground footprints are distinct products.
The latter requires genuine LOFT offset outputs and is never labeled as
survey-grade positional accuracy. MRPolyBuild is not routed onto high-resolution
imagery. Unreleased/missing weights are blockers, not synthetic outputs.


## Cache-only consolidated acceptance

After the original training has fully completed:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/Building-Recovery.ps1
```

This workflow does not fit a network or capture a new model. It reads verified
historical candidates, checks the original checkpoint and compares the new
common recovery pipeline against the previous models on the frozen ROIs. The
trained proposal network participates in a separate joint ablation, never as
a silent replacement. Optional `-UseNativeCache` reuses matching historical
DINO native fields and fails explicitly if those fields are missing.

## Current unified routes

The unified AOI CLI accepts an optional `--proposal-checkpoint` with the
original learned correction directory, verifies matching model identities and
scores only admitted families. For observed scenes above 1M pixels it now
uses bounded overlapping local inference windows, immutable window results,
disk-backed global instance stitching and exact-support vector export.
The existing Web local-building panel accepts unified receipts for preview
and saving reviewed features. This is not server-managed arbitrary upstream
execution. Browser import retains its file and feature limits.

For an operator-confirmed ground-registered projected image with measured
height above ground in apparent roof pixel coordinates, `--geometry
relief-ground --height-raster PATH --view-azimuth DEGREES --view-zenith
DEGREES` enables local parallel-ray relief projection. Azimuth is grid north
clockwise toward the sensor. No invented height/pose and no generic roof/ground
claim. RPC/bundle adjustment and verified footprint accuracy need actual
sensor calibration data.

The optional native dense warm-start action supports `--adapt-rank 4` or 8
to adapt attention projections of the existing merged DINO checkpoint and
uses region-balanced sampling plus bounded radiometric augmentation. This is
not joint fine-tuning of the independent upstream expert networks. No extra
training is initiated by the cache-only acceptance entrypoint.

A fitted portable quality ranker can now be loaded into a frozen evaluation
using `--quality-ranker PATH` only if its exact source-family identities and
feature implementation match and training/model-selection geography is
disjoint. It is evaluated as an independent ablation. No automatic promotion.

## Managed Web execution

The existing local operator can explicitly enable a background unified
building job by setting `GEOFATHOM_BUILDING_UNIFIED_PROFILE` to a reviewed
JSON file. Required keys are schema `building-unified-operator-profile`,
authorized=true, models (explicit list including unibuild), runtime (path to
the reviewed runtime manifest), and runtime_sha256 (SHA-256 of that file).
Optional keys: study, data, native_checkpoint, native_backbone,
proposal_checkpoint, environment (default geofathom-dino), timeout_seconds.
Paths are operator-configured, never submitted from the browser. The existing
admin token, queue, image snapshot, accelerator lease, cancellation, artifact
hash verification, and GIS review panel are reused. No dependency setup,
training, automatic partial success or model promotion is performed by this job.
The CLI remains the resumable research route; managed jobs use isolated
temporary work and publish only complete output.


## Final development-test entrypoint

`Building-Recovery.ps1` now performs a cache/identity preflight before
scoring. `-PreflightOnly` verifies the frozen inputs and original proposal
checkpoint without neural inference; default execution additionally audits
the training validation split and compares all historical measured recipes,
the original trained network alone, and unified recovery. Reports separate
core and all complete instances, size strata, topology and regional scores.
They never promote a model based on a development set or treat an oracle
ceiling as actual accuracy. `-UseNativeCache` is optional and requires
matching pre-existing dense field receipts; no capture or retraining is
triggered by this script. If preflight fails, preserve all historical work.
