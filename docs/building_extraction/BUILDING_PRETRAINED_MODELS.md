# Pretrained building candidates

Status: local research adapters; no upstream checkpoint has been executed by CI. Existing HOT/WHU baseline remains unchanged. No remote code or weights are vendored. Obtain each checkpoint from its official README and review upstream code and checkpoint rights before use. UniBuild's pinned source has no declared license; do not distribute or use without applicable permission. SAMPolyBuild code is Apache-2.0; Pix2Poly code is MIT; checkpoint terms must be checked separately. Never enable unsafe pickle deserialization if a checkpoint is rejected.

## Pinned sources

| Candidate | Official repository | Revision |
|---|---|---|
| UniBuild | https://github.com/zhu-xlab/UniBuild | cfbbdf5682cb435000a19fe7f3f66c3cc341ccc6 |
| SAMPolyBuild | https://github.com/wchh-2000/SAMPolyBuild | 0edf90e3deb5170c141f396db0c77fa5c3295860 |
| Pix2Poly | https://github.com/yeshwanth95/Pix2Poly | 4e4c00359b41f31fe80f7fbdab0fa50eb7a46ab8 |

Each upstream runs in a separate operator-local process. Keep checkout clean and checkpoint outside it. Use the appropriate dependency environment; do not install SAM/Pix2Poly's legacy dependencies into the qualified GeoFathom CUDA environment. The external adapter requires GeoFathom's base dependencies (rasterio, scipy, shapely, pydantic, etc.). UniBuild uses its full HR-DPT checkpoint with strict state-dict load; no gated backbone download. It applies FP32 tile inference at 512/384, native overlap blending, one tile per batch, exact normalization and no upsampling. SAM uses its automatic WHU-mix runner (score .3), the published model's resize and result coordinates, no annotations. Its old Lightning/MMCV dependency compatibility and tensor-only checkpoint loading require real verification. Pix2Poly uses INRIA configuration, 224/168 native windows, no pretrained encoder download, greedy ring generation, and nearest-tile-center ownership; tile truncation and finite vertex capacity are limitations. Its older Transformers/TIMM stack requires isolation. All three require complete uint8 RGB chips <=2048 pixels per axis. No native large-AOI production integration yet.

## Validation-only procedure

`python tooling/building_extraction/building_external_predict.py --model unibuild --upstream LOCAL_REPO --checkpoint LOCAL_CHECKPOINT --dataset OLD/dataset.json --output NEW_SMOKE --device cuda --authorized --limit 1`

Only pass --authorized after verifying code and weight permissions. Smoke run must be finite, native aligned, and contain hash-bound artifacts. Run again without --limit into a fresh directory to generate all validation predictions. Replace --model and paths for SAMPolyBuild/Pix2Poly in their separate environments. Each produces a signed-by-hash (not cryptographic authentication) receipt, checkpoint SHA-256, source SHA-256, settings, duration, and peak PyTorch allocated memory; no test predictions are generated.

`python tooling/building_extraction/building_external_study.py --dataset OLD/dataset.json --baseline hotosm-dinov3s-buildings-fp32 whu-unetplusplus-efficientnet-b4 --bundles UNIBUILD_FULL SAM_FULL PIX_FULL --output NEW_COMPARISON --device cuda`

One bundle is sufficient. Full coverage, exact identity, native grid and valid support are mandatory. The prior flip/50:50/.35/adaptive/6 baseline remains fixed. The grid compares UniBuild alone/with baseline, native vector models, whole-instance semantic support, and greedy object consensus if both vector models are present. Raster collisions are resolved deterministically by confidence and source order; original rings retained, invalid rings and overlaps reported. For Pix2Poly the published score is constant 1, not calibrated confidence. No fabricated hole topology. Binary mask support is not a probability; calibration results are suppressed for vector aggregate reporting. Matching is a heuristic, not globally optimal. Selected native raster/feature bundles preserve the original CRS or pixel coordinates. They are not RFC7946 WGS84 GeoJSON.

This is only validation ranking. INRIA and WHU may overlap pretraining. Do not open the frozen test split or automatically promote candidates. Independent external regions and permission review, actual checkpoint load, GPU accuracy/parity, large-AOI tiling, production worker/API/UI integration are separate release gates.

## Optional UniBuild production conversion candidate

After authorized native inference, use `python tooling/building_extraction/building_unibuild_export.py --upstream LOCAL_REPO --checkpoint LOCAL_CHECKPOINT --sample VALIDATION_IMAGE --output NEW_EXPORT --authorized`. It exports one fixed 512×512 binary-probability head, checks the self-contained graph and CPU parity on up to two real native crops. It does not install the model. After review, copy model.onnx/model.json to the configured local model directory under a new matching identifier (never overwrite). Re-run building_gpu_acceptance.py and the full-image validation grid. The upstream overlap blend and GeoFathom halo-core tiler differ; CPU tile parity alone cannot establish deployment accuracy. Actual upstream export success is untested until real weights are available.

## Pix2Poly checkpoint transfer and encoder caching

Use --pix-variant inria, spacenet or whu (WHU requires 144 vertices instead of 192); default remains INRIA-compatible. --encoder-cache is opt-in: one encoder call per tile, same upstream autoregressive decoder and permutation assignment. Compare identical original and optimized runs using `python tooling/building_extraction/building_pix2poly_parity.py --dataset DATASET --original ORIGINAL --optimized CACHED`. Require byte-identical polygon payloads and exact instance partitions; this is chip-local numerical parity, not a universal speed guarantee.

`python tooling/building_extraction/building_transfer_study.py --dataset DATASET --baseline hotosm-dinov3s-buildings-fp32 whu-unetplusplus-efficientnet-b4 --bundles inria=INRIA_FULL spacenet=SPACENET_FULL whu=WHU_FULL --output NEW_TRANSFER --device cuda`

Multiple checkpoints of the same model can now be ranked in one run, with per-region metrics and explicit noninferiority rejection reasons. Native candidates remain included, and additive experiments preserve every primary pixel; only nonoverlapping whole secondary instances with enough semantic support may be added. No hard semantic filtering of the primary. Cross-checkpoint transfer on INRIA remains validation-only; use separately sourced imagery with documented provenance before deployment.

SAMPolyBuild automatic prediction now configures one CUDA device, batch size 1, zero loader workers, non-distributed execution and no ROI multiprocessing or training checkpoint callbacks. This avoids several Windows worker/legacy distributed hazards without changing the model weights. It still requires a compatible compiled MMCV distribution; the configuration is regression-tested but real upstream execution is not yet qualified.

UniBuild's published checkpoint can include NumPy numeric scalar training metadata. The restricted checkpoint loader uses a temporary allowlist for the legacy and current NumPy scalar names, NumPy dtype and concrete real numeric dtype classes. It never retries with weights_only=False, never auto-imports unknown globals, and requires a nonempty tensor-only state_dict plus strict model loading. This is not a sandbox; only load reviewed, authorized checkpoints. The actual checkpoint must still pass local GPU acceptance.


## Georeferenced AOI and fixed holdout workflows

These are operator-local workflows, not a public execution endpoint. Keep each established dependency environment isolated. Use only authorized upstream code and weights. SAM with an old runtime requires the explicitly verified tensor-only checkpoint digest; a hash is an identity check, not a substitute for safe conversion or permission. The 12-chip Pix2Poly cache acceptance is evidence only for that configuration/runtime.

### Frozen evaluation

From the existing ONNX environment, freeze fixed operating modes on the existing diagnostic dataset:

```powershell
$study="data/building-qualification-20261128-144423"
$dataset="$study/dataset.json"
$plan="$study/fixed-holdout-protocol.json"
python tooling/building_extraction/building_holdout.py freeze --dataset $dataset --validation-dataset $dataset --baseline hotosm-dinov3s-buildings-fp32 whu-unetplusplus-efficientnet-b4 --bundles "$study/unibuild-full" "$study/pix2poly-cached-full" "$study/sampolybuild-full" --output $plan
```

Run each external predictor in its own existing environment, with the same options and dependencies as its frozen validation bundle, adding `--holdout-protocol $plan` and a fresh output. Do not use --limit. Pix2Poly requires --encoder-cache for the specified cached validation bundle. Legacy SAM also requires --verified-checkpoint-sha256 with the exact tensor-only conversion digest.

```powershell
python tooling/building_extraction/building_holdout.py score --dataset $dataset --protocol $plan --bundles "$study/unibuild-holdout" "$study/pix2poly-holdout" "$study/sampolybuild-holdout" --output "$study/fixed-holdout-report" --device cuda
```

Score in the original ONNX environment. The current INRIA held-out chips are NOT independent of possible pretraining. Never tune on this report; it contains fixed mode scores, regional metrics, paired source-group confidence intervals and explicit support checks. The paired gate needs independent reference instances, at least 2 regions and at least 10 groups per region. Runtime/model/code hashes and source review are frozen before test inference.

For a new prospective study, create an inventory JSON with a "sources" list. Every entry requires group, region, image (local georeferenced uint8 RGB TIFF), instances (aligned integer reference instance TIFF, 0=background), source, acquisition, label_source, license, training_overlap_review and status (reviewed_disjoint, overlap_possible or unknown). Do not substitute model-generated labels for independent reference labels. `python tooling/building_extraction/prepare_building_holdout.py --development OLD_DATASET --inventory INVENTORY --output NEW_DIRECTORY` copies development bytes, tiles all eligible test pixels, writes dataset.json and source-audit.json. Use the new dataset in freeze/score, the original development dataset in --validation-dataset, and --source-audit NEW_DIRECTORY/source-audit.json. The review remains operator evidence, not independently authenticated training membership.

### Geographic inference

Choose the same source GeoTIFF for every mode, at most 16,777,216 source pixels and within tile/overlap/instance budgets. RGB inputs must be uint8, with a real CRS and affine transform. Unknown pixels remain nodata; filling masked context can affect adjacent predictions. No invented georeferencing.

```powershell
# geofathom-dino:
python tooling/building_extraction/building_aoi.py --mode fast --source $image --upstream data/upstream/UniBuild --checkpoint $uni --output data/aoi-fast --device cuda --authorized
# geofathom-pix2poly:
python tooling/building_extraction/building_aoi.py --mode precision --source $image --upstream data/upstream/Pix2Poly --checkpoint $pix --output data/aoi-precision --device cuda --authorized
# geofathom-sampolybuild, optional auxiliary:
python tooling/building_extraction/building_aoi.py --mode sam --source $image --upstream data/upstream/SAMPolyBuild --checkpoint $sam --verified-checkpoint-sha256 $samHash --output data/aoi-sam --device cuda --authorized
# original geofathom environment (with vision dependencies):
python tooling/building_extraction/building_aoi_research.py combine --source $image --fast data/aoi-fast --precision data/aoi-precision --sam data/aoi-sam --output data/aoi-research
```

For a task-based recommendation, use `python tooling/building_extraction/building_aoi_research.py plan --source $image --objective coverage|footprints|comparison` (select one literal objective). This is not a learned accuracy router. SAM is limited to 128 windows. Research preserves Precision primary output and exports an unqualified additive candidate separately. disagreement.tif bit codes: 1 Precision, 2 Fast, 4 SAM if supplied; 255 unknown. Agreement is not calibrated uncertainty.

Outputs include georeferenced instance/mask TIFFs, Fast probability TIFF, WGS84 footprints.geojson, native-CRS footprint bundle, building_geometry.csv, and a content-hashed manifest. Native pixel support guards prevent geometry edits that erase/add raster cells; positive-area overlap is audited. Unmatched seams remain separate, and footprint geometry is not surveyed positional accuracy. Full-scene memory is bounded; beyond the budget use a separately validated larger-scale tiling workflow.

In GeoAI > Building extraction > Pretrained building workflows, select the EXACT imported source image, import manifest.json and footprints.geojson, verify, preview/save pages of up to 100 buildings, and open page scientific figures. Browser checks the source identity and actual footprint bytes; the manifest is not a signed attestation. Local upstream execution is deliberately not exposed as a web API. Independent performance, larger-scene GPU throughput, and production deployment require real-data qualification.


### Partition diagnostics and holdout isolation

Cross-tile overlap matching considers near-threshold competing objects before
joining mutual-best instances; ambiguous links remain separate. Research
agreement reports now include partition-level split/merge candidates, objects
with no overlap, and weak-overlap-only objects. These are model disagreement
diagnostics, not calibrated errors. Fixed holdout records also include the same
partition diagnostic against independent reference IDs when present. The
predeclared diagnostic requires at least nine common pixels and at least 10%
coverage of both objects; these are not learned thresholds.

The freeze step rejects reuse of development source-group names, region names,
known source acquisition hashes or image hashes across separate manifests.
Geographic or pretraining overlap with different hashes remains a provenance
review requirement. Because the frozen scoring code changed, old fixed
protocols must not be silently reused; freeze a new protocol before test
inference without using prior test outcomes to tune it.


### Workload preflight and runtime measurements

The plan command now reports actual required windows, retained tile pixels,
and runnable status for each requested model. It does not silently substitute
another model when a requested run is blocked. Mosaic layout rejects excessive
window counts before allocation, and fully unknown semantic windows skip model
inference. AOI receipts include inference/stitch wall time, valid-pixel
throughput and (for in-process CUDA modes only) PyTorch allocator peaks.
These measurements are not total GPU memory, and SAM subprocess memory is
explicitly unavailable. The scene-size limit is unchanged until a larger
streaming implementation can be tested with real source imagery.


### Large-scene semantic streaming

In the isolated UniBuild environment, run:

```powershell
python tooling/building_extraction/building_stream.py --source $image --upstream data/upstream/UniBuild --checkpoint $uni --output data/stream-coverage --device cuda --authorized
```

The streaming path preserves the native affine transform and CRS, uses the
same overlapping Hann weights and shifted final windows, skips all-unknown
tiles, and writes each completed row band directly to probability.tif and
mask.tif. Its separate limits are 268,435,456 source pixels, 4096 windows and
128 MiB for the two float32 accumulation bands (not total memory). Actual
effective scene size depends on all limits. No global building IDs, instance
vectors, or browser footprint import are promised by this semantic-only path.
Real model/GPU and large geographic scene acceptance are still required.


### Corroborated three-model candidate

When SAM is available, AOI Research now requires a SAM addition to overlap a
Fast instance at IoU >= 0.6, with the Fast corroborator disjoint from Precision
ownership, and mean UniBuild support >= 0.7. The complete SAM object must also
be disjoint from the primary. Precision pixels and identities remain intact;
the additive candidate stays separate and unqualified. The external validation
study includes this fixed candidate for comparison on development labels only.
Do not select it from holdout outcomes or describe agreement as independent
statistical confidence. Without SAM, the existing two-model candidate remains.


### Adaptive model routing and geometry

External development comparisons now include a fixed Fast-vs-Precision
ridge-regression routing experiment using RGB brightness, contrast, chroma,
and directional gradients. It leaves regions out when at least three are
available, otherwise source groups; four source groups are required. Source
groups are equally weighted. Out-of-range features and predicted gains below
the fixed margin retain Precision. The profile is validation-only and not
automatically installed or used for the frozen holdout.

Guarded outline simplification now searches multiple tolerances but accepts
only inward, topology-preserving candidates with identical raster support
and the existing strict area-loss allowance. Paired qualification also rejects
different reference object counts and groups assigned to multiple regions.


### Disk-backed global instance raster

Use the isolated Pix2Poly environment with the existing authorized checkpoint:

```powershell
python tooling/building_extraction/building_stream.py --mode precision --source $image --upstream data/upstream/Pix2Poly --checkpoint $pix --output data/stream-instances --device cuda --authorized
```

This path spools predicted tiles once, constructs the guarded overlap graph,
writes disjoint ownership bands, and assigns global connected IDs with a
second disk-backed relabel pass. The scratch estimate is capped at 4 GiB;
the local object graph and provisional connected components are separately
bounded. Output is a georeferenced instance raster and mask with explicit
NoData. Large-scene global vector export is not yet part of this workflow.
The synthetic parity test compares the resulting global partition with the
existing in-memory stitcher, not real pretrained accuracy. Both streaming
modes report in-process CUDA allocator peaks when CUDA is used.


### Optional global vector and object-risk research

Add --vectors to the Precision streaming command to export WGS84 GeoJSON,
native-CRS footprints and a geometry CSV. Per-object bounding boxes are
scanned from raster blocks and checked before polygonization. Every native
polygon must reproduce its complete ID raster support; no full-scene
geometry list is retained. Oversized object windows or total bounding-box
work fail the staged vector run rather than silently dropping buildings.
This is not a global WGS84 topology or positional-accuracy certification.

External development evaluation now reports one-to-one instance correctness
calibration for the fixed UniBuild semantic candidate when independent
reference instances are available. Source-group crossfit, group-macro Brier
scores and risk/coverage curves remain validation-only. Polygon model binary
support is not treated as a confidence probability. The frozen protocol code
hash changes; do not reuse old receipts after code changes.


### Fixed high-IoU shape candidate

The development grid now retains the previous corroborated additive recipe
and adds one guarded whole-object alternative. It requires matched IoU >=
0.75, mean directional semantic evidence on changed pixels >= 0.65 for
additions and <= 0.35 for removals, unchanged hole count, connected support,
limited area change and no collision with other ownership. This candidate
changes native raster pixels; it is not the exact-support vector fitting
operation. It is not assumed to improve Object75. The frozen protocol now
compares corroborated Research, legacy Consensus and a separate shape
candidate alongside fixed Fast, Precision, SAM and baseline. Freeze a fresh
protocol before scoring an untouched holdout; do not refreeze to tune on
previously observed test outcomes.


### Guarded routing and structural object risk

The original five-feature router and scalar calibration remain as diagnostic
controls. The guarded router adds multiscale texture, observed intensity tails
and directional structure. It requires at least 20 source groups and three
regions; nested inner group crossfit must show a positive lower bootstrap
gain and >= 0.01 mean gain before an outer region may use Fast. Insufficient
evidence retains Precision. A positive development result is not deployment
qualification. Structural risk compares scalar and multivariate regularized
logistic models on identical held-out source groups, using object morphology,
boundary/context support and model agreement. It separately measures IoU50
and IoU75 correctness, Brier, pooled AUC and risk/coverage. This is a
post-inference quality diagnostic, not a model-selection shortcut.


### Prospective paired comparison and measured streaming telemetry

The holdout report includes direct, predeclared paired comparisons against
native Precision and between the shape and corroborated candidates.
The paired gates and bootstrap intervals are not selection scores and cannot
justify tuning on the observed holdout. Use source-audited independent
acquisitions, with at least two regions and ten source groups per region for
the existing paired gate. A router development study separately requires
three regions and twenty source groups; more may be needed for useful evidence.

Streaming receipts record measured wall time for loading, inference, stitching
and raster output, separate vector-export wall time, observed-pixel throughput
and in-process PyTorch allocator peaks. The figures describe that exact
operator-local run, not device-wide memory or a synthetic GPU benchmark.
Use a fresh output directory for each run, retain the source and checkpoint
hashes, and compare repeated runs before claiming reproducible performance.


### Independent streaming artifact audit

Run without model weights or CUDA, using the original source and Precision
result directory: `python tooling/building_extraction/building_stream_audit.py --source SOURCE.tif
--result RESULT_DIRECTORY --output NEW_AUDIT.json`. The audit checks sealed
receipt and byte hashes, original source validity, contiguous IDs, binary
mask, native support, vector and CSV area attributes, projected overlap and
geographic round-trip error. The metric gate requires a metre-based
projected CRS; overlap tolerance is 1e-6 square metres and coordinate
round-trip tolerance is 0.001 metres. It is not survey or detection accuracy.
A failed consistency gate returns a nonzero exit code. Invalid or excessive
inputs fail closed. See docs/building_extraction/BUILDING_STREAM_BENCHMARK_20261128.md for the
operator-reported Columbus benchmark.
