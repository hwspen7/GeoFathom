# Building intelligence: all expert models and source data

This is a research/development system. A catalog record, implemented adapter,
successful smoke test, completed run, development improvement and independent
qualification are different milestones. No automatic deployment is enabled.

## Model catalog and execution contracts

| Model | Local execution path | Remaining acceptance dependency |
| --- | --- | --- |
| HiSup | Direct HRNet48; closed contour rings and dense-mask alternatives | Re-evaluate updated adapter; existing 48-tile result is immutable |
| SAM 3 | Direct image concept prompts | Meta access approval, compatible runtime |
| ACPV-Net | Direct WHU DDIM, VAE, vertices and PSLG | Full WHU, KL-f4 VAE and VMamba weights, compiled CUDA runtime |
| LOFT | Direct roof and footprint masks | BONAI checkpoint, compatible legacy MMCV |
| HOT DINOv3-L | Direct upstream Lightning loader plus separately supplied ViT-L | Actual upstream dinov3_hot package; strict tensor checks and true large encoder |
| RSPrompter | Direct WHU anchor MMDetection model | WHU checkpoint and local SAM base files |
| PolyR-CNN | Direct Detectron2 polygon and detector-box output | Actual matching ResNet50 CrowdAI weights not yet verified |
| RoIPoly | Direct RoIPoly corner decoder on sealed PolyR-CNN detector boxes | Actual matching ResNet50 CrowdAI weights; PolyR-CNN captures first |
| PolyWorld | Direct backbone, vertex head and matching graph | All three official weights, compatible CUDA |
| PolyFootNet | Explicit external COCO import contract only | Official repository has no executable released model/weights verified |
| MRPolyBuild | Separate official 8x medium-resolution GeoTIFF pipeline | Real 3–5 m 2048px RGB source, full Stage-2 checkpoint, Linux/WSL2 |
| Satlas Aerial | Frozen SwinB features and supervised building head | Actual aerial backbone weights and independently trained head |

RoIPoly's upstream API calls its proposal input gt_boxes; GeoFathom supplies
only independent predicted PolyR-CNN boxes, never reference annotations.
This is a correlated cascade, not the paper's exact Sparse R-CNN detector.
PolyR-CNN boxes are saved separately and do not enter the polygon oracle.

HiSup's updated adapter retains explicit holes and component masks; the
old completed 48-tile result remains readable without recapture. The new
scale ablation uses .5, 1, 2 scaling (interpolated views, not new measured
detail), original native grid mapping and same-family attribution. Use a
distinct descriptive workspace, e.g. data/building-experts-scale, for the
changed producer. Do not overwrite or mix prediction receipts. A completed
historical expert may still be scored by newer evaluation code.

MRPolyBuild is deliberately separate from the high-resolution nine-ROI
suite. Its 8x output is model-estimated geometry, not 8x measured detail.
Run tooling/building_extraction/building_medium_resolution.py in its upstream environment.

HOT Large uses the public model card's ViT-L/16 and dataset normalization.
It loads through the upstream dinov3_hot.model.DinoV3HotLit API, verifies
provided decoder tensors and missing trainable parameters, and requires a
24-block, 1024-dimensional encoder. The actual large runtime has not yet
been tested. Do not substitute small ONNX weights.

## One local orchestration entry point

Keep the five previously prepared workspaces. From the repository root:

```powershell
python tooling/building_extraction/building_expert_batch.py status
python tooling/building_extraction/building_expert_study.py catalog
python tooling/building_extraction/building_expert_batch.py template
```

Save the runtime template as a local JSON file. For each model set its actual
conda environment, reviewed local source directory, reviewed git revision
(where not pinned in the catalog), checkpoint path and SHA-256. Auxiliary
files must be supplied using the named roles. Do not invent file identities.

For the existing Massachusetts high-resolution suite:

```powershell
python tooling/building_extraction/building_expert_batch.py prepare --plan $plan --suite --models hisup sam3 acpv loft hot-dino-large rsprompter polyrcnn roipoly polyworld polyfootnet satlas-building
python tooling/building_extraction/building_expert_batch.py capture --runtime data/building-expert-runtime.json --authorized --limit 1
```

The capture command explicitly reports missing runtime/weight/data blockers
and exits nonzero if any remain. Once smoke tests pass, remove --limit 1.
Capture never downloads or installs arbitrary upstream software. Completed
captures are skipped by the batch runner, but score validates their actual
tile receipts. Separate conda environments avoid collisions; Linux-specific
upstream runtimes may require manual execution in WSL2.

A combined score requires an explicit completed expert set; it does not
silently ignore failed models. Example preserving the existing HiSup result:

```powershell
python tooling/building_extraction/building_expert_batch.py score --plan $plan --baseline-report $baseline --suite --models hisup
```

All original historical raw receipts are resolved by the exact hashes in
the sealed baseline report. Model weights, source image, layout, native
coordinates, halo and old oracle counts remain verified.

## Reviewed public artifacts

- HiSup: https://github.com/XJKunnn/pretrained_model/releases/download/pretrained_model/crowdai_hrnet48_e100.pth
- SAM 3: https://huggingface.co/facebook/sam3 (requires access)
- RSPrompter: https://huggingface.co/KyanChen/RSPrompter/resolve/main/WHU_anchor.pth
- LOFT: https://huggingface.co/jwwangchn/BONAI/resolve/main/BONAI-LOFT-ROA-F1Score-64.31.pth
- HOT Large decoder: https://huggingface.co/kshitijrajsharma/dinov3-hot-buildings/resolve/main/dinov3l_upernet_hot.ckpt
- HOT matching encoder: https://huggingface.co/kshitijrajsharma/dinov3/resolve/main/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
- Satlas aerial backbone: https://huggingface.co/allenai/satlas-pretrain/resolve/main/aerial_swinb_si.pth

Follow original licenses and review weights. A locally calculated digest
identifies bytes, not their authenticity. Tensor-only checkpoint loading
must not be bypassed. See upstream sources for additional required files.

Auxiliary roles: ACPV `vae` and `vmamba`; RSPrompter `sam` (SAM base
pytorch_model.bin with configuration files in the same directory);
PolyWorld `seg-head` and `matching` (primary is backbone); HOT and Satlas
`backbone`. Satlas primary checkpoint is the trained head.safetensors
with report.json next to it, not the original backbone.

## Global data import

```powershell
python tooling/building_extraction/building_global_dataset.py catalog
python tooling/building_extraction/building_global_dataset.py import --source-root data/global-sources --manifest data/global-source-manifest.json --output data/building-global --authorized
python tooling/building_extraction/building_global_dataset.py audit --dataset data/building-global/dataset.json
```

The eight named sources are ORBITaL-Net, HOT VHR, BONAI, WHU, CrowdAI,
SpaceNet, Inria and Deventer. Import supports binary and instance rasters,
COCO and georeferenced GeoJSON. Source manifests must be prepared from
actual downloaded licensed files. The manifest schema is global-building-import
with sources (per-source authorized and license_url), and samples with id,
region, group, split, source, scene, label_definition, image, label,
image_sha256, label_sha256, and format. Binary raster additionally requires
positive_values and background_values; COCO requires image_id, category_id
and coverage_complete; GeoJSON requires vector_crs, coverage_complete and
optional class_field/building_class. All paths are relative to source-root.
An explicit reviewed grid affine and CRS may be supplied for source chips
with external georeferencing. No fabricated georeferencing is introduced.

Binary labels remain binary; no fabricated instances are inferred from
connected components. Crowds and overlapping annotations become unknown.
Native DINO training currently requires fully observed independently
annotated instance chips, whereas Satlas training accepts valid semantic
support. Existing dataset contract permits at most 1000 chips per immutable
dataset; large-scale cross-shard training and actual source acquisition are
not completed. Geographic region, source-group and duplicate image split
checks are enforced within each frozen manifest.

Train the independent Satlas building head with:

```powershell
python tooling/building_extraction/building_satlas_train.py --dataset data/building-global/dataset.json --backbone PATH --output data/satlas-building-training --device cuda --authorized
```

## Quality, routing and native decoder

Expert scoring now includes per-reference best IoU, no-overlap vs poor
localization vs geometry-error counts, size-specific diagnostics, censored
reference counts, semantic union IoU and a label-dependent translation
sensitivity diagnostic. The latter cannot correct production predictions or
prove roof/footprint shift. Calibration examples exclude censored boundary
candidates. Fit only from at least three geographically disjoint development
regions, not the single Massachusetts region:

```powershell
python tooling/building_extraction/building_expert_calibration.py --reports REPORT_A REPORT_B REPORT_C --output data/expert-calibration.json
```

A supported calibration may be passed to score via --calibration; it
compares calibrated whole-object competition on disjoint regions. It is not
yet a fully learned production router/fusion model. Route advice uses real
GSD, declared off-nadir state and explicitly reviewed model list.

```powershell
python tooling/building_extraction/building_expert_batch.py route --image PATH --models MODEL_A MODEL_B
```

Native DINO validate now evaluates both original center/offset decoder and
the affinity/boundary/distance/corner graph alternative from the same trained
checkpoint. No retraining is required for the ablation. This does not prove
the original heads are accurate.

## Acceptance limitations

No new real upstream GPU inference has been performed by this change.
HiSup's earlier result (2/50 at IoU75, union unchanged 7/50) is not a
qualification. The other runtime adapters and global data sources still
require actual assets, compatible environments and held-region experiments.
PolyFootNet cannot be completed without the released model and source.
No new model is automatically promoted into production GeoAI.
