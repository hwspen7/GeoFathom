# Local building research workflows

All commands run from the repository root. Use the existing model-specific
Conda environments and retain all original local data. No downloaded images,
checkpoints or generated artifacts are committed. The Windows wrapper chooses
the environment; all Python commands can also be executed directly in the
appropriate active environment. Model execution requires explicit authorization.

Install only the data utilities in the main environment if missing:
```powershell
conda activate geofathom
python -m pip install "huggingface-hub>=0.26,<2" "pycocotools>=2.0.8,<3" "pystac-client>=0.8,<1" "planetary-computer>=1,<2"
```

| Action | Python command (with relevant environment active) |
|---|---|
| P3 inventory | `python tooling/building_extraction/building_p3.py inventory` |
| P3 image metadata | `python tooling/building_extraction/building_p3.py metadata` |
| P3 label smoke | `python tooling/building_extraction/building_p3.py smoke` |
| Pinned NAIP acquisition | `python tooling/building_extraction/building_columbus.py --output data/real-aoi/columbus-new` |
| Checkpoint lookup | `python tooling/building_extraction/building_local.py checkpoints` |
| Fast 8192 | `python tooling/building_extraction/building_local.py run --mode fast --size 8192 --authorized` |
| Precision 4096 | `python tooling/building_extraction/building_local.py run --mode precision --size 4096 --authorized` |
| Fast repeat | `python tooling/building_extraction/building_local.py repeat --mode fast --size 8192 --authorized` |
| Precision repeat | `python tooling/building_extraction/building_local.py repeat --mode precision --size 1024 --authorized` |
| Compare existing results | `python tooling/building_extraction/building_local.py compare --previous DIR1 --repeat DIR2` |
| Global audit | `python tooling/building_extraction/building_local.py audit --size 8192` |

Windows one-command examples:
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File tooling/building_extraction/Building-Local.ps1 -Action Smoke
powershell -NoProfile -ExecutionPolicy Bypass -File tooling/building_extraction/Building-Local.ps1 -Action Repeat -Mode Precision -Size 1024 -Authorized
powershell -NoProfile -ExecutionPolicy Bypass -File tooling/building_extraction/Building-Local.ps1 -Action Audit
```

The defaults refer to the existing operator study
`data/building-qualification-20261128-144423` and
`data/real-aoi/columbus`. Override with --study, --source, --checkpoint,
--upstream, --results or --previous as appropriate; the PowerShell wrapper
supports -Study, -Checkpoint and -Previous. A checkpoint must match the
study receipt even when explicitly provided. All runs use fresh outputs.
Repeated runs compare actual files and sealed receipts, not merely reported
hash strings. The audit retains its existing metric-CRS requirements.

P3 is pinned to abaec3f49593511f9b09988147e8efb3830a2383. The smoke action
downloads only the three validation images and required validation annotation
files; overlapping labels, crowd and invalid source pixels are unknown (-1).
It saves report.json and three instance rasters. No test labels are read.
This is a format smoke test, not a frozen holdout or proof of training disjointness.
No CRS is invented for unreferenced imagery. The NAIP utility uses a pinned
item and native center windows; its GeoTIFF encoding may differ from earlier
ad hoc downloads, so its new source receipt must be used for new experiments.

Existing training, study, inference, holdout, plotting and audit scripts remain
the source of truth; these convenience commands do not replace them.


### P3 individual-building coverage

The smoke test now selects the first actually annotated validation image by
numeric image index for each region, rather than assuming image0 is labeled.
Missing individual-building coverage is recorded explicitly in region_coverage.
A successful format smoke may cover fewer than three regions; check
all_requested_regions_converted before any multi-region claim. Building-block
labels are never substituted for individual-building instances. The upstream
history includes removal of NY building annotations (2025-08-12, 64717cd);
the pinned inventory and actual COCO image records determine coverage.
No test annotation contents are accessed. If coverage is insufficient, use
another independent individual-building source for the missing regions.


### Open Cities supplemental candidate source inventory

Run `python tooling/building_extraction/building_open_cities.py` to enumerate actual Tier-1
image/label metadata pairs from the public Open Cities archive (DOI
10.34911/rdnt.f94cxb). This downloads STAC JSON only, records missing pairs
and hashes metadata, and saves a local inventory. Scene counts are candidate
groups, not proof of independence. The 2019-10-29 timestamp is a documented
placeholder where acquisition dates are unknown. OSM/Zanzibar labels
require completeness, alignment, license and training-overlap review.
Do not claim a qualified holdout from this inventory. The current pinned P3
individual-building validation source has 458 annotated CH images only
(operator-reported smoke result); NY and NZ do not have matching labels.


### Open Cities candidate preparation

The inventory's actual region codes include ptn and znz (Pointe-Noire and
Zanzibar). Use the existing inventory, without redownloading it:

```powershell
python tooling/building_extraction/building_open_cities_prepare.py plan
python tooling/building_extraction/building_open_cities_prepare.py prepare --plan data/open-cities/plan-REPLACE.json
```

The default pilot chooses one scene per city and eight nonoverlapping
512-pixel native windows per scene, before any label geometry is read.
Use `plan --all-scenes` to include all paired scenes (up to 512 chips).
The plan is hash-sealed. Preparation uses raster window reads of remote
COGs and downloads bounded GeoJSON references, reprojects explicitly,
rasterizes instance ownership and masks overlaps/unknown pixels. Invalid
reference polygons with finite projected coordinates are quarantined: their
native bounding envelopes plus a conservative pixel margin are unknown, not
repaired labels. Unlocatable references exclude the scene without replacement. Candidate outputs
include per-chip hashes and original reference hashes. The candidate
manifest intentionally has no train/test assignments. City-level grouping
is conservative; no label completeness, independence or model accuracy
qualification is implied. Review provenance, acquisition alignment and
label coverage before creating a formal study or holdout. The original full
COG is not downloaded or byte-hashed; do not describe the metadata digest
as a full-source checksum.


The original sealed pilot plan can be reused after the reference-quarantine
update. Reports preserve original GeoJSON, list each suspect feature index,
reason and bounds, count suspect pixels, distinguish planned and retained
chips, and list excluded scenes. A completely unusable batch saves its
audit report and exits nonzero. No sample is substituted after labels are read.
The modern Shapely array transform supports 2.0+ without the deprecated
ops.transform adapter. Suspect-reference masking is a conservative development
policy, not correction of authoritative ground truth.


### Large reference files

Full-scene annotation files can exceed the original 128 MiB cap. Install
`ijson>=3.3,<4` in the main environment and reuse the frozen sampling plan.
The default per-file download budget is now 2048 MiB, configurable with
`--label-max-mib` up to 4096 MiB. Downloaded reference snapshots are cached
in data/open-cities/reference-cache, with SHA-256 verification on reuse.
The cache binds URL, STAC metadata identity and downloaded bytes, not the
immutability of the remote server. Delete the relevant cache entry only
when deliberately creating a new source snapshot; do not edit cached files.
Candidate packages preserve originals via hard links where supported or
copies otherwise; treat both as immutable. Disk reserve checks apply to
downloads and copies. A streaming JSON scan validates top-level CRS even
if declared after features, checks all feature geometry, and retains only
polygons/envelopes relevant to the predetermined windows. Total scanned
features and retained geometry memory are separately bounded. Issue counts
are complete for successfully scanned scenes; detail records are capped at
10000 and truncation is reported. Unknown geometry masking and the original
scientific qualification limits remain unchanged.


### Audit and assemble the complete candidate batch

Run `python tooling/building_extraction/building_candidate_audit.py audit --candidate CANDIDATE/candidate.json --plan PLAN.json`.
This checks each scene receipt, original reference hash, planned sample identity,
GeoTIFF bytes, native affine/CRS, image validity, semantic unknown pixels,
instance support and regional counts. The output is an independently computed
local consistency report, not an independent accuracy qualification.

Use `assemble --candidate CANDIDATE/candidate.json --plan PLAN.json --development OLD/dataset.json`
to audit again and copy all candidate chips into the original validation split.
Original training/validation/test assignments are retained; the combined dataset
is explicitly development-only and cannot be used as a new holdout. The existing
external comparison retains prediction arrays in memory and has a 768 MiB
admission limit. Do not launch the full multi-model comparison until its
disk-backed evaluation path is available.


### Large multi-region development comparison

The external predictor now supports partial source validity: invalid RGB is
zero-filled for inference, semantic probabilities are -1 and instance IDs 0
outside observed image support. Reference unknown labels are excluded only
during scoring. Model output masks are not interpreted as reference labels.
SAM runs in batches of at most 16; seeds are reset by sample/batch index.
The new inference settings are recorded, so old frozen protocols must not
be reused after this code change.

The predictor and comparison each accept --resume. An output-name.work
directory retains immutable per-sample receipts; resume requires exact
dataset fingerprint, settings/model/code identity and verified bytes.
Completed final outputs are never overwritten. The external comparison
reads prediction grids one sample at a time, caches baseline arrays on disk,
and records the full candidate grid, per-region and per-group metrics with
equal-weight macro summaries, and pooled results. Risk calibration is not
partially fitted when its 250000-object evidence budget is exceeded.
Selected native exports reflect evaluation support (including unknown
reference masks), not deployment predictions. The result remains development
only; pretraining overlap and source independence are unverified.


### Unified local launcher

After assembling the full development dataset, activate geofathom and run:
```powershell
python tooling/building_extraction/building_multiregion.py predict --model unibuild --authorized
python tooling/building_extraction/building_multiregion.py predict --model pix2poly --authorized
python tooling/building_extraction/building_multiregion.py predict --model sampolybuild --authorized
python tooling/building_extraction/building_multiregion.py compare
```
Or run `python tooling/building_extraction/building_multiregion.py all --authorized` to perform
these stages in order. The launcher verifies the previous study's exact
checkpoint hashes and uses geofathom-dino, geofathom-pix2poly and
geofathom-sampolybuild for each respective model. Override a single model's
environment with --environment or checkpoint with --checkpoint; permission
to use the upstream models and weights is still required. Results default
to data/building-multiregion-results. Re-running after interruption resumes
matching workspaces and verifies completed prediction bundles instead of
rerunning them. Do not run concurrent processes on the same workspace.
No test inference or model promotion is performed by the launcher.


### SAM output path compatibility

The pinned SAMPolyBuild COCO metric constructs its mask filename by replacing
every occurrence of "results" in the full path. In directories such as
building-multiregion-results this changes the parent path and raises an I/O
error after prediction. GeoFathom consumes polygon records only; the adapter
now requests polygon-only serialization while retaining the upstream update
and its original mask-derived polygon scores. The upstream checkout is not
modified. An exception during metric.compute resets accumulated states before
re-raising, so teardown does not obscure the original failure.

If a first-batch failure occurred before any saved prediction, archive the
old sampolybuild.work directory before restarting. Its identity binds the old
adapter hash and cannot be resumed with changed code. Completed UniBuild and
Pix2Poly bundles can be reused after receipt verification. Do not discard
any completed bundle.


### SAM batch process isolation

The official MMEngine visualizer is a process-global named instance. Repeated
runner construction can reuse the previous batch's deleted temporary directory.
Each SAM batch now executes in a new interpreter using the same Conda Python,
with its own temporary directory, deterministic seed, source/checkpoint identity
checks and sealed response. The subprocess exit must succeed before any
prediction is saved. This avoids stale visualizer/registry/trainer state and
releases all GPU allocations between batches. The reported SAM peak is the
maximum PyTorch allocated memory among workers in the current invocation only.
An old SAM workspace must be archived before restarting because its code and
execution settings differ; completed other model bundles remain reusable.


### Urban reference-density diagnostic (no inference)

Run after the complete multi-region comparison:
```powershell
python tooling/building_extraction/building_urban_audit.py --contact-sheets
```
This verifies the frozen dataset, comparison selection and all per-sample
work receipts, then recomputes all 53 recipes by reference coverage strata:
zero, (0,1%), [1%,5%), [5%,20%), and >=20%. It also reports all positive
chips, >=5% coverage, all chips, per-region results, local geodesic GSD and
reference instance sizes. Empty-reference chips use background false
positive rates and unmatched predictions instead of undefined building F1.
Output includes report.json, ranking.csv, review.csv and optional RGB contact
sheets. Density is a reference-label proxy, not a verified urban classification;
review imagery and annotation completeness before constructing a separate
urban-focused development set. No prior predictions or reports are altered,
no test scores are read, and no model is promoted.


### Physical-scale and instance-integrity pilot

```powershell
python tooling/building_extraction/building_scale_pilot.py plan
python tooling/building_extraction/building_scale_pilot.py all --authorized
```

The deterministic pilot selects at most four existing validation chips per
region (density-stratified, not prediction-selected). It reuses the complete
UniBuild/Pix2Poly/SAMPolyBuild bundles and runs only Pix2Poly at native,
0.15 m and 0.30 m target GSD with the existing pinned checkpoint. Actual
effective scale, clipping limits and original native grids are recorded;
unknown GSD falls back to native scale. Weighted anti-aliased RGB resampling
and nearest pixel-centre ID mapping preserve support, with cross-window
graph stitching. A native crop cannot supply context outside its boundaries.
The comparison evaluates 13 fixed policies including bidirectional consensus,
supported multiscale additions and vector-seeded instance separation.
It reports legacy connected-polygon scores plus independent one-to-one
ID-level IoU matching and complete-reference-only diagnostics. Neither
changes the original evaluation. Region-held-out risk and routing are
diagnostic, never deployment qualification. Per-scale predictions are
sealed and reused after interruption. The original 419-image report and
all model bundles remain unchanged.


The pilot additionally compares the original eight risk features with sixteen
identity-aware features, including agreement at three physical scales,
approximate physical area, GSD availability, shape compactness, crop-edge
and unknown-edge exposure. Both versions use the same region-held-out folds,
the same native ID-level one-to-one correctness targets, and the same
predicted objects. Reference unknown regions affect correctness eligibility,
not inference features. These results are diagnostic, not deployment gates.


### Object-level refinement, real context, and physical evaluation

```powershell
python tooling/building_extraction/building_object_refinement.py reuse
python tooling/building_extraction/building_object_refinement.py all --authorized
python tooling/building_extraction/building_object_refinement.py validate
```

The first command is CPU-only, comparing the same sealed 32-chip pilot. The
second additionally reads real padded windows from audited Open Cities
source scenes, checks the exact frozen core bytes and georeference, and
runs Pix2Poly at 15/30 cm scales. Missing source locators (e.g. pixel-only
Chicago chips) are explicitly unavailable, not invented context. The
source plan must match the dataset candidate audit. Context is evaluated on
the same frozen cores with a paired subset report. Network and integrity
errors fail closed. Per-sample context and metric receipts support restart.
The third command compares native-only strategies on the full cached
validation dataset; it performs no new neural inference.

Whole-object arbitration uses semantic support, cross-family agreement and
scale agreement, preserving entire accepted shapes. Completion admits only
bounded single-owner expansions with unchanged connectivity/hole counts or
isolated supported components. Physical area strata report visible area;
edge/unknown-touching reference instances are tracked, and complete-object
evaluation ignores unmatched predictions only when most of their observed
area belongs to excluded references. Existing historical metrics are not
rewritten. The original minimum-nine-pixel filter is retained alongside an
unfiltered diagnostic.

Risk feature families and regularization are selected inside nested
region-held-out folds. Cost routing compares a declared workload proxy and,
for the all command, actual local timing of four deterministic sample calls
per model plus measured scale/context work. Estimated seconds are not an
end-to-end latency guarantee. No test scoring or automatic promotion.


### Urban building refinement: primary target >=30 m²

```powershell
python tooling/building_extraction/building_urban_study.py
```

No new GPU inference. Reuses all 419 validation samples, the three sealed
prediction bundles and the previous object-refinement report. Nine policies
include unchanged Fast, SAM-led Consensus and Completed Native controls.
Per-sample control scores must match historical receipts. Selective geometry
replacement handles one-to-one edits, supported splits and conservative
disconnected merges as transactions with semantic energy, coverage,
collision, courtyard, topology and crop/unknown guards. Coverage recovery
adds supported disjoint objects and small single-owner extensions without
changing primary ownership. Separate candidate and control evaluations
retain all historical full-scale metrics and explicitly report physical area
bands <10, 10–30, 30–100, 100–500, 500–2000, 2000–10000 and >=10000 m².
Primary urban metrics cover >=30 m² complete objects, with visible-area
diagnostics, small-reference matching, unknown-GSD strata, hole retention
and split/merge conflict counts. Region-balanced noninferiority guards
prevent a single region from dominating selection. Eight-feature reliability
is re-evaluated on identical region-held-out targets; no deletion or
automatic model promotion.

The operator-local disk mosaic accepts aligned model probability/instance
rasters (all nodata -1), not reference rasters. It fuses overlapping
windows and uses the existing global overlap graph to assign connected
IDs. Optional orthogonal vector fitting uses orientation concentration
and exact native-cell, inward, topology and displacement guards, falling
back to the existing arbitrary-direction fit for irregular structures.
Use `tooling/building_extraction/building_urban_mosaic.py --help` for the explicit inputs.
This is a bounded operator workflow, not a browser-integrated neural
inference mode.

For new urban holdout data, use reviewed independent image/instance
inventories with `prepare_building_holdout.py`, preferably 1024-pixel
chips where coverage and resolution warrant them. Before predictions,
run `building_urban_holdout_audit.py --help` to check known-GSD and
complete core-object support. It does not certify the references or
download new data, and its planning screen is not qualification. The
existing holdout protocol must be extended and frozen for any selected
urban algorithm before test scoring.


### New urban20 development dataset (MassGIS)

```powershell
python tooling/building_extraction/building_urban20_data.py --authorized
# Inspect coverage.json and sites/*/review.jpg before new inference.
python tooling/building_extraction/building_urban20_study.py all --authorized
```

The preparation creates a new dataset; the old 419-chip development
dataset, predictions and reports remain immutable. The 24 targeted urban
windows and two background-control candidates are fixed before model
inference, nonoverlapping, 1024/2048 pixels, at tile LOD18/19 from the
MassGIS spring-2025 rendered RGB orthophoto service. Building labels come
from the MassGIS Building Structures feature layer. Query complete object
IDs, retrieve feature batches, verify coverage and source edit date, hash
source tiles, retain raw GeoJSON, rasterize without deleting small labels,
mark overlaps and invalid reference envelopes unknown, and write image/
outline review sheets. Public roofprints have mixed vintages and may use
AI-assisted updates; this is development evidence, not independent ground
truth. Rendered grid GSD is calculated geodesically, not assumed to be the
native 15cm source acquisition. No new test results are used.

The coverage gate requires five metro areas, at least 1000 complete
>=20m2 references, at least 50 per metro, 60 >=500m2, 20 >=2000m2,
four >=10000m2 and eight complete core courtyard buildings. These are
planning targets, not promised counts. If the gate fails, inspect the
coverage report and improve the predeclared AOI inventory before GPU work.
Five Massachusetts metros are not geographically independent global data.

The study runs the three previously pinned checkpoints on the new
validation split and compares fourteen policies, including whole-object
corroborated >=20m2 coverage recovery with courtyard, source validity and
ownership guards. Existing small objects are preserved. Full-scale metrics
are retained; the 20m2 primary complete-object scores use the new area bins.
Historical urban_score calls still default to 30m2 for reproducibility.
Evaluation includes scene/region breakdowns, eight-feature risk calibration
and explicit background evidence/noninferiority checks. A missing true
background scene prevents promotion screening, rather than implying a pass.
No policy is promoted automatically; independent geographically diverse
holdout data remain necessary.


### Urban96 one-command development workflow

```powershell
python tooling/building_extraction/building_urban96.py all --authorized
```

The fixed 96 MassGIS candidate windows cover 11 scene intentions and multiple
Massachusetts regions. The standard accuracy study uses real rendered imagery
at LOD17–20, 1024/2048 pixels, including wider geographic views for large
facilities. This does not claim native source resolution. Actual area coverage
and label provenance are audited before inference. The stronger planning
targets (10,000 complete >=20m2 references, 1,000 >=500m2, 300 >=2000m2,
80 >=10000m2, 200 core courtyard buildings) are not guaranteed by site count.
If the gate fails, the report is preserved and inference stops. Review data
and revise prospective sampling rather than silently reducing targets.

After the 14-policy three-model accuracy study, six matched-extent higher-LOD
4096/8192-pixel scenes exercise existing UniBuild semantic and Pix2Poly global
instance/vector streaming. This is a separate operator stress study, not
three-model large-scene accuracy validation. Per-scene completed outputs and
verified prediction caches are reused. Interrupted individual large scene
streaming runs restart that scene. All commands require local checkpoints,
existing Conda environments and sufficient disk. `plan` retrieves metadata
and prints tile/pixel/model-window budgets without downloads; `prepare`,
`study`, and `large` run individual phases. The source is spring leaf-off
imagery with mixed-vintage roofprint/footprint references; no human review,
independent global validation or seasonal robustness is implied.


The large-scene stage also computes bandwise full-scene UniBuild/Pix2Poly
semantic F1 and sparse global Pix2Poly instance IoU50/75 and >=20m2 complete
object diagnostics against the same frozen public polygons. Reference IDs
are stable across bands; one-row halos prevent artificial band truncation.
This is still development data, and SAM/fusion are only evaluated in the
96 standard scenes.


### Urban48 / 15 m² (replacement development workflow)

```powershell
git pull --ff-only
python tooling/building_extraction/building_urban48.py all --authorized
```

New independent output roots `data/building-urban48-development` and
`data/building-urban48-results` do not import interrupted urban96 downloads,
workspaces or predictions. Previously pinned weights and the untouched
legacy train/test split are retained. Subsequent restarts of this new
workflow reuse only its own verified receipts. All 48 prospective windows
cover 11 scene intentions and 11 Massachusetts regional groups; 40
2048-pixel windows preserve broader coverage, eight 1024-pixel windows
control cost and preserve local scene coverage. The primary threshold is
15 m² in inventory, complete/visible evaluation, corroborated recovery,
and bandwise large-scene scoring. Default 20/30m² calls remain compatible.
Full-scale labels remain intact.

Coverage must demonstrate 6000 complete >=15m², 5000 >=30m², 2500
>=100m², 600 >=500m², 200 >=2000m², 40 >=10000m² and 100 core courtyard
buildings, with at least eight regions having 50 core objects, all scene
intentions, and one empty observed-reference control. These counts are
targets, not actual coverage. Failure stops before neural inference and
preserves the dataset/coverage report. Standard 14-policy evaluation uses
three models; the four higher-LOD large-scene tests (Logan 8192, Devens,
Longwood, Gillette 4096) use UniBuild/Pix2Poly streaming and global
Pix2Poly instance scoring only. Source and label review and geographically
independent holdout are still required. `plan` gives workloads without
downloading imagery; `prepare`, `study`, `large` run individual phases.


### Explicit post-inventory urban48 development admission

```powershell
git pull --ff-only
python tooling/building_extraction/building_urban48.py all --authorized --development-admission
```

Use this only for the existing frozen 48-scene 15m² dataset. The launcher
skips preparation when that snapshot exists, verifies the original dataset,
plan, all scene receipts and recomputes the original coverage report.
Only the two specialist minima for development are 25 complete >=10000m²
and 50 complete core courtyard buildings. Original targets 40 and 100,
all other checks, accuracy gates, and original coverage files remain
unchanged. The post-inventory admission decision, remaining specialist
deficits and original coverage hash are recorded in standard and large
reports. This is not independent validation, not a qualification or
automatic promotion. Without the explicit switch, the original gate
continues to apply.
