# Independent building experts

This research workflow evaluates pretrained experts on exactly the frozen
Urban48 development ROI plan. No training, no held-out test, no automatic
model promotion, and no changes to old raw prediction caches.

| Expert | Source | Local path |
| --- | --- | --- |
| HiSup | CrowdAI HRNet48 official checkpoint | Direct adapter, pinned code |
| SAM 3 | Meta official gated checkpoint | Direct text-prompt adapter, explicitly pinned local checkout |
| ACPV-Net | Official WHU checkpoint and upstream VAE/VMamba | Direct WHU adapter (DDIM + VAE + vertex extraction + PSLG) |
| LOFT | Official BONAI research checkpoint | Direct adapter, roof and predicted footprint offset separate |
| HOT DINOv3-L | Official decoder-only checkpoint | Import native probability outputs from complete upstream encoder/decoder |

Run each model in a separate reviewed environment. CUDA kernels, legacy
MMCV/MMDetection, model permissions, GPU memory and numerical execution
must be verified locally. Do not change the existing geofathom-dino
environment. No implicit weight downloads and no unsafe pickle fallback.
HiSup uses the published CrowdAI configuration (300px source, internal
512px input); SAM 3 internally resizes its 512px source tile. Neither
resizing operation adds observed detail. LOFT can predict a displaced
roof or ground footprint; compare both, do not treat them as independent
votes. ACPV's published exterior-then-hole ring convention is handled explicitly;
standard COCO polygon unions are not interpreted as holes. HOT large is a dense semantic
expert, not a native instance detector.

## Common commands

```powershell
python scripts/building_expert_study.py catalog
python scripts/building_expert_study.py prepare --model hisup --plan $plan --suite
```

Use the exact same plan, halo, dataset, old results and output parameters
as the previous nine-scene study. Preserve the previous --small-pass
setting; it controls the old raw pool lookup during scoring. Preparation
writes image-only tiles and a hash-bound inputs.json. No reference rasters
or annotations are exported. Repeat prepare for sam3, acpv, loft, and
hot-dino-large. Paths are under data/building-experts/<model>.

For the direct adapters, clone the official repository in a separate
directory, check out the catalog revision (SAM3: explicitly provide the
reviewed revision), obtain the authorized weights and review all
dependencies. HiSup direct official checkpoint link is in catalog.
For SAM3 request access at https://huggingface.co/facebook/sam3.
For LOFT the official weights and digest are at
https://huggingface.co/jwwangchn/BONAI. Use the upstream project's
environment setup; legacy runtime compatibility is not established.

```powershell
$checkpoint = (Resolve-Path 'data/weights/hisup/crowdai_hrnet48_e100.pth').Path
$hash = (Get-FileHash $checkpoint -Algorithm SHA256).Hash.ToLower()
python scripts/building_expert_study.py capture --model hisup --upstream data/upstream/HiSup --checkpoint $checkpoint --checkpoint-sha256 $hash --device cuda --authorized --limit 1
```

Remove --limit 1 after the first tile succeeds; this reuses the smoke tile.
Partial captures cannot enter scoring. GPU allocator telemetry is reported,
not proof of kernel execution.

Repeat with the actual SAM3, LOFT and ACPV paths and their own isolated Python
environments. For SAM3 also specify --upstream-revision with the reviewed
commit. The locally computed hash identifies the file; it is not proof
that the source is authentic. Review licensing and checkpoint origin
before authorizing. A rejected tensor-only checkpoint is a blocker; do
not bypass it. Completed tile receipts allow continuation after an
interruption without redoing identical prediction work.

## External expert outputs

ACPV: see https://github.com/HeinzJiao/ACPV-Net#inference-and-topological-reconstruction.
Use the published WHU checkpoint and both VAE/VMamba files in an isolated
upstream-compatible environment. The direct adapter executes binary
WHU inference, DDIM-200, latent decoding, vertex extraction, then PSLG
for building class 1. Add `--auxiliary vae=PATH vmamba=PATH` to capture.
It uses strict weight matching, which may reject an incompatible published
artifact instead of proceeding with randomly initialized layers.
The compiled selective-scan environment may require WSL2. Upstream
GPU compatibility, runtime and real-weight inference are unverified.

HOT: https://huggingface.co/kshitijrajsharma/dinov3-hot-buildings.
The large checkpoint contains only the decoder. Run the actual complete
ViT-L/16 + UperNet upstream with the published normalization. Export the
native 256x256 probabilities, not logits, not a small-model ONNX. No
direct large-model loader is asserted here.

The external HOT outputs require an explicit JSON manifest with input_sha256
from inputs.json, checkpoint_sha256, and tiles keyed by the numeric
tile_id as strings. HOT values are objects with file (relative .npy path) and sha256, for a
finite floating probability array of shape (256,256). The producer must
provide actual outputs for every tile. The importer verifies identity
and bytes but cannot independently attest how externally supplied
predictions were generated. Include the upstream commit, auxiliary
weight identities and exact command in your external experiment records.
Capture imports with --predictions PATH and the reviewed checkpoint/hash.

## Score

```powershell
python scripts/building_expert_study.py score --plan $plan --suite --models hisup sam3 loft
```

Add acpv and hot-dino-large only when their capture receipts exist.
Reports include independent expert Core IoU50/75/90 scores, per-scene
oracle, old-plus-each and union oracle. All candidate masks are mapped
back to the original image grid. Exact duplicates are removed; tile-edge
alternatives remain, so oracle is deliberately optimistic. Actual
per-expert competition is independent of old semantic gates. No
cross-model confidence calibration or automatic fusion/routing is
claimed. The study uses the original raw/resolved base pool, not the
trained native DINO checkpoint; compare on the same ROI and reference
contract before interpreting improvement.

Synthetic tests cover grid transforms, candidate attribution, basic
polygon conversion, roof offsets and oracle compatibility. Real
upstream inference and GPU acceptance remain outstanding.

HiSup's pinned HRNet code uses legacy NumPy `np.int`, removed in NumPy
1.24, and polygon code uses `np.int0`. The local adapter restores these
aliases only during HiSup construction and inference and removes any
aliases it added afterward. Do not downgrade NumPy further or edit the
pinned upstream checkout to fix these aliases. Real-weight smoke tests
remain required.

### Reuse an exact historical baseline

If raw pool keys changed, pass `--baseline-report PATH` to score. This
reads the sealed four-model report, resolves its exact raw receipt hashes,
checks the model, source, native layout, ROI and halo, and verifies the
recomputed old oracle counts at every threshold. Missing original receipts
remain a hard error; no resolved-only substitution or recapture is performed.
The historical raw receipt path is checked against its own identity, not the
current adapter hash. This accommodates changed adapter/AST fingerprints
without claiming new inference provenance. Existing expert predictions are
read unchanged; do not recapture completed experts merely to score them.

Historical producer fingerprints include the outer raw adapter hash and the
nested model adapter/driver hashes. All are retained in the sealed historical
receipt; they are not compared against the current Python AST or code hash.
Physical grid dimensions and model/checkpoint identity remain exact; only
GSD floating-point fields permit a small numerical tolerance (relative 1e-6,
absolute 1e-8 m). Other mismatches report field names, not just a receipt hash.
