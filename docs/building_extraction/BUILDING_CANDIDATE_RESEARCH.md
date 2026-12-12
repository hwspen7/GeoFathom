# Building candidate research — frozen-plan ceiling diagnosis

This is an experimental candidate pipeline, not a new production default.
The existing three-model inference, legacy caches and evaluation outputs are
unchanged. Do not run large images or train external models before diagnosing
candidate recall.

## First: zero-GPU diagnostic

On the Windows host, in the geofathom environment:

```powershell
$plan = ".\data\building-urban48-upgrade\plans\7891f480da4d2f4cf8ae982a26f364c3c4c79ed92bf48c80db8dd3b570f36301.json"
python tooling/building_extraction/building_candidate_study.py cached --plan $plan
```

The resolved oracle includes prior stitched predictions, original bundle
instances, UniBuild-derived instances and Coverage Only. It reports maximum
one-to-one matches at IoU .25/.50/.75/.90 for complete core references,
per-reference best source and courtyard feasibility. It ignores mutual
candidate overlap, so its optimistic F1 is a relaxed selection ceiling, not
achieved accuracy. A low ceiling does not bound newly generated masks.

## Second: high-fidelity candidate capture

```powershell
python tooling/building_extraction/building_candidate_study.py plan --plan $plan
python tooling/building_extraction/building_candidate_study.py all --plan $plan --authorized
```

The default 96-pixel halo expands inference beyond the original scoring
window. The explicit 64-tile budget is checked before starting a model.
Raw capture uses separate versioned receipts; existing lossy ID-only caches
cannot reconstruct missing raw candidates. Each newly captured tile is
sealed before the next tile, so interruptions can resume. Pix2Poly preserves
vertex-index confidence, including invalid ring records for diagnostics.
SAM captures the original masks, polygons, classification and mask scores
after upstream detector NMS but before our ownership resolution.
Upstream NMS and decoding are not removed; no logits or missing proposals
are invented. Raw masks preserve interior holes. COCO polygon exterior
parts are grouped as one object. The halo candidate output resolves
ownership before clipping to the original frozen evaluation window.

Candidate confidence is uncalibrated. Candidate conflict optimization uses
exact bounded maximum-weight independent sets for small components, and
deterministic conservative approximate selection for large ones. This
does not guarantee improvement over the stable baseline. Raw and resolved
oracle results, individual model ceilings, candidate and halo selection
scores are reported separately. RGB and reference/prediction edge overlays
are provided for human georegistration and temporal/footprint review.
No reference shift is applied to prediction scores. Source-date counts
are scene-level provenance, not per-building verification.

## Learning

Generate multiple geographically distinct development reports with raw
candidate capture. Fit only after collecting >=200 eligible candidate
examples from >=4 geographic regions with both classes in each fold.

```powershell
python tooling/building_extraction/building_candidate_study.py fit --training-report REPORT1 --training-report REPORT2 --training-report REPORT3 --training-report REPORT4
```

The quality learner uses semantic, edge, physical area, topology, native
confidence and family-deduplicated agreement descriptors; the target is
complete-reference IoU75. Leave-region-out Brier score must improve over
the regional prior. Out-of-distribution features fall back to the
uncalibrated engineering score. Evaluation with a fitted model rejects
regions included in its fit. Training does not update external foundation
model weights. Fine-tuning, multi-task boundary/topology heads, and
independent geographic qualification require sufficient audited data and
real experiments; not established by the synthetic tests or Smoke study.


## Accuracy, registration and topology adaptation

Use the **existing** raw candidate receipts on the same frozen plan:

```powershell
python tooling/building_extraction/building_candidate_study.py evaluate --plan $plan --accuracy
```

The original baseline, clipped candidate selection and halo selection remain
separate. The new expanded halo candidate is experimental. It adds bounded
image-only signed-distance level-set perturbations, enclosed chromatically
distinct courtyard proposals, and small semantic components at several
thresholds. No truth or shifted reference is used in proposal generation.
The expanded oracle measures whether generation improved the available
selection ceiling. The strict output scores are unchanged in definition.
This is a native raster ablation, not a continuous vector export or
super-resolution reconstruction.

Registration uses exact CRS/Affine grid and pixel-center roundtrips, a
fixed-support +/-12 pixel integer search, half-pixel interpolated sensitivity,
correct east/north signed geodesic displacement, and local block diagnostics.
They do not prove reference misregistration. Control point diagnostics accept
independent survey or orthophoto ties only; separate noncollinear fit/check
points quantify residuals. They never rewrite a label or shift predictions.
The annotated reference IDs and candidate dispositions support human review.

Optional finer-scale inference (explicit tile budget; no new physical
detail from interpolation) is separately planned:

```powershell
python tooling/building_extraction/building_candidate_study.py plan --plan $plan --small-pass
python tooling/building_extraction/building_candidate_study.py all --plan $plan --small-pass --accuracy --authorized
```

For reviewed adaptation, produce a template using
`tooling/building_extraction/building_reference_review.py template --dataset DATASET --output REVIEW.json`.
Fill only after checking independent imagery/roofprint dates, labels and
georeferencing. The frozen source hashes must match. Rejected scenes require
a new independently reviewed dataset, not silent deletion from a benchmark.
The existing DINO decoder/LoRA trainer supports
`--topology-weight 0.1 --reference-review REVIEW.json` (plus the original
required dataset, backbone and output arguments). The optional objective
combines local differentiable Euler and enclosed background supervision with
the existing dense mask/boundary/distance objective. The trainer still
requires its original minimum training support. No weights are automatically
downloaded, trained, installed or promoted. Operator review is attestation,
not an independent certification; the existing disjoint holdout protocol is
still required and does not automatically qualify this experimental pipeline.


## Incremental four-model development experiment

Use the exact existing Urban48 ROI plan and halo. This workflow never
runs Pix2Poly, SAMPolyBuild or UniBuild. It requires their existing sealed
raw pools and original bundle receipts; missing cache entries stop before
LoRA inference. The installed LoRA must match the frozen learning-study
selection manifest (not a promoted production model).

```powershell
$plan = "data/building-urban48-upgrade/plans/7891f480da4d2f4cf8ae982a26f364c3c4c79ed92bf48c80db8dd3b570f36301.json"
python tooling/building_extraction/building_four_model_study.py plan --plan $plan
python tooling/building_extraction/building_four_model_study.py all --plan $plan --authorized
```

Use the previous plan's exact path and `--halo`/ `--small-pass` if those
were changed during raw capture. The default 64 LoRA core-tile budget is
explicit; flips imply multiple actual forward passes. Only new LoRA native
ROI predictions are cached, binding source hash, extent, model/manifest,
ONNX runtime and inference code. The old raw adapter identity is unchanged.
Repeat `evaluate` to recompute geometry/metrics without neural inference.

Five matched ablations: original selector, new selector without LoRA,
dual semantic evidence without new proposals, LoRA dense independent
connected/adaptive and native small-object candidates, and bounded
topology-preserving overlap repair. Compare the same old full halo pool,
core and eligible references in all cases. Oracle comparisons keep all
unselected proposals and report per-reference IoU gains; they are relaxed
ceilings, not production recall. The actual selected masks never overlap.
Small candidates are admitted with corroboration and no old-union
coverage veto. No interpolation creates new detail. The overlap repair
only offers alternatives removing at most 4% of an outer edge while
preserving components and the exact hole mask. It never replaces original
candidates or removes holes. All fixed scoring parameters remain
development hypotheses; no ground-truth features enter selection.

Reports include pooled pixel and object counts, complete/core F1,
physical-size recall, semantic/instance boundaries, courtyard preservation,
per-reference complementarity, original raw receipt IDs and new LoRA
cache IDs. This first experiment is bounded ROI only; passing it does
not qualify a model or prove independent cross-region gain.

For a future prospective holdout use
`tooling/building_extraction/building_urban_holdout_audit.py` with the Urban48 development
manifest and repeat `--exclude` for every previously exposed corpus,
including building-training-expanded (its Kitsap/Tyrol test is now
exposed) and multiregion development. The new identity screen excludes
all splits of those manifests. Independent source/date, licensing,
physical nonoverlap, and actual label-completeness review remain required.
Do not evaluate or tune on the old test again to manufacture a pass.


## Native image reconstruction and identity pilot

Use the existing Harvard plan first (no new model inference if its LoRA
receipt is already cached). Existing four-model results are retained.

```powershell
$plan = "data/building-urban48-upgrade/plans/7891f480da4d2f4cf8ae982a26f364c3c4c79ed92bf48c80db8dd3b570f36301.json"
python tooling/building_extraction/building_four_model_study.py evaluate --plan $plan --reconstruct
python tooling/building_extraction/building_four_model_study.py plan --plan $plan --reconstruct --suite --max-lora-tiles 128
python tooling/building_extraction/building_four_model_study.py all --plan $plan --reconstruct --suite --max-lora-tiles 128 --authorized
```

The suite adds the fixed residential, dense urban, industrial, hospital,
traditional urban, transport, sports and background pilot sites to the
original ROI. Windows use pre-existing semantic evidence, not reference
labels. New sites use resolved prediction bundles only; raw vs resolved
pools have separate aggregate scores. The preflight rejects missing
legacy receipts, excessive new LoRA tiles and changed model identities.
No external model recapture or training is implied.

The native reconstruction adds exact integer-capacity binary min-cut,
RGB appearance likelihoods, orientation-aware continuous segment fitting,
line intersections and inner-ring checks. A bounded search preserves
original masks and emits alternatives, not a forced correction. Courtyard
holes require two-model background support and RGB edge evidence.
Weak small-roof seeds can expand via observed image contrast. Shared
walls use two independent exclusive cores and a bounded geodesic
partition, preserving topology and pixel exclusivity. Identity selection
deduplicates exact masks and uses area-aware utility; the latter is still
a heuristic, not a learned estimate of correctness.

The report includes three new ablations, additive oracle ceilings,
per-reference selected/rejected candidates, independent-control templates,
relative registration diagnostics, and reproducible WGS84 vector exports
with native coordinates. Continuous fitted rings are retained when their
rasterization exactly equals the selected native-grid mask; otherwise
raster-derived polygons are used. Invalid vector outputs are counted and
excluded from export, not silently repaired. A fractional vertex is not
an independently measured subpixel survey position.

Optional candidate ranker:

```powershell
python tooling/building_extraction/building_geometry_quality.py --report <suite-report.json> --output data/geometry-quality.json
```

Fitting is refused without at least 200 candidates, four regions, both
classes in every held-region fold and improved out-of-fold Brier score.
Use `--quality` only on scenes whose regions were not used for the fit,
with the same dataset and code identity. This is instance-candidate
quality learning, not a newly trained neural instance segmentation head.

Independent control templates are blank by design. Supply acquisition
dates, reviewer, documentary evidence and at least three noncollinear
fit and three separate check ties from survey or independent orthophoto.
Then run `tooling/building_extraction/building_geometry_control.py --dataset ... --review ... --output ...`.
This reports held-out residuals and operator-attested evidence; it never
applies a reference shift. No autonomous inference of reference truth.
All studies remain experimental and are not promoted automatically.
