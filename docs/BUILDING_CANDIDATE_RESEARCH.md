# Building candidate research — frozen-plan ceiling diagnosis

This is an experimental candidate pipeline, not a new production default.
The existing three-model inference, legacy caches and evaluation outputs are
unchanged. Do not run large images or train external models before diagnosing
candidate recall.

## First: zero-GPU diagnostic

On the Windows host, in the geofathom environment:

```powershell
$plan = ".\data\building-urban48-upgrade\plans\7891f480da4d2f4cf8ae982a26f364c3c4c79ed92bf48c80db8dd3b570f36301.json"
python scripts/building_candidate_study.py cached --plan $plan
```

The resolved oracle includes prior stitched predictions, original bundle
instances, UniBuild-derived instances and Coverage Only. It reports maximum
one-to-one matches at IoU .25/.50/.75/.90 for complete core references,
per-reference best source and courtyard feasibility. It ignores mutual
candidate overlap, so its optimistic F1 is a relaxed selection ceiling, not
achieved accuracy. A low ceiling does not bound newly generated masks.

## Second: high-fidelity candidate capture

```powershell
python scripts/building_candidate_study.py plan --plan $plan
python scripts/building_candidate_study.py all --plan $plan --authorized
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
python scripts/building_candidate_study.py fit --training-report REPORT1 --training-report REPORT2 --training-report REPORT3 --training-report REPORT4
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
