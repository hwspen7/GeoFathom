# Offline module qualification

The current upgrade makes bounded offline workflows usable with explicit inputs,
reviewable plans, project authorization, verified outputs and failure reporting.
Engineering qualification and independent scientific accuracy are separate.
A passing test count does not establish universal maturity or field accuracy.

## Module boundaries

| Module | Implemented operational capability | Remaining qualification boundary |
|---|---|---|
| Terrain | Physical elevation preparation, slope/aspect/curvature, multiscale comparison and numerical reference checks | DSM is not converted to ground elevation; site accuracy needs independent elevation references |
| Hydrology | Routing, watershed/HAND, runoff scenarios and conservative closed-domain diffusive wave | No calibrated flood forecast, outlet stage, sewer network or inertial solver |
| Storm timing | Explicit equal-duration rainfall weights, cumulative SCS excess, coarse/fine comparison and per-time mass ledger | Temporal SCS is an approved scenario assumption, not observed infiltration dynamics |
| Optical preparation | Same-grid QA, calibrated spectral quantities and multiresolution preparation | Availability and clear-sky support depend on the source scene |
| DEM/SAR/LiDAR acquisition | Approved sources, bounded transfer, hashes, metadata and managed receipts | Geographic/source coverage, credentials and datum availability are source dependent |
| Elevation integration | Regional DSM and LiDAR DTM/DSM value bands become native-grid one-band terrain assets | Requires explicit metre confirmation; support/count bands and conflicting datums are rejected |
| Temporal cube | Real observation times, common support, windowed processing and reproducible output | Seasonal interpretation and missing observations remain task dependent |
| Cross-sensor fusion | Explicit physical quantities, calibration and uncertainty propagation | Does not infer causal mechanisms from correlation or justify arbitrary sensor averaging |
| Uncertainty | Random and persistent shared errors, covariance-aware temporal fitting | Supplied noise/covariance assumptions require independent evidence |
| Spatial/network/landscape | Bounded native-grid spatial statistics, connectivity and patch/transition workflows | Input topology, spatial scale and reference population remain declared assumptions |
| Point clouds | Geometry, surfaces, registration, reconstruction and structured diagnostics | Sparse or unclassified returns cannot establish an accurate bare-earth surface |
| Local supervised classification | Random forest default, buffered spatial folds, capped training samples, all held-out cells retained | Within-scene spatial validation is not independent geographic qualification; probabilities are uncalibrated |
| Contextual RGB model research | Metric context features, portable numeric forests and deterministic CPU neural adaptation | All current regional candidates remain unqualified; no automatic model promotion |
| Offline AI assistance | Explicit bilingual matching for 16 catalog scopes, evidence phrases, ambiguity and unsupported-request handling | Deterministic matching is not language-model reasoning; live LLM acceptance is deferred by the user |
| Jobs and frontend | Preparation, approval, execution, verification, diagnostics and export workflows | CPU/browser fixtures do not certify GPU parity or production distributed throughput |
| Independent validation | Frozen bytes, geographic separation, held-out datasets, block bootstrap, coverage and per-region gates | Real independent physical reference data are still required for each scientific claim |

## New safeguards

- Research classification retains per-fold confusion matrices, training/sample/test
  support, macro-F1, mean IoU and probability diagnostics. Output verification
  checks the approved algorithm and every fold rather than only a pooled score.
- Offline matching never calls a provider or creates a job. Changing matching mode
  invalidates stale recommendations and approvals. Long ambiguous questions keep
  complete candidate evidence with a bounded clarification prompt.
- A storm scenario is first assessed and prepared; the user must still approve it.
  The final timestamp is exactly the approved duration, including decimal durations
  whose repeated floating-point timestep would otherwise overshoot.
  Its ledger verifies cumulative input and stored volume at every reported time.
- Applicability diagnostics distinguish input support, numerical resolution,
  predictive skill and independent accuracy. Completion cannot hide zero class
  recall, no baseline gain, unstable spatial folds or unresolved time steps.
- Regional validation reports valid prediction cells relative to all finite
  reference cells. The default minimum is 90%, configurable before evaluation.
  Sparse favorable predictions cannot silently pass a regional gate.
- Training manifests reject overlapping train/development/test regions, duplicate
  tiles and byte-identical source images crossing partitions before data acquisition
  or fitting. This check cannot detect undocumented lineage or nearby overlapping
  images with different bytes; source provenance still matters.
- Product acceptance rejects unrelated skipped tests and suite-level collection
  errors. Historical JUnit reports are hashed; the audit script fingerprint
  is explicitly not presented as proof of which source produced old reports.
  The report auditor uses only the Python standard library, so saved evidence
  remains auditable even when numerical runtime dependencies are unavailable.

## Model evidence

See `validation/offline-model-development-2026-12-01.json` for actual development
confusion matrices and source-report hashes. The contextual forest's development
macro-F1 was approximately 0.247. The native neural experiment peaked around
0.332 on its development cohort. The expanded metric experiment peaked around
0.299 on a different cohort, then fell to approximately 0.276 at step 1200.
These numbers cannot be compared as a controlled head-to-head experiment.

The original macro-F1 and natural-class recall thresholds remain 0.4. No candidate
is promoted. Accra, Buenos Aires and Rotterdam remain untouched for evaluation.
The inspected earlier regional tests have been explicitly reclassified as
training/development data. More development work must precede independent testing.

## Reproduction

Install the locked project dependencies and independent engines:

```sh
python -m pip install -c requirements/locks/linux.lock -e '.[dev,vision,lidar]' pysheds==0.5 'onnx>=1.16,<2'
```

The GDAL command-line utilities are required for independent terrain reference
checks. Set `ORT_DISABLE_TELEMETRY=1`, `OPENBLAS_NUM_THREADS=1`,
`OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` for these CPU qualification runs.
The exact scientific suites are in `.github/workflows/research-agent.yml` and
`.github/workflows/offline-science.yml`. Browser tests run the real application
with isolated project storage and do not reuse an existing server by default.

```sh
python -m scripts.offline_module_qualification \
  --research build/acceptance-next/offline-research-upgraded.xml \
  --oracles build/acceptance-next/offline-oracles-upgraded.xml \
  --browser build/acceptance-next/offline-browser-upgraded.xml \
  --output build/acceptance-next/offline-module-qualification.json
```

Neural development is optional and requires a separately installed compatible
CPU PyTorch/Torchvision pair; it is not a production startup dependency. The
recorded experiments used Torch 2.15.0+cpu and Torchvision 0.29.2+cpu, ImageNet
backbone initialization and the recorded weight SHA. Scripts never use an
OpenEarthMap segmentation checkpoint whose validation lineage could overlap the
reserved test cohort. Work directories must be new to preserve prior failures.

```sh
python -m scripts.landcover_neural_upgrade \
  --manifest docs/benchmarks/landcover-expanded-protocol.json \
  --cache build/fusion-natural-cache --work build/new-neural-experiment --metric
```

Do not call all modules scientifically mature until the independent physical
reference, natural-classification, live LLM and relevant deployment hardware
qualification items have actual passing evidence.

## Recorded engineering result

The saved consolidated audit is
`validation/offline-module-qualification-2026-12-01.json`:
730 backend/research cases, 447 domain/oracle cases and 10 real browser workflows
passed with zero failures and zero skips. The domain breakdown is terrain 145,
spatial 107, network 22, spatiotemporal 131 and LiDAR 42. Frontend unit tests
separately passed 358 cases across 59 files, and the production build succeeded.
The final decimal-duration fix is covered in the 730-case backend run; browser
workflows were run before that one-line solver endpoint correction. These are
local observed results, not a statement that remote CI has completed.

The subsequent measured numerical corrections are documented in
`NUMERICAL_ACCURACY_FIXES.md`; their separate evidence records before/after errors
and new regression results without relabeling the earlier tests.
