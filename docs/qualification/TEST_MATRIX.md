# Multi-dimensional validation matrix

The tests below are automated against the real code in the repository.
They do not by themselves certify cadastral accuracy, GPU performance or
a production multi-user deployment.

| Area | What is checked | Test location |
| --- | --- | --- |
| Basic spatial geometry | Polygons, holes, line lengths, geodesic WGS84, malformed coordinates | \`tests/api/test_geo.py\`, \`tests/api/test_robustness.py\` |
| Seeded numeric fuzz | 240 varied geodesic rectangles, containment, area/perimeter comparisons | \`tests/api/test_robustness.py\` |
| C++ native kernels | Point/snap, ring intersections, segmentation, 100K BVH edges, Horn DEM known slope | \`geometry/native/test_geometry.cpp\` |
| Spatial indexing | Native nearest edge, path segments, native fallback policy, large index | \`tests/spatial_science/test_spatial.py\`, \`web/src/spatialIndex.test.ts\` |
| Polygon editor | Move, add/remove corners, rings, live estimates, undo/redo, geodesic moves | \`web/src/editing.test.ts\` |
| Topology/trace | Adjacent shared node, locked rollback, disconnected network | \`tests/geometry/test_topology_shared.py\`, \`tests/geometry/test_tracing.py\` |
| Projects/history | Atomic splits, undo by revision, locked/delete isolation, default layer | \`tests/storage/test_workspace.py\` |
| Attributes | Queries, filters, type handling, versioned bulk updates, lock rollback | \`tests/storage/test_attributes.py\` |
| Cartographic API | Default/persisted style, bad colors/zoom, collision flags, conflict, project isolation | \`tests/visualization/test_cartography.py\` |
| Categorized styling | Unique category palettes, unknown fallback, class legend | \`tests/visualization/test_cartography.py\`, \`web/src/labels.test.ts\` |
| Labels | Name, source, area, length, custom attributes, zoom, Unicode, control text, note overrides | \`web/src/labels.test.ts\` |
| Notes & security | WGS84 validation, Unicode text, locks, cross-project access, XSS-like input | \`tests/visualization/test_cartography.py\`, \`web/e2e/labels.spec.ts\` |
| Vector interchange | GeoJSON, GeoPackage CRS, KML, GPX, Shapefile ZIP, ZIP traversal defense | \`tests/storage/test_vectorio.py\` |
| Raster terrain | Synthetic known-incline DEM, height statistics, profile | \`tests/terrain/test_terrain.py\` |
| Vision prompt correction | Georeferenced SAM inputs, bounds, mocked masks, unavailable model handling | \`tests/geospatial_vision/test_refine.py\` |
| Project scaling | 200 saved features, batched writes, map style and class persistence | \`tests/api/test_robustness.py\` |
| Concurrency | Simultaneous stale-revision attempts accept one writer | \`tests/api/test_robustness.py\` |
| Browser E2E | Actual drawing, vertices/undo, project save, import and attribute table | \`web/e2e/survey.spec.ts\` |
| Browser labeling | Configure labels, reload, place/edit/delete note, classified legend, identify | \`web/e2e/labels.spec.ts\` |
| Cross-platform CI | Linux Python and C++ Release/Debug, Windows MSVC, Web production build | \`.github/workflows/checks.yml\` |
| Coverage | Python statement coverage report for geometry, storage, terrain and vision | CI artifact \`geofathom-python-coverage\` |

## Run locally

\`\`\`powershell
python -m pip install -e ".[dev]"
cmake -S . -B build/native
cmake --build build/native --config Release
ctest --test-dir build/native --build-config Release --output-on-failure
python -m pytest -q --cov=geometry --cov=storage --cov=terrain --cov=vision --cov-report=term-missing

cd web
npm install
npm run build
npm test
npx playwright install chromium
npm run test:e2e
\`\`\`

The Playwright suite starts FastAPI and Vite automatically. Run it from the
\`web\` directory with ports 8000 and 5173 available.

## Interpreting results

- Browser unit tests verify data-level label generation and style
  preparation; only Chromium E2E exercises real UI controls.
- A scale or density test demonstrates a sampled workload, not a hard
  performance service-level objective. Record CPU, GPU, p95 latency,
  memory and project sizes before setting a production limit.
- The C++ million-segment cap is a guardrail, not a guaranteed real-time
  throughput claim.
- The optional SAM 2 CUDA path requires a locally installed model and an
  actual GPU for performance acceptance.
- Linux and Windows CI each need a fresh successful run **on the latest
  commit**, not an older green check.

## Remaining professional GIS capabilities

The implemented workflow includes rectangle/polygon spatial selection,
topology inspection, regional vector PDF export, graduated colors,
conditional/dragged labels, project EPSG conversions and projected grids,
OGC service connectors, indexed SQLite/PostGIS pages, and persistent jobs.

Still outside the current scope:

1. Full alternative-projection basemap rendering, including antimeridian and
   polar map editing.
2. Multi-user authoritative PostGIS editing with identity, row permissions,
   audit trails, concurrent conflict handling, and live replication.
3. Distributed processing, durable multi-process scheduling, and GPU worker
   orchestration instead of the local two-thread worker pool.
4. Streaming vector tiles, out-of-core editing and validated million-feature
   end-to-end rendering benchmarks.
5. Automated topology repair with review/preview and transactionally audited
   topology changes.
6. Fully offline map tiles/fonts and broad real-world WMS/WMTS/WFS provider
   interoperability tests. External service success is configuration-dependent.

Existing automated tests establish correctness for synthetic workloads and
configured CI services, not legally accurate surveying or production
scale/performance guarantees.

## Professional GIS integration coverage

- \`tests/spatial_science/test_pro_spatial.py\`: R-tree maintenance, viewport pagination,
  exact predicates, overlap/duplicate/gap/dangle detection.
- \`tests/visualization/test_printing.py\`: vector PDF paper sizes, text extraction,
  scale/legend and project scope.
- \`tests/test_professional_p1.py\`: equal/quantile/Fisher–Jenks, EPSG
  transformations, graticules, style validation.
- \`tests/api/test_ogc_services.py\`: WMS GetMap, WMTS GetTile, WFS and OGC API
  Features providers, HTTPS allowlist security and permission boundaries.
- \`tests/compute_runtime/test_background_jobs.py\`: persistent job execution, cancellation,
  progress, error, JSON export and administrator-only operations.
- \`tests/storage/test_postgis.py\`: optional real PostGIS query and geometry sync,
  with a dedicated \`postgis\` GitHub Actions service job.
- \`web/e2e/professional.spec.ts\`: actual Chromium map selection, PDF download,
  topology QA, graduated colors, project CRS and queued export.

- \`tests/test_professional_p1.py\` and \`web/src/labels.test.ts\`:
  safe conditional label filters and advanced typography.
- \`web/e2e/professional.spec.ts\`: drag-to-position map label
  stores per-feature offsets with revision history.

## GeoAI raster acceptance coverage

- `tests/geospatial_vision/test_geoai.py`: known synthetic NDVI mask, WGS84 area/provenance,
  reprojected two-date gain/loss, invalid bands, nonoverlap, admin-only
  persistent analysis jobs, project isolation, local vision model manifest,
  simulated ONNX segmentation output and malformed-output rejection.
- `web/e2e/geoai.spec.ts`: real Chromium checks for switching among
  spectral, temporal and semantic workflows without requiring a language prompt.
- True ONNX model inference accuracy, out-of-domain generalization, CUDA GPU
  performance and large-scene scene-by-scene validation require operator-
  provided weights, independently labeled images and physical test hardware.

## Native C++ correctness and lifecycle coverage

- \`geometry/native/test_geometry.cpp\`: direct C ABI tests for polygon,
  color mask, snap, simplification, 100,000-segment BVH, batched indexed
  queries, DEM and nodata-safe spectral kernels.
- \`tests/geometry/test_spectral_native.py\`: native/NumPy parity with randomized
  rasters, NaN/Inf, zero denominators, noncontiguous views, threshold edges,
  validation errors and a 768-by-768-pixel stress case.
- \`tests/spatial_science/test_spatial.py\`: index batch/scalar parity, distant misses,
  explicit close and use-after-close checks.
- CI uses Linux Release/Debug and ASan/UBSan standalone CTest builds and
  Windows MSVC/Python native library tests. Speedup is not asserted on
  shared CI runners; sustained hardware throughput is a separate check.

## Streaming and runtime safety coverage

- `tests/geospatial_vision/test_tiled_raster.py`: per-tile memory/pixel budgets, exact
  geographic tile coverage, cross-tile contiguous polygons, nodata masks,
  temporal gain/loss, partial cancellation and authenticated background jobs.
- `tests/geospatial_vision/test_vision_runtime.py`: model LRU reuse, preventing active model
  eviction, concurrency caps, release after initialization failure,
  malformed ONNX class/logit validation and tensor budgets.
- `tests/spatial_science/test_spatial.py`: shared-index close/query races and exact
  zero-tolerance fallback lookup.
- `web/e2e/geoai.spec.ts`: full-resolution controls in the user interface.

## Expanded acceptance runs

- Linux CI sets `GEOFATHOM_STRESS_8K=1`: both synthetic 4K² and 8K²
  full-resolution GeoTIFF analysis must preserve every classified pixel
  across tile seams. Windows CI runs 4K and skips the optional 8K case.
- `tests/geospatial_vision/test_tiled_raster.py`: diagonal-only pixel contact produces
  separate valid polygons, and aborted scratch-budget tasks clean up.
- `tests/compute_runtime/test_background_jobs.py`: 1 MB results remain in a separate
  SQLite result table; list polling is lightweight and job detail restores
  the complete JSON. Progress writes are throttled.
- `tests/spatial_science/test_spatial.py`: native readers can overlap safely with a
  concurrent close; `GEOFATHOM_STRESS_MILLION_SEGMENTS=1` enables the
  optional 1-million-segment / 10,000-query native stress test.
- `tests/geospatial_vision/test_vision_runtime.py`: mocked CUDA I/O Binding API contract
  plus operator-only real GPU acceptance if `GEOFATHOM_GPU_ACCEPTANCE_MODEL`
  and configured model weights and CUDA hardware are available.
- `benchmarks/native_pipeline.py`: repeatable per-hardware native vs
  NumPy spectral and batched BVH throughput observations.

## Additional native, storage and imagery interface checks

- `tests/storage/test_storage_engine.py`: schema migration happens once, new
  connections retain functional R-tree triggers, and legacy spatial
  records are backfilled.
- `tests/geospatial_vision/test_geoai.py`: four-band ONNX manifest validation and dynamic
  NCHW tensor channels without deploying real weights.
- `tests/imagery/test_imagery.py`: operator-only local tiled GeoTIFF/COG import,
  overview and block metadata, checksums and immutability.
- `web/e2e/professional.spec.ts`: background job polling returns only
  result metadata; the browser fetches full GeoJSON from the job detail.

- `tests/spatial_science/test_pro_spatial.py::test_legacy_features_backfill_rtree`:
  a legacy index that was externally cleared is repopulated before the
  next viewport query without restoring full-table scans to every read.

CI now also sets `GEOFATHOM_STRESS_MILLION_SEGMENTS=1` in the
Linux native/Python acceptance run, so the 1,000,000-segment BVH build
and 10,000 batched nearest-neighbor queries are exercised on a real
GitHub runner, with no fixed speedup threshold.

## Cross-process, security, remote imagery and GPU acceptance

- `tests/compute_runtime/test_job_leases.py`: atomic claims, live-vs-expired lease recovery,
  raster and model slots, ownership fencing, history retention, and external
  polling-worker execution.
- `tests/compute_runtime/test_isolation.py`: spawned child-process IPC, owner preservation
  and resource configuration validation; full GeoTIFF background analysis
  continues through the existing integration test.
- `tests/api/test_api_security.py`: loopback-only local mode, enforced token
  for all project APIs, fail-closed configuration, and CORS preflight.
- `tests/imagery/test_remote_cog.py`: vetted HTTPS host/asset contract, STAC
  metadata bounds, mocked remote COG windows and SCL cloud exclusion.
- `tests/geospatial_vision/test_model_evaluation.py`: confusion-matrix correctness, labelled
  multiband grid alignment, SHA-256 attribution and cloud-exclusion metrics.
- `tests/storage/test_maintenance.py`: SQLite online backup, partial R-tree loss
  detection and operator repair.
- `benchmarks/gpu_acceptance.py`: real RTX 4070 Ti SUPER memory and
  throughput sampling is **operator-only** until weights and actual hardware
  are provided. GPU and real annotation validation must not be marked
  successful based only on mocked CI results.
