# Temporal cube and cross-sensor research engine

The research Sources panel can discover and acquire Sentinel-2 L2A, Copernicus
GLO-30 DSM, Sentinel-1 RTC and USGS 3DEP COPC. Catalog candidates remain separate
from approved research inputs. Sources can create a bounded UTM target grid and
turn classified point clouds into observed ground/surface rasters. The new
`fusion_cube` scientific job builds dated physical products and uncertainty on
that grid, preserving gaps and recording the exact input byte identities.

## Implemented contracts

| Layer | Behavior |
| --- | --- |
| Public acquisition | Fixed collection-specific HTTPS origins, scene-bound paths, transient SAS access, bounded bytes/deadline, re-resolved manifest, full native TIFF/COPC decode, durable receipts |
| DEM semantics | GLO-30 is **DSM**, in metres with EGM2008 height reference. Its publication date is not a measurement epoch. It is not a bare-ground DTM. |
| SAR semantics | Terrain-corrected **linear gamma0** VV/VH; explicit relative orbit and ascending/descending pass. GRD DN, dB and reflectance are not interchangeable. |
| LiDAR semantics | Embedded metric horizontal CRS and vertical datum retained. Native class-2 ground mean and non-noise, non-withheld maximum return are exported without filling unsupported cells. Counts are separate bands. |
| Spatial alignment | Projected metric target, nearest native pixel sampling. Native QA is nearest-aligned to the science grid before target sampling. Uncertainty rasters must match the native science grid. No added spatial resolution is claimed. |
| Time alignment | 3–64 strictly ordered, unique UTC epochs. Dynamic inputs must lie within the declared pairing tolerance. Static elevation needs an explicit validity interval covering the epoch. |
| Physical products | NDVI, SAR VH/VV dB ratio, DSM−DTM height, and GLS of two estimates of the same named quantity/unit/datum |
| Error propagation | Supplied physical standard uncertainties, within-product error covariance and a positive definite between-date correlation matrix. Known-error GLS slope and slope SD use actual irregular times and finite observations. |
| Stream processing | Tiled native reads, serial GDAL access, bounded concurrent numerical work, bounded in-flight tiles, conservative live-array estimate, GDAL cache cap, disk preflight and cooperative cancellation |
| Durable jobs | Managed IDs and approved SHA-256, private snapshots, existing raster slot and subprocess isolation, job-owned cleanup, scientific recipe/repeat, download and imagery registration |
| Independent validation | Three or more distinct, nonoverlapping held-out regions; frozen byte identities; development-set exclusion; per-region RMSE/MAE/bias/95% coverage; whole-spatial-block bootstrap; no pooled score hiding a failing region |

The cube computes conditional physical products, not an unrestricted conversion
between sensors. Reflectance and radar power are never averaged. Cross-date
optical sensor responses must already have consistent calibrated semantics;
use the existing `remote_cube` harmonization corrections when preparing
externally characterized cross-platform optical observations.

## Research workflow

1. In **Assistant → Research Agent → Sources**, open **Terrain, radar and LiDAR acquisition**.
2. Enter a study envelope. Create a metric analysis grid at an appropriate
   resolution; the envelope is limited to one million target cells.
3. Discover an acquisition, select a physical asset and acquire within the
   chosen byte budget. RTC scenes can approach 2 GiB; managed point clouds are
   limited to 128 MiB and ten million points. This individual-asset workflow downloads full files; the regional workflow
   below uses verified bounded native range subsets.
4. For classified LiDAR, select its native metric target and **Grid classified
   LiDAR returns**. Band 1 is ground mean, band 2 is maximum surface return,
   bands 3–4 are counts. Supply uncertainty separately. A maximum return is not
   automatically canopy height: buildings and other structures may contribute.
5. Open **Temporal cube and physical sensor fusion**. Select three or more
   ordered observation dates, physical source bands, calibrated uncertainties,
   QA bands and an error covariance declaration. Multiple products use common valid support by default and expose a
   joint-validity band for each date. The API can explicitly retain per-product support.
6. Build the cube. Download it or explicitly add it to research sources.
   Neither acquisition nor creation automatically promotes a source into an
   approved experiment. Existing terrain, hydrology, optical, raster and
   spatially buffered cross-domain workflows remain available for qualified
   cube products.

The UI supports scalar or same-asset random uncertainty bands, checked bias
models, shared systematic loadings, binary QA from the chosen asset, three
physical product families and constant between-date random-error correlation.
The API/CLI additionally accept separate spatial uncertainty rasters, separate native
QA sources, arbitrary positive definite temporal correlation and same-quantity
GLS. The public scientific payload schema is `imagery.fusion_cube.CubeConfig`;
local references use `path`, managed jobs use `image_id`, and both require
`sha256` and explicit band numbers.

```bash
python -m imagery.fusion_cube cube-config.json new-cube.tif > new-cube.receipt.json
python -m scripts.fusion_source_smoke --collection cop-dem-glo-30 \
  --item Copernicus_DSM_COG_10_N40_00_W084_00_DEM --role data \
  --byte-budget-mb 128 --output new-dem.tif
```

These commands create new outputs and reject overwrites. A local cube receipt
records physical bindings and input paths; managed job results replace private
snapshot paths with image IDs.

## Mathematical interpretation

For each two-input physical product, the propagated variance is
`J1² s1² + J2² s2² + 2 J1 J2 rho s1 s2`. Stable covariance algebra retains
negative Jacobians and supplied correlation; NDVI and radar ratio use analytic
Jacobians. The trend fits intercept and slope with
`C = diag(random_sd) R diag(random_sd) + U Uᵀ` on each pixel's retained dates. Its slope SD is the
known-error GLS covariance, **not** residual-model uncertainty or validated
forecast error. Missingness patterns are handled explicitly.

A pointwise error model does not establish spatial independence. Shared static
height errors and calibration biases require suitable temporal covariance.
Registration errors, atmospheric/model errors and reference uncertainty must
be included in the supplied uncertainty model when applicable. No uncertainty
is estimated from NDVI values or invented from a catalog accuracy slogan.

The parallel work queue performs deterministic window commits. The same inputs
produce identical numerical rasters with one or several workers and different
tile sizes. Worker count is a throughput setting, not a GPU performance claim.
The current path runs on CPU; CUDA acceptance requires separate actual GPU
execution.

## Independent real-region acceptance

The user has no task-specific field reference data. The acceptance process
is implemented and tested. A public independent natural-land-cover benchmark
has now also been executed and failed its frozen criteria (see below);
real-world scientific accuracy has not been accepted. The committed live source receipts establish
source access and decoding, not error bars or prediction accuracy.

Prepare a JSON configuration matching
`imagery.fusion_validation.ValidationConfig`, then run:

```bash
python -m scripts.fusion_holdout independent-holdouts.json \
  --output new-independent-holdout-report.json
```

Each site supplies a region, independent dataset ID, reference provenance/kind,
prediction/reference/SD bands with approved hashes, and a common unit. Metric
height tests also require the same embedded `VERTICAL_DATUM` in all three
rasters. Holdout grids must match exactly; the evaluator does not reproject
truth to improve scores. Use at least eight occupied spatial blocks and thirty
observations per region. Configure an a-priori RMSE limit and an acceptable
coverage interval. Exit code is nonzero if any region fails. A missing,
aliased, overlapping, changed or development-set reference fails closed.

The declaration `confirm_real_independent_references` is an explicit provenance
assertion. Synthetic fixtures only test the evaluator; they are not proof of
independent field accuracy. Dataset independence and the frozen implementation
identifier must be audited against the actual experiment record.

## Live source evidence

`validation/fusion-source-smoke-2026-11-30.json` contains actual downloaded-byte
receipts. Every source completed native decoding during this implementation:

| Source | Verified bytes | Native content |
| --- | ---: | --- |
| Sentinel-2 red | 231,167,440 | 10 m native optical band |
| Copernicus DSM | 40,388,718 | 3600 × 3600 geographic float32 elevation |
| Sentinel-1 RTC | 1,844,924,624 | 20939 × 28321 UTM float32 backscatter |
| USGS COPC | 1,188,326 | 376,166 compressed points, NAD83 UTM 12N + NAVD88 |

Catalog pages are bounded and not exhaustive. A source that covers a region at
one date is not a guarantee of all-date or global availability. Large transfers
have explicit limits. No raw SAR focusing, automatic vertical-datum conversion,
unsupported gap filling, universal biomass inversion or independent regional
accuracy is asserted by this implementation.

## Recorded engineering acceptance

`validation/fusion-engine-acceptance-2026-11-30.json` records 635 research
backend tests, 329 remote-sensing regressions, 354 frontend unit tests, three
revision tests and seven actual browser workflows passing. The scientific
product gate passed with zero failed or skipped research/browser cases.

The 2048 × 2048, six-date, three-product run compared 213,909,504 serial/parallel
output values with zero mismatches. Sampled process RSS grew by 34,762,752 bytes;
the corresponding 1024 × 1024 run grew by 34,697,216 bytes. These are observed
CPU engineering benchmarks, not universal resource guarantees or speedup claims.

Native runtime telemetry is disabled at process startup using the ORT
initialization switch, in addition to the existing session-level disable call.
The complete research regression was rerun with telemetry disabled.

## Regional preparation, calibration and persistent errors

The source panel now includes **Regional preparation and independent
calibration**. Regional preparation is a durable `regional_acquisition` job:

1. Choose a WGS84 box (maximum 0.2° per side), a period up to 350 days and
   3–12 optical epochs. Review the explicit platform, timestamps, source count,
   plan hash and transfer budget before submitting.
2. Planning uses actual polygon coverage and deterministic tile priority. The
   automatic platform setting selects one Sentinel-2 platform throughout.
   Optional Sentinel-1 matching uses distinct acquisitions with the same
   platform, relative orbit and pass and a declared maximum temporal offset.
   Catalog pagination is bounded and its exhaustiveness is reported.
3. The worker revalidates the entire plan before acquiring native subsets.
   Every HTTP range is bound to the same strong ETag, exact content range and
   byte budget. Verified blocks persist for retry; damaged cache blocks fail.
   Credentials are transient. Range receipts deliberately report no whole-file
   checksum for the remote object. The newly produced native crop has its own
   complete SHA-256.
4. Paired optical mosaics choose **red, NIR and SCL from the same observation**
   at every cell. Missing bands cannot be filled from another scene separately.
   Actual common QA-valid coverage must meet the predeclared limit, regardless
   of the catalog's scene-wide cloud percentage. The process fails atomically
   otherwise. DEM and optional radar are prepared on the same bounded metric
   target (up to one million cells).
5. Download the ZIP or register its rasters. Registration is transactional,
   project-scoped and idempotent. Registration never approves a research run.
   Known regional provenance locks the band roles, exact dates, QA and datum
   when building the fusion cube.

`fusion_calibrate` jobs accept candidate/reference/control rasters on an exact
common grid and approved input hashes. Control codes are 1 fit, 2 independent
check and 0 unused; fit/check blocks must be disjoint with a spatial buffer.
Supply source and reference standard uncertainty, a physical unit, dataset
identity/evidence, and a frozen maximum check RMSE. Height requires matching
embedded vertical datums. Robust generalized Deming gain/offset fitting or
an offset-only fit retains a conservative parameter covariance. A failed
held-out RMSE or coverage check produces no calibrated output. The fitted
model cannot extrapolate beyond the observed predictor range.

The four-band calibrated TIFF contains value, random SD, and two **signed
shared coefficient-error loadings**. Registration retains this provenance;
using the raster in a cube requires retaining all three uncertainty bands and
prevents applying the correction twice. Alternatively, refresh checked models
in the cube panel and apply the frozen bias model to a new date's uncorrected
physical channel. Reusing one model reuses its coefficient-error group IDs.
The optional horizontal registration SD contributes native image-gradient
variance to the random measurement SD; it does not estimate displacement from
imagery or replace a registration survey.

Cube channels accept up to eight named shared errors, supplied as signed
physical-unit standard loadings or native-grid raster bands. The temporal
covariance is now `C = diag(random_sd) R diag(random_sd) + U Uᵀ`.
Product Jacobians retain signs, including shared-error cancellation; GLS
weights use contemporaneous full covariance. The bounded Woodbury solve
preserves the common error across dates rather than treating it as repeated
independent evidence. Centering factor loadings absorbs arbitrary constant
bias in the intercept without destroying slope precision. The 1024²,
six-date, three-product shared-error benchmark compared 53,477,376 output
values with zero mismatches and measured about 55.5 MiB additional process
RSS. The observed two-worker run was slower than serial in this environment;
no parallel speedup claim is made.

Independent continuous holdout assessment also accepts scalar or raster
`reference_sd`. It combines reference/prediction errors under an explicit
independence assumption for interval coverage, while reporting the unchanged
observed residual RMSE. Reference dataset IDs are excluded from both declared
development and calibration datasets. Unknown lineage and covariance remain
unverifiable from numbers alone.

## New actual regional observations and scientific limits

The committed `validation/fusion-regional-live-2026-11-30.json` records a
successful actual Columbus acquisition: Sentinel-2C on 2025-04-23,
2025-06-22 and 2025-08-31, plus Copernicus DSM, with 12,714,004 transferred
bytes. The resulting NDVI cube retained 1705, 1629 and 1469 valid cells by
date and 1399 cells with a three-date trend. Input dates and common QA are
real; the example's reflectance SD of 0.01 is an illustrative supplied error
scenario, **not independently measured instrument accuracy**. Its receipt is
`validation/fusion-regional-cube-2026-11-30.json`. An earlier candidate plan
failed actual QA coverage; the implementation did not silently relax its
coverage threshold or publish an incomplete result.

We also ran public human-annotated OpenEarthMap transfer across three unseen
regions, using a fixed RGB/color-texture forest trained in six other regions.
The predeclared macro-F1 >= 0.4 and natural-class recall >= 0.4 requirements
failed in **all three** regions. Kagera macro-F1 was 0.24446, Kyoto 0.15047,
and Vienna 0.24934. The workflow completed, but scientific qualification is
`false`. See `validation/fusion-natural-independent-2026-11-30.json` and
`benchmarks/fusion-natural-manifest-v2.json`. A training-only class-support
audit found no agricultural examples in the original three-region training
population; the revised training population was frozen before any holdout
predictions. Both manifests are retained. No holdout tuning or threshold
lowering followed these failures.

These results demonstrate working acquisition, preparation, covariance and
acceptance machinery. They do **not** close independent accuracy for vegetation
biophysics, flood depth, radar inversion, canopy height or arbitrary global
land-cover classification. Those need appropriate physical models and
independent task-specific reference observations. No raw SAR focusing,
automatic datum conversion, global LiDAR coverage, distributed cluster
throughput or GPU fusion execution is asserted.

The regional planner now selects optical dates jointly with the available
same-orbit radar observations, rather than spacing optical dates first and
rejecting an otherwise feasible sparse radar series. Registered Sentinel-1
platform aliases are canonicalized explicitly; malformed product identities
are still rejected. Matching remains unique, bounded and reviewed before
transfer. Both preparation and cube panels expose the maximum pairing offset.

Temporal regression uses each physical product's actual acquisition timeline,
not the optical/reference epoch label. Spectral and radar pairs retain their
exact simultaneous timestamp. When an allowed derived estimate has two
dynamic input times, its reported representative time is their mean; static
surveys contribute their explicit validity intervals. Per-product times must
remain strictly ordered and are included in receipts and value-band metadata.
No missing-date observations are invented by temporal pairing.


The final real optical/radar task is recorded in
`validation/fusion-optical-sar-regional-2026-11-30.json` and
`validation/fusion-optical-sar-cube-2026-11-30.json`. It combines optical dates
2025-06-22, 2025-08-31 and 2025-09-30 with distinct Sentinel-1A relative-orbit
150 ascending observations on 2025-06-19, 2025-08-30 and 2025-10-05, under an
explicit 168-hour maximum pairing offset. Copernicus DSM is also prepared on
the same grid. The NDVI and radar-ratio cube retains 1629, 1469 and 1406
joint-valid cells, with 1336 valid three-observation trend cells for each
product. Each trend uses its own actual UTC timeline. This is a completed
real regional processing task, with illustrative reflectance SD 0.01 and radar
relative SD 5%; these supplied errors are not an independent calibration.

`validation/fusion-engine-completion-2026-11-30.json` records the final source
fingerprint, 685 passing research/backend tests, 329 remote regressions,
356 frontend unit tests, three revision tests and eight actual browser
workflows, with zero failures or skips. The product engineering gate passes.
Repeating the frozen independent natural benchmark reproduced its entire
report exactly; its scientific qualification remains false. Historical
acceptance reports above retain the results of their earlier implementation.
