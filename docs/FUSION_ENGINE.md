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
   limited to 128 MiB and ten million points. Full source files are downloaded,
   rather than claiming an unimplemented remote range subset.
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

The UI supports constant per-channel uncertainty, binary QA from the chosen
asset, three physical product families and constant between-date correlation.
The API/CLI additionally accept spatial uncertainty rasters, separate native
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
`C = diag(sd) R diag(sd)` on each pixel's retained dates. Its slope SD is the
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

The user has confirmed that independent reference data are not yet available.
The acceptance **process is implemented and tested**; real-world scientific
accuracy has **not** been accepted. The committed live source receipts establish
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
