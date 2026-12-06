# Real scientific campaign

The maintained real-data protocol catalog partitions all 56 tools into 30
semantic input profiles. It never manufactures missing physical observations.
List the required profiles and parameters:

    python -m scripts.research_real_campaign --catalog

With the running API and operator token, reuse the existing verified
geographic collection and its still-registered inputs:

    python -m scripts.research_real_campaign --archive build/study/research.zip --output build/real-campaign --execute

This re-executes applicable area, DEM, optical, spatial and legacy spectral
protocols on the current candidate. Spectral protocols require a stored
production QA assembly receipt. Missing assets and failed runs remain
failures or unexecuted tools. A partial campaign exits with code 2.

For other real sources, supply --manifest path/to/manifest.json (alone or
with --archive). The schema is geofathom-real-campaign-1 with a cases array.
Each case contains name (unique lowercase slug), profile (from the catalog),
area (WGS84 Polygon/MultiPolygon), sources (the exact role mapping), context
(reviewed ResearchContext semantics excluding AOI and source IDs), optional
tool-keyed parameters and optional tools (subset of the profile).
Each source requires kind (raster/cloud/vector), SHA-256, provenance,
and exactly one of path (relative to manifest), url (HTTPS plus filename)
or asset_id (already registered raster only). Cloud sources require epsg
and vertical_datum. Vector sources must be valid nonempty WGS84 GeoJSON
FeatureCollections. Model IDs, band semantics, calibration, reference
completeness and explicit scientific parameters remain operator-approved.

No synthetic fallback, repeated temporal frame, intensity-as-complex-SAR
substitute, or unverified ground cloud is generated. Source receipts,
sealed plans, verified reports and publications remain per geographic
case. The aggregate gate passes only when all 56 tools have positive
verified execution evidence and all attempted variants pass.

Actual external point clouds, paired complex SLC, hyperspectral
reflectance, independent footprint reference, dated class maps and
uncertainty layers must be acquired and reviewed before those cases
can pass. The catalog is an execution contract, not proof that these
assets have already been acquired.

For a multiband raster role, instead of a single source file use a
declaration with kind=raster, provenance and stack (an ordered array).
Each entry contains source (a single local or pinned HTTPS GeoTIFF
declaration), band (one-based), meaning, and optional date,
wavelength_nm or component (real/imaginary). Components require
actual complex samples. Source grids must already be identical;
implicit resampling and repeated band identity are rejected.
All constituents and the derived calibrated float64 output are hashed.


The archive bootstrap also attempts descriptive calibrated red/NIR
association, bounded spatial-error regression and, when the existing
raster alignment resource limits permit, terrain-optical association.
The study subsets are selected geometrically without examining outcomes.
Alignment uses the existing approved endpoint and retains source,
template and output hashes. It does not create new terrain observations.
Use --tools TOOL [TOOL ...] for targeted regression; the resulting
campaign remains incomplete unless all 56 tools have current verified
execution evidence.


## Authenticated source recovery

The public-source campaign supports independent road service fallback, actual annual
source identities, physical MODIS floating or encoded-integer values, and
predeclared repeated-survey candidate regions. A source-specific blockage
must remain visible in coverage. NEON data-download endpoints require a token
from the NEON data portal. OPERA authenticated access requires an Earthdata
bearer token. The Windows entry accepts -PromptDataTokens to request both
locally without storing them in the repository or printing their values.
NOAA OISST uses the upwell ERDDAP endpoint; MUR v4.2 uses the CoastWatch
ERDDAP endpoint with explicit fallback. Product errors remain fatal for the
individual source; a missing uncertainty band is never fabricated.


### Public source recovery details

- Annual Impact Observatory tile-year identifiers, not representative timestamps,
  determine the mapped year. Landscape, temporal transition and independent-map
  agreement are prepared independently; failure of the older map cannot block
  a valid single-year study.
- MOD13Q1 encoded integer NDVI uses a physical factor of 0.0001 even when the
  source reports the reciprocal encoding divisor of 10000. Out-of-range encoded
  data remain rejected. NEON directional reflectance weather quality is a three
  channel RGB stoplight; green (0,255,0) is the clear-weather class.
- Repeat LiDAR uses documented AHN2/AHN3 GeoTiles 57AN2_09 as the primary repeat
  survey pair, with matching RD New/NAP datum (EPSG:7415) checked in both LAS
  headers. USGS remains a fallback. The crop uses a fixed geographic window;
  the assumed covariance scenario is not measured survey accuracy.
- ASF and Earthdata authentication use a restricted HTTPS redirect chain and
  retained session cookies. Bearer tokens are never forwarded to a delivery CDN.
  Users may need to complete the ASF EULA and study-area setup at
  https://search.asf.alaska.edu/ before an authenticated data request succeeds.

### MODLAND and ASF recovery

MOD13Q1 acquisition uses its published AYYYYDDD composite-start identity, not
the catalog representative timestamp. NDVI and pixel reliability must be from
the exact same granule. The native MODLAND sinusoidal sphere (6371007.181 m,
zero central meridian and false offsets) is validated before geographic crop
and explicit nearest-neighbor alignment to the UTM study grid. The receipt
retains original CRS WKT, normalized projection, date, quality mask and hashes.
This is a documented product-specific coordinate convention; the normal
strict PROJ alignment policy is unchanged. NASA grid reference:
https://modis-land.gsfc.nasa.gov/GCTP.html

For ASF 401/403, first sign into https://search.asf.alaska.edu/ and accept
any required ASF data-access terms. The Windows launcher supports
-PromptAsfCredentials to use the official ASF client to obtain scoped session
cookies if bearer-only access fails. The username and password are entered
locally; no password is written to disk or transferred to the GeoFathom API.
Alternatively -OperaDirectory accepts the exact CMR-selected HDF5 filenames
in a local directory after an authorized download. Full local hashes and
native complex-grid checks are recorded; no substitute intensity or phase
resampling is permitted. An account authorization refusal remains a real
acquisition blocker, not a passing scientific result.

### Temporal source continuity

Catalog HTTP failures now report status and host/path, not credentials or signed
queries. Bounded metadata retries cover transient HTTP failures. Exact MODIS QA
item metadata is retrieved directly rather than via a combined search filter.
If MODIS preparation cannot admit all temporal profiles, NOAA/NCEI OISST v2.1
final daily analysed SST is an independent physical source for only the missing
tools. The fixed open-ocean grid and regular 16-day / 91-day sampling schedules
are declared before analysis. The two NOAA ERDDAP mirrors serve the same
product; actual timestamps, native grids, published error screening, output
hashes and a complete common support requirement are enforced. The persistence
scenario uses 25 degrees C instead of the NDVI threshold. No frames are
interpolated or repeated and no NDVI and SST series are mixed. OISST evidence
qualifies generic raster temporal execution, not MODIS-specific NDVI acquisition
or ecological validation. Provider failures and selections remain in receipts.

## Professional publication policy

New real-science and geographic-study runs use the explicit professional policy.
It covers all 56 scientific tools with at most three default figures per step,
prioritizing native thematic maps and spatial compositions. It does not change
the historical all_steps contract or previously sealed report identities.
Explicit figure requests remain additive and are deduplicated by kind and step.
Scalar-only results retain appropriate scientific statistical visualizations;
no geographic map is manufactured from unlocated aggregate values. Professional
reports include an inventory of rendered thematic maps, spatial composites and
statistics. The live publication gate checks exact figure receipts, source output
hashes and rendered spatial step coverage. The LLM schema and UI expose the
professional policy while preserving explicit selected and legacy requests.


## Complete scientific figure integration

The professional policy has a small stable core for ordinary reports, but
the full registry is eligible for task-driven retrieval. The selection
engine searches all registered recipes, including legacy, Native and Atlas,
and materializes relevant distinct additional choices before plan sealing.
The bounded prompt shortlist is a result of retrieval, not a restricted
figure registry. Explicit recipe identifiers remain addressable.

The authenticated figure library exposes all registered kinds with paging,
category and tool filters. The research interface supports choosing a recipe
for a new plan and rendering an additional PNG/SVG/evidence ZIP against a
completed verified source step. The additional product does not change the
original report, source output or plan hashes. Unsupported evidence is
reported as an error, never replaced by an unrelated figure.

The CI full-figure-integration artifact verifies the exact union of legacy,
Native and Atlas production renderer receipts and the complete retrieval
registry. This is numerical/kernel fixture qualification, not geographic
accuracy certification.

For real-geographic per-kind rendering, run:

    python -m scripts.qualify_real_figure_library --campaign build/real-scientific-campaign-... --output build/full-real-figure-qualification

Or use Qualify-RealScience.ps1 with -QualifyAllFigures. Each successful kind
has an individual PNG/SVG ZIP with its original source and report digests.
The gate reports missing and blocked recipes individually and exits nonzero
unless all registered kinds pass. The total figure count is separate from
the number of figures selected for any one scientific report.


## SST multiscale recovery

The 3x3 versus 9x9 multiscale comparison needs complete native analysis
support. The prior 5x5 fusion and 8x8 OISST temporal subsets could not supply
that support. The updated public providers request a larger observed ocean
region and project to 12x12 cells at the original 28 km analysis spacing.
Admission requires at least four common complete 9x9 windows across all
input bands. No padding, interpolation across missing cells or finer output
spacing is used to create artificial support.

On Windows, run Repair-RealFigures.ps1 -PreviousCampaign <campaign-directory>
after closing the earlier API and web consoles. The recovery runs only the
required SST science tools and revalidates prior successful figure ZIPs,
manifest member digests and their original source report/output identities.
It records new source collections in a separate recovery directory and
updates the original figure coverage only after targeted execution. The
combined result is evidence from multiple verified runs, not a claim that
all recipes were rerun on the new software revision.


## External cartographic layout

The publication v4 profile reserves the map frame for scientific spatial
data and essential analytical overlays. North arrows, projected scale
bars, legends, bivariate keys and terrain detail panels are external.
The renderer first measures the actual layout, then preserves map
extent and physical scale while allocating an independent furniture
column. Professional A-series sheets reserve a bottom margin without
changing paper dimensions. Colorbars keep distinct units and color
normalization. Repeated north arrows and scale bars are shared only
where their direction and physical display scale permit it.

Each publication receipt records map-frame and furniture bounds in
physical inches. The full figure integration gate rejects missing
layout evidence, overlap and clipped external furniture. Scientific
data and original sealed reports are not mutated. Previously exported
PNG/SVG files keep their original appearance; regenerate from verified
source collections to obtain the new layout without reacquisition or
reexecution of the scientific tools.


## Transparent scientific figure variants

Every registered research figure supports standard PNG, standard SVG,
transparent PNG and transparent SVG through the authenticated supplemental
figure route and the research gallery/library. Standard publication archives
retain their existing two-format contract and sealed report identities.
The four-format supplemental ZIP contains the two standard images and two
transparent images, a receipt and a per-member SHA-256 manifest.

The transparent variant changes canvas and axes backgrounds and colormap
bad values, not valid white pixels, scientific arrays, units, map extent,
or normalization. The SVG retains vector text and geometry where supported;
raster scientific layers may remain embedded rasters. Transparent exports
require a new four-format qualification directory; older two-format receipts
remain valid historical evidence but cannot satisfy the new gate.

Both fixture and real geographic figure qualification validate alpha,
transparent SVG background, unchanged canvas geometry and visible content.
