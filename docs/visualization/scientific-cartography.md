# Scientific Cartography Engine

The atlas adds 459 selectable recipes: 24 continuous scientific source
fields × 18 distinct spatial operations (432), seven native derivative
maps and twenty domain-specific plates. Palette changes are not counted.
The 82 existing figure contracts remain unchanged. Total registry: 541.
This is not 459 unrelated renderer algorithms or a promise that every
recipe applies to a given study.

All recipes are registered in the same FigureRequest, source-tool and
publication rendering contracts. The full operator API exposes all
recipes; model prompts carry a bounded curated subset plus explicit
requested identifiers. Existing all_steps plans remain reproducible;
new geographic studies automatically generate a separate curated atlas.
Select explicit atlas identifiers in a new plan when a sealed report
must include them.

## Export existing verified evidence

```powershell
python -m scripts.research_atlas_export --input build/xiamen-study/research.zip --output build/xiamen-atlas --profile curated
```

Use --profile all to attempt every applicable recipe, or repeat --kind
to select exact identifiers. The supplemental report leaves original
reports and plans unchanged and verifies their manifest, report and
result digests. It records all unsupported or failed maps and retains
per-figure provenance. No remote data downloads or new scientific jobs
are performed. The original result archive must contain the actual
native evidence, not merely a Markdown index or hash manifest.

Native fields stay on their projected metre grids. Local windows require
complete support; no fill across gaps. Spatial association and decile
patches are descriptive, not significance or risk maps. Terrain
derivatives are deterministically re-evaluated from verified elevation
and checked against recorded slope/summary metrics. 3D displays are
explicit samples, not a reconstructed continuous surface. Vector counts
represent actual returned representative points, not an inventory.

## Qualification

```powershell
python -m pytest -q tests/visualization/test_research_atlas.py
python -m scripts.qualify_scientific_atlas --output build/scientific-atlas-qualification.json
```

The original 82 actual-kernel renderer acceptance remains a separate
gate. The atlas gate checks all 459 recipes with the production renderer
and deterministic numerical spatial fixtures, including PNG/SVG decoding,
evidence identity and exact numerical invariants. Independent real
geographic accuracy, availability of non-DEM sources and visual
editorial review remain separate gates.

## Remaining evidence requirements

The catalog consumes native result arrays, not imagined spatial fields.
New uncertainty, paired routing difference, stream order and event runoff
volume fields now require fresh runs. Time cubes,
full-resolution point density, high-resolution imagery/footprint overlays
and training-label classifications require their actual evidence fields.
They must be added to their scientific source outputs before such maps
can be claimed, and a figure recipe cannot create those missing data.


## Advanced scientific composition

Twelve additional composition recipes extend the 459 base atlas recipes
(471 extended recipes, 553 including legacy). They provide native
terrain meshes with NoData-safe faces and physical axis scales, exact
row/column transects, down-gradient vectors, terrain detail insets,
bivariate empirical rank maps, basin/stream overlays, co-registered
before/after plates, observation/forecast plates and discrete dated
space-time slices. They do not infer water velocity, building height,
subsurface geology, or missing observations.

Optical change and raster forecast now retain supplementary common-support
native frames within an 8 MB encoded supplemental evidence budget and
24 MB combined field budget. When data are too large or old, the
supplemental renderer reports unavailable evidence instead of generating
invented temporal fields. The original scientific result remains valid.
The time cube is a static sampled native-cell display at actual approved
times, not a continuous 4D simulator. All composite maps use matching
native grid evidence from one verified source step; arbitrary cross-run
overlay and mixed-resolution alignment remain separate capabilities.

Every new recipe participates in the existing exhaustive atlas
qualification, as well as targeted mesh, bivariate and evidence tests.


## Collection-level composition

Seven independently named cross-task products supplement the 553
single-step recipes. They automatically compose verified archived evidence
into slope-method and routing-method comparison plates, native-grid
terrain/hydrology and terrain/optical overviews, optical-index 3D terrain
drapes, same-grid elevation/optical bivariate maps and optional arbitrary
path profiles. They are produced in atlas/composition with separate
per-layer report, run, output, asset, grid and array hashes.

Method comparisons require the same DEM fingerprint, scientific software,
and non-method parameters, identical native grids and common valid cells.
Overview panels retain separate grids. Mixed-resolution drapes explicitly
assign nearest source cells for display only. Bivariate analysis across
resolutions is allowed only for exact integer-nested projected grids:
complete fine cells are area-averaged into coarser cells, with 100%
support required and full alignment provenance. Other grid combinations
are rejected. No invented textures, building heights, or subsurface data.
A default transect spans valid native cells along the longer study
dimension; optional --transect accepts an operator's WGS84 GeoJSON
LineString. Both compute exact projected grid-edge path intervals;
invalid intervals remain gaps. Temporal GIFs use verified original
optical or forecast frames, fixed shared color limits, and explicit
labels. Playback is 1.2 seconds per frame, not physical elapsed time.
No intermediate observations are fabricated.

Use the existing atlas export command; composition is enabled by default.
--no-composition disables it. All missing/unsupported products are recorded
rather than counted as rendered. See tests/test_research_atlas_collection.py.


## Conservative non-nested composition and interactive scenes

Cross-task bivariate elevation/optical maps accept shifted and noninteger
resolution ratios in a shared north-up projected metre CRS. Exact
rectangle-overlap area means require complete target support, and do
not upsample. This is a piecewise-constant intensive-variable model;
cross-projection geodetic area overlap, extensive totals and categories
are outside this operator's contract.

New drainage-network runs retain native D8 directed channel receiver
codes. The collection renderer checks edge count and length against
the verified metrics, rejects cycles and highlights the longest routed
channel path. This is graph connectivity, not hydraulic velocity.
Old reports without the direction field require recomputation for this
product.

The collection export also writes terrain-scene.html, a self-contained
offline interactive sampled physical-coordinate terrain mesh with rotation,
zoom, field selection, and face-level recorded value inspection. Optical
index coloring uses display-only nearest assignment and leaves
unsupported faces uncolored. The scene has no remote services or
external scripts. It retains a mesh digest and per-layer provenance.
This is a bounded Canvas renderer, not a full WebGL GIS, true satellite
RGB texture pipeline, verified building-height reconstruction, or a
continuous four-dimensional physical simulator.

The scientific-contracts CI generates the actual offline HTML scene and
exercises layer selection, rotation, zoom, reset, absence of script errors
and absence of remote HTTP requests in Chromium. Numerical fixtures check
non-nested area conservation, missing support, and channel DAG length.

## Local structure and robust departure release candidate

The registry adds 24 local gradient-tensor anisotropy maps and five robust
local departure maps (500 single-task atlas recipes, 582 including legacy).
The nine collection-level products remain separate (591 combined products).
Anisotropy is dimensionless eigenvalue contrast of the 3 × 3 gradient
tensor on complete 5 × 5 native support, with physical pixel spacing;
zero gradient energy is undefined. Robust departure is the center minus
local median divided by 1.4826 MAD, with zero MAD undefined. Neither
quantity is a hypothesis test, hazard probability, or inferred flow.
NoData gaps and borders remain unsupported, and output is computed in
bounded tiles. Qualification decodes actual PNGs and parses SVG roots
in addition to verifying all receipts and source hashes.

```powershell
python -m pytest -q tests/visualization/test_research_atlas.py tests/visualization/test_research_atlas_collection.py tests/visualization/test_research_atlas_local.py
python -m scripts.qualify_scientific_atlas --output build/scientific-atlas-qualification.json
```

Independent real-region data and complete CI qualification are still
required; these commands do not certify physical source accuracy.
