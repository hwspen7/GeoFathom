# Professional cartographic sheets

Professional maps are a separate, evidence-bound export from immutable verified
research collections. The operator explicitly authorizes a single bounded OSM
Overpass query or supplies a saved context snapshot. Context contains mapped
coastlines, roads, water, parks, administrative way boundaries and place nodes.
It is not a complete geographic inventory, official maritime chart or survey.
OpenStreetMap attribution and source snapshot SHA-256 are recorded on sheets
and receipts. No public raster tile scraping is performed.

The renderer retains each scientific raster on its original native grid,
projects context vectors into the native CRS, clips geographic context to the
display extent, preserves polygon holes, shows the AOI and a WGS84 graticule,
and uses a projected scale bar and locally evaluated true-north arrow.
Contextual labels have screen-space collision avoidance; names without
available glyphs are reported rather than silently rendering tofu. A4/A3
landscape and A4 portrait are supported. Thematic legends use signed symmetric,
positive logarithmic, fixed 0–1 or categorical semantics where appropriate.
RGB imagery is a separately attributed, hashed local calibrated GeoTIFF;
nearest display reprojection and fixed reflectance stretch do not create
new scientific values. NIR and SWIR composites require the actual bands.

Existing collection (no API restart or scientific rerun):

```powershell
python -m tooling.research_professional_maps --input build/xiamen-study/research.zip --output build/xiamen-professional --fetch-osm --assembly-dir build/xiamen-study
```

Offline replay:

```powershell
python -m tooling.research_professional_maps --input build/xiamen-study/research.zip --output build/xiamen-professional-replay --basemap-file build/xiamen-professional/osm-context.json
```

For new studies add `--professional` to research_area_publication, optionally
with `--basemap-file` and `--map-layout`. Successful local Sentinel 10 m
assemblies can provide actual true-color and NIR composite backgrounds.
For other local inputs use `--rgb-manifest` with path, sha256, explicit
red/green/blue and optional nir/swir1/swir2 band indices, ISO date,
attribution and reflectance_confirmed=true. No synthetic satellite imagery
is substituted. Missing source data or nonspatial-only tool results remain
explicitly blocked in summary.json. Test with
`python -m pytest -q tests/research/test_research_professional_maps.py`.
Offline fixtures test numerical geometry and rendering, not live OSM coverage
or independent physical accuracy.
