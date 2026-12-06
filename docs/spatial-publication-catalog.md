# Spatial publication catalog

The single-task registry contains 1,000 scientific recipes: 82 legacy
defaults, 806 atlas products (500 existing plus 306 spatial publication
products), and 112 module-native recipes (76 existing plus 36 new-tool
products). Collection compositions and professional map sheets are separate
and not added to this total.

The new spatial publication families use finite native cells, disjoint
district populations, exact adjacency, direction-specific pair counts,
native cell-edge geometry, four-connected regions, population variance
decomposition, nonnegative concentration and native transects. The
registered quantities and scientific grammar selections are explicit in
research_spatial_publication_catalog.py. No palette variants count as
independent products. Some views share a layout but measure different
quantities; the registry count is not a count of visually unique layouts.

A complete fixture-renderer qualification uses
`python -m scripts.qualify_scientific_atlas` (806 products). Actual
kernel-backed native figure qualification remains separate. Real-data
availability and independent physical accuracy must also be verified.
Unique-recipe export is recommended for broad qualification, with an
explicit output budget; repeated runs may be exported without that flag.
