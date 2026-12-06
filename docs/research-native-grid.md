# Native-grid research execution

This change introduces a shared C++17 tile layout and common-support
multiscale reduction inside the existing native library. Python retains
project approval, GDAL reads, geometry masking, cancellation, storage and
publication. Core windows partition the original AOI raster exactly; read
windows carry the largest requested radius as a halo. Every valid center
is reduced once. Population moments are merged by count, not averages of
tile averages. The global mask identity is independent of tile size.

The Research Agent's terrain_multiscale operation now uses this path,
including source grids over 250,000 cells, up to the lesser of the approved
pixel budget and 8 million cells. The per-tile memory estimate is conservative
and is not a hard process memory guarantee. Native-required mode rejects
missing symbols; optional installations use a NumPy parity path. No resolution
downgrade is applied. Full-AOI report export uses the existing verified
multiscale figure contract.

## Remaining admission boundaries

Other native terrain and optical research methods retain existing budgets.
Global hydrology, topology, temporal and correlated uncertainty methods
cannot be decomposed as independent tiles: they need global graph/field
state, boundary exchange and independent numerical acceptance. Full-resolution
map evidence and cross-run publication aggregation also have separate limits.
Automatic source discovery across every scientific modality is not completed
by this change. It must not be described as full large-area Research Agent
qualification.
