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


## Extended grid paths

Morphology now computes exact complete 3x3 neighborhoods through halo tiles,
writes full-resolution elevation/slope/aspect work fields to scratch, and
binds figure evidence to the global mask. Optical profile and change use
calibrated zero-halo tiles for larger AOIs; exact global quantiles are retained.
D8 accumulation uses a global C++ topological graph with mass conservation,
not isolated tile routing. Existing D-infinity/MFD remain global algorithms.
Grid admission is operation-specific and bounded by the approved memory
estimate. Figure byte caps and archive caps still fail closed.
This is not an out-of-core global hydrology solver; larger graph states and
large array packing still need independently validated memory and disk limits.


## Geographic result collection

Run `python -m scripts.research_area_publication --place "Xiamen Island, China" --execute --output build/xiamen-study`.
If the mapped island polygon is unavailable, a rectangle is only used with
explicit --bbox and --allow-envelope, and is marked as an envelope study.
The runner downloads a GLO-30 public DSM and calibrated Sentinel-2 L2A,
keeps the ten-metre physical grid for 10m-only indices and uses a twenty-metre
source template for indices requiring those bands. It verifies each child
run and figure before producing a single checksummed result collection.
The coverage ledger enumerates every registered tool and discloses missing
data and unqualified protocols. Exit code 2 means not every tool passed.
The command is a local operator-authorized protocol, not a blind LLM test.
No LiDAR, SAR SLC, field reference or high-resolution building source is
fabricated. Other automatic acquisition modalities, truly out-of-core
global graph/field solvers, multi-worker hard resource arbitration and
unbounded publication still need separate implementation and acceptance.
