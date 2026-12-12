"""Conservative planar overlap for continuous intensive quantities.

Only north-up metre grids in the same projected CRS, target cells no
finer on either axis. Exact rectangle intersections under a piecewise
constant source-cell model. No interpolation or partial support filling.
"""

import math
import numpy as np
from scipy.sparse import csr_matrix
from .research_atlas import SpatialSupportError, _digest
from pyproj import CRS

MAX_CELLS = 4_000_000
MAX_OVERLAPS = 20_000_000


def _axis(n, m, step, target_step, offset):
    rows = []
    cols = []
    weights = []
    for j in range(m):
        lo = offset + j * target_step
        hi = lo + target_step
        first = max(0, math.floor(lo / step))
        end = min(n, math.ceil(hi / step))
        for i in range(first, end):
            weight = max(0.0, min(hi, (i + 1) * step) - max(lo, i * step))
            if weight > step * 1e-12:
                rows.append(j)
                cols.append(i)
                weights.append(weight / target_step)
        if len(rows) > MAX_OVERLAPS:
            raise SpatialSupportError("Overlap axis exceeds resource budget")
    return csr_matrix((weights, (rows, cols)), shape=(m, n))


def remap_intensive(layer, target):
    src = layer.grid
    f = src["affine"]
    g = target["affine"]
    if CRS.from_user_input(src["crs"]) != CRS.from_user_input(target["crs"]):
        raise SpatialSupportError(
            "Conservative planar remap requires a common projected CRS"
        )
    sh, sw = src["shape"]
    h, w = target["shape"]
    if not (
        len(g) == 9
        and np.isfinite(g).all()
        and g[1] == g[3] == 0
        and g[0] > 0
        and g[4] < 0
        and g[6:] == [0.0, 0.0, 1.0]
        and 0 < h * w <= MAX_CELLS
        and sh * sw <= MAX_CELLS
    ):
        raise ValueError("Invalid conservative target grid")
    if g[0] < f[0] or -g[4] < -f[4]:
        raise SpatialSupportError(
            "Conservative comparison does not upsample scientific values"
        )
    x = _axis(sw, w, f[0], g[0], g[2] - f[2])
    y = _axis(sh, h, -f[4], -g[4], f[5] - g[5])
    if x.nnz * y.nnz > MAX_OVERLAPS or sh * w > MAX_CELLS:
        raise SpatialSupportError(
            "Conservative overlap work exceeds bounded budget"
        )
    a = layer.values
    valid = np.isfinite(a)
    # X maps source columns, Y maps source rows. Each coefficient is the
    # exact overlap length divided by the target edge length.
    horizontal = x @ np.where(valid, a, 0.0).T
    totals = y @ horizontal.T
    coverage = y @ (x @ valid.astype(np.float64).T).T
    if np.any(coverage > 1 + 1e-9):
        raise ValueError("Overlap coverage exceeds target area")
    supported = np.abs(coverage - 1.0) <= 1e-9
    if not supported.any():
        raise SpatialSupportError("No fully covered conservative target cells")
    out = np.where(
        supported, totals / np.where(supported, coverage, 1.0), np.nan
    )
    return out, {
        "method": "exact_rectangular_overlap_area_mean",
        "source_grid": src,
        "target_grid": target,
        "source_cell_model": "piecewise_constant_intensive_quantity",
        "minimum_valid_fraction": 1.0,
        "coverage_tolerance": 1e-9,
        "valid_pixels": int(supported.sum()),
        "partial_or_missing_pixels": int((~supported).sum()),
        "coverage_digest": _digest(coverage),
        "aggregated_digest": _digest(out),
        "qualification": "Projected planar overlap; no inference of subcell variability. Not an extensive-total or categorical remapping operator.",
    }
