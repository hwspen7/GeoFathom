"""Loss-aware, bounded native raster previews (all finite cells represented)."""

import math
import numpy as np


def make_preview(values, grid, quantity, unit):
    values = np.asarray(values, dtype=np.float64)
    h, w = values.shape
    rows = min(h, 32)
    cols = min(w, 32)
    ys = np.linspace(0, h, rows + 1, dtype=int)
    xs = np.linspace(0, w, cols + 1, dtype=int)
    finite = values[np.isfinite(values)]
    if not len(finite):
        raise ValueError("No finite raster preview.")
    lo = float(finite.min())
    hi = float(finite.max())
    counts = []
    means = []
    for y0, y1 in zip(ys, ys[1:]):
        for x0, x1 in zip(xs, xs[1:]):
            z = values[y0:y1, x0:x1]
            z = z[np.isfinite(z)]
            counts.append(int(len(z)))
            means.append(
                min(float(z.max()), max(float(z.min()), float(z.mean())))
                if len(z)
                else None
            )
    from .research_figures import _pack, MAX_CELLS

    native = (
        {"native_values": _pack(np.where(np.isfinite(values), values, np.nan))}
        if values.size <= MAX_CELLS
        else {}
    )
    return {
        **native,
        "protocol": "native_block_mean_v1",
        "quantity": quantity,
        "unit": unit,
        "grid": grid,
        "rows": rows,
        "cols": cols,
        "row_edges": ys.tolist(),
        "column_edges": xs.tolist(),
        "counts": counts,
        "means": means,
        "minimum": lo,
        "maximum": hi,
        "valid_pixels": int(len(finite)),
        "qualification": "Each displayed tile is the mean of every finite native cell in its block; not a resampled scientific result. Empty tiles are NoData.",
    }


def validate_preview(p, maximum_count):
    rows = p["rows"]
    cols = p["cols"]
    grid = p["grid"]
    h, w = grid["shape"]
    if (
        p["protocol"] != "native_block_mean_v1"
        or type(rows) is not int
        or type(cols) is not int
        or not 1 <= rows <= min(32, h)
        or not 1 <= cols <= min(32, w)
    ):
        raise ValueError("Invalid scientific preview dimensions.")
    yy = p["row_edges"]
    xx = p["column_edges"]
    values = p["means"]
    counts = p["counts"]
    if (
        yy != np.linspace(0, h, rows + 1, dtype=int).tolist()
        or xx != np.linspace(0, w, cols + 1, dtype=int).tolist()
        or len(values) != rows * cols
        or len(counts) != rows * cols
    ):
        raise ValueError("Invalid preview block partition.")
    if (
        not isinstance(grid["crs"], str)
        or len(grid["affine"]) != 9
        or not all(math.isfinite(x) for x in grid["affine"])
    ):
        raise ValueError("Invalid preview grid.")
    low = p["minimum"]
    high = p["maximum"]
    if not math.isfinite(low) or not math.isfinite(high) or high < low:
        raise ValueError("Invalid preview range.")
    for j, (n, z) in enumerate(zip(counts, values)):
        y, x = divmod(j, cols)
        capacity = (yy[y + 1] - yy[y]) * (xx[x + 1] - xx[x])
        if (
            type(n) is not int
            or not 0 <= n <= capacity
            or (not n and z is not None)
            or (
                n
                and (
                    isinstance(z, bool)
                    or not isinstance(z, (int, float))
                    or not math.isfinite(z)
                    or not low <= z <= high
                )
            )
        ):
            raise ValueError("Invalid preview block mean or count.")
    if not 0 < sum(counts) == p["valid_pixels"] <= maximum_count:
        raise ValueError("Preview support count mismatch.")


def map_preview(p, area):
    """Display-only block footprints, clipped to the approved AOI."""
    from affine import Affine
    from pyproj import Transformer
    from shapely.geometry import shape, Polygon, mapping
    from shapely.ops import transform, unary_union
    from shapely import make_valid

    validate_preview(p, p["valid_pixels"])
    grid = p["grid"]
    affine = Affine(*grid["affine"][:6])
    forward = Transformer.from_crs("EPSG:4326", grid["crs"], always_xy=True)
    inverse = Transformer.from_crs(grid["crs"], "EPSG:4326", always_xy=True)
    region = transform(forward.transform, shape(area))
    if region.is_empty or not region.is_valid:
        raise ValueError("Invalid projected preview AOI.")
    features = []
    bounds = []
    lo, hi = p["minimum"], p["maximum"]
    for j, (count, value) in enumerate(zip(p["counts"], p["means"])):
        if not count:
            continue
        y, x = divmod(j, p["cols"])
        a, b = p["column_edges"][x : x + 2]
        c, d = p["row_edges"][y : y + 2]
        block = Polygon(
            [affine * (a, c), affine * (b, c), affine * (b, d), affine * (a, d)]
        )
        clipped = block.intersection(region)
        if clipped.is_empty or clipped.area <= 0:
            raise ValueError("Preview block has no AOI footprint.")
        if clipped.geom_type == "GeometryCollection":
            from shapely.ops import unary_union

            clipped = unary_union(
                [
                    g
                    for g in clipped.geoms
                    if g.geom_type in ("Polygon", "MultiPolygon")
                ]
            )

        # Reprojection can collapse sub-ULP slivers at coincident edges.
        # Repair polygonal display geometry only; preserve every block count.
        def polygonal(g):
            if g.geom_type in ("Polygon", "MultiPolygon"):
                return g
            if hasattr(g, "geoms"):
                return unary_union([polygonal(part) for part in g.geoms])
            return Polygon()

        geo = polygonal(make_valid(transform(inverse.transform, clipped)))
        geo = polygonal(make_valid(geo.intersection(shape(area))))
        if geo.is_empty or geo.area <= 0:
            raise ValueError(
                "Preview block lost its polygonal display footprint."
            )
        west, south, east, north = geo.bounds
        if (
            not geo.is_valid
            or not all(math.isfinite(v) for v in geo.bounds)
            or not -180 <= west <= east <= 180
            or not -85.051129 <= south <= north <= 85.051129
            or east - west > 180
        ):
            raise ValueError(
                "Preview cannot be displayed safely in the current Web Mercator map."
            )
        bounds.append(geo.bounds)
        fraction = 0.5 if hi == lo else (value - lo) / (hi - lo)
        features.append(
            {
                "type": "Feature",
                "id": j,
                "geometry": mapping(geo),
                "properties": {
                    "mean": value,
                    "native_count": count,
                    "block_cells": (b - a) * (d - c),
                    "normalized": min(1.0, max(0.0, fraction)),
                },
            }
        )
    if (
        not features
        or sum(f["properties"]["native_count"] for f in features)
        != p["valid_pixels"]
    ):
        raise ValueError(
            "Preview map support differs from scientific evidence."
        )
    return {
        "features": {"type": "FeatureCollection", "features": features},
        "bounds": [
            min(b[0] for b in bounds),
            min(b[1] for b in bounds),
            max(b[2] for b in bounds),
            max(b[3] for b in bounds),
        ],
        "quantity": p["quantity"],
        "unit": p["unit"],
        "minimum": lo,
        "maximum": hi,
        "valid_pixels": p["valid_pixels"],
        "qualification": "Native block means over clipped block footprints, not per-pixel values. Within-block NoData and variation are unresolved. Display-only; not an analysis layer.",
    }


def native_preview_values(p, maximum_count):
    """Reconcile original raster cells with each recorded block receipt."""
    from .research_figures import _unpack

    validate_preview(p, maximum_count)
    if "native_values" not in p:
        raise ValueError(
            "Native raster evidence unavailable; recompute the result."
        )
    a = _unpack(p["native_values"], p["grid"]["shape"])
    finite = a[np.isfinite(a)]
    if (
        len(finite) != p["valid_pixels"]
        or float(finite.min()) != p["minimum"]
        or float(finite.max()) != p["maximum"]
    ):
        raise ValueError(
            "Native figure support or range differs from preview receipt."
        )
    for j, (n, mean) in enumerate(zip(p["counts"], p["means"])):
        y, x = divmod(j, p["cols"])
        y0, y1 = p["row_edges"][y : y + 2]
        x0, x1 = p["column_edges"][x : x + 2]
        b = a[y0:y1, x0:x1]
        b = b[np.isfinite(b)]
        if len(b) != n or (
            n and not np.isclose(b.mean(), mean, rtol=1e-7, atol=1e-10)
        ):
            raise ValueError(
                "Native figure differs from recorded block statistics."
            )
    return a
