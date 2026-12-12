"""Optional Manhattan edge fit for demonstrably rectilinear footprints.

Exact native-cell support is mandatory, including holes. Arbitrary rotated
and irregular structures retain the non-Manhattan fitted outline.
"""

import math
import numpy as np
from shapely.affinity import affine_transform
from shapely.geometry import Polygon, mapping
from rasterio.features import rasterize
from rasterio.transform import Affine
from .building_outline import fitted_outline, _topology


def orthogonal_outline(geometry, transform, *, max_pixels=1_048_576):
    fallback = lambda reason: (
        lambda result: (result[0], {**result[1], "orthogonal_status": reason})
    )(fitted_outline(geometry, transform, maximum_window_pixels=max_pixels))
    if geometry.geom_type != "Polygon" or not geometry.is_valid:
        return fallback("non_polygon_or_invalid")
    affine = lambda t: [t.a, t.b, t.d, t.e, t.c, t.f]
    source = affine_transform(geometry, affine(~transform))
    x0, y0, x1, y1 = source.bounds
    x0, y0, x1, y1 = (
        math.floor(x0) - 1,
        math.floor(y0) - 1,
        math.ceil(x1) + 1,
        math.ceil(y1) + 1,
    )
    shape = (y1 - y0, x1 - x0)
    if np.prod(shape) > max_pixels:
        return fallback("window_budget")
    guide = source.simplify(0.6, preserve_topology=True)
    if (
        guide.geom_type != "Polygon"
        or not guide.is_valid
        or _topology(guide) != _topology(source)
    ):
        return fallback("topology")
    outer = np.asarray(guide.exterior.coords[:-1], float)
    diff = np.roll(outer, -1, axis=0) - outer
    lengths = np.linalg.norm(diff, axis=1)
    if len(outer) < 4 or len(outer) > 4096 or np.any(lengths < 1e-6):
        return fallback("unsupported_ring")
    angles = np.arctan2(diff[:, 1], diff[:, 0])
    # Fourth harmonic: one orientation for both orthogonal edge families.
    z = np.sum(lengths * np.exp(4j * angles)) / lengths.sum()
    if abs(z) < 0.93:
        return fallback("irregular_orientation")
    angle = float(np.angle(z) / 4)
    axes = np.array(
        [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]
    )

    def fit(ring):
        coords = np.asarray(ring.coords[:-1], float)
        delta = np.roll(coords, -1, axis=0) - coords
        lens = np.linalg.norm(delta, axis=1)
        if len(coords) < 4 or np.any(lens < 1e-6):
            return None
        projections = delta @ axes.T
        orientation = np.argmax(np.abs(projections), axis=1)
        residual = np.min(np.abs(projections), axis=1) / lens
        if np.sum(lens[residual > np.sin(np.deg2rad(12))]) > 0.05 * lens.sum():
            return None
        # Consecutive collinear guide segments cannot define a corner.
        if np.any(orientation == np.roll(orientation, 1)):
            return None
        center = (coords + np.roll(coords, -1, axis=0)) / 2
        normal = axes[1 - orientation]
        offsets = np.sum(center * normal, axis=1)
        fitted = []
        for i in range(len(coords)):
            v = np.linalg.solve(
                np.stack((normal[i - 1], normal[i])),
                [offsets[i - 1], offsets[i]],
            )
            if np.linalg.norm(v - coords[i]) > 0.45:
                return None
            fitted.append(v)
        return fitted

    exterior = fit(guide.exterior)
    holes = [fit(r) for r in guide.interiors]
    if exterior is None or any(h is None for h in holes):
        return fallback("corner_or_hole_guard")
    candidate = Polygon(exterior, holes)
    if (
        not candidate.is_valid
        or candidate.is_empty
        or _topology(candidate) != _topology(source)
        or candidate.difference(source).area > 1e-8
        or source.area - candidate.area > min(2.0, source.area * 0.005)
        or candidate.hausdorff_distance(source) > 0.6
    ):
        return fallback("geometry_guard")

    def cells(g):
        return rasterize(
            [(mapping(g), 1)],
            out_shape=shape,
            transform=Affine.translation(x0, y0),
            dtype="uint8",
        )

    if not np.array_equal(cells(candidate), cells(source)):
        return fallback("native_support_guard")
    result = affine_transform(candidate, affine(transform))
    if not result.is_valid:
        return fallback("native_geometry_guard")
    return result, {
        "outline_status": "orthogonal_native_support_preserved",
        "orthogonal_status": "accepted",
        "orientation_radians": angle,
        "orientation_concentration": float(abs(z)),
        "displacement_pixels": float(candidate.hausdorff_distance(source)),
    }
