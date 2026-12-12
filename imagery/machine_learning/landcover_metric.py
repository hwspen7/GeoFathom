"""Declared metric normalization for RGB models; reference grids remain original."""

import math
import numpy as np
from affine import Affine
from rasterio.warp import reproject, Resampling, transform_bounds
from rasterio.crs import CRS


def normalize(rgb, labels, grid, resolution=1.0):
    crs = CRS.from_user_input(grid[0])
    transform = Affine(*grid[1][:6])
    h, w = rgb.shape[1:]
    if (
        not np.isfinite(tuple(transform)).all()
        or abs(transform.determinant) < 1e-20
        or not math.isfinite(resolution)
        or not 0.25 <= resolution <= 5
    ):
        raise ValueError(
            'Neural metric normalization requires a finite spatial reference and declared metre spacing.'
        )
    corners = [
        transform * (col, row) for col, row in [(0, 0), (w, 0), (w, h), (0, h)]
    ]
    xs, ys = zip(*corners)
    bounds = (min(xs), min(ys), max(xs), max(ys))
    west, south, east, north = transform_bounds(
        crs, 'EPSG:4326', *bounds, densify_pts=21
    )
    if not -80 < south < north < 84 or east - west > 3 or north - south > 3:
        raise ValueError('Use a bounded UTM-compatible original scene.')
    zone = min(60, int(((west + east) / 2 + 180) // 6) + 1)
    metric = CRS.from_epsg(
        (32600 if (south + north) / 2 >= 0 else 32700) + zone
    )
    left, bottom, right, top = transform_bounds(
        crs, metric, *bounds, densify_pts=21
    )
    width = max(1, math.ceil((right - left) / resolution - 1e-9))
    height = max(1, math.ceil((top - bottom) / resolution - 1e-9))
    if width * height > 4_000_000:
        raise ValueError('Normalized neural image exceeds four million cells.')
    target = Affine(resolution, 0, left, 0, -resolution, top)
    out = np.zeros((3, height, width), np.uint8)
    for i in range(3):
        reproject(
            rgb[i],
            out[i],
            src_transform=transform,
            src_crs=crs,
            dst_transform=target,
            dst_crs=metric,
            resampling=Resampling.bilinear,
        )
    truth = None
    if labels is not None:
        truth = np.zeros((height, width), labels.dtype)
        reproject(
            labels,
            truth,
            src_transform=transform,
            src_crs=crs,
            dst_transform=target,
            dst_crs=metric,
            resampling=Resampling.nearest,
        )
    return out, truth, (str(metric), tuple(target), (height, width))


def restore(prediction, metric_grid, original_grid):
    result = np.zeros(original_grid[2], np.uint8)
    reproject(
        prediction,
        result,
        src_transform=Affine(*metric_grid[1][:6]),
        src_crs=metric_grid[0],
        dst_transform=Affine(*original_grid[1][:6]),
        dst_crs=original_grid[0],
        resampling=Resampling.nearest,
    )
    if not np.isin(result, np.arange(1, 9)).all():
        raise ValueError(
            'Normalized prediction does not cover the original reference grid.'
        )
    return result
