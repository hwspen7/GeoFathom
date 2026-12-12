"""Construct a bounded metric analysis grid from a geographic study envelope."""

import math
from pathlib import Path

import numpy as np
from pyproj import CRS
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds

from intelligence.research_discovery import _bbox
from .remote_windowed import digest


def create(bbox, resolution, output):
    w, s, e, n = _bbox(bbox)
    if (
        e - w > 3
        or n - s > 3
        or not -80 < s < n < 84
        or type(resolution) not in (float, int)
        or not math.isfinite(resolution)
        or not 2 <= resolution <= 1000
    ):
        raise ValueError('Use a bounded UTM envelope and a 2–1000 metre grid.')
    zone = min(60, int(((w + e) / 2 + 180) // 6) + 1)
    epsg = (32600 if (s + n) / 2 >= 0 else 32700) + zone
    crs = CRS.from_epsg(epsg)
    left, bottom, right, top = transform_bounds(
        'EPSG:4326', crs, w, s, e, n, densify_pts=21
    )
    left = math.floor(left / resolution) * resolution
    top = math.ceil(top / resolution) * resolution
    width = math.ceil((right - left) / resolution)
    height = math.ceil((top - bottom) / resolution)
    if width * height > 1_000_000 or min(width, height) < 1:
        raise ValueError(
            'Analysis target exceeds one million cells; choose a coarser resolution or smaller area.'
        )
    path = Path(output)
    # Exclusive creation ensures existing data cannot be truncated.
    with path.open('xb') as stream:
        try:
            with rasterio.open(
                stream,
                'w',
                driver='GTiff',
                width=width,
                height=height,
                count=1,
                dtype='uint8',
                crs=crs,
                transform=from_origin(left, top, resolution, resolution),
                compress='deflate',
                nodata=0,
            ) as ds:
                ds.write(np.ones((height, width), np.uint8), 1)
                ds.set_band_description(1, 'analysis_target_validity')
                ds.set_band_unit(1, 'binary')
        except BaseException:
            path.unlink(missing_ok=True)
            raise
    return dict(
        schema='geofathom-fusion-target-1',
        bbox=list(bbox),
        resolution_m=resolution,
        epsg=epsg,
        shape=[height, width],
        sha256=digest(path),
        qualification='Metric rectangular analysis envelope; no science observations or increased source resolution.',
    )
