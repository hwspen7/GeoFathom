"""Explicit, bounded horizontal raster alignment to an existing template grid.

No automatic scientific approval, vertical conversion, or resolution claim.
"""

import hashlib
from pathlib import Path

import numpy as np
import rasterio
from pyproj import CRS, Transformer

MAX_CELLS = 1_000_000
MAX_BYTES = 64 * 1024**2


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def _grid(ds, target=False):
    if (
        ds.driver != 'GTiff'
        or not ds.crs
        or len(ds.files) != 1
        or ds.gcps[0]
        or ds.rpcs
        or ds.width * ds.height > MAX_CELLS
    ):
        raise ValueError(
            'Require a self-contained affine GeoTIFF within one million cells.'
        )
    crs = CRS.from_user_input(ds.crs)
    if crs.is_compound or not (crs.is_projected or crs.is_geographic):
        raise ValueError(
            'Only horizontal projected or geographic CRS supported.'
        )
    if target and (
        not crs.is_projected
        or any(a.unit_conversion_factor != 1 for a in crs.axis_info)
    ):
        raise ValueError('Template must use projected metre coordinates.')
    a = ds.transform
    if (
        not np.isfinite(tuple(a)).all()
        or a.b != 0
        or a.d != 0
        or a.a <= 0
        or a.e >= 0
        or a.is_identity
    ):
        raise ValueError('Require finite north-up non-identity affine grid.')
    return crs


def _sample(data, col, row, method):
    h, w = data.shape
    valid = (
        np.isfinite(col)
        & np.isfinite(row)
        & (col >= 0)
        & (row >= 0)
        & (col < w)
        & (row < h)
    )
    result = np.full(col.shape, np.nan)
    if not valid.any():
        return result
    c, r = col[valid], row[valid]
    if method == 'nearest':
        result[valid] = data[np.floor(r).astype(int), np.floor(c).astype(int)]
        return result
    # Pixel-center bilinear interpolation: every positive-weight neighbor
    # must exist and be valid. Do not interpolate across holes or outside edges.
    c, r = c - 0.5, r - 0.5
    x, y = np.floor(c).astype(int), np.floor(r).astype(int)
    fx, fy = c - x, r - y
    total = np.zeros(c.shape)
    good = np.ones(c.shape, dtype=bool)
    for dx, dy, weight in (
        (0, 0, (1 - fx) * (1 - fy)),
        (1, 0, fx * (1 - fy)),
        (0, 1, (1 - fx) * fy),
        (1, 1, fx * fy),
    ):
        xx, yy = x + dx, y + dy
        inside = (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
        values = data[np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)]
        supported = inside & np.isfinite(values)
        good &= (weight == 0) | supported
        total += weight * np.where(supported, values, 0)
    result[valid] = np.where(good, total, np.nan)
    return result


def align(
    source,
    template,
    output,
    *,
    kind,
    method,
    minimum_valid_fraction=0.95,
    source_grid=None,
):
    """Write one derived band. Inputs are immutable private snapshots."""
    source, template, output = map(Path, (source, template, output))
    if output.exists() or output.resolve() in (
        source.resolve(),
        template.resolve(),
    ):
        raise ValueError('Output must be a new file.')
    if kind not in ('continuous', 'categorical') or method not in (
        'nearest',
        'bilinear',
    ):
        raise ValueError('Unsupported raster semantics or resampling method.')
    if kind == 'categorical' and method != 'nearest':
        raise ValueError(
            'Categorical values require nearest-neighbor resampling.'
        )
    if (
        type(minimum_valid_fraction) not in (int, float)
        or not 0 < minimum_valid_fraction <= 1
    ):
        raise ValueError('Minimum valid fraction must be in (0,1].')
    if any(not 0 < p.stat().st_size <= MAX_BYTES for p in (source, template)):
        raise ValueError('Input exceeds 64 MiB file budget.')
    with rasterio.open(source) as src, rasterio.open(template) as dst:
        source_crs, target_crs = _grid(src), _grid(dst, True)
        if src.count != 1 or src.dtypes[0] not in (
            'uint8',
            'int8',
            'uint16',
            'int16',
            'uint32',
            'int32',
            'float32',
            'float64',
        ):
            raise ValueError(
                'Only one real-valued band with lossless float64 representation is supported.'
            )
        if src.scales[0] != 1 or src.offsets[0] != 0:
            raise ValueError(
                'Convert scale/offset to physical values before alignment.'
            )
        masked = src.read(1, masked=True).astype('float64')
        data = masked.filled(np.nan)
        data[~np.isfinite(data)] = np.nan
        finite = data[np.isfinite(data)]
        if not finite.size or np.max(np.abs(finite)) > 1e30:
            raise ValueError(
                'Source has no usable values or exceeds numerical range.'
            )
        if kind == 'categorical' and (
            np.any(finite != np.floor(finite)) or np.max(np.abs(finite)) > 2**53
        ):
            raise ValueError(
                'Categorical class codes must be exactly representable integers.'
            )
        if source_grid == "modland-sinusoidal":
            from imagery.modis_grid import verified_crs, lonlat_to_native

            if src.tags().get("SOURCE_COLLECTION") != "modis-13Q1-061":
                raise ValueError(
                    "MODLAND alignment requires admitted MOD13Q1 source metadata."
                )
            verified_crs(source_crs)
            to_wgs84 = Transformer.from_crs(
                target_crs, "EPSG:4326", always_xy=True, allow_ballpark=False
            )

            def project(xs, ys):
                lon, lat = to_wgs84.transform(xs, ys, errcheck=True)
                return lonlat_to_native(lon, lat)

            coordinate_operation = "WGS84 geographic coordinates to documented MODLAND spherical sinusoidal"
        elif source_grid is None:
            transform = Transformer.from_crs(
                target_crs, source_crs, always_xy=True, allow_ballpark=False
            )
            project = transform.transform
            coordinate_operation = "Strict PROJ transformation; no ballpark"
        else:
            raise ValueError("Unsupported explicit source grid.")
        grid = dst.transform
        result = np.full((dst.height, dst.width), np.nan)
        for top in range(0, dst.height, 128):
            rr, cc = np.indices(
                (min(128, dst.height - top), dst.width), dtype='float64'
            )
            xs = grid.c + (cc + 0.5) * grid.a
            ys = grid.f + (rr + top + 0.5) * grid.e
            x, y = project(xs, ys)
            result[top : top + len(rr)] = _sample(
                data,
                (x - src.transform.c) / src.transform.a,
                (y - src.transform.f) / src.transform.e,
                method,
            )
        count = int(np.isfinite(result).sum())
        fraction = count / result.size
        if fraction < minimum_valid_fraction:
            raise ValueError(
                'Aligned valid coverage below the approved template-wide minimum.'
            )
        # Preserve declared physical metadata, never copy target values or tags.
        tags = {
            k: v
            for k, v in src.tags().items()
            if k
            in (
                'VERTICAL_UNIT',
                'VERTICAL_DATUM',
                'VERTICAL_REFERENCE',
                'TERRAIN_OPERATION',
                'TERRAIN_UNIT',
                'ACQUISITION_DATE',
                'TIFFTAG_DATETIME',
            )
        }
        with rasterio.open(
            output,
            'w',
            driver='GTiff',
            width=dst.width,
            height=dst.height,
            count=1,
            dtype='float64',
            crs=dst.crs,
            transform=grid,
            nodata=np.nan,
            compress='deflate',
        ) as out:
            out.write(result, 1)
            out.update_tags(
                **tags, ALIGNMENT_METHOD=method, ALIGNMENT_KIND=kind
            )
            if src.units[0]:
                out.set_band_unit(1, src.units[0])
            if src.descriptions[0]:
                out.set_band_description(1, src.descriptions[0])
        receipt = {
            'schema': 'geofathom-alignment-1',
            'kind': kind,
            'method': method,
            'source_sha256': digest(source),
            'template_sha256': digest(template),
            'output_sha256': digest(output),
            'target_crs': str(dst.crs),
            'target_affine': list(grid),
            'shape': [dst.height, dst.width],
            'valid_pixels': count,
            'valid_fraction': fraction,
            'minimum_valid_fraction': minimum_valid_fraction,
            'coordinate_operation': coordinate_operation,
            'qualification': 'Derived horizontal grid; template mask ignored. No vertical conversion, independent accuracy, anti-aliasing or added native resolution established.',
        }
    return receipt
