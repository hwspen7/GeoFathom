"""Explicit single-band physical elevation sources from managed multi-band data."""

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import rasterio
from .remote_windowed import digest, windows
from storage.snapshots import copy_verified


def extract(identifier, expected, band, datum=None):
    from .store import image_file, imagery_dir, describe, store_upload
    from terrain.vertical import vertical_datum

    original = image_file(identifier)
    root = imagery_dir()
    root.mkdir(parents=True, exist_ok=True)
    if original.stat().st_size > 256 * 1024**2:
        raise ValueError(
            'Elevation source exceeds the 256 MiB preparation budget.'
        )
    raw = describe(identifier).get('provenance', '')
    try:
        source = json.loads(raw)
    except (ValueError, TypeError):
        source = {}
    if not isinstance(source, dict):
        source = {}
    quantity = None
    bound_datum = None
    if source.get('schema') == 'geofathom-regional-asset-1':
        product = source['source_product']
        if product['kind'] != 'dsm' or band != 1:
            raise ValueError(
                'Regional elevation is its DSM value band; support and optical/radar bands cannot become heights.'
            )
        quantity = 'dsm'
        bound_datum = product['datum']
    elif source.get('schema') == 'geofathom-trusted-acquisition-1':
        if source['quantity'] != 'dsm' or band != 1:
            raise ValueError('Trusted physical quantity is not elevation.')
        quantity = 'dsm'
        bound_datum = source['vertical_datum']
    elif source.get('schema') == 'geofathom-lidar-cube-grid-1':
        quantity = source['band_quantities'].get(str(band))
        bound_datum = source['vertical_datum']
        if quantity not in ('dtm', 'dsm'):
            raise ValueError(
                'LiDAR return-count bands cannot be elevation sources.'
            )
    elif source.get('schema') == 'geofathom-elevation-source-1':
        if band != 1:
            raise ValueError('A prepared elevation source has one value band.')
        quantity = source.get('quantity')
        bound_datum = source.get('vertical_datum')
    with TemporaryDirectory(prefix='.elevation-source-', dir=root) as folder:
        local = Path(folder) / 'approved.tif'
        if copy_verified(original, local) != expected:
            raise ValueError('Elevation source bytes differ from approval.')
        output = Path(folder) / 'elevation.tif'
        with (
            rasterio.Env(GDAL_CACHEMAX=16 * 1024**2),
            rasterio.open(local) as src,
        ):
            if (
                src.driver != 'GTiff'
                or not src.crs
                or not 1 <= band <= src.count
                or src.width * src.height > 4_000_000
                or src.transform.b
                or src.transform.d
                or src.transform.a <= 0
                or src.transform.e >= 0
            ):
                raise ValueError(
                    'Choose a bounded north-up source and existing elevation band.'
                )
            for unit in (src.units[band - 1], src.tags().get('VERTICAL_UNIT')):
                if unit and unit.casefold() not in (
                    'm',
                    'metre',
                    'meter',
                    'metres',
                    'meters',
                ):
                    raise ValueError(
                        'Elevation source must declare metres, not other physical quantities.'
                    )
            band_datum = src.tags(band).get('VERTICAL_DATUM')
            root_datum = vertical_datum(src)
            datums = {
                re.sub(r'[^A-Z0-9]+', '', v.upper())
                for v in (datum, bound_datum, band_datum, root_datum)
                if v
            }
            datums.discard('')
            if len(datums) > 1:
                raise ValueError(
                    'Elevation datums conflict; this operation does not transform them.'
                )
            selected_datum = next(iter(datums), None)
            if quantity is None and src.tags().get('SURFACE_TYPE') in (
                'dtm',
                'dsm',
            ):
                quantity = src.tags()['SURFACE_TYPE']
            scale = src.scales[band - 1]
            offset = src.offsets[band - 1]
            if not np.isfinite([scale, offset]).all() or scale <= 0:
                raise ValueError('Unsupported elevation calibration.')
            profile = src.profile.copy()
            profile.update(
                driver='GTiff',
                count=1,
                dtype='float64',
                nodata=np.nan,
                tiled=True,
                blockxsize=128,
                blockysize=128,
                compress='deflate',
            )
            with rasterio.open(output, 'w', **profile) as dst:
                for win in windows(src.width, src.height, 128):
                    z = (
                        src.read(band, window=win, masked=True)
                        .astype(float)
                        .filled(np.nan)
                    )
                    dst.write(z * scale + offset, 1, window=win)
                dst.set_band_unit(1, 'm')
                dst.set_band_description(
                    1, quantity or 'operator-declared elevation'
                )
                dst.update_tags(
                    VERTICAL_UNIT='m', SURFACE_TYPE=quantity or 'unknown'
                )
                if selected_datum:
                    dst.update_tags(VERTICAL_DATUM=selected_datum)
                    dst.update_tags(1, VERTICAL_DATUM=selected_datum)
            receipt = dict(
                schema='geofathom-elevation-source-1',
                source_image_id=identifier,
                source_sha256=expected,
                source_band=band,
                sha256=digest(output),
                quantity=quantity or 'operator_declared_elevation',
                vertical_datum=selected_datum,
                scale=scale,
                offset=offset,
                qualification='One native-grid physical metre band; no interpolation, gap filling, datum conversion or ground/surface substitution. Unknown source semantics remain operator-declared.',
            )
        if digest(original) != expected:
            raise ValueError('Original source changed during preparation.')
        asset = store_upload(
            output,
            'Terrain elevation source.tif',
            provenance=json.dumps(receipt, sort_keys=True, allow_nan=False),
        )
    return {'asset': asset, 'elevation': receipt, 'research_approval': False}
