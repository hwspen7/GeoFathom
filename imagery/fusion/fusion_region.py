"""Trusted native AOI clipping and deterministic common-grid mosaics."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import os

import numpy as np
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds, Resampling
from rasterio.windows import from_bounds, Window

from .fusion_ranges import RangeReader
from .remote_windowed import digest, windows


def crop(
    client,
    approved,
    bbox,
    output,
    cache,
    *,
    byte_budget_mb=64,
    check=lambda: None,
):
    from . import research_acquisition as optical
    from . import trusted_sources as trusted
    from intelligence.research_discovery import _bbox

    _bbox(bbox)
    if (
        bbox[2] - bbox[0] > 0.2
        or bbox[3] - bbox[1] > 0.2
        or type(byte_budget_mb) is not int
        or not 1 <= byte_budget_mb <= 256
    ):
        raise ValueError(
            'Use a bounded 0.2 degree AOI and 1–256 MiB range budget.'
        )
    if approved['schema'] == 'geofathom-sentinel-acquisition-1':
        current = optical.resolve(client, approved['item'], approved['role'])
        href = current['href']
        quantity = 'class' if current['role'] == 'scl' else 'reflectance'
        calibration = current.get('catalog_calibration')
        if quantity == 'reflectance' and calibration is None:
            raise ValueError(
                'Optical AOI acquisition requires catalog calibration.'
            )
    else:
        current = trusted.resolve(
            client, approved['collection'], approved['item'], approved['role']
        )
        if current['quantity'] == 'point_cloud':
            raise ValueError(
                'Use the project COPC streaming workflow for point clouds.'
            )
        href = trusted.signed_href(client, current['href'])
        quantity = current['quantity']
        calibration = None
    if current != approved:
        raise ValueError('Catalog changed after AOI approval.')
    output = Path(output)
    if output.exists():
        raise ValueError('AOI output must be new.')
    with (
        RangeReader(
            client,
            href,
            cache,
            byte_budget=byte_budget_mb * 1024**2,
            check=check,
        ) as reader,
        rasterio.Env(
            GDAL_CACHEMAX=16 * 1024**2, GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR'
        ),
    ):
        with rasterio.open('approved-object.tif', opener=reader.opener) as ds:
            if (
                ds.driver != 'GTiff'
                or not ds.crs
                or ds.count != 1
                or ds.transform.a <= 0
                or ds.transform.e >= 0
                or ds.transform.b
                or ds.transform.d
                or ds.gcps[0]
                or ds.rpcs
            ):
                raise ValueError(
                    'AOI source is not a supported native single-band GeoTIFF.'
                )
            bounds = transform_bounds(
                'EPSG:4326', ds.crs, *bbox, densify_pts=21
            )
            raw = from_bounds(*bounds, transform=ds.transform)
            left = max(0, math.floor(raw.col_off))
            top = max(0, math.floor(raw.row_off))
            right = min(ds.width, math.ceil(raw.col_off + raw.width))
            bottom = min(ds.height, math.ceil(raw.row_off + raw.height))
            if (
                min(right - left, bottom - top) <= 0
                or (right - left) * (bottom - top) > 4_000_000
            ):
                raise ValueError(
                    'Native AOI is empty or exceeds four million cells.'
                )
            window = Window(left, top, right - left, bottom - top)
            profile = ds.profile.copy()
            profile.update(
                driver='GTiff',
                width=right - left,
                height=bottom - top,
                transform=ds.window_transform(window),
                count=1,
                dtype='float64',
                nodata=np.nan,
                compress='deflate',
                tiled=True,
                blockxsize=128,
                blockysize=128,
            )
            with TemporaryDirectory(
                prefix='.aoi-', dir=output.parent
            ) as folder:
                staged = Path(folder) / 'native.tif'
                with rasterio.open(staged, 'w', **profile) as dst:
                    for win in windows(right - left, bottom - top, 128):
                        check()
                        part = Window(
                            win.col_off + left,
                            win.row_off + top,
                            win.width,
                            win.height,
                        )
                        z = (
                            ds.read(1, window=part, masked=True)
                            .astype(float)
                            .filled(np.nan)
                        )
                        if calibration:
                            z = z * calibration['scale'] + calibration['offset']
                        dst.write(z, 1, window=win)
                    unit = {
                        'class': 'class',
                        'reflectance': 'reflectance',
                        'gamma0': 'linear_power',
                        'dsm': 'm',
                    }[quantity]
                    dst.set_band_unit(1, unit)
                    dst.update_tags(
                        ACQUISITION_DATETIME=current.get('acquired_at')
                        or current.get('datetime')
                        or '',
                        PHYSICAL_QUANTITY=quantity,
                    )
                    if current.get('vertical_datum'):
                        dst.update_tags(
                            1, VERTICAL_DATUM=current['vertical_datum']
                        )
                # Recheck entity identity after all decoder reads, even if every
                # requested block was satisfied from the persistent cache.
                with client.stream(
                    'GET',
                    href,
                    headers={
                        'Range': 'bytes=0-0',
                        'Accept-Encoding': 'identity',
                        'If-Match': reader.etag,
                    },
                    follow_redirects=False,
                ) as response:
                    if (
                        response.status_code != 206
                        or response.headers.get('etag') != reader.etag
                        or response.headers.get('content-range')
                        != f'bytes 0-0/{reader.size}'
                    ):
                        raise ValueError(
                            'Source entity changed before AOI publication.'
                        )
                    reader._body(response, 1)
                check()
                result = dict(
                    schema='geofathom-native-aoi-1',
                    parent_manifest=current,
                    source_identity=reader.receipt(),
                    source_window=[left, top, right - left, bottom - top],
                    bbox=list(bbox),
                    quantity=quantity,
                    unit=unit,
                    sha256=digest(staged),
                    calibration=calibration,
                    qualification='Native bounded subset of a revalidated catalog asset; physical calibration retained, cloud QA must still be explicitly applied.',
                )
                os.link(staged, output)
                return result


def mosaic(
    sources,
    target,
    output,
    *,
    quality=None,
    minimum_fraction=0.5,
    check=lambda: None,
):
    """Sources are pre-calibrated equal-quantity parts in declared priority order."""
    output = Path(output)
    if (
        output.exists()
        or not sources
        or len(sources) > 24
        or not 0 < minimum_fraction <= 1
    ):
        raise ValueError('Invalid bounded mosaic request.')
    paths = {
        str(Path(p).resolve()): digest(p)
        for p in [target, *sources, *(quality or [])]
    }
    if str(output.resolve()) in paths:
        raise ValueError('Mosaic output aliases input.')
    if quality and len(quality) != len(sources):
        raise ValueError('Bind one native QA source per mosaic part.')
    with ExitStack() as stack:
        stack.enter_context(rasterio.Env(GDAL_CACHEMAX=16 * 1024**2))
        dstgrid = stack.enter_context(rasterio.open(target))
        parts = []
        units = set()
        datums = set()
        if (
            not dstgrid.crs
            or not dstgrid.crs.is_projected
            or dstgrid.width * dstgrid.height > 1_000_000
        ):
            raise ValueError('Mosaic target requires a bounded metric grid.')
        for i, path in enumerate(sources):
            ds = stack.enter_context(rasterio.open(path))
            units.add(ds.units[0])
            datums.add(ds.tags(1).get('VERTICAL_DATUM'))
            warp = lambda dataset: stack.enter_context(
                WarpedVRT(
                    dataset,
                    crs=dstgrid.crs,
                    transform=dstgrid.transform,
                    width=dstgrid.width,
                    height=dstgrid.height,
                    dtype='float64',
                    nodata=np.nan,
                    resampling=Resampling.nearest,
                    warp_mem_limit=8,
                )
            )
            qa = None
            if quality:
                native = stack.enter_context(rasterio.open(quality[i]))
                native = stack.enter_context(
                    WarpedVRT(
                        native,
                        crs=ds.crs,
                        transform=ds.transform,
                        width=ds.width,
                        height=ds.height,
                        dtype='float64',
                        nodata=np.nan,
                        resampling=Resampling.nearest,
                        warp_mem_limit=8,
                    )
                )
                qa = warp(native)
            parts.append((warp(ds), qa))
        if len(units) != 1 or None in units or len(datums) != 1:
            raise ValueError(
                'Mosaic sources require common calibrated units and height datum.'
            )
        valid_cells = 0
        choices = np.zeros(len(parts), dtype=int)
        with TemporaryDirectory(prefix='.mosaic-', dir=output.parent) as folder:
            staged = Path(folder) / 'mosaic.tif'
            profile = dstgrid.profile.copy()
            profile.update(
                driver='GTiff',
                count=2,
                dtype='float64',
                nodata=np.nan,
                compress='deflate',
                tiled=True,
                blockxsize=128,
                blockysize=128,
            )
            with rasterio.open(staged, 'w', **profile) as dst:
                dst.set_band_unit(1, next(iter(units)))
                dst.set_band_unit(2, 'binary')
                dst.set_band_description(2, 'common_valid')
                if next(iter(datums)):
                    dst.update_tags(1, VERTICAL_DATUM=next(iter(datums)))
                for win in windows(dstgrid.width, dstgrid.height, 128):
                    check()
                    valid = np.zeros((int(win.height), int(win.width)), bool)
                    out = np.full(valid.shape, np.nan)
                    covered = ~np.ma.getmaskarray(
                        dstgrid.read(1, window=win, masked=True)
                    )
                    for i, (ds, qa) in enumerate(parts):
                        z = ds.read(1, window=win, masked=True).filled(np.nan)
                        ok = np.isfinite(z) & covered & ~valid
                        if qa:
                            from .research_assembly import _qa

                            ok &= _qa(
                                qa.read(1, window=win, masked=True).filled(
                                    np.nan
                                ),
                                'sentinel_clear',
                            )
                        out[ok] = z[ok]
                        valid |= ok
                        choices[i] += int(ok.sum())
                    valid_cells += int(valid.sum())
                    dst.write(out, 1, window=win)
                    dst.write(valid.astype(float), 2, window=win)
            fraction = valid_cells / (dstgrid.width * dstgrid.height)
            if fraction < minimum_fraction:
                raise ValueError(
                    'Mosaic has insufficient actual QA-valid area support.'
                )
            if any(digest(p) != h for p, h in paths.items()):
                raise ValueError('Mosaic inputs changed during processing.')
            check()
            receipt = dict(
                schema='geofathom-regional-mosaic-1',
                sha256=digest(staged),
                source_sha256=paths,
                valid_cells=valid_cells,
                valid_fraction=fraction,
                source_pixel_counts=choices.tolist(),
                resampling='nearest',
                unit=next(iter(units)),
                datum=next(iter(datums)),
            )
            os.link(staged, output)
            return receipt


def optical_mosaic(
    red,
    nir,
    quality,
    target,
    output,
    *,
    minimum_fraction=0.5,
    check=lambda: None,
):
    """Choose all bands from one QA-valid native observation at each cell."""
    if (
        not red
        or len(red) > 8
        or len(red) != len(nir)
        or len(red) != len(quality)
        or not 0 < minimum_fraction <= 1
    ):
        raise ValueError(
            'Bind matching optical band pairs and QA per native observation.'
        )
    output = Path(output)
    inputs = [target, *red, *nir, *quality]
    identities = {str(Path(p).resolve()): digest(p) for p in inputs}
    if output.exists() or str(output.resolve()) in identities:
        raise ValueError('Optical mosaic output must be new.')
    with ExitStack() as stack:
        stack.enter_context(rasterio.Env(GDAL_CACHEMAX=16 * 1024**2))
        grid = stack.enter_context(rasterio.open(target))
        if (
            not grid.crs
            or not grid.crs.is_projected
            or grid.width * grid.height > 1_000_000
        ):
            raise ValueError('Optical mosaic requires a bounded metric target.')
        warp = lambda ds: stack.enter_context(
            WarpedVRT(
                ds,
                crs=grid.crs,
                transform=grid.transform,
                width=grid.width,
                height=grid.height,
                dtype='float64',
                nodata=np.nan,
                resampling=Resampling.nearest,
                warp_mem_limit=8,
            )
        )
        parts = []
        for a, b, q in zip(red, nir, quality):
            datasets = [
                stack.enter_context(rasterio.open(p)) for p in (a, b, q)
            ]
            r, n, qa = datasets
            if (
                r.count != 1
                or n.count != 1
                or qa.count != 1
                or r.units[0] != 'reflectance'
                or n.units[0] != 'reflectance'
            ):
                raise ValueError(
                    'Optical inputs require single-band calibrated reflectance and SCL.'
                )
            # Coarse QA is sampled on the native paired reflectance grid first.
            if (
                r.crs != n.crs
                or r.transform != n.transform
                or r.shape != n.shape
            ):
                raise ValueError(
                    'Each native optical band pair must share one grid.'
                )
            qa = stack.enter_context(
                WarpedVRT(
                    qa,
                    crs=r.crs,
                    transform=r.transform,
                    width=r.width,
                    height=r.height,
                    dtype='float64',
                    nodata=np.nan,
                    resampling=Resampling.nearest,
                    warp_mem_limit=8,
                )
            )
            parts.append(tuple(warp(ds) for ds in (r, n, qa)))
        counts = np.zeros(len(parts), dtype=int)
        valid_cells = 0
        with TemporaryDirectory(
            prefix='.paired-optical-', dir=output.parent
        ) as folder:
            staged = Path(folder) / 'optical.tif'
            profile = grid.profile.copy()
            profile.update(
                driver='GTiff',
                count=3,
                dtype='float64',
                nodata=np.nan,
                tiled=True,
                blockxsize=128,
                blockysize=128,
                compress='deflate',
            )
            with rasterio.open(staged, 'w', **profile) as dst:
                for band, role in [(1, 'red'), (2, 'nir')]:
                    dst.set_band_description(band, role)
                    dst.set_band_unit(band, 'reflectance')
                dst.set_band_description(3, 'common_binary_qa')
                dst.set_band_unit(3, 'binary')
                from .research_assembly import _qa

                for win in windows(grid.width, grid.height, 128):
                    check()
                    shape = (int(win.height), int(win.width))
                    a = np.full(shape, np.nan)
                    b = a.copy()
                    valid = np.zeros(shape, bool)
                    covered = ~np.ma.getmaskarray(
                        grid.read(1, window=win, masked=True)
                    )
                    for i, (r, n, q) in enumerate(parts):
                        x, y, z = [
                            ds.read(1, window=win, masked=True).filled(np.nan)
                            for ds in (r, n, q)
                        ]
                        ok = (
                            covered
                            & ~valid
                            & np.isfinite(x)
                            & np.isfinite(y)
                            & _qa(z, 'sentinel_clear')
                        )
                        a[ok] = x[ok]
                        b[ok] = y[ok]
                        valid |= ok
                        counts[i] += int(ok.sum())
                    dst.write(a, 1, window=win)
                    dst.write(b, 2, window=win)
                    dst.write(valid.astype(float), 3, window=win)
                    valid_cells += int(valid.sum())
            fraction = valid_cells / (grid.width * grid.height)
            if fraction < minimum_fraction:
                raise ValueError(
                    'Paired optical mosaic has insufficient actual common QA-valid area support.'
                )
            if any(digest(p) != h for p, h in identities.items()):
                raise ValueError('Optical inputs changed during preparation.')
            check()
            result = dict(
                schema='geofathom-paired-optical-mosaic-1',
                sha256=digest(staged),
                source_sha256=identities,
                valid_cells=valid_cells,
                valid_fraction=fraction,
                source_pixel_counts=counts.tolist(),
                resampling='nearest',
                unit='reflectance',
                selection='One native observation supplies both bands and its SCL at each cell.',
            )
            os.link(staged, output)
            return result
