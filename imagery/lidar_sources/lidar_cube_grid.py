"""Stream classified LAS/LAZ into observed ground and surface cells.

Only class-2 ground and non-noise, non-withheld surface returns are used. Empty
cells remain NoData; no TIN extrapolation or canopy/biomass inference is made.
"""

from pathlib import Path
import os
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from pyproj import CRS

from .remote_windowed import digest
from .research_assembly import _open_grid


def grid_cloud(
    stream,
    template,
    output,
    *,
    epsg,
    datum,
    minimum_returns=3,
    check=lambda: None,
):
    import laspy

    if type(minimum_returns) is not int or not 1 <= minimum_returns <= 100:
        raise ValueError('Minimum return count must be 1–100.')
    out = Path(output)
    if out.exists() or out.resolve() == Path(template).resolve():
        raise ValueError('Cloud raster output must be new.')
    expected = digest(template)
    with (
        rasterio.open(template) as target,
        laspy.open(stream, closefd=False) as reader,
    ):
        _open_grid(target, True)
        if (
            target.crs != CRS.from_epsg(epsg)
            or target.width * target.height > 1_000_000
        ):
            raise ValueError(
                'Use the cloud native horizontal metric CRS and at most one million target cells.'
            )
        from analysis.lidar_disk import _metadata, _points

        _metadata(reader.header, epsg)
        if not datum.strip() or not 0 < reader.header.point_count <= 10_000_000:
            raise ValueError(
                'Declare native metric height datum and use at most ten million points.'
            )
        count = target.width * target.height
        ground_count = np.zeros(count, dtype=np.int64)
        surface_count = np.zeros(count, dtype=np.int64)
        ground_sum = np.zeros(count)
        surface_max = np.full(count, -np.inf)
        total = inside = accepted = 0
        z_origin = None
        for chunk in reader.chunk_iterator(100_000):
            check()
            points = _points(chunk)
            total += len(points)
            cols = np.floor(
                (points[:, 0] - target.transform.c) / target.transform.a
            )
            rows = np.floor(
                (points[:, 1] - target.transform.f) / target.transform.e
            )
            mask = (
                (cols >= 0)
                & (cols < target.width)
                & (rows >= 0)
                & (rows < target.height)
            )
            inside += int(mask.sum())
            mask &= ~np.asarray(chunk.withheld, dtype=bool) & ~np.isin(
                np.asarray(chunk.classification), [7, 18]
            )
            accepted += int(mask.sum())
            if not mask.any():
                continue
            keys = rows[mask].astype(int) * target.width + cols[mask].astype(
                int
            )
            z = points[mask, 2]
            if z_origin is None:
                z_origin = float(z[0])
            np.add.at(surface_count, keys, 1)
            np.maximum.at(surface_max, keys, z)
            g = np.asarray(chunk.classification)[mask] == 2
            np.add.at(ground_count, keys[g], 1)
            np.add.at(ground_sum, keys[g], z[g] - z_origin)
        if total != reader.header.point_count:
            raise ValueError('Cloud decode count differs from header.')
        good = ground_count >= minimum_returns
        if not good.any() or not np.any(surface_count >= minimum_returns):
            raise ValueError(
                'Insufficient classified ground or surface support in the target.'
            )
        ground = np.full(count, np.nan)
        ground[good] = z_origin + ground_sum[good] / ground_count[good]
        surface_max[surface_count < minimum_returns] = np.nan
        arrays = [
            ground,
            surface_max,
            ground_count.astype(float),
            surface_count.astype(float),
        ]
        with TemporaryDirectory(
            prefix='.lidar-grid-', dir=out.parent
        ) as folder:
            staged = Path(folder) / 'grid.tif'
            with rasterio.open(
                staged,
                'w',
                driver='GTiff',
                width=target.width,
                height=target.height,
                count=4,
                dtype='float64',
                crs=target.crs,
                transform=target.transform,
                nodata=np.nan,
                compress='deflate',
            ) as dst:
                for i, (array, name) in enumerate(
                    zip(
                        arrays,
                        [
                            'observed_ground_mean',
                            'observed_surface_max',
                            'ground_returns',
                            'surface_returns',
                        ],
                    ),
                    1,
                ):
                    dst.write(array.reshape(target.shape), i)
                    dst.set_band_description(i, name)
                    dst.set_band_unit(i, 'm' if i <= 2 else 'count')
                    dst.update_tags(i, VERTICAL_DATUM=datum)
                dst.update_tags(
                    VERTICAL_DATUM=datum,
                    LIDAR_SCHEMA='geofathom-lidar-cube-grid-1',
                )
            check()
            if digest(template) != expected:
                raise ValueError('Cloud grid template changed.')
            receipt = dict(
                schema='geofathom-lidar-cube-grid-1',
                source_points=total,
                inside_points=inside,
                accepted_points=accepted,
                ground_cells=int(good.sum()),
                surface_cells=int(np.count_nonzero(np.isfinite(surface_max))),
                template_sha256=expected,
                vertical_datum=datum,
                epsg=epsg,
                minimum_returns=minimum_returns,
                band_quantities={'1': 'dtm', '2': 'dsm'},
                output_sha256=digest(staged),
                qualification='Observed class-2 mean ground and maximum non-noise return per cell. Missing cells preserved; no interpolation, bare-ground completeness, canopy separation or survey accuracy attested. Supply uncertainty independently.',
            )
            os.link(staged, out)
            return receipt
