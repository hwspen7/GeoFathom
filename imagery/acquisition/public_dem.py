"""Bounded, fixed-provider Copernicus DSM acquisition. No arbitrary remote URLs.

Source: https://registry.opendata.aws/copernicus-dem/
Original public 2021 release: meter elevations on a geographic grid.
The output is an explicitly resampled local UTM subset, with nodata preserved.
"""

import math
import time
import tempfile
from pathlib import Path
from datetime import date
from threading import BoundedSemaphore

import numpy as np
import rasterio
import httpx
from rasterio.io import MemoryFile
from rasterio.transform import array_bounds
from rasterio.transform import from_origin
from rasterio.windows import Window, transform as window_transform
from rasterio.warp import transform_bounds, reproject, Resampling
from .raster import RasterError
from .store import imagery_dir, store_upload
from terrain.cancellation import checkpoint

_FETCH_SLOT = BoundedSemaphore(1)
_NODATA = -9999.0
# A bounded working set: ~32 MiB for one float32 output grid, with room for
# masks, GDAL reprojection buffers and concurrent server workloads.
MAX_DEM_CELLS = 8_000_000
MAX_DEM_SIDE = 4096
MAX_USGS_TILE_SIDE = 1024
MAX_USGS_TILE_BYTES = 12 * 1024 * 1024


def tile_url(lat, lon, resolution):
    if resolution not in (30, 90):
        raise RasterError("Choose GLO-30 or GLO-90.")
    arc = 10 if resolution == 30 else 30
    name = f"Copernicus_DSM_COG_{arc}_{'N' if lat>=0 else 'S'}{abs(lat):02d}_00_{'E' if lon>=0 else 'W'}{abs(lon):03d}_00_DEM"
    return f"https://copernicus-dem-{resolution}m.s3.amazonaws.com/{name}/{name}.tif"


def _grid(bbox, resolution):
    if (
        resolution not in (1, 3, 10, 30, 90)
        or len(bbox) != 4
        or not all(math.isfinite(v) for v in bbox)
    ):
        raise RasterError("Invalid DEM area or resolution.")
    w, s, e, n = bbox
    if not (-180 <= w < e <= 180 and -79 <= s < n <= 83):
        raise RasterError(
            "Select a local non-polar area; antimeridian regions are not supported."
        )
    if e - w > 0.25 or n - s > 0.25:
        raise RasterError(
            "Zoom in or select a smaller area before fetching elevation."
        )
    lon = (w + e) / 2
    lat = (s + n) / 2
    zone = min(60, max(1, math.floor((lon + 180) / 6) + 1))
    crs = f"EPSG:{(32600 if lat>=0 else 32700)+zone}"
    x0, y0, x1, y1 = transform_bounds(
        "EPSG:4326", crs, w, s, e, n, densify_pts=21
    )
    # Add a few cells so slope neighborhoods and boundary clipping have context.
    x0 = math.floor(x0 / resolution) * resolution - 2 * resolution
    y1 = math.ceil(y1 / resolution) * resolution + 2 * resolution
    width = max(5, math.ceil((x1 - x0) / resolution) + 2)
    height = max(5, math.ceil((y1 - y0) / resolution) + 2)
    if max(width, height) > MAX_DEM_SIDE or width * height > MAX_DEM_CELLS:
        raise RasterError(
            "DEM grid exceeds the bounded 8-million-cell / 4096-pixel-side budget. Choose a coarser resolution or split the area."
        )
    return crs, from_origin(x0, y1, resolution, resolution), width, height


def _tile_indices(bounds):
    w, s, e, n = bounds
    tiles = [
        (y, x)
        for y in range(math.floor(s), math.ceil(n))
        for x in range(math.floor(w), math.ceil(e))
    ]
    if len(tiles) > 4:
        raise RasterError("DEM area spans too many source tiles.")
    return tiles


def _read_tiles(bbox, resolution, cancel=None):
    crs, affine, width, height = _grid(bbox, resolution)
    expanded = transform_bounds(
        crs,
        "EPSG:4326",
        *rasterio.transform.array_bounds(height, width, affine),
        densify_pts=21,
    )
    destination = np.full((height, width), _NODATA, dtype=np.float32)
    unavailable = []
    # Fixed trusted public bucket; bounded range reads and one concurrent job.
    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        GDAL_HTTP_TIMEOUT="15",
        GDAL_HTTP_CONNECTTIMEOUT="5",
        GDAL_HTTP_MAX_RETRY="0",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
    ):
        for y, x in _tile_indices(expanded):
            checkpoint(cancel)
            url = tile_url(y, x, resolution)
            try:
                with rasterio.open(url) as source:
                    if source.count != 1 or source.crs is None:
                        raise RasterError(
                            "Unexpected Copernicus DEM tile format."
                        )
                    part = np.full_like(destination, _NODATA)
                    reproject(
                        source=rasterio.band(source, 1),
                        destination=part,
                        dst_transform=affine,
                        dst_crs=crs,
                        dst_nodata=_NODATA,
                        resampling=Resampling.bilinear,
                        num_threads=1,
                        warp_mem_limit=32,
                    )
                    valid = np.isfinite(part) & (part != _NODATA)
                    destination[valid] = part[valid]
            except rasterio.errors.RasterioIOError:
                unavailable.append(f"{y},{x}")
    valid = np.isfinite(destination) & (destination != _NODATA)
    if not valid.any():
        raise RasterError(
            "No public DEM data returned. Check network/coverage or try GLO-90. No elevations were fabricated."
        )
    return destination, crs, affine, int(valid.sum()), unavailable


USGS_EXPORT = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"


def _usgs_chunk_bytes(params, cancel=None):
    """Retry only transient failures, always restarting the exact chunk.

    Do not change product, grid or requested resolution. Honor provider
    cooldowns and keep cancellation responsive. A malformed raster is
    independently rejected by the caller rather than accepted as a DEM.
    """
    from .provider_health import cooldown, record

    errors = []
    for attempt in range(3):
        checkpoint(cancel)
        started = time.monotonic()
        try:
            content = bytearray()
            with httpx.stream(
                "GET",
                USGS_EXPORT,
                params=params,
                timeout=httpx.Timeout(30.0, connect=8.0),
                follow_redirects=False,
            ) as response:
                response.raise_for_status()
                for block in response.iter_bytes():
                    checkpoint(cancel)
                    content.extend(block)
                    if len(content) > MAX_USGS_TILE_BYTES:
                        raise RasterError(
                            "USGS DEM chunk exceeded the bounded 12 MiB transfer limit."
                        )
            record(USGS_EXPORT, 200, time.monotonic() - started)
            return bytes(content)
        except httpx.HTTPError as error:
            status = (
                error.response.status_code
                if isinstance(error, httpx.HTTPStatusError)
                else 0
            )
            record(USGS_EXPORT, status, time.monotonic() - started)
            errors.append(
                "HTTP " + str(status) if status else type(error).__name__
            )
            transient = status in (408, 429, 500, 502, 503, 504) or isinstance(
                error, httpx.TransportError
            )
            if not transient or attempt == 2:
                break
            retry_after = (
                error.response.headers.get("Retry-After")
                if isinstance(error, httpx.HTTPStatusError)
                else None
            )
            delay = max(
                float(2**attempt),
                cooldown(retry_after)
                if retry_after is not None
                else (30.0 if status == 429 else 0.0),
            )
            if delay > 15.0:
                errors.append("provider cooldown exceeds retry budget")
                break
            end = time.monotonic() + delay
            while time.monotonic() < end:
                checkpoint(cancel)
                time.sleep(min(0.2, max(0.0, end - time.monotonic())))
    raise RasterError(
        "USGS 3DEP elevation unavailable; attempts: "
        + ", ".join(errors)
        + "; no elevations were fabricated."
    )


def _read_usgs(bbox, resolution, cancel=None):
    w, s, e, n = bbox
    if not (-180 <= w < e <= -60 and 17 <= s < n <= 72):
        raise RasterError(
            "USGS 3DEP request is outside the supported US service area."
        )
    crs, affine, width, height = _grid(bbox, resolution)
    epsg = crs.split(":")[1]
    destination = np.full((height, width), _NODATA, dtype=np.float32)
    # Export one fixed-size chunk at a time. A single oversized remote TIFF
    # may be truncated or rejected by the provider. All chunks share one exact
    # projected UTM grid and are mosaicked without dropping edge samples.
    for row in range(0, height, MAX_USGS_TILE_SIDE):
        for col in range(0, width, MAX_USGS_TILE_SIDE):
            checkpoint(cancel)
            chunk_h = min(MAX_USGS_TILE_SIDE, height - row)
            chunk_w = min(MAX_USGS_TILE_SIDE, width - col)
            window = Window(col, row, chunk_w, chunk_h)
            local_transform = window_transform(window, affine)
            bounds = array_bounds(chunk_h, chunk_w, local_transform)
            params = {
                "bbox": ",".join(map(str, bounds)),
                "bboxSR": epsg,
                "imageSR": epsg,
                "size": f"{chunk_w},{chunk_h}",
                "format": "tiff",
                "pixelType": "F32",
                "noData": "-9999",
                "interpolation": "RSP_BilinearInterpolation",
                "f": "image",
            }
            try:
                content = _usgs_chunk_bytes(params, cancel)
                with MemoryFile(content) as memory:
                    with memory.open() as source:
                        if (
                            source.count != 1
                            or not source.crs
                            or source.width != chunk_w
                            or source.height != chunk_h
                        ):
                            raise RasterError(
                                "USGS returned an unexpected raster band count or grid size."
                            )
                        if source.dtypes[0] not in {"float32", "float64"}:
                            raise RasterError(
                                "USGS returned a display raster, not raw floating-point elevation."
                            )
                        if source.crs != rasterio.crs.CRS.from_string(crs):
                            raise RasterError(
                                "USGS DEM chunk CRS differs from the requested UTM grid."
                            )
                        if not source.transform.almost_equals(local_transform):
                            raise RasterError(
                                "USGS DEM chunk is not aligned with the requested georeferenced grid."
                            )
                        part = np.full(
                            (chunk_h, chunk_w), _NODATA, dtype=np.float32
                        )
                        reproject(
                            rasterio.band(source, 1),
                            part,
                            src_nodata=source.nodata
                            if source.nodata is not None
                            else _NODATA,
                            dst_transform=local_transform,
                            dst_crs=crs,
                            dst_nodata=_NODATA,
                            resampling=Resampling.bilinear,
                            num_threads=1,
                            warp_mem_limit=32,
                        )
                        destination[
                            row : row + chunk_h, col : col + chunk_w
                        ] = part
            except rasterio.errors.RasterioError as error:
                raise RasterError(
                    "USGS 3DEP elevation unavailable: returned bytes could not be decoded as a raster; no elevations were fabricated."
                ) from error
    valid = np.isfinite(destination) & (destination != _NODATA)
    if valid.any() and np.any(
        (destination[valid] < -12000) | (destination[valid] > 10000)
    ):
        raise RasterError(
            "USGS DEM contains implausible elevation values; no dataset was saved."
        )
    if not valid.any():
        raise RasterError("No valid USGS 3DEP elevations returned.")
    return destination, crs, affine, int(valid.sum()), []


def fetch_dem_subset(bbox, resolution, cancel=None):
    checkpoint(cancel)
    _grid(bbox, resolution)
    if not _FETCH_SLOT.acquire(blocking=False):
        raise RasterError("Another elevation download is active.")
    temporary = None
    try:
        usgs = resolution in (1, 3, 10)
        array, crs, affine, count, missing = (
            _read_usgs if usgs else _read_tiles
        )(bbox, resolution, cancel)
        checkpoint(cancel)
        root = imagery_dir()
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            prefix=".dem-", suffix=".tif", dir=root, delete=False
        ) as f:
            temporary = Path(f.name)
        # Source attribution is persisted; missing data is not assumed to be zero.
        provenance = (
            f"Copernicus DEM GLO-{resolution} Public 2021 DSM, accessed {date.today().isoformat()} "
            f"from registry.opendata.aws/copernicus-dem; local UTM {resolution} m bilinear resampling. "
            "Contains modified Copernicus DEM data; buildings and vegetation are included."
        )
        if usgs:
            provenance = f"USGS 3DEP Bare Earth DEM, accessed {date.today().isoformat()}; requested local UTM grid {resolution} m; native source resolution varies and is not verified by exportImage."
        with rasterio.open(
            temporary,
            "w",
            driver="GTiff",
            height=array.shape[0],
            width=array.shape[1],
            count=1,
            dtype="float32",
            crs=crs,
            transform=affine,
            nodata=_NODATA,
            compress="deflate",
        ) as output:
            output.write(array, 1)
            output.update_tags(SOURCE=provenance, VERTICAL_UNIT="meter")
        label = (
            f"USGS 3DEP {resolution} m grid"
            if usgs
            else f"Copernicus GLO-{resolution}"
        )
        checkpoint(cancel)
        asset = store_upload(
            temporary, f"{label} {bbox[0]:.6f},{bbox[1]:.6f}.tif", provenance
        )
        return {
            "asset": asset,
            "resolution_m": resolution,
            "valid_cells": count,
            "total_cells": int(array.size),
            "missing_tiles": missing,
            "requested_bbox": list(bbox),
            "valid_coverage_pct": 100 * count / int(array.size),
            "warning": (
                "3DEP bare-earth DEM; requested grid spacing is not proof of native resolution or survey-grade accuracy."
                if usgs
                else "DSM, not bare-earth DTM. Source coverage and elevation accuracy vary; not survey-grade."
            ),
        }
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        _FETCH_SLOT.release()
