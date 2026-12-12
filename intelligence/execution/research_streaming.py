"""Full-AOI finite-neighborhood research on the original projected source grid."""

from pathlib import Path
import math
import shutil
import tempfile
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import Window, from_bounds
from rasterio.warp import transform_geom
from shapely.geometry import shape, box
from geometry.measure import measure_geometry
from geometry.research_grid import MAX_RESEARCH_CELLS, plan_tiles, reduce_multiscale
from orchestration.reproducibility import canonical_hash
from terrain.engine import _check_dem
from imagery.raster import RasterError


def multiscale(path, payload, check):
    geometry = payload["geometry"]
    measure_geometry(geometry)
    if geometry["type"] not in ("Polygon", "MultiPolygon"):
        raise RasterError("Select a polygon research area.")
    radii = payload["options"]["radii"]
    halo = max(radii)
    memory = payload.get("memory_mb", 64)
    check()
    with rasterio.open(path) as src:
        _check_dem(src)
        projected = transform_geom("EPSG:4326", src.crs, geometry)
        boundary = shape(projected)
        raw = from_bounds(*boundary.bounds, transform=src.transform)
        x, y = math.floor(raw.col_off), math.floor(raw.row_off)
        x1, y1 = math.ceil(raw.col_off + raw.width), math.ceil(
            raw.row_off + raw.height
        )
        window = Window(x, y, x1 - x, y1 - y).intersection(
            Window(0, 0, src.width, src.height)
        )
        width, height = int(window.width), int(window.height)
        ngrid = width * height
        cap = min(MAX_RESEARCH_CELLS, payload["max_pixels"])
        if ngrid > cap or min(width, height) < 2 * halo + 1:
            raise RasterError(
                "Multiscale research exceeds the approved native grid budget or lacks neighborhood support."
            )
        affine = src.window_transform(window)
        dx, dy = abs(affine.a), abs(affine.e)
        tiles = plan_tiles(width, height, halo, memory)
        from imagery.store import imagery_dir

        scratch = imagery_dir() / ".research-scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(scratch).free < ngrid + 16 * 1024**2:
            raise RasterError("Insufficient research scratch space.")
        covered_count = valid_count = common_count = 0
        stats = np.zeros((len(radii), 3))
        backends = set()
        with tempfile.TemporaryDirectory(
            prefix="multiscale-", dir=scratch
        ) as directory:
            mask = np.memmap(
                Path(directory) / "support.bin",
                mode="w+",
                dtype=np.uint8,
                shape=(height, width),
            )
            try:
                for cx, cy, cw, ch, rx, ry, rw, rh in tiles.windows():
                    check()
                    read = Window(
                        window.col_off + rx, window.row_off + ry, rw, rh
                    )
                    samples = src.read(1, window=read, masked=True).astype(
                        np.float64
                    )
                    z = samples.filled(np.nan)
                    covered = geometry_mask(
                        [projected],
                        out_shape=z.shape,
                        transform=src.window_transform(read),
                        invert=True,
                    )
                    valid = (
                        covered & np.isfinite(z) & ~np.ma.getmaskarray(samples)
                    )
                    ox, oy = cx - rx, cy - ry
                    core = (slice(oy, oy + ch), slice(ox, ox + cw))
                    covered_count += int(covered[core].sum())
                    local = valid[core]
                    valid_count += int(local.sum())
                    mask[cy : cy + ch, cx : cx + cw] = local
                    n, m, backend = reduce_multiscale(
                        z, valid, (ox, oy, cw, ch), radii
                    )
                    backends.add(backend)
                    if n:
                        total = common_count + n
                        delta = m[:, 1] - stats[:, 1]
                        stats[:, 2] += m[:, 2] + delta**2 * (
                            common_count * n / total
                        )
                        stats[:, :2] += (m[:, :2] - stats[:, :2]) * (n / total)
                        common_count = total
                check()
                if not (
                    0 < common_count <= valid_count <= covered_count <= ngrid
                ):
                    raise RasterError(
                        "No complete common-support terrain neighborhoods."
                    )
                # Exact existing support identity: global row-major packed mask.
                packed = np.packbits(mask).tobytes().hex()
                support = canonical_hash(
                    {
                        "shape": [height, width],
                        "affine": list(affine),
                        "crs": str(src.crs),
                        "mask": packed,
                    }
                )
            finally:
                mask._mmap.close()
        if not np.isfinite(stats).all():
            raise RasterError("Nonfinite multiscale reduction.")
        rows = [
            {
                "radius": r,
                "radius_east_m": r * dx,
                "radius_north_m": r * dy,
                "tri_mean_m": float(stats[i, 0]),
                "tpi_mean_m": float(stats[i, 1]),
                "tpi_sd_m": math.sqrt(
                    max(0.0, float(stats[i, 2]) / common_count)
                ),
            }
            for i, r in enumerate(radii)
        ]
        overlap = min(
            100.0,
            100 * boundary.intersection(box(*src.bounds)).area / boundary.area,
        )
        return {
            "valid_pixels": valid_count,
            "covered_pixels": covered_count,
            "window_pixels": ngrid,
            "cell_area_m2": dx * dy,
            "source_overlap_pct": overlap,
            "valid_fraction": valid_count / covered_count,
            "support_sha256": support,
            "common_pixels": common_count,
            "scales": rows,
            "tri_scale_difference_m": rows[-1]["tri_mean_m"]
            - rows[0]["tri_mean_m"],
            "streaming": {
                "protocol": "geofathom-halo-reduction-1",
                "core_side": tiles.side,
                "halo_cells": halo,
                "tiles": tiles.count,
                "max_read_cells": tiles.read_cells,
                "tile_backend": tiles.backend,
                "reduction_backends": sorted(backends),
                "source_resolution_m": [dx, dy],
                "resampling": "none",
                "processed_core_cells": ngrid,
            },
            "warning": "TRI uses the root sum of squared neighbor differences; all scales use identical valid centers. Full native-grid halo reduction; no tile-local resampling. Sensitivity is not accuracy.",
        }


def morphology(path, payload, check):
    """Exact 3x3 derivative tiles, full-resolution scientific evidence."""
    from geometry.research_grid import morphology_tile
    from .research_figures import capture_morphology
    from .research_preview import make_preview
    from geometry.research_grid import grid_cap
    from imagery.store import imagery_dir

    geometry = payload["geometry"]
    measure_geometry(geometry)
    if geometry["type"] not in ("Polygon", "MultiPolygon"):
        raise RasterError("Select a polygon research area.")
    memory = payload.get("memory_mb", 64)
    method = payload["options"]["gradient_method"]
    check()
    with rasterio.open(path) as src:
        _check_dem(src)
        projected = transform_geom("EPSG:4326", src.crs, geometry)
        boundary = shape(projected)
        raw = from_bounds(*boundary.bounds, transform=src.transform)
        x, y = math.floor(raw.col_off), math.floor(raw.row_off)
        x1, y1 = math.ceil(raw.col_off + raw.width), math.ceil(
            raw.row_off + raw.height
        )
        window = Window(x, y, x1 - x, y1 - y).intersection(
            Window(0, 0, src.width, src.height)
        )
        width, height = int(window.width), int(window.height)
        cells = width * height
        if min(width, height) < 3 or cells > grid_cap(
            "terrain_morphology", payload["max_pixels"], memory
        ):
            raise RasterError(
                "Morphology exceeds the approved native evidence or memory budget."
            )
        affine = src.window_transform(window)
        dx, dy = abs(affine.a), abs(affine.e)
        grid = {
            "shape": [height, width],
            "affine": list(affine),
            "crs": str(src.crs),
        }
        tiles = plan_tiles(width, height, 1, memory)
        scratch = imagery_dir() / ".research-scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(scratch).free < 24 * cells + 16 * 1024**2:
            raise RasterError(
                "Insufficient scratch space for native morphology evidence."
            )
        covered_count = valid_count = grad_count = directional_count = 0
        sum_tri = sum_tpi = sum_lap = 0.0
        backends = set()
        with tempfile.TemporaryDirectory(
            prefix="morphology-", dir=scratch
        ) as folder:
            arrays = []
            try:
                for name in ("elevation", "slope", "aspect"):
                    arrays.append(
                        np.memmap(
                            Path(folder) / (name + ".bin"),
                            mode="w+",
                            dtype=np.float64,
                            shape=(height, width),
                        )
                    )
                elevation, slope, aspect = arrays
                for cx, cy, cw, ch, rx, ry, rw, rh in tiles.windows():
                    check()
                    read = Window(
                        window.col_off + rx, window.row_off + ry, rw, rh
                    )
                    samples = src.read(1, window=read, masked=True).astype(
                        np.float64
                    )
                    z = samples.filled(np.nan)
                    covered = geometry_mask(
                        [projected],
                        out_shape=z.shape,
                        transform=src.window_transform(read),
                        invert=True,
                    )
                    valid = (
                        covered & np.isfinite(z) & ~np.ma.getmaskarray(samples)
                    )
                    ox, oy = cx - rx, cy - ry
                    core = (slice(oy, oy + ch), slice(ox, ox + cw))
                    target = (slice(cy, cy + ch), slice(cx, cx + cw))
                    elevation[target] = np.where(valid[core], z[core], np.nan)
                    slope[target] = np.nan
                    aspect[target] = np.nan
                    covered_count += int(covered[core].sum())
                    valid_count += int(valid[core].sum())
                    d, backend = morphology_tile(
                        z, valid, (ox, oy, cw, ch), dx, dy, method
                    )
                    backends.add(backend)
                    s = d["slope_map"]
                    a = d["aspect_map"]
                    good = np.isfinite(s)
                    directional = np.isfinite(a)
                    slope[target] = s
                    aspect[target] = a
                    grad_count += int(good.sum())
                    directional_count += int(directional.sum())
                    sum_tri += float(d["tri"][good].sum(dtype=np.float64))
                    sum_tpi += float(d["tpi"][good].sum(dtype=np.float64))
                    sum_lap += float(d["curvature"][good].sum(dtype=np.float64))
                check()
                if not 0 < grad_count <= valid_count <= covered_count <= cells:
                    raise RasterError(
                        "No complete valid native morphology neighborhoods."
                    )
                valid = np.isfinite(elevation)
                finite = slope[np.isfinite(slope)]
                directions = np.deg2rad(aspect[np.isfinite(aspect)])
                sine = (
                    float(np.sin(directions).mean()) if directions.size else 0.0
                )
                cosine = (
                    float(np.cos(directions).mean()) if directions.size else 0.0
                )
                resultant = float(np.hypot(sine, cosine))
                support = canonical_hash(
                    {**grid, "mask": np.packbits(valid).tobytes().hex()}
                )
                result = {
                    "valid_pixels": valid_count,
                    "covered_pixels": covered_count,
                    "window_pixels": cells,
                    "cell_area_m2": dx * dy,
                    "valid_fraction": valid_count / covered_count,
                    "source_overlap_pct": min(
                        100.0,
                        100
                        * boundary.intersection(box(*src.bounds)).area
                        / boundary.area,
                    ),
                    "support_sha256": support,
                    "gradient_pixels": grad_count,
                    "directional_pixels": directional_count,
                    "mean_slope_deg": min(
                        float(finite.max()), float(finite.mean())
                    ),
                    "maximum_slope_deg": float(finite.max()),
                    "mean_tri_m": sum_tri / grad_count,
                    "mean_tpi_m": sum_tpi / grad_count,
                    "mean_laplacian_per_m": sum_lap / grad_count,
                    "aspect_resultant": min(1.0, resultant),
                    "preview": make_preview(slope, grid, "Slope", "degrees"),
                    "figure_data": capture_morphology(
                        elevation, valid, slope, aspect, grid
                    ),
                    "streaming": {
                        "protocol": "geofathom-halo-reduction-1",
                        "core_side": tiles.side,
                        "halo_cells": 1,
                        "tiles": tiles.count,
                        "max_read_cells": tiles.read_cells,
                        "tile_backend": tiles.backend,
                        "derivative_backends": sorted(backends),
                        "resampling": "none",
                        "processed_core_cells": cells,
                    },
                    "warning": "Native complete 3x3 neighborhoods with halo support; circular aspect excludes flats; curvature is the elevation Laplacian, not a survey accuracy estimate.",
                }
                if resultant > 1e-12:
                    result["circular_mean_aspect_deg"] = float(
                        np.degrees(np.arctan2(sine, cosine)) % 360
                    )
                check()
                return result
            finally:
                for a in arrays:
                    a._mmap.close()
