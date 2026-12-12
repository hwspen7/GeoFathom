"""Deterministic, bounded geographic coverage and native-grid source assembly.

Catalog footprints are not valid-pixel guarantees. This module never changes
an approved date, physical quantity, AOI or grid without explicit authority.
"""

from collections import defaultdict
from datetime import date
from math import isfinite
from shapely.geometry import shape
from shapely.ops import unary_union
from orchestration.reproducibility import canonical_hash

MAX_TILES = 8
MAX_CELLS = 4_000_000
MAX_RANGE_BYTES = 128 * 1024**2


def polygon(value):
    geom = shape(value)
    if (
        geom.geom_type not in ("Polygon", "MultiPolygon")
        or not geom.is_valid
        or geom.is_empty
        or geom.area <= 0
        or not all(isfinite(x) for x in geom.bounds)
    ):
        raise ValueError("Source footprint is not a valid polygon.")
    w, s, e, n = geom.bounds
    if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
        raise ValueError("Source footprint is outside WGS84 bounds.")
    return geom


def coverage_fraction(area, footprints):
    """Fraction of AOI in a union, in local equal-area coordinates."""
    from pyproj import CRS, Transformer
    from shapely.ops import transform

    target = polygon(area)
    if not footprints:
        return 0.0
    p = target.representative_point()
    crs = CRS.from_proj4(
        f"+proj=laea +lat_0={p.y} +lon_0={p.x} +datum=WGS84 +units=m +no_defs"
    )
    project = Transformer.from_crs(4326, crs, always_xy=True).transform
    covered = target.intersection(unary_union([polygon(g) for g in footprints]))
    return min(
        1.0,
        max(
            0.0,
            transform(project, covered).area / transform(project, target).area,
        ),
    )


def cover_candidates(area, tiles):
    """Rank complete same-year covers, preserving every source observation day.

    Each tile is an independently verified manifest plus its source footprint.
    Never mix acquisition years as an implicit substitute. Greedy selection
    is bounded; it is not a proof that no other cover exists.
    """
    if len(tiles) > 96:
        raise ValueError("Source candidate budget exceeded.")
    target = polygon(area)
    groups = defaultdict(list)
    singles = []
    mosaics = []
    partial = []
    for row, footprint in tiles:
        geom = polygon(footprint)
        if not target.intersection(geom).area:
            continue
        day = date.fromisoformat(row["acquisition_day_utc"])
        groups[day.year].append((row, geom))
        if geom.covers(target):
            singles.append(row)
    for year, rows in sorted(groups.items()):
        # Prefer fewer sources; favor most recent observed dates on ties.
        uncovered = target
        chosen = []
        pool = sorted(rows, key=lambda x: x[0]["id"])
        while pool and len(chosen) < MAX_TILES and not uncovered.is_empty:
            rank = max(
                range(len(pool)),
                key=lambda i: (
                    uncovered.intersection(pool[i][1]).area,
                    pool[i][0]["acquisition_day_utc"],
                    pool[i][0]["id"],
                ),
            )
            row, geom = pool.pop(rank)
            if uncovered.intersection(geom).area <= 0:
                break
            chosen.append((row, geom))
            uncovered = uncovered.difference(geom)
        if not chosen:
            continue
        union = unary_union([g for _, g in chosen])
        full = union.covers(target)
        fraction = coverage_fraction(
            area, [g.__geo_interface__ for _, g in chosen]
        )
        partial.append(
            {
                "year": year,
                "catalog_coverage_fraction": fraction,
                "catalog_covers_aoi": full,
                "tile_count": len(chosen),
                "tile_ids": [r["id"] for r, _ in chosen],
            }
        )
        if full and len(chosen) > 1:
            mosaics.append(mosaic_manifest(area, [r for r, _ in chosen]))
    ranked = sorted(
        singles + mosaics,
        key=lambda r: (
            len(r.get("tiles", [r])),
            -date.fromisoformat(r["acquisition_day_utc"]).toordinal(),
            r["id"],
        ),
    )
    return ranked, partial


def mosaic_manifest(area, tiles):
    if not 2 <= len(tiles) <= MAX_TILES:
        raise ValueError("Invalid mosaic tile count.")
    rows = sorted(tiles, key=lambda r: r["id"])
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate mosaic source identity.")
    if any(
        r["area_sha256"] != canonical_hash(area) or r["collection"] != "naip"
        for r in rows
    ):
        raise ValueError("Mosaic source role or AOI differs.")
    days = sorted(r["acquisition_day_utc"] for r in rows)
    if len({date.fromisoformat(day).year for day in days}) != 1:
        raise ValueError("Mosaic must not silently mix acquisition years.")
    core = {
        "collection": "naip",
        "mode": "native_rgb_mosaic",
        "tiles": rows,
        "area_sha256": canonical_hash(area),
        "acquisition_day_utc": days[-1],
        "acquisition_start_day_utc": days[0],
        "acquisition_end_day_utc": days[-1],
        "quantity": "USDA NAIP native RGB aerial imagery",
        "catalog_coverage": "complete_union",
        "resampling": "none",
    }
    core["id"] = "naip-mosaic-" + canonical_hash(core)[:40]
    return {**core, "manifest_sha256": canonical_hash(core)}


def assemble_native_rgb(datasets, area, minimum, output):
    """Read only intersecting native windows onto a common exact pixel lattice.

    Refuse different CRS, pixel sizes, rotated grids or fractional grid shifts.
    Stable first-valid overlap precedence preserves measured sample values.
    """
    import numpy as np
    import rasterio
    from rasterio.features import geometry_window, geometry_mask
    from rasterio.enums import ColorInterp
    from rasterio.warp import transform_geom
    from rasterio.windows import Window
    from rasterio.errors import WindowError

    if not 1 <= len(datasets) <= MAX_TILES or not 0.5 <= minimum <= 1:
        raise ValueError("Invalid native mosaic request.")
    base = datasets[0]
    affine = base.transform
    geom = transform_geom("EPSG:4326", base.crs, area) if base.crs else None

    def validate(ds):
        a = ds.transform
        if (
            not ds.crs
            or not ds.crs.is_projected
            or ds.crs.linear_units.lower()
            not in ("metre", "meter", "metres", "meters")
            or ds.crs != base.crs
            or ds.count < 3
            or ds.dtypes[:3] != ("uint8",) * 3
            or tuple(ds.colorinterp[:3])
            != (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
            or ds.gcps[0]
            or ds.rpcs
            or a.b != 0
            or a.d != 0
            or a.a <= 0
            or a.e >= 0
            or not all(isfinite(v) for v in a)
            or abs(a.a - affine.a) > 1e-9
            or abs(a.e - affine.e) > 1e-9
        ):
            raise ValueError(
                "Native RGB source grids or physical band semantics differ."
            )
        col, row = (~affine) * (a.c, a.f)
        if abs(col - round(col)) > 1e-6 or abs(row - round(row)) > 1e-6:
            raise ValueError(
                "Native RGB source has a fractional pixel-grid offset; explicit alignment required."
            )
        return round(col), round(row)

    offsets = [validate(ds) for ds in datasets]
    win = geometry_window(base, [geom], boundless=True)
    width, height = int(win.width), int(win.height)
    if not 0 < width * height <= MAX_CELLS:
        raise ValueError("Native RGB AOI exceeds cell budget.")
    x0, y0 = int(win.col_off), int(win.row_off)
    values = np.zeros((3, height, width), dtype=np.uint8)
    valid = np.zeros((height, width), dtype=bool)
    dest = base.window_transform(win)
    inside = geometry_mask(
        [geom], out_shape=valid.shape, transform=dest, invert=True
    )
    if not inside.any():
        raise ValueError("Native RGB AOI has no pixel support.")
    details = []
    for ds, (x, y) in zip(datasets, offsets):
        left, top = max(x, x0), max(y, y0)
        right, bottom = min(x + ds.width, x0 + width), min(
            y + ds.height, y0 + height
        )
        if left >= right or top >= bottom:
            details.append({"contributing_pixels": 0})
            continue
        part = Window(left - x, top - y, right - left, bottom - top)
        data = ds.read([1, 2, 3], window=part)
        mask = np.all(ds.read_masks([1, 2, 3], window=part) > 0, axis=0)
        sy = slice(top - y0, bottom - y0)
        sx = slice(left - x0, right - x0)
        use = mask & ~valid[sy, sx]
        values[:, sy, sx][:, use] = data[:, use]
        valid[sy, sx] |= mask
        details.append(
            {
                "window": list(part.flatten()),
                "contributing_pixels": int((use & inside[sy, sx]).sum()),
            }
        )
    fraction = float((valid & inside).sum() / inside.sum())
    if fraction < minimum:
        raise ValueError(
            f"Native RGB AOI valid coverage {fraction:.6f} is below approved minimum {minimum:.6f}."
        )
    with (
        rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True),
        rasterio.open(
            output,
            "w",
            driver="GTiff",
            count=3,
            width=width,
            height=height,
            dtype="uint8",
            crs=base.crs,
            transform=dest,
            compress="deflate",
        ) as dst,
    ):
        dst.write(values)
        dst.write_mask(valid.astype(np.uint8) * 255)
        dst.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
    return {
        "window": list(win.flatten()),
        "crs": str(base.crs),
        "resampling": "none",
        "valid_fraction": fraction,
        "overlap_policy": "first_valid_in_manifest_order",
        "source_windows": details,
        "grid": {
            "width": width,
            "height": height,
            "affine": list(dest),
            "resolution_m": [affine.a, -affine.e],
        },
    }


def cached_native_rgb(current, area, minimum):
    """Reuse an exact historical acquisition, after local hash and mask checks.

    The caller re-resolves every catalog manifest before this lookup. Reuse is
    not a fresh network acquisition or an assertion of unchanged remote bytes.
    """
    import hashlib
    import json
    from uuid import UUID
    import numpy as np
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.enums import ColorInterp
    from rasterio.warp import transform_geom
    from imagery.store import imagery_dir, describe, catalog_limits
    from imagery.raster import RasterError

    root = imagery_dir()
    limit, _ = catalog_limits()
    for sidecar in sorted(root.glob("*.json"))[:limit]:
        try:
            if (
                sidecar.is_symlink()
                or str(UUID(sidecar.stem)) != sidecar.stem
                or sidecar.stat().st_size > 1024**2
            ):
                continue
            doc = json.loads(sidecar.read_text(encoding="utf-8"))
            receipt = json.loads(doc.get("provenance") or "null")
            if (
                not isinstance(receipt, dict)
                or receipt.get("assembly_schema") != "geofathom-native-rgb-1"
            ):
                continue
            if (
                any(receipt.get(k) != v for k, v in current.items())
                or receipt.get("resampling") != "none"
            ):
                continue
            path = root / (sidecar.stem + ".tif")
            if (
                path.is_symlink()
                or not path.is_file()
                or path.stat().st_size != receipt.get("output_bytes")
            ):
                continue
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024**2), b""):
                    digest.update(block)
            if digest.hexdigest() != receipt.get(
                "output_sha256"
            ) or digest.hexdigest() != doc.get("sha256"):
                continue
            with rasterio.open(path) as ds:
                if (
                    not ds.crs
                    or not ds.crs.is_projected
                    or ds.count != 3
                    or ds.dtypes != ("uint8",) * 3
                    or tuple(ds.colorinterp)
                    != (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
                    or not 0 < ds.width * ds.height <= MAX_CELLS
                ):
                    continue
                a = ds.transform
                grid = {
                    "width": ds.width,
                    "height": ds.height,
                    "affine": list(a),
                    "resolution_m": [a.a, -a.e],
                }
                if receipt.get("grid") != grid or receipt.get("crs") != str(
                    ds.crs
                ):
                    continue
                geom = transform_geom("EPSG:4326", ds.crs, area)
                inside = geometry_mask(
                    [geom], out_shape=ds.shape, transform=a, invert=True
                )
                if not inside.any():
                    continue
                valid = np.all(ds.read_masks([1, 2, 3]) > 0, axis=0)
                fraction = float((valid & inside).sum() / inside.sum())
                if (
                    fraction < minimum
                    or abs(fraction - receipt["valid_fraction"]) > 1e-12
                ):
                    continue
            return describe(sidecar.stem), {
                **receipt,
                "cache": {
                    "status": "verified_hit",
                    "manifest_sha256": current["manifest_sha256"],
                    "verification": "Fresh local bytes and native grid/mask; retained original range evidence.",
                },
            }
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            RasterError,
        ):
            continue
    return None
