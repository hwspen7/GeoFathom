"""Assemble explicitly calibrated optical bands on a bounded metric template."""

import math
from datetime import date
from pathlib import Path
from hashlib import sha256

import numpy as np
import rasterio
from rasterio.windows import Window, from_bounds
from rasterio.warp import transform_bounds
from pyproj import CRS, Transformer
from .harmonize import digest

ROLES = ("blue", "green", "red", "nir", "rededge", "swir1", "swir2")
MAX_TARGET = 4_000_000
MAX_READ = 4_000_000
MAX_BYTES = 256 * 1024**2
MAX_SNAPSHOT_BYTES = 8 * MAX_BYTES


def _open_grid(ds, metric=False):
    crs = CRS.from_user_input(ds.crs) if ds.crs else None
    a = ds.transform
    if (
        ds.driver != "GTiff"
        or crs is None
        or crs.is_compound
        or not (crs.is_projected or crs.is_geographic)
        or ds.gcps[0]
        or ds.rpcs
        or len(ds.files) != 1
        or not 1 <= ds.width <= 20000
        or not 1 <= ds.height <= 20000
        or not all(math.isfinite(x) for x in a)
        or a.b != 0
        or a.d != 0
        or a.a <= 0
        or a.e >= 0
        or a.is_identity
    ):
        raise ValueError("Require a self-contained north-up affine GeoTIFF.")
    if metric and (
        not crs.is_projected
        or any(x.unit_conversion_factor != 1 for x in crs.axis_info)
    ):
        raise ValueError("Template must use projected metre coordinates.")
    return crs


def _target(ds, bbox):
    _open_grid(ds, True)
    if (
        not isinstance(bbox, (list, tuple))
        or len(bbox) != 4
        or not all(type(x) in (float, int) and math.isfinite(x) for x in bbox)
    ):
        raise ValueError("Expected finite WGS84 bounding box.")
    w, s, e, n = bbox
    if not (
        -180 <= w < e <= 180 and -90 < s < n < 90 and e - w <= 3 and n - s <= 3
    ):
        raise ValueError("Unsupported target bounds.")
    bounds = transform_bounds("EPSG:4326", ds.crs, w, s, e, n, densify_pts=21)
    win = from_bounds(*bounds, transform=ds.transform)
    x0, y0 = math.floor(win.col_off), math.floor(win.row_off)
    x1, y1 = math.ceil(win.col_off + win.width), math.ceil(
        win.row_off + win.height
    )
    # Reject clipping of the requested bounding envelope.
    if not (
        0 <= x0 < x1 <= ds.width
        and 0 <= y0 < y1 <= ds.height
        and (x1 - x0) * (y1 - y0) <= MAX_TARGET
    ):
        raise ValueError(
            "Requested target envelope is outside the template or exceeds four million cells."
        )
    window = Window(x0, y0, x1 - x0, y1 - y0)
    return ds.window_transform(window), (y1 - y0, x1 - x0)


def _nearest(ds, band, crs, xs, ys):
    source = _open_grid(ds)
    if (
        type(band) is not int
        or not 1 <= band <= ds.count
        or ds.dtypes[band - 1]
        not in (
            "uint8",
            "int8",
            "uint16",
            "int16",
            "uint32",
            "int32",
            "float32",
            "float64",
        )
    ):
        raise ValueError("Unsupported band or dtype.")
    x, y = Transformer.from_crs(
        crs, source, always_xy=True, allow_ballpark=False
    ).transform(xs, ys)
    c = (x - ds.transform.c) / ds.transform.a
    r = (y - ds.transform.f) / ds.transform.e
    valid = (
        np.isfinite(c)
        & np.isfinite(r)
        & (c >= 0)
        & (r >= 0)
        & (c < ds.width)
        & (r < ds.height)
    )
    result = np.full(xs.shape, np.nan)
    if not valid.any():
        return result
    cols = np.floor(c[valid]).astype(np.int64)
    rows = np.floor(r[valid]).astype(np.int64)
    left, top = int(cols.min()), int(rows.min())
    width, height = int(cols.max()) - left + 1, int(rows.max()) - top + 1
    if width * height > MAX_READ:
        raise ValueError("Source window exceeds four million cells.")
    raw = (
        ds.read(band, window=Window(left, top, width, height), masked=True)
        .astype("float64")
        .filled(np.nan)
    )
    result[valid] = raw[rows - top, cols - left]
    return result


def _qa(raw, scheme):
    v = raw[np.isfinite(raw)]
    if not np.all((v >= 0) & (v <= 65535) & (v == np.floor(v))):
        raise ValueError("Invalid raw QA codes.")
    if scheme == "sentinel_clear":
        if np.any(v > 11):
            raise ValueError("SCL codes must be 0–11.")
        return np.isin(raw, [4, 5, 6])
    if scheme == "binary":
        if np.any(v > 1):
            raise ValueError("Binary QA codes must be 0 or 1.")
        return raw == 1
    raise ValueError("Unsupported QA scheme.")


def assemble(
    template,
    bindings,
    qa,
    output,
    *,
    bbox,
    minimum_valid_fraction=0.5,
    acquisition_date=None,
    area=None,
):
    """Nearest center sampling only; no mixing cloud-contaminated neighbors."""
    if acquisition_date is not None and (
        not isinstance(acquisition_date, str)
        or date.fromisoformat(acquisition_date).isoformat() != acquisition_date
    ):
        raise ValueError("Declare a valid ISO acquisition day.")
    output = Path(output)
    template = Path(template)
    if output.exists():
        raise ValueError("Output must be new.")
    if (
        not isinstance(bindings, dict)
        or not 2 <= len(bindings) <= 7
        or not set(bindings) <= set(ROLES)
    ):
        raise ValueError(
            "Select two to seven distinct supported reflectance roles."
        )
    if (
        type(minimum_valid_fraction) not in (int, float)
        or not 0 < minimum_valid_fraction <= 1
    ):
        raise ValueError("Invalid common support threshold.")
    paths = {
        template,
        Path(qa["path"]),
        *(Path(v["path"]) for v in bindings.values()),
    }
    if output.resolve() in {p.resolve() for p in paths}:
        raise ValueError("Output aliases an input.")
    if (
        any(not 0 < p.stat().st_size <= MAX_BYTES for p in paths)
        or sum(p.stat().st_size for p in paths) > MAX_SNAPSHOT_BYTES
    ):
        raise ValueError("Optical assembly snapshot byte budget exceeded.")
    identities = [
        (Path(v["path"]).resolve(), v["band"]) for v in bindings.values()
    ]
    if (
        len(set(identities)) != len(identities)
        or (Path(qa["path"]).resolve(), qa["band"]) in identities
    ):
        raise ValueError(
            "The same source band cannot serve multiple physical roles."
        )
    created = False
    try:
        with rasterio.open(template) as dst:
            crs = _open_grid(dst, True)
            grid, shape = _target(dst, bbox)
            target_crs = dst.crs
        from contextlib import ExitStack
        from geometry.research_grid import plan_tiles

        common = np.empty(shape, dtype=bool)
        inside = None
        if area is not None:
            from shapely.geometry import shape as geometry_shape, box
            from rasterio.features import geometry_mask
            from rasterio.warp import transform_geom
            from orchestration.reproducibility import canonical_hash
            from geometry.measure import measure_geometry

            if not isinstance(area, dict) or area.get("type") not in (
                "Polygon",
                "MultiPolygon",
            ):
                raise ValueError("Assembly AOI must be a WGS84 polygon.")
            measure_geometry(area)
            polygon = geometry_shape(area)
            if (
                not polygon.is_valid
                or polygon.is_empty
                or not box(*bbox).buffer(1e-9).covers(polygon)
            ):
                raise ValueError(
                    "Assembly AOI must be valid and contained in the requested envelope."
                )
            local = transform_geom("EPSG:4326", target_crs, area)
            inside = geometry_mask(
                [local], out_shape=shape, transform=grid, invert=True
            )
            if not inside.any():
                raise ValueError("Assembly AOI has no native cell centers.")
        population = (
            int(inside.sum()) if inside is not None else int(np.prod(shape))
        )
        roles = [r for r in ROLES if r in bindings]
        receipts = {}
        tiles = plan_tiles(shape[1], shape[0], 0, 128, bytes_per_cell=512)
        qa_count = 0
        with ExitStack() as stack:
            qds = stack.enter_context(rasterio.open(qa["path"]))
            q = qa["band"]
            if (
                type(q) is not int
                or not 1 <= q <= qds.count
                or qds.scales[q - 1] != 1
                or qds.offsets[q - 1] != 0
            ):
                raise ValueError("QA must be an unscaled source band.")
            inputs = {}
            for role in roles:
                spec = bindings[role]
                b = spec["band"]
                src = stack.enter_context(rasterio.open(spec["path"]))
                if type(b) is not int or not 1 <= b <= src.count:
                    raise ValueError("Invalid reflectance source band.")
                scale, offset = src.scales[b - 1], src.offsets[b - 1]
                if spec.get("encoding", "metadata") == "explicit":
                    scale, offset = spec["scale"], spec["offset"]
                elif spec.get("encoding", "metadata") != "metadata":
                    raise ValueError("Unknown calibration encoding.")
                if (
                    not all(
                        type(v) in (int, float) and math.isfinite(v)
                        for v in (scale, offset)
                    )
                    or not 0 < scale <= 1e6
                    or abs(offset) > 1e6
                ):
                    raise ValueError("Invalid reflectance calibration.")
                inputs[role] = (src, b, scale, offset)
                receipts[role] = {
                    "source_sha256": digest(spec["path"]),
                    "source_band": b,
                    "encoding": spec.get("encoding", "metadata"),
                    "scale": scale,
                    "offset": offset,
                    "native_resolution": [
                        abs(src.transform.a),
                        abs(src.transform.e),
                    ],
                    "native_crs": str(src.crs),
                    "native_affine": list(src.transform),
                    "valid_pixels": 0,
                    "qa_missing": 0,
                    "qa_below_zero": 0,
                    "qa_above_one": 0,
                    "qa_valid_pixels": 0,
                    "qa_raw_minimum": None,
                    "qa_raw_maximum": None,
                }
            with rasterio.open(
                output,
                "w",
                driver="GTiff",
                width=shape[1],
                height=shape[0],
                count=len(roles) + 1,
                dtype="float64",
                crs=target_crs,
                transform=grid,
                nodata=np.nan,
                compress="deflate",
                tiled=True,
                blockxsize=256,
                blockysize=256,
            ) as out:
                created = True
                for i, role in enumerate(roles, 1):
                    out.set_band_description(i, role)
                    out.set_band_unit(i, "reflectance")
                out.set_band_description(len(roles) + 1, "common_binary_qa")
                for x, y, w, h, _, _, _, _ in tiles.windows():
                    rr, cc = np.indices((h, w), dtype=np.float64)
                    xs = grid.c + (cc + x + 0.5) * grid.a
                    ys = grid.f + (rr + y + 0.5) * grid.e
                    mask = _qa(_nearest(qds, q, crs, xs, ys), qa["scheme"])
                    if inside is not None:
                        mask &= inside[y : y + h, x : x + w]
                    qa_count += int(mask.sum())
                    data = {}
                    qa_mask = mask.copy()
                    for role, (src, b, scale, offset) in inputs.items():
                        raw = _nearest(src, b, crs, xs, ys)
                        values = raw * scale + offset
                        valid = (
                            np.isfinite(values) & (values >= 0) & (values <= 1)
                        )
                        receipt = receipts[role]
                        finite = np.isfinite(raw) & qa_mask
                        receipt["qa_missing"] += int(
                            (qa_mask & ~np.isfinite(raw)).sum()
                        )
                        receipt["qa_below_zero"] += int(
                            (finite & (values < 0)).sum()
                        )
                        receipt["qa_above_one"] += int(
                            (finite & (values > 1)).sum()
                        )
                        receipt["qa_valid_pixels"] += int(
                            (qa_mask & valid).sum()
                        )
                        if finite.any():
                            lo, hi = float(raw[finite].min()), float(
                                raw[finite].max()
                            )
                            receipt["qa_raw_minimum"] = (
                                lo
                                if receipt["qa_raw_minimum"] is None
                                else min(lo, receipt["qa_raw_minimum"])
                            )
                            receipt["qa_raw_maximum"] = (
                                hi
                                if receipt["qa_raw_maximum"] is None
                                else max(hi, receipt["qa_raw_maximum"])
                            )
                        if inside is not None:
                            valid &= inside[y : y + h, x : x + w]
                        receipts[role]["valid_pixels"] += int(valid.sum())
                        mask &= valid
                        data[role] = values
                    common[y : y + h, x : x + w] = mask
                    win = Window(x, y, w, h)
                    for i, role in enumerate(roles, 1):
                        out.write(
                            np.where(mask, data[role], np.nan), i, window=win
                        )
                    out.write(
                        mask.astype(np.float64), len(roles) + 1, window=win
                    )
                count = int(common.sum())
                if count / population < minimum_valid_fraction:
                    raise ValueError(
                        f"Common QA-valid reflectance support below approved minimum: "
                        f"{count}/{population} ({count/population:.4f}); "
                        f"required {minimum_valid_fraction:.4f}; QA-valid {qa_count}; "
                        + "; ".join(
                            f"{r}: valid={v['qa_valid_pixels']}, missing={v['qa_missing']}, negative={v['qa_below_zero']}, above_one={v['qa_above_one']}, raw=[{v['qa_raw_minimum']},{v['qa_raw_maximum']}], scale={v['scale']}, offset={v['offset']}"
                            for r, v in receipts.items()
                        )
                    )
                out.update_tags(
                    ASSEMBLY_SCHEMA="geofathom-optical-assembly-1",
                    RESAMPLING="nearest",
                )
                if acquisition_date:
                    out.update_tags(
                        ACQUISITION_DATE=acquisition_date,
                        ACQUISITION_DATE_STATUS="operator_declared",
                    )
        return {
            "schema": "geofathom-optical-assembly-1",
            "output_sha256": digest(output),
            "template_sha256": digest(template),
            "qa_source_sha256": digest(qa["path"]),
            "qa_source_band": qa["band"],
            "qa_scheme": qa["scheme"],
            "bands": receipts,
            "acquisition_date": acquisition_date,
            "band_roles": {r: i for i, r in enumerate(roles, 1)},
            "qa_band": len(roles) + 1,
            "shape": list(shape),
            "target_crs": str(target_crs),
            "target_affine": list(grid),
            "qa_valid_pixels": qa_count,
            "common_valid_pixels": count,
            "common_valid_fraction": count / population,
            "support_population_pixels": population,
            "support_scope": "aoi_cell_centers"
            if inside is not None
            else "target_envelope",
            "aoi_sha256": canonical_hash(area) if inside is not None else None,
            "common_mask_sha256": sha256(
                np.packbits(common).tobytes()
            ).hexdigest(),
            "qualification": "Nearest target-center sampling, common support across selected bands. No cloud-free guarantee, independent calibration, temporal co-registration, anti-aliasing or increased native resolution.",
        }
    except BaseException:
        if created:
            output.unlink(missing_ok=True)
        raise
