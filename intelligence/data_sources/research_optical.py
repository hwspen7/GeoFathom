"""Calibrated optical ecology on exact native grids and explicit QA support.

No model selects band roles, radiometric scales, or cloud semantics. Operator
attestation is required, and metadata is applied before production index kernels.
"""

import math
import numpy as np
from orchestration.reproducibility import canonical_hash

ROLES = {
    "ndvi": ("nir", "red"),
    "evi": ("nir", "red", "blue"),
    "evi2": ("nir", "red"),
    "savi": ("nir", "red"),
    "msavi2": ("nir", "red"),
    "osavi": ("nir", "red"),
    "gndvi": ("nir", "green"),
    "ndwi": ("green", "nir"),
    "mndwi": ("green", "swir1"),
    "ndmi": ("nir", "swir1"),
    "nbr": ("nir", "swir2"),
    "nbr2": ("swir1", "swir2"),
    "bsi": ("swir1", "red", "nir", "blue"),
    "ndsi": ("green", "swir1"),
    "ndre": ("nir", "rededge"),
}
TOOLS = {"optical_profile", "optical_change"}


def reflectance(path, geometry, roles, config, cap, check):
    import rasterio
    from rasterio.features import geometry_window, geometry_mask
    from rasterio.warp import transform_geom
    from imagery.remote_kernels import quality_mask
    from terrain.projection import grid_scale_error_percent

    with rasterio.open(path) as src:
        if (
            not src.crs
            or not src.crs.is_projected
            or src.crs.linear_units.lower()
            not in ("metre", "meter", "metres", "meters")
        ):
            raise ValueError(
                "Optical research requires a projected metric native grid."
            )
        if (
            abs(src.transform.b) > 1e-9
            or abs(src.transform.d) > 1e-9
            or src.transform.a <= 0
            or src.transform.e >= 0
        ):
            raise ValueError(
                "Optical research requires north-up native imagery."
            )
        grid_scale_error_percent(src)
        geom = transform_geom("EPSG:4326", src.crs, geometry)
        window = geometry_window(src, [geom])
        if window.width * window.height > cap:
            raise ValueError(
                "Optical native AOI exceeds pixel or memory budget."
            )
        affine = src.window_transform(window)
        covered = geometry_mask(
            [geom],
            out_shape=(int(window.height), int(window.width)),
            transform=affine,
            invert=True,
        )
        if not covered.any():
            raise ValueError("No native pixel centers in the AOI.")
        mask = covered.copy()
        qa = config.get("qa_band")
        if qa is not None:
            if src.scales[qa - 1] != 1 or src.offsets[qa - 1] != 0:
                raise ValueError("Quality codes must be unscaled.")
            raw = (
                src.read(qa, window=window, masked=True)
                .astype(np.float64)
                .filled(np.nan)
            )
            raw[~covered] = np.nan
            mask &= quality_mask(raw, config["qa_scheme"]) == 1
        qa_pixels = int(mask.sum())
        bands = {}
        for role in roles:
            check()
            index = config["bands"][role]
            scale = float(src.scales[index - 1])
            offset = float(src.offsets[index - 1])
            if (
                not math.isfinite(scale)
                or not math.isfinite(offset)
                or scale <= 0
            ):
                raise ValueError(
                    "Invalid reflectance band calibration metadata."
                )
            raw = (
                src.read(index, window=window, masked=True)
                .astype(np.float64)
                .filled(np.nan)
            )
            data = raw * scale + offset
            # A physically bounded reflectance protocol; do not clip or
            # silently convert raw DN to reflectance. Invalid values excluded.
            mask &= np.isfinite(data) & (data >= 0) & (data <= 1)
            bands[role] = data
        grid = {
            "shape": list(covered.shape),
            "affine": list(affine),
            "crs": str(src.crs),
        }
        return (
            {k: np.where(mask, x, np.nan) for k, x in bands.items()},
            mask,
            covered,
            grid,
            qa_pixels,
            abs(affine.a * affine.e),
        )


def _read(path, geometry, options, config, cap, check):
    from imagery.remote_kernels import optical

    bands, mask, covered, grid, qa, cell = reflectance(
        path, geometry, ROLES[options["index"]], config, cap, check
    )
    values = optical(options["index"], bands, options)
    mask &= np.isfinite(values)
    if not mask.any():
        raise ValueError("No usable calibrated, QA-valid optical pixels.")
    return np.where(mask, values, np.nan), mask, covered, grid, qa, cell


def _execute_reference(path, after, payload, check):
    config = payload["optical_config"]
    options = payload["options"]
    cap = min(
        250000, payload["max_pixels"], payload["memory_mb"] * 1024**2 // 256
    )
    first = _read(path, payload["geometry"], options, config, cap, check)
    second = (
        _read(after, payload["geometry"], options, config, cap, check)
        if after is not None
        else None
    )
    return _summarize(*first, second, payload, check)


def _summarize(
    before, valid, covered, grid, qa, cell, other_result, payload, check
):
    options = payload["options"]
    result = {
        "index": options["index"],
        "covered_pixels": int(covered.sum()),
        "window_pixels": int(covered.size),
        "cell_area_m2": cell,
        "qa_valid_pixels": qa,
        "before_valid_pixels": int(valid.sum()),
    }
    from .research_preview import make_preview

    if other_result is not None:
        second, other, other_covered, other_grid, other_qa, other_cell = (
            other_result
        )
        if (
            grid != other_grid
            or cell != other_cell
            or not np.array_equal(covered, other_covered)
        ):
            raise ValueError(
                "Optical change requires exactly aligned native AOI grids; no implicit resampling."
            )
        result.update(
            after_valid_pixels=int(other.sum()), after_qa_valid_pixels=other_qa
        )
        valid &= other
        if not valid.any():
            raise ValueError("No common valid optical support across dates.")
        delta = second[valid] - before[valid]
        threshold = options["change_threshold"]
        result["preview"] = make_preview(
            np.where(valid, second - before, np.nan),
            grid,
            options["index"] + " change",
            "index",
        )
        from .research_atlas_evidence import capture_frames

        frames = capture_frames(
            [np.where(valid, before, np.nan), np.where(valid, second, np.nan)],
            grid,
            ["Before acquisition", "After acquisition"],
            unit="index",
            existing_bytes=len(result["preview"].get("native_values", "")),
        )
        if frames is not None:
            result["atlas_frames"] = frames
        gain = int((delta >= threshold).sum())
        loss = int((delta <= -threshold).sum())
        result.update(
            before_mean=float(before[valid].mean()),
            after_mean=float(second[valid].mean()),
            mean_change=float(delta.mean()),
            mean_absolute_change=float(np.abs(delta).mean()),
            gain_pixels=gain,
            loss_pixels=loss,
            stable_pixels=int(delta.size) - gain - loss,
        )
    else:
        data = before[valid]
        q = np.quantile(data, [0.05, 0.5, 0.95])
        result["preview"] = make_preview(
            before, grid, options["index"], "index"
        )
        selected = int((data >= options["threshold"]).sum())
        lo = float(data.min())
        hi = float(data.max())
        # A floating-point reduction may exceed an identical min/max by one ULP.
        # Bound the mean by the mathematical range; center before variance.
        mean = min(hi, max(lo, lo + float(np.mean(data - lo))))
        result.update(
            index_min=lo,
            index_max=hi,
            index_mean=mean,
            index_sd=float(np.sqrt(np.mean((data - mean) ** 2))),
            index_p05=float(q[0]),
            index_median=float(q[1]),
            index_p95=float(q[2]),
            selected_pixels=selected,
            selected_area_m2=selected * cell,
            selected_fraction=selected / int(valid.sum()),
        )
    count = int(valid.sum())
    result.update(
        valid_pixels=count,
        valid_fraction=count / result["covered_pixels"],
        support_sha256=canonical_hash(
            {**grid, "mask": np.packbits(valid).tobytes().hex()}
        ),
    )
    result["warning"] = (
        "Native center-cell AOI statistics on operator-confirmed calibrated reflectance; metadata scale/offset applied. QA semantics are operator-approved; cloud-free status without QA is attested, not independently verified. Index thresholds and changes are spectral proxies, not independently validated land cover, biomass, burn severity or flood extent."
    )
    check()
    return result


def _stream_read(path, geometry, options, config, cap, memory, check, out):
    """Read calibrated roles by core windows into a disk-backed result field."""
    import rasterio
    from rasterio.features import geometry_window, geometry_mask
    from rasterio.windows import Window
    from rasterio.warp import transform_geom
    from imagery.remote_kernels import optical, quality_mask
    from terrain.projection import grid_scale_error_percent
    from geometry.research_grid import plan_tiles

    roles = ROLES[options["index"]]
    with rasterio.open(path) as src:
        if (
            not src.crs
            or not src.crs.is_projected
            or src.crs.linear_units.lower()
            not in ("metre", "meter", "metres", "meters")
        ):
            raise ValueError(
                "Optical research requires a projected metric native grid."
            )
        if (
            abs(src.transform.b) > 1e-9
            or abs(src.transform.d) > 1e-9
            or src.transform.a <= 0
            or src.transform.e >= 0
        ):
            raise ValueError(
                "Optical research requires north-up native imagery."
            )
        grid_scale_error_percent(src)
        geom = transform_geom("EPSG:4326", src.crs, geometry)
        window = geometry_window(src, [geom])
        h, w = int(window.height), int(window.width)
        if h * w > cap:
            raise ValueError(
                "Optical native AOI exceeds pixel or evidence budget."
            )
        affine = src.window_transform(window)
        grid = {"shape": [h, w], "affine": list(affine), "crs": str(src.crs)}
        tiles = plan_tiles(w, h, 0, memory, bytes_per_cell=512)
        covered = np.memmap(
            str(out) + ".covered", mode="w+", dtype=np.bool_, shape=(h, w)
        )
        values = np.memmap(out, mode="w+", dtype=np.float64, shape=(h, w))
        try:
            qa_pixels = 0
            qa = config.get("qa_band")
            if qa is not None and (
                src.scales[qa - 1] != 1 or src.offsets[qa - 1] != 0
            ):
                raise ValueError("Quality codes must be unscaled.")
            for x, y, cw, ch, _, _, _, _ in tiles.windows():
                check()
                read = Window(window.col_off + x, window.row_off + y, cw, ch)
                target = (slice(y, y + ch), slice(x, x + cw))
                inside = geometry_mask(
                    [geom],
                    out_shape=(ch, cw),
                    transform=src.window_transform(read),
                    invert=True,
                )
                covered[target] = inside
                mask = inside.copy()
                if qa is not None:
                    raw = (
                        src.read(qa, window=read, masked=True)
                        .astype(np.float64)
                        .filled(np.nan)
                    )
                    raw[~inside] = np.nan
                    mask &= quality_mask(raw, config["qa_scheme"]) == 1
                qa_pixels += int(mask.sum())
                bands = {}
                for role in roles:
                    check()
                    index = config["bands"][role]
                    scale = float(src.scales[index - 1])
                    offset = float(src.offsets[index - 1])
                    if (
                        not math.isfinite(scale)
                        or not math.isfinite(offset)
                        or scale <= 0
                    ):
                        raise ValueError(
                            "Invalid reflectance band calibration metadata."
                        )
                    raw = (
                        src.read(index, window=read, masked=True)
                        .astype(np.float64)
                        .filled(np.nan)
                    )
                    data = raw * scale + offset
                    mask &= np.isfinite(data) & (data >= 0) & (data <= 1)
                    bands[role] = data
                v = optical(
                    options["index"],
                    {k: np.where(mask, a, np.nan) for k, a in bands.items()},
                    options,
                )
                values[target] = np.where(mask & np.isfinite(v), v, np.nan)
            check()
            if not covered.any():
                raise ValueError("No native pixel centers in the AOI.")
            valid = np.isfinite(values)
            if not valid.any():
                raise ValueError(
                    "No usable calibrated, QA-valid optical pixels."
                )
            return (
                values,
                valid,
                covered,
                grid,
                qa_pixels,
                abs(affine.a * affine.e),
            )
        except BaseException:
            values._mmap.close()
            covered._mmap.close()
            raise


def execute(path, after, payload, check):
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import shutil
    from imagery.store import imagery_dir
    from geometry.research_grid import grid_cap

    memory = payload["memory_mb"]
    operation = payload.get(
        "operation",
        "optical_change" if after is not None else "optical_profile",
    )
    cap = grid_cap(operation, payload["max_pixels"], memory)
    # Keep small requests on the established independent array implementation.
    import rasterio
    from rasterio.features import geometry_window
    from rasterio.warp import transform_geom

    with rasterio.open(path) as src:
        w = geometry_window(
            src, [transform_geom("EPSG:4326", src.crs, payload["geometry"])]
        )
        cells = int(w.width * w.height)
    if cells > cap:
        raise ValueError("Optical native AOI exceeds pixel or evidence budget.")
    legacy = min(250000, payload["max_pixels"], memory * 1024**2 // 256)
    if cells <= legacy:
        return _execute_reference(path, after, payload, check)
    scratch = imagery_dir() / ".research-scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    if (
        shutil.disk_usage(scratch).free
        < (18 if after else 9) * cells + 16 * 1024**2
    ):
        raise ValueError("Insufficient native optical scratch space.")
    with TemporaryDirectory(prefix="optical-", dir=scratch) as folder:
        mapped = []

        def read(source, name):
            item = _stream_read(
                source,
                payload["geometry"],
                payload["options"],
                payload["optical_config"],
                cap,
                memory,
                check,
                Path(folder) / name,
            )
            mapped.extend((item[0], item[2]))
            return item

        try:
            before, valid, covered, grid, qa, cell = read(path, "before.bin")
            second = read(after, "after.bin") if after is not None else None
            result = _summarize(
                before, valid, covered, grid, qa, cell, second, payload, check
            )
            result["streaming"] = {
                "protocol": "geofathom-optical-tiles-1",
                "resampling": "none",
                "processed_core_cells": cells,
            }
            return result
        finally:
            for a in mapped:
                a._mmap.close()
