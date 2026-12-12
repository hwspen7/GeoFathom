"""Disk-backed physical inference and complete upgraded large-scene fusion."""

from contextlib import ExitStack
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from skimage.measure import label

from .building_external import native_instances, windows
from .building_stream import stream_plan
from .building_stream_instances import stream_instances
from .building_upgrade_geometry import reconstruct, add_supported, selective_geometry
from .building_identity_metrics import compact


def raster_profile(source, *, shape=None, transform=None):
    h, w = shape or source.shape
    return {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": 1,
        "crs": source.crs,
        "transform": transform or source.transform,
        "compress": "deflate",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "BIGTIFF": "IF_SAFER",
    }


def physical_disk_plan(shape, gsd, target, size, stride):
    if (
        None in gsd
        or not np.isfinite([*gsd, target]).all()
        or min(*gsd, target) <= 0
        or max(shape) > 16384
    ):
        raise ValueError(
            "Large physical inference requires a known bounded source grid."
        )
    requested = np.asarray([gsd[1] / target, gsd[0] / target])
    factors = np.clip(requested, 0.125, 2.0)
    dimensions = tuple(
        map(int, np.maximum(1, np.rint(np.asarray(shape) * factors)))
    )
    plan = stream_plan(dimensions, size, stride, maximum_windows=16384)
    return {
        **plan,
        "native_shape": list(shape),
        "target_gsd_m": float(target),
        "effective_gsd_m": [
            gsd[0] * shape[1] / dimensions[1],
            gsd[1] * shape[0] / dimensions[0],
        ],
        "resampling_limited": bool(np.any(requested != factors)),
        "full_scene_array_allocated": False,
    }


def _hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def infer_disk_instances(
    source,
    destination,
    gsd,
    target,
    producer,
    cache,
    model_identity,
    scratch,
    *,
    size=224,
    stride=168,
    batch_size=1,
    progress=None,
):
    """Read only warped tiles, reuse raw predictions, restore native global IDs."""
    source, destination, scratch = map(Path, (source, destination, scratch))
    if not 1 <= batch_size <= 16:
        raise ValueError("Invalid disk inference batch.")
    with (
        rasterio.Env(GDAL_CACHEMAX=64 * 1024**2),
        rasterio.open(source) as src,
        TemporaryDirectory(prefix=".physical-", dir=scratch) as temp,
    ):
        if (
            not src.crs
            or src.count < 3
            or any(t != "uint8" for t in src.dtypes[:3])
        ):
            raise ValueError(
                "Large inference needs observed georeferenced uint8 RGB."
            )
        plan = physical_disk_plan(src.shape, gsd, target, size, stride)
        scaled_shape = (plan["height"], plan["width"])
        transform = src.transform * rasterio.Affine.scale(
            src.width / scaled_shape[1], src.height / scaled_shape[0]
        )
        keys, pending = {}, []
        produced = 0
        with WarpedVRT(
            src,
            crs=src.crs,
            transform=transform,
            width=scaled_shape[1],
            height=scaled_shape[0],
            resampling=Resampling.bilinear,
            add_alpha=True,
        ) as view:

            def flush():
                nonlocal produced
                if not pending:
                    return
                records = producer([patch for _, patch, _ in pending])
                if len(records) != len(pending):
                    raise ValueError("Incomplete large-scene model batch.")
                for (key, patch, valid), prediction in zip(pending, records):
                    ids, diagnostic = native_instances(
                        prediction, valid.shape, minimum_pixels=1
                    )
                    cache.put(
                        key,
                        np.where(valid, ids, 0).astype(np.int32),
                        diagnostic,
                    )
                    produced += 1
                pending.clear()
                if progress:
                    progress(
                        {
                            "new_tiles": produced,
                            "planned_tiles": plan["windows"],
                        }
                    )

            for y, x, h, w in windows(scaled_shape, size, stride):
                window = Window(x, y, w, h)
                image = np.moveaxis(view.read([1, 2, 3], window=window), 0, -1)
                valid = view.read(view.count, window=window) == 255
                image[~valid] = 0
                key = {
                    "schema": "building-raw-tile-1",
                    "model": model_identity,
                    "rgb_sha256": _hash(image),
                    "valid_sha256": _hash(valid),
                    "shape": [h, w],
                }
                keys[(y, x)] = key if valid.any() else None
                if not valid.any() or cache.get(key) is not None:
                    continue
                pending.append((key, image, valid))
                if len(pending) == batch_size:
                    flush()
            flush()
            scaled = Path(temp) / "scaled.tif"
            with rasterio.open(
                scaled,
                "w",
                **raster_profile(src, shape=scaled_shape, transform=transform),
                dtype="int32",
                nodata=-1,
            ) as out:

                def read(y, x, h, w):
                    key = keys[(y, x)]
                    valid = (
                        view.read(view.count, window=Window(x, y, w, h)) == 255
                    )
                    ids = (
                        cache.get(key)[0]
                        if key is not None
                        else np.zeros((h, w), np.int32)
                    )
                    if (
                        ids.shape != (h, w)
                        or ids.dtype != np.int32
                        or np.any(ids[~valid])
                    ):
                        raise ValueError(
                            "Cached large-scene tile layout differs."
                        )
                    return ids, valid

                def write(y, ids, valid):
                    out.write(
                        np.where(valid, ids, -1).astype(np.int32),
                        1,
                        window=Window(0, y, scaled_shape[1], len(ids)),
                    )

                scaled_diagnostic = stream_instances(
                    scaled_shape,
                    lambda ids: ids,
                    read,
                    write,
                    temp,
                    size=size,
                    stride=stride,
                    maximum_windows=16384,
                    scratch_budget_bytes=8 * 1024**3,
                )
        # Nearest-label reprojection never interpolates numeric instance IDs.
        # A final connected streaming pass explicitly splits inverse-map cuts.
        with (
            rasterio.open(scaled) as scaled_src,
            WarpedVRT(
                scaled_src,
                crs=src.crs,
                transform=src.transform,
                width=src.width,
                height=src.height,
                resampling=Resampling.nearest,
            ) as inverse,
            rasterio.open(
                destination,
                "w",
                **raster_profile(src),
                dtype="int32",
                nodata=-1,
            ) as out,
        ):

            def native_read(y, x, h, w):
                window = Window(x, y, w, h)
                valid = (src.read_masks([1, 2, 3], window=window) == 255).all(0)
                ids = inverse.read(1, window=window, masked=True).filled(0)
                return (
                    compact(
                        np.where(valid, np.maximum(ids, 0), 0).astype(np.int32)
                    ),
                    valid,
                )

            def native_write(y, ids, valid):
                out.write(
                    np.where(valid, ids, -1).astype(np.int32),
                    1,
                    window=Window(0, y, src.width, len(ids)),
                )

            native_diagnostic = stream_instances(
                src.shape,
                lambda ids: ids,
                native_read,
                native_write,
                temp,
                size=1024,
                stride=768,
                maximum_windows=16384,
                scratch_budget_bytes=8 * 1024**3,
                split_local_components=False,
            )
    return {
        **plan,
        "scaled_mosaic": scaled_diagnostic,
        "native_mosaic": native_diagnostic,
        "new_tiles": produced,
        "cache": cache.stats(),
        "qualification": "operator_local_unqualified",
    }


def object_index(path, maximum_objects=500000):
    """One bounded raster scan; O(objects) boxes rather than O(scene pixels) RAM."""
    n = maximum_objects + 1
    left = np.full(n, np.iinfo(np.int32).max, np.int32)
    top = left.copy()
    right = np.full(n, -1, np.int32)
    bottom = right.copy()
    count = np.zeros(n, np.int64)
    with rasterio.Env(GDAL_CACHEMAX=64 * 1024**2), rasterio.open(path) as src:
        for _, window in src.block_windows(1):
            values = src.read(1, window=window)
            if (
                values.dtype != np.int32
                or values.min() < -1
                or values.max() > maximum_objects
            ):
                raise ValueError("Invalid streamed instance grid.")
            y, x = np.nonzero(values > 0)
            ids = values[y, x]
            np.minimum.at(left, ids, x + int(window.col_off))
            np.minimum.at(top, ids, y + int(window.row_off))
            np.maximum.at(right, ids, x + int(window.col_off))
            np.maximum.at(bottom, ids, y + int(window.row_off))
            np.add.at(count, ids, 1)
    present = np.flatnonzero(count)
    return {
        "count": count,
        "left": left,
        "top": top,
        "right": right,
        "bottom": bottom,
        "ids": present,
        "objects": len(present),
    }


def fuse_disk(
    source,
    probability,
    pix,
    sam,
    context,
    destination,
    scratch,
    gsd,
    *,
    risk=None,
    policy=None,
    router=None,
    size=1024,
    stride=768,
    halo=128,
):
    """Complete reconstruction on bounded whole-object halos, then global IDs.

    Every neural stage is already on the native grid. Complete source object
    boxes expand a tile up to 4M pixels. Objects exceeding that local refinement
    budget keep their source support and are explicitly counted as deferred.
    """
    paths = [pix, sam, context] + ([risk] if risk is not None else [])
    indices = [object_index(p) for p in paths]
    statistics = {
        "windows": 0,
        "expanded_windows": 0,
        "oversized_object_references": 0,
        "courtyards_recovered": 0,
        "shadow_rejected": 0,
        "maximum_window_pixels": 0,
        "full_scene_array_allocated": False,
    }
    with ExitStack() as stack:
        stack.enter_context(rasterio.Env(GDAL_CACHEMAX=64 * 1024**2))
        image = stack.enter_context(rasterio.open(source))
        pro = stack.enter_context(rasterio.open(probability))
        models = [stack.enter_context(rasterio.open(p)) for p in paths]
        grid = (image.shape, image.crs, image.transform)
        if (
            not image.crs
            or any(
                (s.shape, s.crs, s.transform) != grid for s in [pro, *models]
            )
            or pro.dtypes[0] != "float32"
            or pro.nodata != -1
            or any(s.dtypes[0] != "int32" or s.nodata != -1 for s in models)
        ):
            raise ValueError(
                "Large reconstruction requires aligned native prediction grids."
            )
        out = stack.enter_context(
            rasterio.open(
                destination,
                "w",
                **raster_profile(image),
                dtype="int32",
                nodata=-1,
            )
        )

        def read(y, x, h, w):
            y0, x0 = max(0, y - halo), max(0, x - halo)
            y1, x1 = min(image.height, y + h + halo), min(
                image.width, x + w + halo
            )
            deferred = False
            # Expand only IDs touching the requested tile. Recursively adding
            # every object visible in a halo could chase neighboring roofs
            # across an entire dense city and exhaust an otherwise safe budget.
            bounds = [y0, x0, y1, x1]
            for src, index in zip(models, indices):
                ids = np.unique(src.read(1, window=Window(x, y, w, h)))
                ids = ids[ids > 0]
                if len(ids):
                    bounds[0] = min(bounds[0], int(index["top"][ids].min()))
                    bounds[1] = min(bounds[1], int(index["left"][ids].min()))
                    bounds[2] = max(
                        bounds[2], int(index["bottom"][ids].max()) + 1
                    )
                    bounds[3] = max(
                        bounds[3], int(index["right"][ids].max()) + 1
                    )
            if (bounds[2] - bounds[0]) * (bounds[3] - bounds[1]) > 4_194_304:
                deferred = True
                statistics["oversized_object_references"] += 1
            else:
                y0, x0, y1, x1 = bounds
            window = Window(x0, y0, x1 - x0, y1 - y0)
            data = image.read([1, 2, 3], window=window, masked=True)
            valid = ~np.ma.getmaskarray(data).any(0)
            p = pro.read(1, window=window)
            arrays = [src.read(1, window=window) for src in models]
            if not np.array_equal(p >= 0, valid) or any(
                not np.array_equal(a >= 0, valid) for a in arrays
            ):
                raise ValueError(
                    "Large reconstruction observed masks disagree."
                )
            arrays = [compact(np.maximum(a, 0)) for a in arrays]
            payload = (
                np.moveaxis(data.filled(0), 0, -1),
                valid,
                p,
                arrays,
                (y - y0, x - x0, h, w),
                deferred,
            )
            statistics["windows"] += 1
            statistics["expanded_windows"] += int(
                window.height != h or window.width != w
            )
            statistics["maximum_window_pixels"] = max(
                statistics["maximum_window_pixels"],
                int(window.width * window.height),
            )
            return payload, valid[y - y0 : y - y0 + h, x - x0 : x - x0 + w]

        def predict(payload):
            rgb, valid, p, arrays, crop, deferred = payload
            # Full source IDs are preserved through the final global stitch;
            # uncertain partial context must not merge neighboring buildings.
            if deferred or (
                not any(a.any() for a in arrays)
                and not np.any(valid & (p >= 0.5))
            ):
                ids = arrays[0]
            else:
                fields = {"probability": p, "valid": valid}
                ids, diagnostic = reconstruct(
                    *arrays[:3], fields, rgb, gsd, policy=policy, router=router
                )
                statistics["courtyards_recovered"] += diagnostic["courtyards"][
                    "recovered"
                ]
                statistics["shadow_rejected"] += diagnostic["courtyards"][
                    "shadow_rejected"
                ]
                if len(arrays) == 4:
                    from .building_instances import separate_components

                    fast = separate_components(
                        valid & (p >= 0.5),
                        np.maximum(p, 0),
                        seed_distance=6,
                        graph=True,
                    ).astype(np.int32)
                    ids = selective_geometry(
                        ids, arrays[3], fast, fields, gsd, mode="split"
                    )[0]
                    ids = add_supported(ids, arrays[3], p, valid, gsd)[0]
            y, x, h, w = crop
            return compact(ids[y : y + h, x : x + w])

        def write(y, ids, valid):
            out.write(
                np.where(valid, ids, -1).astype(np.int32),
                1,
                window=Window(0, y, image.width, len(ids)),
            )

        diagnostic = stream_instances(
            image.shape,
            predict,
            read,
            write,
            scratch,
            size=size,
            stride=stride,
            maximum_windows=16384,
            scratch_budget_bytes=8 * 1024**3,
            split_local_components=False,
        )
    return {
        **statistics,
        "mosaic": diagnostic,
        "local_refinement_pixel_budget": 4_194_304,
        "gdal_cache_bytes": 64 * 1024**2,
        "native_scene_pixels": image.width * image.height,
        "counts_scope": "Processing events in overlapping windows; not unique final-object counts.",
        "qualification": "operator_local_unqualified_large_reconstruction",
    }
