"""Physically scaled, resumable tiled inference shared by SAM and Pix2Poly."""

import hashlib
from pathlib import Path

import numpy as np
from skimage.measure import label

from .building_external import native_instances, windows
from .building_scale_adaptive import resize_observed
from .building_stream_instances import stream_instances


def physical_plan(
    shape, gsd, target, *, size, stride, maximum_pixels=16_777_216
):
    if (
        len(shape) != 2
        or min(shape) < 1
        or len(gsd) != 2
        or None in gsd
        or not np.isfinite([*gsd, target]).all()
        or min(*gsd, target) <= 0
        or not 1 <= stride < size <= 1024
    ):
        raise ValueError(
            "Require a known positive GSD and overlapping bounded windows."
        )
    requested = np.array([gsd[1] / target, gsd[0] / target])
    factors = np.clip(requested, 0.125, 2.0)
    dimensions = np.maximum(1, np.rint(np.asarray(shape) * factors)).astype(int)
    if (
        np.prod(dimensions.astype(np.int64)) > maximum_pixels
        or max(dimensions) > 8192
    ):
        raise ValueError(
            "Physical inference exceeds the explicit pixel budget; use a smaller AOI."
        )
    grid = tuple(map(int, dimensions))
    tiles = windows(grid, size, stride)
    if len(tiles) > 4096:
        raise ValueError("Physical inference exceeds the tile budget.")
    return {
        "shape": list(grid),
        "native_shape": list(shape),
        "target_gsd_m": float(target),
        "effective_gsd_m": [
            float(gsd[0] * shape[1] / grid[1]),
            float(gsd[1] * shape[0] / grid[0]),
        ],
        "resampling_limited": bool(np.any(requested != factors)),
        "tile_size": size,
        "stride": stride,
        "tiles": len(tiles),
        "model_input_pixels": sum(h * w for _, _, h, w in tiles),
    }


def _digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def infer_tiled(
    rgb,
    valid,
    gsd,
    target,
    producer,
    cache,
    identity,
    scratch,
    *,
    size=224,
    stride=168,
    batch_size=1,
    semantic=None,
    guided=False,
    progress=None,
):
    """Batch missing tiles once, then stitch all cached native predictions.

    The producer accepts RGB arrays and returns polygon-record lists. It never
    sees labels. Optional semantic guidance retains periodic sentinel tiles;
    it is explicitly opt-in because semantic models can also miss buildings.
    """
    if (
        rgb.dtype != np.uint8
        or valid.dtype != np.bool_
        or rgb.shape != (*valid.shape, 3)
        or not 1 <= batch_size <= 16
        or not valid.any()
    ):
        raise ValueError("Invalid observed RGB or inference batch.")
    plan = physical_plan(valid.shape, gsd, target, size=size, stride=stride)
    shape = tuple(plan["shape"])
    image, observed = resize_observed(rgb, valid, shape)
    guide = None
    if guided:
        from skimage.transform import resize
        from scipy import ndimage as ndi

        if (
            semantic is None
            or semantic.shape != valid.shape
            or not np.isfinite(semantic[valid]).all()
            or np.any((semantic[valid] < 0) | (semantic[valid] > 1))
        ):
            raise ValueError(
                "Guided inference requires aligned semantic evidence."
            )
        guide = (
            resize(
                np.where(valid, semantic, 0),
                shape,
                order=1,
                preserve_range=True,
                anti_aliasing=True,
            )
            >= 0.08
        )
        halo = max(1, int(np.ceil(3 / min(plan["effective_gsd_m"]))))
        guide = ndi.binary_dilation(guide, iterations=min(halo, 32))
    tiles = windows(shape, size, stride)
    keys = {}
    pending = []
    skipped = sentinel = produced = saturated = 0

    def flush():
        nonlocal produced, saturated
        if not pending:
            return
        predictions = producer([patch for _, patch, _ in pending])
        if len(predictions) != len(pending):
            raise ValueError("Model returned incomplete tile batch.")
        for (key, patch, support), records in zip(pending, predictions):
            ids, diagnostic = native_instances(
                records, support.shape, minimum_pixels=1
            )
            ids = np.where(support, ids, 0).astype(np.int32)
            cap = identity.get("max_instances")
            diagnostic["capacity_reached"] = bool(cap and len(records) >= cap)
            saturated += int(diagnostic["capacity_reached"])
            cache.put(key, ids, diagnostic)
            produced += 1
        pending.clear()
        if progress:
            progress(
                {"completed_new_tiles": produced, "planned_tiles": len(tiles)}
            )

    for i, (y, x, h, w) in enumerate(tiles):
        patch = image[y : y + h, x : x + w]
        support = observed[y : y + h, x : x + w]
        key = {
            "schema": "building-raw-tile-1",
            "model": identity,
            "rgb_sha256": _digest(patch),
            "valid_sha256": _digest(support),
            "shape": [h, w],
        }
        keys[(y, x)] = key
        skip = not support.any()
        if guided and not skip and not guide[y : y + h, x : x + w].any():
            if i % 16:
                skip = True
            else:
                sentinel += 1
        if skip:
            skipped += 1
            # A guided negative is not a model prediction; do not cache it.
            keys[(y, x)] = None
            continue
        cached = cache.get(key)
        if cached is not None:
            ids = cached[0]
            if (
                ids.dtype != np.int32
                or ids.shape != support.shape
                or np.any(ids < 0)
                or np.any(ids[~support])
            ):
                raise ValueError("Cached tile support differs.")
            continue
        pending.append((key, patch.copy(), support.copy()))
        if len(pending) == batch_size:
            flush()
    flush()
    scaled = np.zeros(shape, np.int32)

    def read(y, x, h, w):
        key = keys[(y, x)]
        ids = np.zeros((h, w), np.int32) if key is None else cache.get(key)[0]
        return ids, observed[y : y + h, x : x + w]

    def write(y, ids, support):
        scaled[y : y + len(ids)] = np.where(support, ids, 0)

    diagnostic = stream_instances(
        shape,
        lambda ids: ids,
        read,
        write,
        Path(scratch),
        size=size,
        stride=stride,
    )
    iy = np.minimum(
        shape[0] - 1,
        ((np.arange(valid.shape[0]) + 0.5) * shape[0] / valid.shape[0]).astype(
            int
        ),
    )
    ix = np.minimum(
        shape[1] - 1,
        ((np.arange(valid.shape[1]) + 0.5) * shape[1] / valid.shape[1]).astype(
            int
        ),
    )
    result = label(
        np.where(valid, scaled[np.ix_(iy, ix)], 0), background=0, connectivity=1
    ).astype(np.int32)
    return result, {
        **plan,
        "mosaic": diagnostic,
        "new_tiles": produced,
        "skipped_tiles": skipped,
        "sentinel_tiles": sentinel,
        "saturated_new_tiles": saturated,
        "guided": guided,
        "cache": cache.stats(),
        "qualified": False,
    }
