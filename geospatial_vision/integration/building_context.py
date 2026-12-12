"""Read real native context around frozen evaluation cores."""

import numpy as np
from rasterio.windows import Window
from .building_identity_metrics import compact


def context_window(core, scene_shape, gsd, *, max_side=2048, margin_m=15.0):
    x, y, w, h = map(int, core)
    height, width = map(int, scene_shape)
    if (
        min(x, y) < 0
        or min(w, h) <= 0
        or x + w > width
        or y + h > height
        or max(w, h) > max_side
        or not 0 < margin_m <= 50
        or None in gsd
        or not np.isfinite(gsd).all()
        or min(gsd) <= 0
    ):
        raise ValueError("Invalid native context window.")
    # Aim for 15m on each side and at least a 224px window at 30cm GSD.
    px = max(
        128,
        int(np.ceil(margin_m / gsd[0])),
        int(np.ceil((67.2 / gsd[0] - w) / 2)),
    )
    py = max(
        128,
        int(np.ceil(margin_m / gsd[1])),
        int(np.ceil((67.2 / gsd[1] - h) / 2)),
    )
    px = min(px, (max_side - w) // 2)
    py = min(py, (max_side - h) // 2)
    x0 = max(0, x - px)
    y0 = max(0, y - py)
    x1 = min(width, x + w + px)
    y1 = min(height, y + h + py)
    return [x0, y0, x1 - x0, y1 - y0], [x - x0, y - y0, w, h]


def read_context(scene, core_source, core, gsd):
    if (
        scene.count < 3
        or scene.dtypes[:3] != ("uint8",) * 3
        or core_source.count != 3
    ):
        raise ValueError("Expected original RGB uint8 context.")
    context, offset = context_window(core, scene.shape, gsd)
    if (
        scene.crs != core_source.crs
        or scene.window_transform(Window(*core)) != core_source.transform
        or core_source.shape != (core[3], core[2])
    ):
        raise ValueError("Native context core georeference differs.")
    raw = scene.read([1, 2, 3], window=Window(*context), masked=True)
    valid = ~np.ma.getmaskarray(raw).any(0)
    rgb = np.moveaxis(raw.filled(0), 0, -1)
    rgb[~valid] = 0
    x, y, w, h = offset
    frozen = core_source.read([1, 2, 3], masked=True)
    fv = ~np.ma.getmaskarray(frozen).any(0)
    reference = np.moveaxis(frozen.filled(0), 0, -1)
    reference[~fv] = 0
    if not np.array_equal(
        valid[y : y + h, x : x + w], fv
    ) or not np.array_equal(rgb[y : y + h, x : x + w], reference):
        raise ValueError(
            "Remote context centre differs from frozen native core."
        )
    return rgb, valid, context, offset


def crop_instances(ids, offset, valid):
    x, y, w, h = offset
    if (
        ids.ndim != 2
        or min(x, y) < 0
        or min(w, h) <= 0
        or y + h > ids.shape[0]
        or x + w > ids.shape[1]
        or valid.shape != (h, w)
    ):
        raise ValueError("Context prediction does not cover frozen core.")
    return compact(np.where(valid, ids[y : y + h, x : x + w], 0))
