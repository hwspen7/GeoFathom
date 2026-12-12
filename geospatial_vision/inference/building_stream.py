"""Row-band semantic mosaicking with bounded working memory and exact native grids."""

import numpy as np
from imagery.raster import RasterError

MAX_SCENE_PIXELS = 268_435_456
MAX_WINDOWS = 4096
MAX_ACCUMULATOR_BYTES = 128 * 1024**2


def stream_plan(shape, size=512, stride=384, *, maximum_windows=MAX_WINDOWS):
    if (
        len(shape) != 2
        or any(not isinstance(n, (int, np.integer)) or n < 1 for n in shape)
        or type(size) is not int
        or type(stride) is not int
        or not 1 <= stride < size <= 1024
    ):
        raise RasterError(
            "Invalid streaming mosaic shape or tile configuration."
        )
    h, w = map(int, shape)
    band = min(h, size)
    memory = 2 * band * w * np.dtype(np.float32).itemsize

    def count(n):
        last = max(0, n - size)
        return last // stride + 1 + int(last % stride != 0)

    n = count(h) * count(w)
    if not MAX_WINDOWS <= maximum_windows <= 16384:
        raise RasterError("Invalid explicit streaming window allowance.")
    if (
        h * w > MAX_SCENE_PIXELS
        or memory > MAX_ACCUMULATOR_BYTES
        or n > maximum_windows
    ):
        raise RasterError(
            "Streaming scene exceeds pixel, accumulator or window budget."
        )
    return {
        "height": h,
        "width": w,
        "band_rows": band,
        "windows": n,
        "accumulator_bytes": memory,
        "tile_size": size,
        "stride": stride,
    }


def stream_semantic(shape, predict, read, write, *, size=512, stride=384):
    """Emit final, disjoint row bands in order, never buffer the entire scene.

    read(y,x,h,w) returns RGB and a Boolean valid mask; write(y,p,valid)
    consumes a band synchronously. Tile order and float32 accumulation match
    the bounded in-memory implementation, including the final shifted tile.
    """
    plan = stream_plan(shape, size, stride)
    h, w = plan["height"], plan["width"]
    rows = plan["band_rows"]

    def starts(n):
        last = max(0, n - size)
        return sorted(set([*range(0, last + 1, stride), last]))

    ys, xs = starts(h), starts(w)
    total = np.zeros((rows, w), np.float32)
    weight = np.zeros_like(total)
    taper = np.maximum(
        np.outer(np.hanning(size), np.hanning(size)), 1e-6
    ).astype(np.float32)
    predicted = skipped = valid_count = emitted = 0
    for i, y in enumerate(ys):
        th = min(size, h - y)
        for x in xs:
            tw = min(size, w - x)
            rgb, valid = read(y, x, th, tw)
            if valid.shape != (th, tw) or valid.dtype != np.bool_:
                raise RasterError("Invalid streaming tile validity grid.")
            if not valid.any():
                skipped += 1
                continue
            p = np.asarray(predict(rgb), np.float32)
            if (
                p.shape != (th, tw)
                or not np.isfinite(p).all()
                or np.any((p < 0) | (p > 1))
            ):
                raise RasterError("Invalid streaming semantic prediction.")
            local = taper[:th, :tw] * valid
            total[:th, x : x + tw] += p * local
            weight[:th, x : x + tw] += local
            predicted += 1
        # No later tile can contribute to rows above its starting position.
        stop = ys[i + 1] if i + 1 < len(ys) else h
        count = stop - y
        p = total[:count]
        valid = weight[:count] > 0
        np.divide(p, weight[:count], out=p, where=valid)
        p[~valid] = -1
        write(y, p, valid)
        valid_count += int(valid.sum())
        emitted += count
        remain = rows - count
        # Shift safely without allocating a second full band.
        if remain:
            for row in range(remain):
                total[row] = total[row + count]
                weight[row] = weight[row + count]
        total[remain:] = 0
        weight[remain:] = 0
    if emitted != h:
        raise RasterError("Streaming output coverage is incomplete.")
    return {
        **plan,
        "predicted_tiles": predicted,
        "skipped_unknown_tiles": skipped,
        "valid_pixels": valid_count,
        "unknown_pixels": h * w - valid_count,
        "emitted_rows": emitted,
        "working_memory_scope": "two float32 accumulation bands only",
    }
