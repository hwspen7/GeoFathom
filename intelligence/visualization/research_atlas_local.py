"""Physical local structure and robust departure on complete native support."""

import numpy as np


def local_structure(a, dx, dy, *, tile=128):
    """5x5 support, 3x3 centered physical gradients; tensor anisotropy [0,1].

    Undefined on zero-gradient neighborhoods. This is not an orientation,
    directional flow, significance probability or physical classification.
    """
    return _local(a, dx, dy, 'local_structure', tile)


def robust_local_departure(a, *, tile=128):
    """Center minus median divided by 1.4826 MAD; zero MAD is undefined."""
    return _local(a, 1.0, 1.0, 'robust_local_departure', tile)


def _local(a, dx, dy, operation, tile):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or not (
        np.isfinite(dx) and np.isfinite(dy) and dx > 0 and dy > 0
    ):
        raise ValueError('Invalid physical raster spacing or shape')
    if not isinstance(tile, int) or not 1 <= tile <= 256:
        raise ValueError('Invalid bounded tile size')
    h, w = a.shape
    out = np.full(a.shape, np.nan)
    window = np.lib.stride_tricks.sliding_window_view
    for y in range(2, h - 2, tile):
        for x in range(2, w - 2, tile):
            y1, x1 = min(y + tile, h - 2), min(x + tile, w - 2)
            p = window(a[y - 2 : y1 + 2, x - 2 : x1 + 2], (5, 5))
            good = np.isfinite(p).all(axis=(-1, -2))
            if not good.any():
                continue
            v = p[good]
            # Positive normalization cancels in both dimensionless quantities,
            # avoiding overflow in the tensor and in median subtraction.
            scale = np.max(np.abs(v), axis=(1, 2))
            q = v / np.where(scale > 0, scale, 1.0)[:, None, None]
            if operation == 'local_structure':
                # Common normalization preserves the physical aspect ratio.
                spacing = min(dx, dy)
                gx = (q[:, 1:4, 2:5] - q[:, 1:4, 0:3]) * (spacing / dx) * 0.5
                gy = (q[:, 0:3, 1:4] - q[:, 2:5, 1:4]) * (spacing / dy) * 0.5
                gscale = np.maximum(
                    np.max(np.abs(gx), axis=(1, 2)),
                    np.max(np.abs(gy), axis=(1, 2)),
                )
                gscale = np.where(gscale > 0, gscale, 1.0)[:, None, None]
                gx, gy = gx / gscale, gy / gscale
                xx = np.mean(gx * gx, axis=(1, 2))
                yy = np.mean(gy * gy, axis=(1, 2))
                xy = np.mean(gx * gy, axis=(1, 2))
                trace = xx + yy
                val = np.divide(
                    np.hypot(xx - yy, 2 * xy),
                    trace,
                    out=np.full(len(v), np.nan),
                    where=trace > 0,
                )
                val = np.clip(val, 0.0, 1.0)
            else:
                med = np.median(q, axis=(1, 2))
                mad = np.median(np.abs(q - med[:, None, None]), axis=(1, 2))
                with np.errstate(
                    over='ignore', invalid='ignore', divide='ignore'
                ):
                    val = np.divide(
                        q[:, 2, 2] - med,
                        1.4826 * mad,
                        out=np.full(len(v), np.nan),
                        where=mad > 0,
                    )
                val[~np.isfinite(val)] = np.nan
            out[y:y1, x:x1][good] = val
    return out
