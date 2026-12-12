"""Metric, label-free RGB context for regional land-cover models.

Original RGB remains color imagery, not calibrated spectral reflectance.
Context scales are declared in metres and evaluated on the native grid.
"""

import numpy as np
from scipy.ndimage import uniform_filter


def features(rgb, dx, dy, scales=(1.5, 5.0, 15.0)):
    rgb = np.asarray(rgb)
    if (
        rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[0] != 3
        or min(rgb.shape[1:]) < 3
    ):
        raise ValueError(
            'Use original three-band uint8 RGB with two-dimensional support.'
        )
    if (
        not np.isfinite([dx, dy]).all()
        or min(dx, dy) <= 0
        or max(dx, dy) > 100
        or len(scales) > 4
        or any(not np.isfinite(s) or not 0 < s <= 100 for s in scales)
    ):
        raise ValueError(
            'Declare bounded native metric pixel spacing and context scales.'
        )
    x = rgb.astype(np.float32) / 255.0
    lum = x.mean(axis=0)
    total = x.sum(axis=0)
    fraction = x / np.maximum(total, 1e-5)
    red, green, blue = x
    minimum = x.min(axis=0)
    maximum = x.max(axis=0)
    saturation = (maximum - minimum) / np.maximum(maximum, 1e-5)
    gy, gx = np.gradient(lum, dy, dx)
    result = [
        *x,
        *fraction,
        2 * green - red - blue,
        (green - red) / (green + red + 1e-5),
        lum,
        saturation,
        np.hypot(gx, gy),
    ]
    names = [
        'red',
        'green',
        'blue',
        'r_fraction',
        'g_fraction',
        'b_fraction',
        'excess_green',
        'green_red_ratio',
        'brightness',
        'saturation',
        'metric_gradient',
    ]
    for scale in scales:
        h = 2 * min(64, max(1, int(round(scale / dy)))) + 1
        w = 2 * min(64, max(1, int(round(scale / dx)))) + 1
        local = uniform_filter(lum, size=(h, w), mode='reflect')
        spread = np.sqrt(
            np.maximum(
                0,
                uniform_filter(lum * lum, size=(h, w), mode='reflect')
                - local * local,
            )
        )
        result.extend([local, spread, (lum - local) / np.maximum(spread, 0.02)])
        names.extend(
            [
                f'brightness_mean_{scale}m',
                f'brightness_sd_{scale}m',
                f'local_contrast_{scale}m',
            ]
        )
        for i, color in enumerate(['r', 'g', 'b']):
            mean = uniform_filter(fraction[i], size=(h, w), mode='reflect')
            result.append(mean)
            names.append(f'{color}_fraction_mean_{scale}m')
        for i, color in enumerate(['r', 'g', 'b']):
            mean = uniform_filter(x[i], size=(h, w), mode='reflect')
            sd = np.sqrt(
                np.maximum(
                    0,
                    uniform_filter(x[i] * x[i], size=(h, w), mode='reflect')
                    - mean * mean,
                )
            )
            result.append(sd)
            names.append(f'{color}_sd_{scale}m')
    return np.stack(result).astype(np.float32), names
