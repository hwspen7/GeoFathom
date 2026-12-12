"""Common-support terrain and hydrology experiments, using production kernels."""

import math
import numpy as np

TOOLS = {"terrain_multiscale", "terrain_uncertainty", "hydrology_sensitivity"}


def multiscale(z, valid, dx, dy, options, cancel):
    from terrain.multiscale import multiscale_terrain

    radii = options["radii"]
    grids = [
        (
            multiscale_terrain(z, valid, r, "tri", cancel),
            multiscale_terrain(z, valid, r, "tpi", cancel),
        )
        for r in radii
    ]
    common = np.logical_and.reduce(
        [np.isfinite(g) for pair in grids for g in pair]
    )
    if not common.any():
        raise ValueError(
            "No common valid neighborhoods across selected scales."
        )
    rows = []
    for radius, (tri, tpi) in zip(radii, grids):
        tri = tri[common]
        tpi = tpi[common]
        rows.append(
            {
                "radius": radius,
                "radius_east_m": radius * dx,
                "radius_north_m": radius * dy,
                "tri_mean_m": float(tri.mean()),
                "tpi_mean_m": float(tpi.mean()),
                "tpi_sd_m": float(tpi.std()),
            }
        )
    return {
        "common_pixels": int(common.sum()),
        "scales": rows,
        "tri_scale_difference_m": rows[-1]["tri_mean_m"]
        - rows[0]["tri_mean_m"],
        "warning": "TRI is root sum of squared neighbor differences and depends on neighborhood size; all scales use the same valid center cells. Sensitivity is not accuracy.",
    }


def uncertainty(z, valid, dx, dy, options, check, *, grid=None):
    from terrain.professional import derivatives
    from terrain.studio_geostatistics import gaussian_kernel, correlated_noise

    count = options["samples"]
    sigma = options["sigma_m"]
    model = options["error_model"]
    if z.size * count > 8_000_000:
        raise ValueError("DEM uncertainty exceeds native ensemble cell budget.")
    if model == "gaussian_spatial":
        ky = gaussian_kernel(options["correlation_length_m"], dy)
        kx = gaussian_kernel(options["correlation_length_m"], dx)
        if (
            count
            * (z.shape[0] + 2 * len(ky) - 2)
            * (z.shape[1] + 2 * len(kx) - 2)
            > 24_000_000
        ):
            raise ValueError(
                "Spatial DEM ensemble exceeds padded FFT work budget."
            )
    rng = np.random.default_rng(options["seed"])
    baseline = derivatives(z, valid, dx, dy)["slope_map"]
    common = np.isfinite(baseline)
    baseline_mean = float(baseline[common].mean())
    means = []
    if grid is not None:
        mean_field = np.zeros(z.shape, np.float64)
        m2 = np.zeros(z.shape, np.float64)
    for i in range(count):
        check()
        if model == "gaussian_spatial":
            noise = correlated_noise(
                rng, z.shape, dx, dy, options["correlation_length_m"], sigma
            )
        else:
            noise = rng.normal(
                0, sigma, z.shape if model == "independent" else 1
            )
        slope = derivatives(z + noise, valid, dx, dy)["slope_map"]
        if not np.array_equal(np.isfinite(slope), common):
            raise ValueError(
                "Uncertainty realization changed derivative support."
            )
        means.append(float(slope[common].mean()))
        if grid is not None:
            delta = slope[common] - mean_field[common]
            mean_field[common] += delta / (i + 1)
            m2[common] += delta * (slope[common] - mean_field[common])
    low, high = np.quantile(means, [0.025, 0.975])
    sd = float(np.std(means, ddof=1))
    result = {
        "common_pixels": int(common.sum()),
        "baseline_slope_deg": baseline_mean,
        "realizations": means,
        "mean_slope_deg": float(np.mean(means)),
        "slope_sd_deg": sd,
        "slope_low_deg": float(low),
        "slope_high_deg": float(high),
        "mean_mc_standard_error_deg": sd / math.sqrt(count),
        "warning": "Seeded empirical 95% model coverage of AOI mean slope, conditional on assumed Gaussian DEM error. Not measured DEM accuracy or a confidence interval of the mean.",
    }

    if grid is not None:
        from .research_preview import make_preview

        bias = np.where(common, mean_field - baseline, np.nan)
        std = np.where(common, np.sqrt(np.maximum(m2, 0) / (count - 1)), np.nan)
        result["figure_fields"] = {
            "slope_error_mean": make_preview(
                bias, grid, "Mean slope departure from baseline", "degrees"
            ),
            "slope_error_sd": make_preview(
                std, grid, "Ensemble slope sample standard deviation", "degrees"
            ),
        }
    return result


def sensitivity(z, valid, dx, dy, options, check, *, grid=None):
    from .research_nature import _condition, _flow

    working, _ = _condition(z, valid, dx, dy, options["conditioning"], check)
    data = {}
    terminal_counts = {}
    for method in ("d8", "dinf", "mfd"):
        _, acc, terminal, mass = _flow(
            working, valid, dx, dy, method, options["mfd_exponent"], check
        )
        data[method] = acc[valid]
        terminal_counts[method] = int(terminal.sum())
    rows = []
    fields = {}
    from itertools import combinations

    for a, b in combinations(data, 2):
        left = data[a]
        right = data[b]
        la = np.log1p(left)
        lb = np.log1p(right)
        if grid is not None:
            from .research_preview import make_preview

            field = np.full(z.shape, np.nan)
            field[valid] = la - lb
            fields["routing_" + a + "_" + b] = make_preview(
                field,
                grid,
                a + " minus " + b + " log(1 + contributing cells)",
                "unitless",
            )
        ma = left >= options["stream_cells"]
        mb = right >= options["stream_cells"]
        union = int((ma | mb).sum())
        overlap = int((ma & mb).sum())
        rows.append(
            {
                "a": a,
                "b": b,
                "mean_absolute_log1p_difference": float(np.abs(la - lb).mean()),
                "threshold_union_cells": union,
                "threshold_intersection_cells": overlap,
                "threshold_iou": overlap / union if union else None,
            }
        )
    result = {
        "pairs": rows,
        "terminal_counts": terminal_counts,
        "maximum_log1p_difference": max(
            row["mean_absolute_log1p_difference"] for row in rows
        ),
        "warning": "Routing sensitivity on identical conditioned native cells. Thresholded contributing-area masks are not mapped rivers or flood extents; no independent reference.",
    }
    defined = [
        row["threshold_iou"] for row in rows if row["threshold_iou"] is not None
    ]
    if defined:
        result["minimum_threshold_iou"] = min(defined)
    if fields:
        result["figure_fields"] = fields
    return result
