"""Explicitly assumed event runoff and drainage-relative terrain screening.

Neither calculation is a hydraulic inundation model or an event forecast.
"""

import numpy as np


def curve_number_depth(rainfall_mm, curve_number):
    storage = 25400 / curve_number - 254
    excess = max(0.0, rainfall_mm - 0.2 * storage)
    return excess**2 / (excess + storage) if excess > 0 else 0.0


def execute(operation, z, valid, dx, dy, options, check, *, grid=None):
    from .research_nature import _condition, _flow

    working, _ = _condition(z, valid, dx, dy, options["conditioning"], check)
    dst, acc, terminal, mass = _flow(working, valid, dx, dy, "d8", 1.1, check)
    n = int(valid.sum())
    cell = dx * dy
    if operation == "hydrology_runoff_scenario":
        p = options["rainfall_mm"]
        depth = curve_number_depth(p, options["curve_number"])
        volume = depth / 1000 * cell * n
        at_terminals = depth / 1000 * cell * mass
        result = {
            "rainfall_volume_m3": p / 1000 * cell * n,
            "runoff_depth_mm": depth,
            "generated_runoff_volume_m3": volume,
            "terminal_runoff_volume_m3": at_terminals,
            "runoff_volume_residual_m3": abs(volume - at_terminals),
            "runoff_fraction": depth / p if p > 0 else 0.0,
            "terminal_cells": int(terminal.sum()),
            "warning": "Uniform event rainfall and assumed NRCS curve number, initial abstraction 0.2S; no observed precipitation or soil calibration. D8 local contributing-volume accounting, no travel time, discharge, infiltration dynamics, storage routing or hydraulic flood depth.",
        }
        if grid is not None:
            from .research_preview import make_preview

            result["figure_fields"] = {
                "contributing_volume": make_preview(
                    np.where(valid, acc * depth / 1000 * cell, np.nan),
                    grid,
                    "Contributing event runoff volume",
                    "m³",
                )
            }
        return result
    channel = valid & (acc >= options["stream_cells"])
    if not channel.any():
        raise ValueError(
            "No channel cells meet the approved contributing-area threshold."
        )
    # Follow the strict downhill receiver DAG, lowest elevations first.
    # Only cells whose routed path reaches a thresholded channel are supported.
    flat = dst.ravel()
    heights = working.ravel()
    valid_ids = np.flatnonzero(valid.ravel())
    ordered = valid_ids[np.argsort(heights[valid_ids], kind="stable")]
    target = np.full(z.size, -1, np.int64)
    target[channel.ravel()] = np.flatnonzero(channel.ravel())
    for j, idx in enumerate(ordered):
        if j % 2048 == 0:
            check()
        if target[idx] >= 0:
            continue
        to = flat[idx]
        if to >= 0:
            target[idx] = target[to]
    good = target >= 0
    hand = heights[good] - heights[target[good]]
    if not np.isfinite(hand).all() or np.any(hand < 0):
        raise ValueError("Invalid drainage-relative height.")
    low = int((hand <= options["height_threshold_m"]).sum())
    supported = int(good.sum())
    result = {
        "channel_cells": int(channel.sum()),
        "supported_pixels": supported,
        "unsupported_pixels": n - supported,
        "height_mean_m": float(hand.mean()),
        "height_p95_m": float(np.quantile(hand, 0.95)),
        "low_relative_height_pixels": low,
        "low_relative_height_area_m2": low * cell,
        "low_relative_height_fraction": low / supported,
        "warning": "Height above first downstream thresholded channel on the same conditioned DEM (HAND-style screening); unsupported routes excluded. Low relative height is not inundation depth, flood probability or an emergency warning.",
    }
    if grid is not None:
        from .research_preview import make_preview

        surface = np.full(z.size, np.nan)
        surface[good] = hand
        result["preview"] = make_preview(
            surface.reshape(z.shape), grid, "Height above drainage", "m"
        )
    return result
