"""Bounded conservative 2-D diffusive-wave screening.

Finite-volume face fluxes follow the water-surface gradient, Manning
friction and a donor-volume positivity limiter. Closed AOI and NoData
faces are impermeable. No momentum/inertial terms, downstream stage,
sewers, infiltration feedback, or calibrated event forecast.
"""

import math
import numpy as np


def distributed_depth(rain, cn):
    if (
        not np.isfinite(rain).all()
        or not np.isfinite(cn).all()
        or np.any((rain < 0) | (rain > 2000) | (cn < 1) | (cn > 100))
    ):
        raise ValueError("Rainfall must be 0–2000 mm and curve number 1–100.")
    storage = 25400 / cn - 254
    excess = np.maximum(rain - 0.2 * storage, 0)
    return np.divide(
        excess**2,
        excess + storage,
        out=np.zeros_like(rain, dtype=float),
        where=excess > 0,
    )


def simulate(z, valid, dx, dy, opts, check, *, grid=None):
    from .research_hazards import curve_number_depth

    duration = opts["duration_s"]
    steps = opts["steps"]
    dt = duration / steps
    if z.size * steps * 3 > 12_000_000:
        raise ValueError(
            "Diffusive-wave native cell-step work budget exceeded."
        )
    rain = opts["rainfall_mm"]
    depth = curve_number_depth(rain, opts["curve_number"]) / 1000
    timing = opts.get('runoff_timing', 'uniform_effective')
    weights = np.asarray(opts.get('rainfall_weights') or [1.0], float)
    if (
        timing not in ('uniform_effective', 'cumulative_scs')
        or weights.ndim != 1
        or not 1 <= len(weights) <= 48
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or weights.sum() <= 0
    ):
        raise ValueError('Invalid approved storm timing.')
    if (
        timing == 'uniform_effective'
        and opts.get('rainfall_weights') is not None
    ):
        raise ValueError(
            'Temporal rainfall weights require cumulative SCS timing.'
        )
    breaks = np.linspace(0, duration, len(weights) + 1)
    cumulative = np.r_[0.0, np.cumsum(weights) / weights.sum()]

    def runoff_at(t):
        return (
            depth * t / duration
            if timing == 'uniform_effective'
            else curve_number_depth(
                rain * float(np.interp(t, breaks, cumulative)),
                opts['curve_number'],
            )
            / 1000
        )

    cell = dx * dy
    n = int(valid.sum())
    rough = opts["manning_n"]
    bed = np.where(valid, z, 0.0)
    east = valid[:, :-1] & valid[:, 1:]
    south = valid[:-1, :] & valid[1:, :]

    def solve(count, record=False):
        h = np.zeros_like(bed, dtype=float)
        delta_t = duration / count
        limited = 0
        peak = 0.0
        ledger = []
        previous = 0.0
        for j in range(count):
            if j % 8 == 0:
                check()
            time_s = duration if j == count - 1 else (j + 1) * delta_t
            total = runoff_at(time_s)
            increment = total - previous
            if increment < -1e-14:
                raise ValueError('Cumulative runoff cannot decrease.')
            h[valid] += max(increment, 0.0)
            previous = total
            eta = bed + h

            def flux(a, b, za, zb, distance, width, mask):
                slope = (a - b) / distance
                # Water above the shared bed sill on the higher-stage side.
                depth_face = np.maximum(
                    np.maximum(a, b) - np.maximum(za, zb), 0.0
                )
                return np.where(
                    mask,
                    np.sign(slope)
                    * width
                    / rough
                    * depth_face ** (5 / 3)
                    * np.sqrt(np.abs(slope)),
                    0.0,
                )

            qx = flux(
                eta[:, :-1], eta[:, 1:], bed[:, :-1], bed[:, 1:], dx, dy, east
            )
            qy = flux(
                eta[:-1, :], eta[1:, :], bed[:-1, :], bed[1:, :], dy, dx, south
            )
            outgoing = np.zeros_like(h)
            outgoing[:, :-1] += np.maximum(qx, 0)
            outgoing[:, 1:] += np.maximum(-qx, 0)
            outgoing[:-1, :] += np.maximum(qy, 0)
            outgoing[1:, :] += np.maximum(-qy, 0)
            # Cap donor exports before updating shared antisymmetric flux.
            factor = np.minimum(
                1.0,
                np.divide(
                    h * cell,
                    delta_t * outgoing,
                    out=np.ones_like(h),
                    where=outgoing > 0,
                ),
            )
            limited += int(np.count_nonzero(valid & (factor < 1 - 1e-12)))
            qx *= np.where(qx >= 0, factor[:, :-1], factor[:, 1:])
            qy *= np.where(qy >= 0, factor[:-1, :], factor[1:, :])
            change = np.zeros_like(h)
            change[:, :-1] -= qx
            change[:, 1:] += qx
            change[:-1, :] -= qy
            change[1:, :] += qy
            h += change * (delta_t / cell)
            if not np.isfinite(h).all() or h.min() < -1e-10:
                raise ValueError("Invalid numerical water depth.")
            # Only floating point noise may be clipped.
            h = np.maximum(h, 0.0)
            peak = max(peak, float(h.max()))
            if record and (
                j % max(1, math.ceil(count / 200)) == 0 or j == count - 1
            ):
                stored = float(h[valid].sum() * cell)
                expected_now = total * n * cell
                if abs(stored - expected_now) > max(1e-8, expected_now * 1e-9):
                    raise ValueError(
                        'Temporal water-budget conservation failed.'
                    )
                ledger.append(
                    dict(
                        time_s=time_s,
                        cumulative_runoff_mm=total * 1000,
                        stored_volume_m3=stored,
                        input_volume_m3=expected_now,
                        maximum_depth_m=float(h.max()),
                    )
                )
        volume = float(h[valid].sum() * cell)
        expected = depth * n * cell
        if abs(volume - expected) > max(1e-8, expected * 1e-9):
            raise ValueError("Closed-domain flood mass conservation failed.")
        return h, volume, limited, peak, ledger

    coarse, _, _, _, _ = solve(steps)
    fine, volume, limited, peak, ledger = solve(2 * steps, record=True)
    error = float(np.mean(np.abs(fine[valid] - coarse[valid])))
    wet = int((valid & (fine >= opts["wet_threshold_m"])).sum())
    expected = depth * n * cell
    result = {
        "runoff_timing": timing,
        "rainfall_weights": weights.tolist(),
        "water_budget_timeseries": ledger,
        "generated_volume_m3": expected,
        "stored_volume_m3": volume,
        "mass_residual_m3": abs(expected - volume),
        "maximum_final_depth_m": float(fine.max()),
        "peak_depth_m": peak,
        "mean_final_depth_m": float(fine[valid].mean()),
        "wet_pixels": wet,
        "wet_area_m2": wet * cell,
        "refinement_mean_absolute_depth_m": error,
        "fine_steps": 2 * steps,
        "limited_cell_steps": limited,
        "refinement_target_met": int(error <= opts["refinement_tolerance_m"]),
        "warning": "Closed-domain 2-D diffusive-wave screening with explicit uniform-effective or cumulative-SCS storm timing, Manning flux and positivity limiter. Coarse/fine agreement is numerical sensitivity, not proof of convergence or flood accuracy; no inertia, external inflow, outlet stage, sewer or observed event calibration.",
    }
    if grid is not None:
        from .research_preview import make_preview

        result["preview"] = make_preview(
            np.where(valid, fine, np.nan),
            grid,
            "Scenario final water depth",
            "m",
        )
    return result
