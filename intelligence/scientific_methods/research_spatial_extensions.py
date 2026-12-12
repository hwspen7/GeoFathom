"""Bounded native physical and statistical fields, retaining explicit support."""

import math
import numpy as np
from .research_preview import make_preview, native_preview_values

TERRAIN = {"terrain_surface_geometry", "terrain_horizon"}
RASTER = {"raster_variogram", "raster_temporal_persistence"}
DIRECTIONS = (
    ("north", -1, 0),
    ("northeast", -1, 1),
    ("east", 0, 1),
    ("southeast", 1, 1),
    ("south", 1, 0),
    ("southwest", 1, -1),
    ("west", 0, -1),
    ("northwest", -1, -1),
)
AXES = DIRECTIONS[:3] + (DIRECTIONS[-1],)


def fields(items, g):
    return {
        k: make_preview(a, g, q, u)
        for k, (a, q, u) in items.items()
        if np.isfinite(a).any()
    }


def surface(z, valid, dx, dy, grid, check):
    check()
    a = np.where(valid, z, np.nan).astype(float)
    ul, ur, ll, lr = a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:]
    good = np.isfinite(ul) & np.isfinite(ur) & np.isfinite(ll) & np.isfinite(lr)
    if not good.any():
        raise ValueError("No complete four-center surface patches")

    def tri(e, n):
        return 0.5 * dx * dy * np.sqrt(1 + (e / dx) ** 2 + (n / dy) ** 2)

    top = ur - ul
    bottom = lr - ll
    left = ul - ll
    right = ur - lr
    first = tri(top, right) + tri(bottom, left)
    second = tri(top, left) + tri(bottom, right)
    area = np.where(good, (first + second) * 0.5, np.nan)
    ratio = area / (dx * dy)
    diff = np.where(good, np.abs(first - second), np.nan)
    twist = np.where(good, np.abs(ul + lr - ur - ll), np.nan)
    g = {**grid, "shape": list(area.shape), "affine": list(grid["affine"])}
    g["affine"][2] += dx * 0.5
    g["affine"][5] -= dy * 0.5
    n = int(good.sum())
    plan = n * dx * dy
    total = float(np.nansum(area))
    if not math.isfinite(total) or total < plan - max(1e-9, plan * 1e-12):
        raise ValueError("Invalid surface area")
    return {
        "patch_count": n,
        "patch_plan_area_m2": plan,
        "surface_area_m2": total,
        "surface_to_plan_ratio": total / plan,
        "mean_diagonal_difference_m2": float(np.nanmean(diff)),
        "figure_fields": fields(
            {
                "surface_patch_area": (
                    area,
                    "Triangulated surface patch area",
                    "m²",
                ),
                "surface_area_ratio": (
                    ratio,
                    "Surface to projected area ratio",
                    "ratio",
                ),
                "surface_area_excess": (
                    area - dx * dy,
                    "Surface area excess",
                    "m²",
                ),
                "surface_diagonal_difference": (
                    diff,
                    "Triangulation diagonal disagreement",
                    "m²",
                ),
                "surface_twist": (twist, "Four-center nonplanarity", "m"),
            },
            g,
        ),
        "warning": "Average of both piecewise-planar native-center triangulations. Complete patches only, excluding missing neighbors and AOI edges; not surveyed surface area or subpixel terrain.",
    }


def horizon(z, valid, dx, dy, grid, radius, check):
    h, w = z.shape
    if (
        type(radius) is not int
        or not 1 <= radius <= 16
        or min(h, w) <= 2 * radius
        or h * w * radius * 8 > 100_000_000
    ):
        raise ValueError("Horizon support or work budget exceeded")
    a = np.where(valid, z, np.nan).astype(float)
    core = a[radius : h - radius, radius : w - radius]
    common = np.isfinite(core)
    angles = []
    azimuths = []
    for name, dr, dc in DIRECTIONS:
        maximum = np.zeros(core.shape)
        for k in range(1, radius + 1):
            check()
            v = a[
                radius + k * dr : h - radius + k * dr,
                radius + k * dc : w - radius + k * dc,
            ]
            common &= np.isfinite(v)
            maximum = np.maximum(
                maximum,
                np.degrees(
                    np.arctan2(v - core, k * math.hypot(dx * dc, dy * dr))
                ),
            )
        angles.append(maximum)
        azimuths.append(math.degrees(math.atan2(dc * dx, -dr * dy)) % 360)
    if not common.any():
        raise ValueError("No complete eight-ray horizon support")
    aa = np.asarray(angles)
    az = np.asarray(azimuths)
    gaps = np.diff(np.r_[az, az[0] + 360])
    weights = (gaps + np.roll(gaps, 1)) / 720.0
    sky = np.clip(
        np.sum(np.cos(np.radians(aa)) ** 2 * weights[:, None, None], axis=0),
        0,
        1,
    )

    def place(v):
        out = np.full(z.shape, np.nan)
        out[radius : h - radius, radius : w - radius] = np.where(
            common, v, np.nan
        )
        return out

    high = aa.max(axis=0)
    items = {
        "horizon_sky_view": (
            place(sky),
            "Finite-radius horizontal sky-view fraction",
            "fraction",
        ),
        "horizon_maximum": (
            place(high),
            "Maximum sampled horizon elevation",
            "degrees",
        ),
        "horizon_range": (
            place(np.ptp(aa, axis=0)),
            "Directional horizon elevation range",
            "degrees",
        ),
    }
    rows = []
    for i, (name, dr, dc) in enumerate(DIRECTIONS):
        items["horizon_" + name] = (
            place(aa[i]),
            name.capitalize() + " sampled horizon elevation",
            "degrees",
        )
        rows.append(
            {
                "direction": name,
                "azimuth_grid_deg": azimuths[i],
                "weight": float(weights[i]),
                "mean_horizon_deg": float(aa[i][common].mean()),
                "reach_m": radius * math.hypot(dx * dc, dy * dr),
            }
        )
    return {
        "radius_cells": radius,
        "horizon_pixels": int(common.sum()),
        "mean_sky_view_fraction": float(sky[common].mean()),
        "mean_maximum_horizon_deg": float(high[common].mean()),
        "horizon_directions": rows,
        "figure_fields": fields(items, grid),
        "warning": "Eight sampled grid rays with complete finite-radius support. Approximate horizontal sky-view only; terrain beyond radius, unsampled azimuths, atmospheric effects and solar irradiance are not evaluated.",
    }


def variogram(a, common, dx, dy, grid, unit, max_lag, check):
    if (
        type(max_lag) is not int
        or not 1 <= max_lag <= 32
        or a.size * max_lag * 4 > 32_000_000
    ):
        raise ValueError("Directional pair work budget exceeded")
    a = np.where(common, a, np.nan).astype(float)
    h, w = a.shape
    rows = []
    for name, dr, dc in AXES:
        for lag in range(1, max_lag + 1):
            check()
            r, c = dr * lag, dc * lag
            r0, r1 = max(0, -r), min(h, h - r)
            c0, c1 = max(0, -c), min(w, w - c)
            if r0 >= r1 or c0 >= c1:
                continue
            x, y = a[r0:r1, c0:c1], a[r0 + r : r1 + r, c0 + c : c1 + c]
            g = np.isfinite(x) & np.isfinite(y)
            if not g.any():
                continue
            gamma = float(np.mean((x[g] - y[g]) ** 2) * 0.5)
            if not math.isfinite(gamma):
                raise ValueError("Nonfinite semivariance")
            rows.append(
                {
                    "direction": name,
                    "lag_cells": lag,
                    "distance_m": lag * math.hypot(dx * dc, dy * dr),
                    "pairs": int(g.sum()),
                    "semivariance": gamma,
                }
            )
    one = [r for r in rows if r["lag_cells"] == 1]
    if not one:
        raise ValueError("No finite adjacent pairs")
    items = {}
    u = unit + " squared"
    if min(a.shape) >= 3:
        c = a[1:-1, 1:-1]
        e = a[1:-1, 2:]
        w = a[1:-1, :-2]
        n = a[:-2, 1:-1]
        s = a[2:, 1:-1]
        good = (
            np.isfinite(c)
            & np.isfinite(e)
            & np.isfinite(w)
            & np.isfinite(n)
            & np.isfinite(s)
        )
        east = ((e - c) ** 2 + (w - c) ** 2) / 4
        north = ((n - c) ** 2 + (s - c) ** 2) / 4

        def place(v):
            out = np.full(a.shape, np.nan)
            out[1:-1, 1:-1] = np.where(good, v, np.nan)
            return out

        items = {
            "variogram_local_east": (
                place(east),
                "Local east-west semivariance",
                u,
            ),
            "variogram_local_north": (
                place(north),
                "Local north-south semivariance",
                u,
            ),
            "variogram_local_mean": (
                place((east + north) / 2),
                "Local four-neighbor semivariance",
                u,
            ),
            "variogram_local_contrast": (
                place(east - north),
                "Local directional semivariance contrast",
                u,
            ),
        }
    return {
        "max_lag": max_lag,
        "variogram_rows": rows,
        "variogram_unit": u,
        "total_pairs": sum(r["pairs"] for r in rows),
        "lag_one_mean_semivariance": sum(
            r["semivariance"] * r["pairs"] for r in one
        )
        / sum(r["pairs"] for r in one),
        "figure_fields": fields(items, grid),
        "warning": "Exact empirical semivariance for native physical offsets. Pair counts are not independent samples; no fitted covariance or significance.",
    }


def persistence(stack, common, grid, times, threshold, direction, check):
    times = np.asarray(times, float)
    k = len(times)
    n = int(common.sum())
    if (
        k != stack.shape[0]
        or not 4 <= k <= 24
        or n == 0
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Invalid dated common support")
    if direction not in ("at_or_above", "at_or_below") or not math.isfinite(
        threshold
    ):
        raise ValueError("Invalid state definition")
    values = stack[:, common]
    state = (
        values >= threshold
        if direction == "at_or_above"
        else values <= threshold
    )
    count = state.sum(axis=0)
    transitions = np.count_nonzero(state[1:] != state[:-1], axis=0)
    starts = state[0].astype(int) + np.count_nonzero(
        state[1:] & ~state[:-1], axis=0
    )
    current = np.zeros(n, int)
    longest = current.copy()
    timeline = []
    matrix = np.zeros((2, 2), np.int64)
    for i in range(k):
        check()
        current = np.where(state[i], current + 1, 0)
        longest = np.maximum(current, longest)
        timeline.append(
            {"day": float(times[i]), "selected_pixels": int(state[i].sum())}
        )
        if i:
            matrix += np.bincount(
                state[i - 1].astype(int) * 2 + state[i], minlength=4
            ).reshape(2, 2)
    relative = times - times[0]
    ever = count > 0
    first = np.where(ever, relative[np.argmax(state, axis=0)], np.nan)
    last = np.where(
        ever, relative[k - 1 - np.argmax(state[::-1], axis=0)], np.nan
    )

    def place(v):
        a = np.full(common.shape, np.nan)
        a[common] = v
        return a

    items = {
        "persistence_occupancy": (
            place(count / k),
            "Fraction of acquisitions in selected state",
            "fraction",
        ),
        "persistence_transitions": (
            place(transitions),
            "Adjacent acquisition state transitions",
            "count",
        ),
        "persistence_longest": (
            place(longest),
            "Longest consecutive selected acquisitions",
            "count",
        ),
        "persistence_episodes": (
            place(starts),
            "Observed selected-state episodes",
            "count",
        ),
        "persistence_first": (
            place(first),
            "First observed selected acquisition since initial date",
            "days",
        ),
        "persistence_last": (
            place(last),
            "Last observed selected acquisition since initial date",
            "days",
        ),
    }
    return {
        "observations": k,
        "threshold": threshold,
        "direction": direction,
        "mean_observed_occupancy": float(count.mean() / k),
        "ever_selected_pixels": int(ever.sum()),
        "persistent_pixels": int((count == k).sum()),
        "total_state_transitions": int(transitions.sum()),
        "state_timeline": timeline,
        "state_transition_matrix": matrix.tolist(),
        "figure_fields": fields(items, grid),
        "warning": "Complete observed acquisition states only. Fractions and runs count acquisitions, not elapsed time; unobserved intervening transitions remain unknown.",
    }


def verify(tool, params, result, number, metrics, n, cell, cfg=None):
    arrays = {
        k: native_preview_values(p, n)
        for k, p in result["figure_fields"].items()
    }

    def match(key, expected, lo=None, hi=None):
        v = number(key, lo, hi)
        if not math.isclose(v, float(expected), rel_tol=1e-11, abs_tol=1e-9):
            raise ValueError("Scientific arithmetic differs: " + key)
        metrics[key] = v

    def same(mask, keys):
        if any(not np.array_equal(np.isfinite(arrays[k]), mask) for k in keys):
            raise ValueError("Native supports differ")

    if tool == "terrain_surface_geometry":
        a = arrays["surface_patch_area"]
        g = np.isfinite(a)
        count = int(g.sum())
        same(g, arrays)
        if (
            np.any(a[g] < cell * (1 - 1e-12))
            or not np.allclose(arrays["surface_area_ratio"][g], a[g] / cell)
            or not np.allclose(arrays["surface_area_excess"][g], a[g] - cell)
            or np.any(arrays["surface_diagonal_difference"][g] < 0)
        ):
            raise ValueError("Surface patch arithmetic differs")
        match("patch_count", count, 1, n)
        match("patch_plan_area_m2", count * cell, 0)
        match("surface_area_m2", a[g].sum(), 0)
        match("surface_to_plan_ratio", a[g].mean() / cell, 1 - 1e-12)
        match(
            "mean_diagonal_difference_m2",
            arrays["surface_diagonal_difference"][g].mean(),
            0,
        )
    elif tool == "terrain_horizon":
        if result["radius_cells"] != params["radius_cells"]:
            raise ValueError("Horizon radius differs")
        rows = result["horizon_directions"]
        sky = arrays["horizon_sky_view"]
        g = np.isfinite(sky)
        same(g, arrays)
        if [r["direction"] for r in rows] != [d[0] for d in DIRECTIONS]:
            raise ValueError("Horizon directions differ")
        v = np.stack([arrays["horizon_" + r["direction"]][g] for r in rows])
        weights = np.asarray([r["weight"] for r in rows])
        if (
            np.any(weights <= 0)
            or not math.isclose(weights.sum(), 1, abs_tol=1e-12)
            or np.any((v < 0) | (v > 90))
            or not np.allclose(sky[g], weights @ np.cos(np.radians(v)) ** 2)
            or not np.allclose(arrays["horizon_maximum"][g], v.max(axis=0))
            or not np.allclose(arrays["horizon_range"][g], np.ptp(v, axis=0))
        ):
            raise ValueError("Horizon evidence differs")
        for row, a in zip(rows, v):
            if not math.isclose(
                row["mean_horizon_deg"], float(a.mean()), abs_tol=1e-10
            ):
                raise ValueError("Horizon mean differs")
        match("horizon_pixels", int(g.sum()), 1, n)
        match("mean_sky_view_fraction", sky[g].mean(), 0, 1)
        match("mean_maximum_horizon_deg", v.max(axis=0).mean(), 0, 90)
    elif tool == "raster_variogram":
        rows = result["variogram_rows"]
        keys = set()
        if result["max_lag"] != params["max_lag"]:
            raise ValueError("Variogram lag differs")
        for r in rows:
            key = (r["direction"], r["lag_cells"])
            if (
                key in keys
                or key[0] not in {d[0] for d in AXES}
                or type(key[1]) is not int
                or not 1 <= key[1] <= params["max_lag"]
                or type(r["pairs"]) is not int
                or not 1 <= r["pairs"] <= n
                or not math.isfinite(r["distance_m"])
                or r["distance_m"] <= 0
                or not math.isfinite(r["semivariance"])
                or r["semivariance"] < 0
            ):
                raise ValueError("Invalid variogram pair ledger")
            keys.add(key)
        one = [r for r in rows if r["lag_cells"] == 1]
        if not one:
            raise ValueError("Missing adjacent pairs")
        match(
            "total_pairs",
            sum(r["pairs"] for r in rows),
            1,
            n * params["max_lag"] * 4,
        )
        match(
            "lag_one_mean_semivariance",
            sum(r["pairs"] * r["semivariance"] for r in one)
            / sum(r["pairs"] for r in one),
            0,
        )
        if arrays:
            e = arrays["variogram_local_east"]
            v = arrays["variogram_local_north"]
            g = np.isfinite(e)
            same(g, arrays)
            if (
                np.any(e[g] < 0)
                or np.any(v[g] < 0)
                or not np.allclose(
                    arrays["variogram_local_mean"][g], (e[g] + v[g]) / 2
                )
                or not np.allclose(
                    arrays["variogram_local_contrast"][g], e[g] - v[g]
                )
            ):
                raise ValueError("Local semivariance differs")
    elif tool == "raster_temporal_persistence":
        k = len(cfg["bands"])
        a = arrays["persistence_occupancy"]
        g = np.isfinite(a)
        v = a[g]
        same(
            g,
            (
                "persistence_transitions",
                "persistence_longest",
                "persistence_episodes",
            ),
        )
        t = arrays["persistence_transitions"][g]
        longest = arrays["persistence_longest"][g]
        episodes = arrays["persistence_episodes"][g]
        if (
            len(v) != n
            or result["observations"] != k
            or result["threshold"] != params["threshold"]
            or result["direction"] != params["direction"]
            or np.any((v < 0) | (v > 1))
            or not np.allclose(v * k, np.rint(v * k))
            or np.any((t < 0) | (t > k - 1) | (t != np.floor(t)))
            or np.any(
                (longest < 0)
                | (longest > v * k + 1e-10)
                | (longest != np.floor(longest))
            )
            or np.any(
                (episodes < 0)
                | (episodes > v * k + 1e-10)
                | (episodes != np.floor(episodes))
            )
        ):
            raise ValueError("Persistence evidence differs")
        rows = result["state_timeline"]
        mat = np.asarray(result["state_transition_matrix"])
        if (
            len(rows) != k
            or [r["day"] for r in rows] != cfg["times_days"]
            or any(
                type(r["selected_pixels"]) is not int
                or not 0 <= r["selected_pixels"] <= n
                for r in rows
            )
            or mat.shape != (2, 2)
            or not np.issubdtype(mat.dtype, np.integer)
            or (mat < 0).any()
            or mat.sum() != n * (k - 1)
            or not math.isclose(
                sum(r["selected_pixels"] for r in rows),
                float(v.sum() * k),
                abs_tol=1e-7,
            )
            or mat[0, 1] + mat[1, 0] != t.sum()
        ):
            raise ValueError("Temporal state accounting differs")
        match("mean_observed_occupancy", v.mean(), 0, 1)
        match("ever_selected_pixels", np.count_nonzero(v > 0), 0, n)
        match("persistent_pixels", np.count_nonzero(v == 1), 0, n)
        match("total_state_transitions", t.sum(), 0, n * (k - 1))
    else:
        raise ValueError("Unknown spatial extension")
    return metrics
