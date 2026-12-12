"""Native-grid geomorphology and screening hydrology for approved research AOIs.

Reuses production terrain kernels, never derives precipitation, discharge or
flood probability from DEM accumulation. A clipped AOI is an open study
boundary: contributing area outside the window is unknown.
"""

import numpy as np
from orchestration.reproducibility import canonical_hash

from .research_nature_experiments import TOOLS as EXPERIMENTS

HAZARDS = {
    "hydrology_runoff_scenario",
    "hydrology_hand",
    "hydrology_diffusive_wave",
}
from .research_spatial_extensions import TERRAIN as EXTENSIONS

OPERATIONS = (
    {
        "terrain_morphology",
        "hydrology_conditioning",
        "hydrology_flow",
        "hydrology_network",
    }
    | EXPERIMENTS
    | HAZARDS
    | EXTENSIONS
)
MAX_CELLS = 250_000


class _Cancellation:
    """Bridge the queue's raising callback to terrain's Event contract."""

    def __init__(self, check):
        self.check = check

    def is_set(self):
        self.check()
        return False


def _condition(z, valid, dx, dy, method, check):
    from terrain.hydrology import condition_dem
    from terrain.scientific_kernels import breach_depressions

    if method == "none":
        return z, {}
    if method == "fill":
        return condition_dem(z, valid, _Cancellation(check))
    if method == "breach":
        return breach_depressions(z, valid, dx, dy, cancel=_Cancellation(check))
    raise ValueError("Unknown conditioning method.")


def _conditioning_receipt(method, meta, cell):
    if method == "fill":
        return {
            "conditioning_method": method,
            "conditioned_cells": meta["conditioned_cells"],
            "maximum_fill_depth_m": meta["maximum_fill_depth_m"],
            "total_fill_depth_m": meta["total_fill_depth_m"],
            "fill_volume_m3": meta["total_fill_depth_m"] * cell,
            "flat_routing_cells": meta["flat_routing_cells"],
        }
    if method == "breach":
        return {
            "conditioning_method": method,
            "breached_pits": meta["breached_pits"],
            "unresolved_pits": meta["unresolved_pits"],
            "breach_carved_cells": meta["breach_carved_cells"],
            "breach_maximum_cut_m": meta["breach_maximum_cut_m"],
            "breach_total_excavation_depth_m": meta[
                "breach_total_excavation_depth_m"
            ],
            "excavation_volume_m3": meta["breach_total_excavation_depth_m"]
            * cell,
        }
    return {"conditioning_method": "none"}


def _native(path, payload):
    from terrain.advanced import _window
    from geometry.research_grid import grid_cap

    cap = grid_cap(
        payload["operation"],
        payload["max_pixels"],
        payload.get("memory_mb", 128),
    )
    z, valid, covered, affine, crs, _, overlap = _window(
        path, payload["geometry"], 4096, max_cells=cap
    )
    n = int(valid.sum())
    m = int(covered.sum())
    # Bind all methods to identical actual native cells, mask and transform.
    support = canonical_hash(
        {
            "shape": list(z.shape),
            "affine": list(affine),
            "crs": str(crs),
            "mask": np.packbits(valid).tobytes().hex(),
        }
    )
    return (
        z,
        valid,
        affine,
        {
            "valid_pixels": n,
            "covered_pixels": m,
            "window_pixels": int(z.size),
            "cell_area_m2": abs(affine.a * affine.e),
            "source_overlap_pct": overlap,
            "valid_fraction": n / m,
            "support_sha256": support,
        },
    )


def _flow(z, valid, dx, dy, method, exponent, check):
    from terrain.professional import d8_flow, d8_directions
    from terrain.multiflow import mfd_accumulation
    from terrain.scientific_kernels import dinfinity_accumulation

    if method == "d8":
        dst, _, acc = d8_flow(z, valid, dx, dy, _Cancellation(check))
        terminal = valid & (dst < 0)
    elif method == "mfd":
        dst, _ = d8_directions(z, valid, dx, dy, _Cancellation(check))
        acc = mfd_accumulation(
            z, valid, dx, dy, exponent=exponent, cancel=_Cancellation(check)
        )
        terminal = valid & (dst < 0)
    elif method == "dinf":
        acc, angles = dinfinity_accumulation(
            z, valid, dx, dy, cancel=_Cancellation(check)
        )
        terminal = valid & ~np.isfinite(angles)
        dst = None
    else:
        raise ValueError("Unknown flow routing method.")
    values = acc[valid]
    n = int(valid.sum())
    if (
        not np.isfinite(values).all()
        or np.any(values < 1 - 1e-9)
        or np.any(values > n + 1e-7)
    ):
        raise ValueError("Invalid contributing-area grid.")
    mass = float(acc[terminal].sum())
    if not terminal.any() or abs(mass - n) > max(1e-7, n * 1e-9):
        raise ValueError(
            "Flow contribution is not conserved at terminal cells."
        )
    return dst, acc, terminal, mass


def execute(path, payload, check):
    from terrain.professional import derivatives

    operation = payload["operation"]
    options = payload["options"]
    if operation == "terrain_multiscale":
        from .research_streaming import multiscale

        return multiscale(path, payload, check)
    if operation == "terrain_morphology":
        from .research_streaming import morphology

        return morphology(path, payload, check)
    z, valid, affine, result = _native(path, payload)
    dx, dy = abs(affine.a), abs(affine.e)
    n = result["valid_pixels"]
    cell = result["cell_area_m2"]
    import rasterio
    from .research_preview import make_preview

    with rasterio.open(path) as src:
        grid = {
            "shape": list(z.shape),
            "affine": list(affine),
            "crs": str(src.crs),
        }
    check()
    if operation in EXTENSIONS:
        from .research_spatial_extensions import surface, horizon

        if operation == "terrain_surface_geometry":
            result.update(surface(z, valid, dx, dy, grid, check))
        else:
            result.update(
                horizon(z, valid, dx, dy, grid, options["radius_cells"], check)
            )
    elif operation == "hydrology_diffusive_wave":
        from .research_hydrodynamics import simulate

        result.update(simulate(z, valid, dx, dy, options, check, grid=grid))
    elif operation in HAZARDS:
        from .research_hazards import execute as hazard

        result.update(
            hazard(operation, z, valid, dx, dy, options, check, grid=grid)
        )
    elif operation in EXPERIMENTS:
        from .research_nature_experiments import multiscale, uncertainty, sensitivity

        if operation == "terrain_multiscale":
            result.update(
                multiscale(z, valid, dx, dy, options, _Cancellation(check))
            )
        elif operation == "terrain_uncertainty":
            result.update(
                uncertainty(z, valid, dx, dy, options, check, grid=grid)
            )
        else:
            result.update(
                sensitivity(z, valid, dx, dy, options, check, grid=grid)
            )
    elif operation == "terrain_morphology":
        d = derivatives(z, valid, dx, dy, options["gradient_method"])
        slope = d["slope_map"]
        good = np.isfinite(slope)
        result["preview"] = make_preview(slope, grid, "Slope", "degrees")
        aspect = d["aspect_map"]
        directional = np.isfinite(aspect)
        from .research_figures import capture_morphology

        result["figure_data"] = capture_morphology(
            z, valid, slope, aspect, grid
        )
        a = np.deg2rad(aspect[directional])
        resultant = (
            float(np.hypot(np.sin(a).mean(), np.cos(a).mean()))
            if a.size
            else 0.0
        )
        result.update(
            gradient_pixels=int(good.sum()),
            directional_pixels=int(directional.sum()),
            mean_slope_deg=min(
                float(slope[good].max()),
                float(slope[good].astype(np.float64).mean()),
            ),
            maximum_slope_deg=float(slope[good].max()),
            mean_tri_m=float(d["tri"][good].mean()),
            mean_tpi_m=float(d["tpi"][good].mean()),
            mean_laplacian_per_m=float(d["curvature"][good].mean()),
            aspect_resultant=min(1.0, resultant),
        )
        if resultant > 1e-12:
            result["circular_mean_aspect_deg"] = float(
                np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) % 360
            )
        result["warning"] = (
            "Native complete 3x3 neighborhoods only; circular aspect excludes flats; curvature is the elevation Laplacian, not a survey accuracy estimate."
        )
    elif operation == "hydrology_conditioning":
        from terrain.professional import d8_directions

        original, _ = d8_directions(z, valid, dx, dy, _Cancellation(check))
        working, meta = _condition(
            z, valid, dx, dy, options["conditioning"], check
        )
        after, _ = d8_directions(working, valid, dx, dy, _Cancellation(check))
        result.update(
            before_terminal_cells=int((valid & (original < 0)).sum()),
            after_terminal_cells=int((valid & (after < 0)).sum()),
            conditioning_metrics=meta,
        )
        result.update(
            _conditioning_receipt(options["conditioning"], meta, cell)
        )
        result["figure_fields"] = {
            "conditioning_delta": make_preview(
                np.where(valid, working - z, np.nan),
                grid,
                "Conditioned minus original elevation",
                "m",
            ),
            "terminal_before": make_preview(
                np.where(valid, (original < 0).astype(float), np.nan),
                grid,
                "Original terminal cells",
                "class",
            ),
            "terminal_after": make_preview(
                np.where(valid, (after < 0).astype(float), np.nan),
                grid,
                "Conditioned terminal cells",
                "class",
            ),
        }
        result["warning"] = (
            "Terminal cells include valid open boundaries, flats and unresolved sinks; fewer terminal cells is not proof of a correct hydrological surface. Numerical flat adjustments are not physical earthwork."
        )
    else:
        working, meta = _condition(
            z, valid, dx, dy, options["conditioning"], check
        )
        method = options.get("routing", "d8")
        dst, acc, terminal, mass = _flow(
            working,
            valid,
            dx,
            dy,
            method,
            options.get("mfd_exponent", 1.1),
            check,
        )
        result["preview"] = make_preview(
            np.where(valid, acc * cell, np.nan), grid, "Contributing area", "m²"
        )
        maximum = float(acc[valid].max())
        result.update(
            routing=method,
            terminal_cells=int(terminal.sum()),
            terminal_contribution_cells=mass,
            conservation_error_cells=abs(mass - n),
            maximum_contributing_cells=maximum,
            maximum_contributing_area_m2=maximum * cell,
            mean_contributing_cells=float(acc[valid].mean()),
            conditioning_metrics=meta,
        )
        result.update(
            _conditioning_receipt(options["conditioning"], meta, cell)
        )
        if operation == "hydrology_network":
            from terrain.multiflow import strahler_orders, shreve_magnitudes

            channel = valid & (acc >= options["stream_cells"])
            flat = dst.ravel()
            mask = channel.ravel()
            edges = np.flatnonzero(mask & (flat >= 0))
            edges = edges[mask[flat[edges]]]
            widths = z.shape[1]
            length = float(
                np.hypot(
                    (edges // widths - flat[edges] // widths) * dy,
                    (edges % widths - flat[edges] % widths) * dx,
                ).sum()
            )
            channels = int(channel.sum())
            order = 0
            order_map = np.where(valid, 0.0, np.nan)
            if channels:
                fn = (
                    strahler_orders
                    if options["order_scheme"] == "strahler"
                    else shreve_magnitudes
                )
                ordered = fn(dst, channel, _Cancellation(check))
                order = int(np.nanmax(ordered))
                order_map[channel] = ordered[channel]
            result["figure_fields"] = {
                "stream_order": make_preview(
                    order_map,
                    grid,
                    options["order_scheme"].capitalize()
                    + " stream order (0 = nonchannel)",
                    "order",
                )
            }
            from .research_atlas_routing import capture

            directions = capture(dst, valid, edges)
            result["figure_fields"]["channel_direction"] = make_preview(
                directions,
                grid,
                "D8 channel receiver offset code (0 = no edge)",
                "code",
            )
            # The dominant terminal is chosen deterministically from the
            # actual raster, not invented by the language model.
            terminals = np.flatnonzero(terminal.ravel())
            outlet = int(terminals[np.argmax(acc.ravel()[terminals])])
            from terrain.advanced import _watershed

            basin = _watershed(
                working,
                valid,
                divmod(outlet, widths),
                affine,
                _Cancellation(check),
            )
            result["preview"] = make_preview(
                np.where(valid, basin.astype(float), np.nan),
                grid,
                "Dominant basin membership fraction",
                "fraction",
            )
            basin_cells = int(basin.sum())
            if basin_cells != int(acc.ravel()[outlet]):
                raise ValueError(
                    "Reverse watershed traversal differs from D8 accumulation."
                )
            result.update(
                channel_cells=channels,
                channel_edges=int(len(edges)),
                channel_length_m=length,
                drainage_density_m_per_km2=length / (n * cell / 1e6),
                maximum_channel_order=order,
                dominant_basin_cells=basin_cells,
                dominant_basin_area_m2=basin_cells * cell,
                dominant_basin_fraction=basin_cells / n,
            )
        result["warning"] = (
            "DEM-derived contributing area within the selected native grid only; unknown upstream flow outside AOI, precipitation, infiltration and hydraulic dynamics are not evaluated. Channels and dominant D8 basin are screening estimates, not surveyed rivers or flood predictions."
        )
    check()
    return result
