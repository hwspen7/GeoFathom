"""Native-grid metadata preflight; runtime still validates actual pixel support."""

from imagery.store import image_file


def native_grid(asset, area, cap, *, dem=False, side=None):
    import rasterio
    from rasterio.features import geometry_window
    from rasterio.warp import transform_geom
    from terrain.engine import _check_dem
    from terrain.projection import grid_scale_error_percent

    with rasterio.open(image_file(asset["id"])) as src:
        if dem:
            _check_dem(src)
        else:
            if (
                not src.crs
                or not src.crs.is_projected
                or src.crs.linear_units.lower()
                not in ("metre", "meter", "metres", "meters")
            ):
                raise ValueError("Choose a projected metric raster.")
            if (
                abs(src.transform.b) > 1e-9
                or abs(src.transform.d) > 1e-9
                or src.transform.a <= 0
                or src.transform.e >= 0
            ):
                raise ValueError("Choose a north-up raster.")
            grid_scale_error_percent(src)
        geom = transform_geom("EPSG:4326", src.crs, area)
        try:
            window = geometry_window(src, [geom])
        except rasterio.errors.WindowError as error:
            raise ValueError(
                "No native raster window intersects the AOI."
            ) from error
        width, height = int(window.width), int(window.height)
        if (
            width < 1
            or height < 1
            or width * height > cap
            or (
                side is not None
                and (min(width, height) < 2 or max(width, height) > side)
            )
        ):
            raise ValueError(
                f"Native AOI window {width} × {height} exceeds the supported grid or {cap:,} pixel budget; reduce AOI or choose a coarser compatible raster."
            )
        affine = src.window_transform(window)
        return {
            "shape": [height, width],
            "affine": list(affine),
            "crs": str(src.crs),
            "window_pixels": width * height,
            "resolution_m": [abs(affine.a), abs(affine.e)],
            "pixel_budget": cap,
        }


def check(plan, frozen):
    from .research_raster import MODES, PAIRED
    from .research_nature import OPERATIONS, MAX_CELLS

    assets = frozen["assets"]
    area = frozen["area"]
    maximum = frozen["max_pixels"]
    memory = frozen["memory_mb"]
    cache = {}
    rows = []

    def grid(role, cap, dem=False, side=None):
        key = (role, cap, dem, side)
        if key not in cache:
            cache[key] = native_grid(
                assets[role], area, cap, dem=dem, side=side
            )
        return cache[key]

    for step in plan.steps:
        tool = step.tool
        roles = []
        grids = []
        if tool == "terrain_multiscale":
            from geometry.research_grid import MAX_RESEARCH_CELLS, plan_tiles

            roles = ["dem"]
            grids = [dict(grid("dem", min(MAX_RESEARCH_CELLS, maximum), True))]
            h, w = grids[0]["shape"]
            radius = max(step.params["radii"])
            if min(h, w) < 2 * radius + 1:
                raise ValueError(
                    "Insufficient native multiscale neighborhoods."
                )
            tiles = plan_tiles(w, h, radius, memory)
            grids[0]["execution_layout"] = {
                "mode": "native_halo",
                "core_side": tiles.side,
                "halo_cells": radius,
                "tiles": tiles.count,
                "max_read_cells": tiles.read_cells,
                "resampling": "none",
            }
        elif tool == "terrain_morphology":
            from geometry.research_grid import grid_cap, plan_tiles

            roles = ["dem"]
            grids = [dict(grid("dem", grid_cap(tool, maximum, memory), True))]
            h, w = grids[0]["shape"]
            if min(h, w) < 3:
                raise ValueError(
                    "Insufficient native morphology neighborhoods."
                )
            tiles = plan_tiles(w, h, 1, memory)
            grids[0]["execution_layout"] = {
                "mode": "native_halo",
                "core_side": tiles.side,
                "halo_cells": 1,
                "tiles": tiles.count,
                "max_read_cells": tiles.read_cells,
                "resampling": "none",
            }
        elif tool in OPERATIONS:
            from geometry.research_grid import grid_cap

            roles = ["dem"]
            grids = [grid("dem", grid_cap(tool, maximum, memory), True, 4096)]
            cells = grids[0]["window_pixels"]
            if (
                tool == "terrain_uncertainty"
                and cells * step.params["samples"] > 8_000_000
            ):
                raise ValueError(
                    "DEM uncertainty ensemble exceeds the approved work budget."
                )
            if (
                tool == "hydrology_diffusive_wave"
                and cells * step.params["steps"] * 3 > 12_000_000
            ):
                raise ValueError(
                    "Diffusive-wave cell-step work budget exceeded."
                )
        elif tool in ("optical_profile", "optical_change"):
            from geometry.research_grid import grid_cap

            cap = grid_cap(tool, maximum, memory)
            roles = ["image"] + (
                ["after_image"] if tool == "optical_change" else []
            )
            grids = [grid(role, cap) for role in roles]
        elif tool in (
            "terrain_optical_association",
            "landcover_classification",
        ):
            cap = min(125000, maximum, memory * 1024**2 // 512)
            roles = [
                "image",
                "dem"
                if tool == "terrain_optical_association"
                else "after_image",
            ]
            grids = [grid(role, cap, role == "dem") for role in roles]
            if min(grids[0]["shape"]) < 3:
                raise ValueError(
                    "Cross-domain analysis needs a nontrivial native grid."
                )
        elif tool in MODES:
            bands = len(frozen["raster_config"]["bands"])
            cap = min(250000, maximum, memory * 1024**2 // max(256, bands * 64))
            roles = ["image"] + (["after_image"] if tool in PAIRED else [])
            grids = [grid(role, cap) for role in roles]
        elif tool in (
            "terrain_summary",
            "terrain_sensitivity",
            "terrain_autocorrelation",
        ):
            import rasterio
            from terrain.engine import _check_dem

            with rasterio.open(image_file(assets["dem"]["id"])) as src:
                _check_dem(src)
        if len(grids) > 1 and any(
            any(g[k] != grids[0][k] for k in ("shape", "affine", "crs"))
            for g in grids[1:]
        ):
            raise ValueError(
                "Selected "
                + "/".join(roles)
                + " sources require exactly aligned native AOI grids; align them explicitly before analysis."
            )
        if grids:
            rows.append(
                {"step": step.id, "tool": tool, "roles": roles, **grids[0]}
            )
    return rows
