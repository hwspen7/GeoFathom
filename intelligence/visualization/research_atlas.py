"""Evidence-bound scientific cartography: native fields, exact local support,
multi-panel maps, physical gradients and explicitly sampled 3D views."""

import hashlib
import math
import numpy as np
from . import research_figure_style as style
from .research_atlas_catalog import ATLAS, FIELDS, OPERATORS
from .research_atlas_local import local_structure, robust_local_departure


class SpatialSupportError(ValueError):
    """A specific spatial product has no scientifically supported cells."""


def _grid(grid, values):
    from pyproj import CRS

    a = grid["affine"]
    h, w = grid["shape"]
    if (
        values.shape != (h, w)
        or h <= 0
        or w <= 0
        or len(a) != 9
        or not np.isfinite(a).all()
        or a[1] != 0
        or a[3] != 0
        or a[0] <= 0
        or a[4] >= 0
        or tuple(a[6:]) != (0.0, 0.0, 1.0)
    ):
        raise ValueError("Atlas requires aligned north-up native evidence")
    crs = CRS.from_user_input(grid["crs"])
    if not crs.is_projected or any(
        abs(x.unit_conversion_factor - 1) > 1e-9 for x in crs.axis_info[:2]
    ):
        raise ValueError("Atlas spatial analyses require projected metre grids")
    if not np.isfinite(values).any():
        raise SpatialSupportError("No supported spatial cells")
    return float(a[0]), float(-a[4])


def _digest(values):
    a = np.asarray(values, dtype="<f8")
    # Normalize all NaN payloads before hashing display-derived fields.
    a = np.where(np.isfinite(a), a, np.nan).astype("<f8", copy=False)
    return hashlib.sha256(a.tobytes(order="C")).hexdigest()


def _terrain(result, metrics, document, step, cache):
    from .research_figures import _native

    if "terrain_base" not in cache:
        z, slope, _, grid = _native(result, metrics)
        approved = next(x for x in document["plan"]["steps"] if x["id"] == step)
        method = approved.get("params", {}).get("gradient_method", "horn")
        if method not in ("horn", "zevenbergen_thorne"):
            raise ValueError("Unknown approved slope method")
        cache["terrain_base"] = (z, slope, grid, method)
    return cache["terrain_base"]


def _terrain_field(name, result, metrics, document, step, cache):
    z, slope, grid, method = _terrain(result, metrics, document, step, cache)
    if name == "elevation":
        return z, grid
    if name == "slope":
        return slope, grid
    if name in cache:
        return cache[name], grid
    from terrain.professional import derivatives

    dx, dy = _grid(grid, z)
    h, w = z.shape
    out = np.full(z.shape, np.nan)
    for y in range(0, h, 256):
        for x in range(0, w, 256):
            y1, x1 = min(y + 256, h), min(x + 256, w)
            a, b = max(0, y - 1), max(0, x - 1)
            c, d = min(h, y1 + 1), min(w, x1 + 1)
            tile = z[a:c, b:d]
            valid = np.isfinite(tile)
            if (
                min(tile.shape) < 3
                or not np.lib.stride_tricks.sliding_window_view(valid, (3, 3))
                .all(axis=(-1, -2))
                .any()
            ):
                continue
            derived = derivatives(tile, valid, dx, dy, method)
            crop = (slice(y - a, y1 - a), slice(x - b, x1 - b))
            if not np.allclose(
                derived["slope_map"][crop],
                slope[y:y1, x:x1],
                equal_nan=True,
                rtol=1e-6,
                atol=1e-7,
            ):
                raise ValueError(
                    "Atlas derivative support differs from verified slope"
                )
            value = derived["south" if name == "north" else name][crop]
            out[y:y1, x:x1] = -value if name == "north" else value
    # Recomputed fields are deterministic functions of verified source pixels.
    for field, key in (
        ("tri", "mean_tri_m"),
        ("tpi", "mean_tpi_m"),
        ("curvature", "mean_laplacian_per_m"),
    ):
        if (
            name == field
            and key in metrics
            and not np.isclose(
                np.nanmean(out), metrics[key], rtol=1e-6, atol=1e-8
            )
        ):
            raise ValueError("Atlas derived field differs from verified metric")
    cache[name] = out
    return out, grid


def field_values(field, result, metrics, document, step, cache):
    tool, quantity, selector, unit = FIELDS[field]
    if selector.startswith("terrain:"):
        a, grid = _terrain_field(
            selector.split(":", 1)[1], result, metrics, document, step, cache
        )
    else:
        from .research_preview import native_preview_values

        p = (
            result["preview"]
            if selector == "preview"
            else result["figure_fields"][selector.split(":", 1)[1]]
        )
        if field not in cache:
            cache[field] = native_preview_values(p, metrics["valid_pixels"])
        a = cache[field]
        grid = p["grid"]
        quantity = p["quantity"]
        unit = p["unit"]
    _grid(grid, a)
    return a, grid, quantity, unit


def _window(a, radius, op):
    """Complete neighborhoods, bounded temporary arrays; no masked-cell filling."""
    h, w = a.shape
    out = np.full(a.shape, np.nan)
    k = 2 * radius + 1
    if min(h, w) < k:
        return out
    view = np.lib.stride_tricks.sliding_window_view
    for y in range(radius, h - radius, 128):
        for x in range(radius, w - radius, 128):
            y1, x1 = min(y + 128, h - radius), min(x + 128, w - radius)
            cells = view(
                a[y - radius : y1 + radius, x - radius : x1 + radius], (k, k)
            )
            good = np.isfinite(cells).all(axis=(-1, -2))
            if not good.any():
                continue
            v = cells[good].reshape(-1, k * k)
            center = v[:, k * k // 2]
            if op == "local_mean":
                value = v.mean(axis=1)
            elif op == "local_sd":
                value = v.std(axis=1)
            elif op == "local_iqr":
                q = np.quantile(v, [0.25, 0.75], axis=1)
                value = q[1] - q[0]
            elif op == "local_mad":
                value = np.median(
                    np.abs(v - np.median(v, axis=1)[:, None]), axis=1
                )
            elif op == "local_range":
                value = v.max(axis=1) - v.min(axis=1)
            elif op == "mean_residual":
                value = center - v.mean(axis=1)
            elif op == "median_residual":
                value = center - np.median(v, axis=1)
            elif op == "local_moran":
                value = center * (v.sum(axis=1) - center) / (k * k - 1)
            else:
                raise ValueError("Unknown neighborhood operator")
            out[y:y1, x:x1][good] = value
    return out


def analyze(a, grid, op):
    dx, dy = _grid(grid, a)
    a = np.asarray(a, np.float64)
    valid = np.isfinite(a)
    v = a[valid]
    out = np.full(a.shape, np.nan)
    meta = {"source_cells": int(v.size), "source_digest": _digest(a)}
    if op in ("native", "contours", "profiles"):
        out = a
    elif op == "percentile":
        unique, inverse, counts = np.unique(
            v, return_inverse=True, return_counts=True
        )
        out[valid] = (
            100 * (np.cumsum(counts)[inverse] - 0.5 * counts[inverse]) / len(v)
        )
    elif op == "median_departure":
        out[valid] = v - np.median(v)
        meta["reference_median"] = float(np.median(v))
    elif op in (
        "local_mean",
        "local_sd",
        "local_iqr",
        "local_mad",
        "local_range",
        "mean_residual",
        "median_residual",
    ):
        out = _window(a, 2, op)
        meta["window_cells"] = 5
    elif op in ("gradient", "east_derivative", "north_derivative", "laplace"):
        if min(a.shape) >= 3:
            p = np.lib.stride_tricks.sliding_window_view(a, (3, 3))
            good = np.isfinite(p).all(axis=(-1, -2))
            c = p[:, :, 1, 1]
            east = (p[:, :, 1, 2] - p[:, :, 1, 0]) / (2 * dx)
            north = (p[:, :, 0, 1] - p[:, :, 2, 1]) / (2 * dy)
            lap = ((p[:, :, 1, 0] - c) + (p[:, :, 1, 2] - c)) / dx**2 + (
                (p[:, :, 0, 1] - c) + (p[:, :, 2, 1] - c)
            ) / dy**2
            data = {
                "gradient": np.hypot(east, north),
                "east_derivative": east,
                "north_derivative": north,
                "laplace": lap,
            }[op]
            out[1:-1, 1:-1] = np.where(good, data, np.nan)
        meta["window_cells"] = 3
    elif op in ("local_structure", "robust_local_departure"):
        out = (
            local_structure(a, dx, dy)
            if op == "local_structure"
            else robust_local_departure(a)
        )
        meta.update(
            window_cells=5,
            inference="descriptive; no p-value or significance",
            undefined_cells="zero gradient energy"
            if op == "local_structure"
            else "zero MAD",
        )
    elif op == "local_moran":
        sd = float(v.std())
        if not sd > 0:
            raise SpatialSupportError(
                "Spatial association undefined for constant field"
            )
        standardized = np.where(valid, (a - v.mean()) / sd, np.nan)
        out = _window(standardized, 1, "local_moran")
        meta.update(
            window_cells=3, inference="descriptive; no p-value or significance"
        )
    elif op == "tail_patches":
        from scipy.ndimage import label

        low, high = np.quantile(v, [0.1, 0.9])
        out[valid] = 0.0
        meta.update(
            low_threshold=float(low),
            high_threshold=float(high),
            connectivity=4,
            low_patches=0,
            high_patches=0,
        )
        if low < high:
            for mask, sign, key in (
                (valid & (a <= low), -1, "low_patches"),
                (valid & (a >= high), 1, "high_patches"),
            ):
                labels, n = label(mask)
                count = np.bincount(labels.ravel())
                out[mask] = sign * count[labels[mask]] * dx * dy
                meta[key] = int(n)
        meta["qualification"] = (
            "Signed patch area: negative lower tail, positive upper tail, zero other cells; ties retained; not hazard probability."
        )
    elif op == "multiscale":
        fine = _window(a, 1, "local_mean")
        coarse = _window(a, 4, "local_mean")
        common = np.isfinite(fine) & np.isfinite(coarse)
        fine = np.where(common, fine, np.nan)
        coarse = np.where(common, coarse, np.nan)
        out = fine - coarse
        meta["window_cells"] = [3, 9]
        meta["panels"] = [fine, coarse, out]
    else:
        raise ValueError("Unknown spatial analysis")
    if np.isinf(out).any():
        raise ValueError("Nonfinite derived atlas field")
    finite = out[np.isfinite(out)]
    if not len(finite):
        raise SpatialSupportError("No complete native support for " + op)
    meta.update(
        valid_pixels=int(len(finite)),
        minimum=float(finite.min()),
        maximum=float(finite.max()),
        derived_digest=_digest(out),
    )
    return out, meta


def _extent(grid):
    a = grid["affine"]
    h, w = grid["shape"]
    return [a[2], a[2] + a[0] * w, a[5] + a[4] * h, a[5]]


def _map(
    ax,
    fig,
    a,
    grid,
    area,
    title,
    unit,
    cmap="viridis",
    symmetric=False,
    compact=False,
):
    finite = a[np.isfinite(a)]
    if not len(finite):
        raise SpatialSupportError("Empty map")
    args = {}
    if symmetric:
        limit = max(float(np.max(np.abs(finite))), 1e-12)
        args = {"vmin": -limit, "vmax": limit}
    im = style.raster_image(
        ax,
        np.ma.masked_invalid(a),
        extent=_extent(grid),
        origin="upper",
        interpolation="nearest",
        cmap=style.masked_cmap(cmap),
        **args,
    )
    fig.colorbar(im, ax=ax, label=unit, shrink=0.78, pad=0.025)
    ax.set_title(title, loc="left", fontsize=10)
    return style.map_context(
        ax, grid["crs"], grid=grid, area=area, compact=compact
    )


# Bounds on SVG path complexity, not on scientific contour geometry.
_CONTOUR_VECTOR_VERTICES = 120_000
_CONTOUR_VECTOR_PATHS = 2_000
_CONTOUR_LABEL_PATHS = 32
_CONTOUR_LABEL_VERTICES = 12_000


def _contours(ax, a, grid, color="#334155", *, diagnostics=None):
    """Interpolate all native isolines; bound only their publication encoding.

    Dense contours use a rasterized LineCollection in mixed-mode SVG.
    No input resampling, contour thinning, tolerance simplification or
    threshold changes are performed. Avoid costly labels on fragmented
    contours; exact level values remain in the scientific receipt.
    """
    from hashlib import sha256
    from matplotlib.collections import LineCollection

    meta = {
        "encoding": "none",
        "path_count": 0,
        "vertex_count": 0,
        "inline_labels": False,
        "geometry_sha256": None,
        "vector_vertex_limit": _CONTOUR_VECTOR_VERTICES,
        "vector_path_limit": _CONTOUR_VECTOR_PATHS,
        "scientific_resampling": False,
    }
    if diagnostics is not None:
        diagnostics.update(meta)
    v = a[np.isfinite(a)]
    if not len(v) or min(a.shape) < 2:
        return []
    levels = np.unique(np.quantile(v, np.linspace(0.1, 0.9, 9)))
    levels = levels[(levels > v.min()) & (levels < v.max())]
    if not len(levels):
        return []
    if (
        not np.lib.stride_tricks.sliding_window_view(np.isfinite(a), (2, 2))
        .all(axis=(-1, -2))
        .any()
    ):
        return []
    affine = grid["affine"]
    h, w = a.shape
    x = affine[2] + (np.arange(w) + 0.5) * affine[0]
    y = affine[5] + (np.arange(h) + 0.5) * affine[4]
    lines = ax.contour(
        x,
        y,
        np.ma.masked_invalid(a),
        levels=levels,
        colors=color,
        linewidths=0.48,
        corner_mask=False,
    )
    segments = []
    vertices = 0
    digest = sha256()
    for level, paths in zip(levels, lines.allsegs):
        digest.update(np.asarray([level], dtype="<f8").tobytes())
        for path in paths:
            if len(path) < 2:
                continue
            p = np.asarray(path, dtype="<f8", order="C")
            if not np.isfinite(p).all():
                raise ValueError("Nonfinite contour geometry")
            digest.update(np.asarray([len(p)], dtype="<u8").tobytes())
            digest.update(p.tobytes())
            segments.append(p)
            vertices += len(p)
    dense = (
        vertices > _CONTOUR_VECTOR_VERTICES
        or len(segments) > _CONTOUR_VECTOR_PATHS
    )
    labeled = False
    if dense:
        # Use a conventional Collection with reliable mixed-mode support
        # across Matplotlib versions. Preserve every computed polyline.
        zorder = lines.get_zorder() if hasattr(lines, "get_zorder") else 2
        if hasattr(lines, "remove"):
            lines.remove()
        else:
            for collection in lines.collections:
                collection.remove()
        layer = LineCollection(
            segments,
            colors=color,
            linewidths=0.48,
            rasterized=True,
            zorder=zorder,
        )
        for path in layer.get_paths():
            path.should_simplify = False
        ax.add_collection(layer, autolim=False)
    elif (
        len(segments) <= _CONTOUR_LABEL_PATHS
        and vertices <= _CONTOUR_LABEL_VERTICES
    ):
        # Do not cut holes into the scientific line geometry for labels.
        ax.clabel(lines, fmt="%g", fontsize=6, inline=False)
        labeled = True
    meta.update(
        encoding="rasterized_contour_layer" if dense else "vector_contours",
        path_count=len(segments),
        vertex_count=vertices,
        inline_labels=False,
        label_text_present=labeled,
        geometry_sha256=digest.hexdigest(),
    )
    if diagnostics is not None:
        diagnostics.update(meta)
    return levels.tolist()


def _panels(fig, shape):
    fig.clear()
    fig.get_layout_engine().set(
        rect=(0.02, 0.07, 0.96, 0.90), w_pad=0.08, h_pad=0.08
    )
    return fig.subplots(*shape, squeeze=False).ravel()


def _plot_field(ax, fig, a, grid, area, quantity, unit, op):
    out, meta = analyze(a, grid, op)
    signed = op in (
        "median_departure",
        "mean_residual",
        "median_residual",
        "east_derivative",
        "north_derivative",
        "laplace",
        "local_moran",
        "tail_patches",
        "robust_local_departure",
    )
    output_unit = (
        "%"
        if op == "percentile"
        else "m² (signed)"
        if op == "tail_patches"
        else "unitless"
        if op in ("local_moran", "local_structure", "robust_local_departure")
        else unit + "/m²"
        if op == "laplace"
        else unit + "/m"
        if op in ("gradient", "east_derivative", "north_derivative")
        else unit
    )
    cmap = "RdBu_r" if signed else "viridis"
    if op == "multiscale":
        data = meta.pop("panels")
        axes = _panels(fig, (1, 3))
        finite = np.concatenate([v[np.isfinite(v)] for v in data[:2]])
        lo, hi = float(finite.min()), float(finite.max())
        for i, (axis, v, title) in enumerate(
            zip(axes, data, ("3 × 3 mean", "9 × 9 mean", "Fine minus coarse"))
        ):
            cart = _map(
                axis,
                fig,
                v,
                grid,
                area,
                title,
                unit,
                "RdBu_r" if i == 2 else "viridis",
                i == 2,
                True,
            )
            if i < 2:
                axis.images[0].set_clim(lo, hi)
        meta["panel_digests"] = [_digest(v) for v in data]
        meta["shared_mean_limits"] = [lo, hi]
    elif op == "profiles":
        axes = _panels(fig, (1, 3))
        cart = _map(
            axes[0], fig, out, grid, area, "Native field", unit, compact=True
        )
        valid = np.isfinite(out)
        axf = grid["affine"]
        sums = np.where(valid, out, 0.0)
        cols = valid.sum(axis=0)
        rows = valid.sum(axis=1)
        c = np.divide(
            sums.sum(axis=0),
            cols,
            out=np.full(len(cols), np.nan),
            where=cols > 0,
        )
        r = np.divide(
            sums.sum(axis=1),
            rows,
            out=np.full(len(rows), np.nan),
            where=rows > 0,
        )
        axes[1].plot(
            axf[2] + (np.arange(len(c)) + 0.5) * axf[0], c, color=style.BLUE
        )
        axes[1].set(xlabel="Easting (m)", ylabel=unit, title="Column mean")
        axes[1].grid(alpha=0.3)
        axes[2].plot(
            r, axf[5] + (np.arange(len(r)) + 0.5) * axf[4], color=style.TEAL
        )
        axes[2].set(xlabel=unit, ylabel="Northing (m)", title="Row mean")
        axes[2].grid(alpha=0.3)
        meta.update(
            column_counts=cols.tolist(),
            row_counts=rows.tolist(),
            column_mean_digest=_digest(c),
            row_mean_digest=_digest(r),
        )
    else:
        cart = _map(
            ax, fig, out, grid, area, quantity, output_unit, cmap, signed
        )
        if op == "local_structure":
            ax.images[0].set_clim(0.0, 1.0)
            meta["display_limits"] = [0.0, 1.0]
        if op == "contours":
            meta["contour_publication"] = {}
            meta["contour_levels"] = _contours(
                ax, out, grid, diagnostics=meta["contour_publication"]
            )
    meta.update(
        grid=grid,
        quantity=quantity,
        unit=output_unit,
        cartography=cart,
        operation=op,
    )
    caption = (
        OPERATORS[op][1]
        if op in OPERATORS
        else "Native deterministic terrain field"
    )
    if op == "contours":
        caption += ". Isoline geometry is interpolated between valid cell centers; no new raster observations"
        if (
            meta["contour_publication"]["encoding"]
            == "rasterized_contour_layer"
        ):
            caption += ". Dense isolines are rendered as a raster layer at publication DPI within the SVG; all native contour paths and levels are used, with no geometric thinning"
    return (
        meta,
        caption
        + ". No resampling of scientific fields; masked neighborhoods excluded. Derived descriptive map, not independent validation.",
    )


def _shade(slope, aspect, azimuth):
    s = np.deg2rad(slope)
    a = np.deg2rad(np.where(np.isfinite(aspect), aspect, 0.0))
    return np.where(
        np.isfinite(slope),
        np.clip(
            np.cos(np.pi / 4) * np.cos(s)
            + np.sin(np.pi / 4) * np.sin(s) * np.cos(np.deg2rad(azimuth) - a),
            0,
            1,
        ),
        np.nan,
    )


def _terrain_special(ax, fig, op, document, result, metrics, step, cache):
    z, slope, grid, method = _terrain(result, metrics, document, step, cache)
    area = document["context"].get("area")
    aspect, _ = _terrain_field(
        "aspect_map", result, metrics, document, step, cache
    )
    meta = {
        "grid": grid,
        "gradient_method": method,
        "source_digest": _digest(z),
    }
    if op == "aspect":
        from matplotlib.colors import ListedColormap, BoundaryNorm

        sectors = np.where(
            np.isfinite(aspect),
            np.floor(((aspect + 22.5) % 360) / 45),
            np.where(np.isfinite(slope), 8, np.nan),
        )
        cmap = ListedColormap(
            [
                "#3668a9",
                "#45a5b4",
                "#56a978",
                "#a9c95f",
                "#e2bb63",
                "#dc8d4c",
                "#b66b94",
                "#725c9e",
                "#a5a5a5",
            ]
        )
        cmap.set_bad(style.MASK)
        im = style.raster_image(
            ax,
            np.ma.masked_invalid(sectors),
            extent=_extent(grid),
            origin="upper",
            interpolation="nearest",
            cmap=cmap,
            norm=BoundaryNorm(np.arange(10) - 0.5, 9),
        )
        cb = fig.colorbar(im, ax=ax, ticks=np.arange(9), shrink=0.8)
        cb.set_ticklabels(["N", "NE", "E", "SE", "S", "SW", "W", "NW", "Flat"])
        meta["cartography"] = style.map_context(
            ax, grid["crs"], grid=grid, area=area
        )
        meta["counts"] = [int((sectors == i).sum()) for i in range(9)]
        return (
            meta,
            "Aspect sectors from the approved terrain gradient; valid flats have no direction.",
        )
    if op in ("relief", "shading"):
        azimuths = (45, 135, 225, 315)
        shades = [_shade(slope, aspect, az) for az in azimuths]
        combined = np.mean(shades, axis=0)
        if op == "relief":
            cart = _map(
                ax,
                fig,
                combined,
                grid,
                area,
                "Multi-direction relief",
                "illumination fraction",
                "gray",
            )
            meta["contour_publication"] = {}
            meta["contour_levels_m"] = _contours(
                ax, z, grid, "#20688b", diagnostics=meta["contour_publication"]
            )
        else:
            axes = _panels(fig, (2, 3))
            for axis, v, title in zip(
                axes,
                [*shades, combined],
                [str(x) + "° illumination" for x in azimuths]
                + ["Mean illumination"],
            ):
                cart = _map(
                    axis,
                    fig,
                    v,
                    grid,
                    area,
                    title,
                    "illumination",
                    "gray",
                    compact=True,
                )
                axis.images[0].set_clim(0, 1)
            axes[-1].axis("off")
        meta.update(
            cartography=cart,
            azimuths_deg=list(azimuths),
            altitude_deg=45,
            derived_digest=_digest(combined),
        )
        return (
            meta,
            "Lambertian synthetic illumination from approved slopes/aspects. Relief is a visualization, not measured radiance.",
        )
    if op == "geomorphology":
        axes = _panels(fig, (2, 3))
        fields = (
            "elevation",
            "slope",
            "tri",
            "tpi",
            "laplacian",
            "plan_curvature",
        )
        panels = []
        for axis, field in zip(axes, fields):
            try:
                a, g, q, u = field_values(
                    field, result, metrics, document, step, cache
                )
                cart = _map(
                    axis,
                    fig,
                    a,
                    g,
                    area,
                    q,
                    u,
                    "RdBu_r"
                    if field in ("tpi", "laplacian", "plan_curvature")
                    else "viridis",
                    field in ("tpi", "laplacian", "plan_curvature"),
                    True,
                )
                panels.append(
                    {
                        "field": field,
                        "valid_pixels": int(np.isfinite(a).sum()),
                        "digest": _digest(a),
                    }
                )
            except SpatialSupportError:
                axis.text(
                    0.5,
                    0.5,
                    "No supported cells",
                    ha="center",
                    va="center",
                    transform=axis.transAxes,
                )
                axis.set_axis_off()
                panels.append(
                    {"field": field, "valid_pixels": 0, "status": "no_support"}
                )
        meta["panels"] = panels
        meta["cartography"] = cart
        return (
            meta,
            "Six physically distinct terrain fields on the same approved native grid; unsupported directional curvature is disclosed.",
        )
    if op == "joint":
        good = np.isfinite(z) & np.isfinite(slope)
        counts = ax.hexbin(
            z[good],
            slope[good],
            gridsize=45,
            mincnt=1,
            cmap="viridis",
            bins="log",
        )
        fig.colorbar(counts, ax=ax, label="Cell count (log color)")
        ax.set(xlabel="Elevation (m)", ylabel="Slope (degrees)")
        meta["population"] = int(good.sum())
        return (
            meta,
            "Joint elevation and slope distribution on common native support; no inferred causal relationship.",
        )
    if op == "terrain3d":
        fig.clear()
        axis = fig.add_subplot(111, projection="3d")
        stride = max(1, math.ceil(math.sqrt(z.size / 24000)))
        y, x = np.indices(z[::stride, ::stride].shape)
        data = z[::stride, ::stride]
        good = np.isfinite(data)
        a = grid["affine"]
        points = axis.scatter(
            a[2] + (x[good] * stride + 0.5) * a[0],
            a[5] + (y[good] * stride + 0.5) * a[4],
            data[good],
            c=data[good],
            s=2,
            cmap="terrain",
            depthshade=False,
        )
        fig.colorbar(points, ax=axis, label="Elevation (m)", shrink=0.65)
        axis.set(
            xlabel="Easting (m)", ylabel="Northing (m)", zlabel="Elevation (m)"
        )
        meta.update(
            display_stride_cells=stride,
            displayed=int(good.sum()),
            population=int(np.isfinite(z).sum()),
        )
        return (
            meta,
            "Three-dimensional native cell-center display sample; no interpolated surface or inferred building heights.",
        )
    raise ValueError("Unknown terrain plate")


def density_grid(width, height, *, target=40, max_cells=100000):
    """Choose a 1–2–5 grid at or above the desired width; never exceed budget."""
    if not (
        math.isfinite(width)
        and math.isfinite(height)
        and width > 0
        and height > 0
        and target >= 1
        and max_cells >= 1
    ):
        raise ValueError("Invalid vector density extent or budget")
    desired = max(1.0, max(width, height) / target)
    power = 10 ** math.floor(math.log10(desired))
    size = next(
        v * power for v in (1.0, 2.0, 5.0, 10.0) if v * power >= desired
    )
    nx, ny = math.ceil(width / size), math.ceil(height / size)
    while nx * ny > max_cells:
        size *= 2
        nx, ny = math.ceil(width / size), math.ceil(height / size)
    return size, nx, ny


def _vector_special(ax, fig, op, tool, document, result):
    from shapely.geometry import shape
    from shapely.ops import transform
    from pyproj import CRS, Transformer

    area = shape(document["context"]["area"])
    center = area.representative_point()
    crs = CRS.from_proj4(
        f"+proj=laea +lat_0={center.y} +lon_0={center.x} +datum=WGS84 +units=m +no_defs"
    )
    forward = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
    region = transform(forward, area)
    rows = result["features" if tool == "building_extraction" else "results"]
    if isinstance(rows, dict):
        rows = rows["features"]
    if not 1 <= len(rows) <= 50000:
        raise SpatialSupportError(
            "Vector atlas requires a nonempty bounded feature result"
        )
    geometries = [transform(forward, shape(r["geometry"])) for r in rows]
    xmin, ymin, xmax, ymax = region.bounds
    if op == "centroids":
        points = [
            g.representative_point() for g in geometries if not g.is_empty
        ]
        # Full returned feature representative points, not an areal density of
        # footprint unions. Grid size is explicit and projected equal-area.
        size, nx, ny = density_grid(xmax - xmin, ymax - ymin)
        xedges = xmin + np.arange(nx + 1) * size
        yedges = ymin + np.arange(ny + 1) * size
        eligible = [p for p in points if region.covers(p)]
        count, _, _ = np.histogram2d(
            [p.y for p in eligible],
            [p.x for p in eligible],
            bins=[yedges, xedges],
        )
        im = ax.pcolormesh(
            xedges,
            yedges,
            np.ma.masked_where(count == 0, count),
            cmap=style.masked_cmap("magma"),
            shading="flat",
        )
        fig.colorbar(im, ax=ax, label="Representative-point count")
        meta = {
            "grid_cell_m": size,
            "total_features": len(rows),
            "inside_points": len(eligible),
            "excluded_points": len(points) - len(eligible),
            "count_digest": _digest(count),
        }
    else:
        from matplotlib.collections import PolyCollection

        verts = []
        values = []
        for g in geometries:
            parts = (
                [g]
                if g.geom_type == "Polygon"
                else list(g.geoms)
                if g.geom_type == "MultiPolygon"
                else []
            )
            for p in parts:
                if not p.is_empty:
                    verts.append(np.array(p.exterior.coords))
                    values.append(g.area)
        if not verts:
            raise SpatialSupportError("No polygon footprints")
        # Draw outlines colored by full footprint area, preserving holes as
        # unfilled interiors rather than painting a solid fabricated surface.
        from matplotlib.collections import LineCollection

        lines = []
        areas = []
        for g in geometries:
            parts = (
                [g]
                if g.geom_type == "Polygon"
                else list(g.geoms)
                if g.geom_type == "MultiPolygon"
                else []
            )
            for p in parts:
                for ring in (p.exterior, *p.interiors):
                    lines.append(np.array(ring.coords))
                    areas.append(g.area)
        collection = LineCollection(
            lines, array=np.asarray(areas), cmap="viridis", linewidths=0.7
        )
        ax.add_collection(collection)
        fig.colorbar(collection, ax=ax, label="Candidate footprint area (m²)")
        meta = {
            "total_features": len(rows),
            "polygon_parts": len(verts),
            "area_min_m2": float(min(values)),
            "area_max_m2": float(max(values)),
        }
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    meta["cartography"] = style.map_context(
        ax, crs, area=document["context"]["area"]
    )
    return (
        meta,
        "Equal-area projection of actual returned geometries. Counts describe the returned feature set, not a verified complete census.",
    )


def render_atlas(ax, fig, kind, document, result, metrics, step, cache):
    tool, title, field, op = ATLAS[kind]
    if op.startswith("publication:"):
        from .research_spatial_publication import render

        return render(
            ax,
            fig,
            field,
            op.split(":", 1)[1],
            document,
            result,
            metrics,
            step,
            cache,
        )
    if field == "composition":
        from .research_atlas_composition import render

        return render(ax, fig, op, document, result, metrics, step, cache)
    if field in FIELDS and op in (*OPERATORS, "native"):
        a, grid, quantity, unit = field_values(
            field, result, metrics, document, step, cache
        )
        return _plot_field(
            ax,
            fig,
            a,
            grid,
            document["context"].get("area"),
            quantity,
            unit,
            op,
        )
    if field == "elevation":
        return _terrain_special(
            ax, fig, op, document, result, metrics, step, cache
        )
    if field == "basin":
        from .research_preview import native_preview_values

        p = result["preview"]
        a = native_preview_values(p, metrics["valid_pixels"])
        grid = p["grid"]
        if not np.isin(a[np.isfinite(a)], [0.0, 1.0]).all():
            raise ValueError("Basin membership is not binary")
        from matplotlib.colors import ListedColormap, BoundaryNorm

        cmap = ListedColormap(["#c7d9db", "#287c9e"])
        cmap.set_bad(style.MASK)
        im = style.raster_image(
            ax,
            np.ma.masked_invalid(a),
            extent=_extent(grid),
            origin="upper",
            interpolation="nearest",
            cmap=cmap,
            norm=BoundaryNorm([-0.5, 0.5, 1.5], 2),
        )
        cb = fig.colorbar(im, ax=ax, ticks=[0, 1])
        cb.set_ticklabels(["Outside dominant basin", "Dominant basin"])
        # Exact pixel-edge boundaries, including holes; no interpolation.
        from rasterio.features import shapes
        from affine import Affine
        from shapely.geometry import shape

        for g, value in shapes(
            np.where(np.isfinite(a), a, 0).astype(np.uint8),
            mask=np.isfinite(a) & (a == 1),
            transform=Affine(*grid["affine"][:6]),
        ):
            poly = shape(g)
            for part in ([poly] if poly.geom_type == "Polygon" else poly.geoms):
                for ring in (part.exterior, *part.interiors):
                    ax.plot(*ring.xy, color="#173f57", linewidth=0.8)
        cart = style.map_context(
            ax, grid["crs"], grid=grid, area=document["context"].get("area")
        )
        return (
            {
                "grid": grid,
                "valid_pixels": int(np.isfinite(a).sum()),
                "basin_cells": int((a == 1).sum()),
                "cartography": cart,
                "derived_digest": _digest(a),
            },
            "Native D8 dominant basin membership with exact cell-edge boundaries. AOI boundaries are open; not a surveyed watershed.",
        )
    if field == "evidence":
        from .research_preview import native_preview_values

        fields = result.get("figure_fields", {})
        if op not in fields:
            raise SpatialSupportError(
                "New spatial source evidence requires a new scientific run"
            )
        p = fields[op]
        a = native_preview_values(p, metrics["valid_pixels"])
        grid = p["grid"]
        _grid(grid, a)
        signed = op == "slope_error_mean" or op.startswith("routing_")
        cart = _map(
            ax,
            fig,
            a,
            grid,
            document["context"].get("area"),
            p["quantity"],
            p["unit"],
            "RdBu_r" if signed else "viridis",
            signed,
        )
        return {
            "grid": grid,
            "valid_pixels": int(np.isfinite(a).sum()),
            "derived_digest": _digest(a),
            "quantity": p["quantity"],
            "unit": p["unit"],
            "cartography": cart,
            "minimum": p["minimum"],
            "maximum": p["maximum"],
        }, (
            "Native recorded spatial field from the approved numerical experiment. "
            "Conditional model sensitivity or assumed scenario; not measured accuracy, discharge or flood probability."
        )
    if field == "vector":
        return _vector_special(ax, fig, op, tool, document, result)
    if field == "cloud":
        d = result["cloud_figure_data"]["point_map"]
        p = np.asarray(d["points"], float)
        if (
            d["population"] != metrics["input_points"]
            or p.ndim != 2
            or p.shape[1] != 3
            or not 1 <= len(p) <= 12000
            or not np.isfinite(p).all()
        ):
            raise ValueError("Invalid verified LiDAR sample")
        if op == "cloud3d":
            fig.clear()
            axis = fig.add_subplot(111, projection="3d")
            im = axis.scatter(
                *p.T, c=p[:, 2], s=2, cmap="terrain", depthshade=False
            )
            fig.colorbar(im, ax=axis, label="Elevation (m)", shrink=0.65)
            axis.set(
                xlabel="Easting (m)",
                ylabel="Northing (m)",
                zlabel="Elevation (m)",
            )
        else:
            x = 0 if op == "cloud_east" else 1
            im = ax.scatter(
                p[:, x], p[:, 2], c=p[:, 1 - x], s=3, cmap="viridis"
            )
            fig.colorbar(im, ax=ax, label="Orthogonal coordinate (m)")
            ax.set(
                xlabel=("Easting" if x == 0 else "Northing") + " (m)",
                ylabel="Elevation (m)",
            )
        return (
            {
                "population": d["population"],
                "displayed": len(p),
                "epsg": d["epsg"],
                "sampling": d["sampling"],
                "sample_digest": _digest(p),
            },
            "Deterministic recorded display sample; orthogonal projection is not a narrow transect or density estimate.",
        )
    raise ValueError("Unregistered cartography renderer")


def figure_size(kind):
    op = ATLAS[kind][3]
    if op.startswith("publication:"):
        from .research_spatial_publication import figure_size as publication_size

        return publication_size(op.split(":", 1)[1])
    if ATLAS[kind][2] == "composition":
        from .research_atlas_composition import figure_size as composition_size

        return composition_size(op)
    if op in ("multiscale", "profiles"):
        return (14.0, 5.8)
    if op in ("geomorphology", "shading"):
        return (14.0, 10.0)
    if op in ("terrain3d", "cloud3d"):
        return (9.0, 7.0)
    return (8.3, 5.8)
