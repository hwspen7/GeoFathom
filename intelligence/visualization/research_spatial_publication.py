"""Native-coordinate spatial publication grammars, with no fabricated samples."""

import math
import numpy as np
from . import research_atlas as atlas
from . import research_figure_style as style


def _need(ok, message):
    if not ok:
        raise atlas.SpatialSupportError(message)


def _values(field, result, metrics, document, step, cache):
    from .research_spatial_publication_catalog import EXTRA_FIELDS

    if field not in EXTRA_FIELDS:
        return atlas.field_values(field, result, metrics, document, step, cache)
    from .research_preview import native_preview_values

    p = result.get("figure_fields", {}).get(field)
    _need(
        p is not None, "Run the approved source tool to obtain the native field"
    )
    a = native_preview_values(p, metrics["valid_pixels"])
    atlas._grid(p["grid"], a)
    return a, p["grid"], p["quantity"], p["unit"]


def district_size(shape):
    # Bound the number of nonoverlapping districts, retain all native cells.
    size = 8
    h, w = shape
    while math.ceil(h / size) * math.ceil(w / size) > 12000:
        size *= 2
    return size


def districts(a, size):
    import os

    native = None
    if os.getenv("GEOFATHOM_ATLAS_NUMERIC_BACKEND") in ("cpp", "cpp-cuda"):
        from geometry.figure_native import district_stats

        native = district_stats(a, size)
    h, w = a.shape
    mean = np.full_like(a, np.nan)
    sd = mean.copy()
    median = mean.copy()
    iqr = mean.copy()
    counts = []
    means = []
    variances = []
    for y in range(0, h, size):
        for x in range(0, w, size):
            sl = np.s_[y : min(y + size, h), x : min(x + size, w)]
            b = a[sl]
            good = np.isfinite(b)
            v = b[good]
            if not len(v):
                continue
            if native is not None:
                count, m, variance, med, spread = native[y // size, x // size]
                if count != len(v):
                    raise ValueError("Native district count differs")
            else:
                m = float(v.mean())
                variance = float(v.var())
                q = np.quantile(v, [0.25, 0.5, 0.75])
                med = q[1]
                spread = q[2] - q[0]
            mean[sl][good] = m
            sd[sl][good] = math.sqrt(variance)
            median[sl][good] = med
            iqr[sl][good] = spread
            counts.append(len(v))
            means.append(m)
            variances.append(variance)
    return (
        mean,
        sd,
        median,
        iqr,
        np.asarray(counts),
        np.asarray(means),
        np.asarray(variances),
    )


def pair(a, dr, dc):
    h, w = a.shape
    r0, r1 = max(0, -dr), min(h, h - dr)
    c0, c1 = max(0, -dc), min(w, w - dc)
    if r0 >= r1 or c0 >= c1:
        return np.empty(0), np.empty(0)
    x = a[r0:r1, c0:c1]
    y = a[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
    g = np.isfinite(x) & np.isfinite(y)
    return x[g], y[g]


def scale_decomposition(a, sizes):
    v = a[np.isfinite(a)]
    n = len(v)
    global_mean = float(v.mean())
    total = float(v.var())
    rows = []
    for size in sizes:
        counts = []
        means = []
        variances = []
        for y in range(0, a.shape[0], size):
            for x in range(0, a.shape[1], size):
                b = a[y : y + size, x : x + size]
                b = b[np.isfinite(b)]
                if not len(b):
                    continue
                counts.append(len(b))
                means.append(float(b.mean()))
                variances.append(float(b.var()))
        count = np.asarray(counts)
        mean = np.asarray(means)
        var = np.asarray(variances)
        within = float(np.dot(count, var) / n)
        between = float(np.dot(count, (mean - global_mean) ** 2) / n)
        if count.sum() != n or not math.isclose(
            within + between,
            total,
            rel_tol=1e-10,
            abs_tol=max(1e-12, total * 1e-12),
        ):
            raise ValueError(
                "District variance does not conserve source population"
            )
        rows.append(
            {
                "district_cells": size,
                "districts": len(count),
                "within_variance": within,
                "between_variance": between,
            }
        )
    return rows, total


def concentration_curve(values):
    """Equal-area Lorenz curve and Gini coefficient, stable under positive scaling."""
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or not len(v) or not np.isfinite(v).all() or np.any(v < 0):
        raise ValueError("Invalid nonnegative value population")
    s = np.sort(v)
    x = np.arange(len(s) + 1, dtype=float) / len(s)
    if not s[-1]:
        return x, None, None
    normalized = s / s[-1]
    y = np.r_[0.0, np.cumsum(normalized) / normalized.sum()]
    # Gini is twice the area between equality and the concentration curve.
    gini = float(np.clip(1.0 - np.sum((y[:-1] + y[1:]) * np.diff(x)), 0.0, 1.0))
    return x, y, gini


def _grid_lines(ax, g, size):
    x0, x1, y0, y1 = atlas._extent(g)
    h, w = g["shape"]
    dx = g["affine"][0]
    dy = -g["affine"][4]
    for x in range(size, w, size):
        ax.axvline(
            x0 + x * dx, color="#43566a", linewidth=0.35, alpha=0.55, zorder=4
        )
    for y in range(size, h, size):
        ax.axhline(
            y1 - y * dy, color="#43566a", linewidth=0.35, alpha=0.55, zorder=4
        )


def _map(ax, fig, a, g, area, q, u, cmap="viridis", compact=False):
    return atlas._map(ax, fig, a, g, area, q, u, cmap, compact=compact)


def _receipt(a, g, **extra):
    return {
        "grid": g,
        "valid_pixels": int(np.isfinite(a).sum()),
        "source_field_digest": atlas._digest(a),
        **extra,
    }


def _quantiles(a, axis):
    rows = a if axis == 1 else a.T
    out = np.full((len(rows), 3), np.nan)
    count = []
    for i, row in enumerate(rows):
        v = row[np.isfinite(row)]
        count.append(len(v))
        if len(v):
            out[i] = np.quantile(v, [0.1, 0.5, 0.9])
    return out, count


def _json_array(a):
    return [[float(x) if np.isfinite(x) else None for x in row] for row in a]


def render(ax, fig, field, grammar, document, result, metrics, step, cache):
    a, g, q, u = _values(field, result, metrics, document, step, cache)
    dx, dy = atlas._grid(g, a)
    valid = np.isfinite(a)
    v = a[valid]
    area = document["context"].get("area")
    h, w = a.shape
    x0, x1, y0, y1 = atlas._extent(g)
    if grammar.startswith("district_"):
        size = district_size(a.shape)
        mean, sd, med, iqr, counts, means, variances = districts(a, size)
        if counts.sum() != len(v):
            raise ValueError("District population mismatch")
        extra = {
            "district_cells": size,
            "district_size_m": [size * dx, size * dy],
            "district_count": len(counts),
            "minimum_finite_cells_per_district": int(counts.min()),
            "maximum_finite_cells_per_district": int(counts.max()),
        }
        if grammar == "district_robust":
            fig.clear()
            axes = fig.subplots(1, 2)
            for axis, z, title, cmap in zip(
                axes,
                (med, iqr),
                ("District median", "District interquartile range"),
                ("viridis", "magma"),
            ):
                _map(axis, fig, z, g, area, title, u, cmap, True)
                _grid_lines(axis, g, size)
            return (
                _receipt(
                    a,
                    g,
                    panel_digests=[atlas._digest(med), atlas._digest(iqr)],
                    **extra,
                ),
                "Nonoverlapping native districts; median and IQR on each finite population, with native NoData unchanged.",
            )
        z = mean if grammar == "district_mean" else sd
        title = (
            "District mean"
            if grammar == "district_mean"
            else "Within-district population SD"
        )
        cart = _map(
            ax,
            fig,
            z,
            g,
            area,
            title,
            u,
            "viridis" if grammar == "district_mean" else "magma",
        )
        _grid_lines(ax, g, size)
        return (
            _receipt(
                a, g, derived_digest=atlas._digest(z), cartography=cart, **extra
            ),
            "Nonoverlapping native districts with finite-cell statistics, not moving windows or interpolated scientific values.",
        )
    if grammar == "coordinate_envelopes":
        fig.clear()
        axes = fig.subplots(2, 1)
        series = []
        for axis, which, coord, label in (
            (
                axes[0],
                0,
                (np.arange(w) + 0.5) * dx,
                "Eastward distance from western grid edge (m)",
            ),
            (
                axes[1],
                1,
                (np.arange(h) + 0.5) * dy,
                "Southward distance from northern grid edge (m)",
            ),
        ):
            z, count = _quantiles(a, which)
            axis.fill_between(
                coord,
                z[:, 0],
                z[:, 2],
                color="#b6dce2",
                label="10th–90th percentile",
            )
            axis.plot(coord, z[:, 1], color="#286d98", label="Median")
            axis.set(xlabel=label, ylabel=u)
            axis.grid(alpha=0.2)
            axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=2)
            series.append(
                {
                    "coordinates_m": coord.tolist(),
                    "quantiles": _json_array(z),
                    "finite_cells": count,
                }
            )
        return (
            _receipt(a, g, series=series),
            "Orthogonal finite-cell quantile envelopes; empty rows or columns remain gaps. Not confidence intervals.",
        )
    if grammar == "directional_variation":
        from .research_figure_acceleration import directional_semivariance

        definitions = [
            (name, dr, dc, lag)
            for name, dr, dc in (
                ("East", 0, 1),
                ("North", -1, 0),
                ("Northeast", -1, 1),
                ("Northwest", -1, -1),
            )
            for lag in range(1, 9)
        ]
        values, backend = directional_semivariance(
            a, [(dr * lag, dc * lag) for name, dr, dc, lag in definitions]
        )
        rows = []
        for (name, dr, dc, lag), (count, value) in zip(definitions, values):
            if count:
                rows.append(
                    {
                        "direction": name,
                        "distance_m": lag * math.hypot(dr * dy, dc * dx),
                        "pairs": count,
                        "semivariance": value,
                    }
                )
        for name in ("East", "North", "Northeast", "Northwest"):
            rr = [r for r in rows if r["direction"] == name]
            if rr:
                ax.plot(
                    [r["distance_m"] for r in rr],
                    [r["semivariance"] for r in rr],
                    "o-",
                    label=name,
                )
        _need(len(rows) > 0, "No finite directional pairs")
        ax.set(xlabel="Native physical offset (m)", ylabel=u + " squared")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2)
        return (
            _receipt(a, g, pairs=rows, numeric_backend=backend),
            "Descriptive semivariance at native offsets; no fitted covariance, independent-pair confidence intervals or extrapolation.",
        )
    if grammar == "neighbor_density":
        fig.clear()
        axes = fig.subplots(1, 2)
        details = []
        for axis, (name, dr, dc) in zip(
            axes, (("Eastward", 0, 1), ("Northward", -1, 0))
        ):
            x, y = pair(a, dr, dc)
            if not len(x):
                axis.text(
                    0.5,
                    0.5,
                    "No finite adjacent pairs",
                    ha="center",
                    va="center",
                    transform=axis.transAxes,
                )
                details.append({"direction": name, "pairs": 0})
                continue
            im = axis.hexbin(x, y, gridsize=36, mincnt=1, cmap="magma")
            fig.colorbar(im, ax=axis, label="Adjacent pairs", shrink=0.8)
            lo, hi = float(min(x.min(), y.min())), float(max(x.max(), y.max()))
            axis.plot([lo, hi], [lo, hi], "--", color="#78909c", linewidth=0.8)
            axis.set(
                xlabel="First cell (" + u + ")",
                ylabel="Adjacent cell (" + u + ")",
                title=name,
            )
            if not math.isclose(float(im.get_array().sum()), len(x)):
                raise ValueError("Hexbin pair count differs")
            details.append(
                {
                    "direction": name,
                    "pairs": len(x),
                    "pair_digest": atlas._digest(np.column_stack((x, y))),
                }
            )
        _need(sum(d["pairs"] for d in details) > 0, "No finite adjacent pairs")
        return (
            _receipt(a, g, directions=details),
            "Eastward and northward native adjacent pairs, counted once per direction; equal-value diagonal is a reference.",
        )
    if grammar == "discontinuity_edges":
        from matplotlib.collections import LineCollection

        ex = a[:, 1:] - a[:, :-1]
        ey = a[1:, :] - a[:-1, :]
        exv = np.abs(ex[np.isfinite(ex)])
        eyv = np.abs(ey[np.isfinite(ey)])
        _need(len(exv) + len(eyv) > 0, "No finite shared cell edges")
        contrasts = np.r_[exv, eyv]
        threshold = float(np.quantile(contrasts, 0.9))
        parts = []
        colors = []
        for z, vertical in ((ex, True), (ey, False)):
            r, c = np.nonzero(
                np.isfinite(z) & (np.abs(z) >= threshold) & (z != 0)
            )
            if len(r) > 400000:
                raise atlas.SpatialSupportError(
                    "Edge network exceeds bounded display budget"
                )
            x = x0 + (c + int(vertical)) * dx
            y = y1 - (r + int(not vertical)) * dy
            segments = np.stack(
                (
                    np.column_stack((x, y)),
                    np.column_stack(
                        (
                            x + (0 if vertical else dx),
                            y - (dy if vertical else 0),
                        )
                    ),
                ),
                axis=1,
            )
            parts.append(segments)
            colors.append(np.abs(z[r, c]))
        style.raster_image(
            ax,
            np.ma.masked_invalid(np.where(valid, 0.0, np.nan)),
            extent=(x0, x1, y0, y1),
            origin="upper",
            interpolation="nearest",
            cmap=style.masked_cmap("Greys"),
            vmin=0,
            vmax=1,
        )
        seg = np.concatenate(parts)
        c = np.concatenate(colors)
        if len(seg):
            lc = LineCollection(
                seg,
                array=c,
                cmap="plasma",
                linewidths=0.75,
                zorder=4,
                rasterized=True,
            )
            ax.add_collection(lc)
            fig.colorbar(
                lc, ax=ax, label="Absolute adjacent contrast (" + u + ")"
            )
        else:
            ax.set_title("No nonzero contrast at the recorded threshold")
        cart = style.map_context(ax, g["crs"], grid=g, area=area)
        return (
            _receipt(
                a,
                g,
                cartography=cart,
                threshold=threshold,
                finite_edges=len(contrasts),
                displayed_edges=len(seg),
                edge_digest=atlas._digest(seg),
                edge_length_m=float(
                    np.sum(np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1))
                ),
            ),
            "Exact shared native pixel edges with nonzero contrast at or above the empirical 90th percentile. Not a surveyed feature boundary.",
        )
    if grammar == "median_regions":
        from scipy.ndimage import label
        from matplotlib.colors import ListedColormap, BoundaryNorm

        cut = float(np.median(v))
        masks = [valid & (a < cut), valid & (a >= cut)]
        counts = []
        region_area = np.full_like(a, np.nan)
        structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
        for mask in masks:
            labels, n = label(mask, structure=structure)
            sizes = np.bincount(labels.ravel(), minlength=n + 1)[1:]
            counts.append(sizes)
            if n:
                region_area[mask] = sizes[labels[mask] - 1] * dx * dy
        if sum(int(c.sum()) for c in counts) != len(v):
            raise ValueError("Connected regions do not conserve source cells")
        fig.clear()
        axes = fig.subplots(1, 2)
        classes = np.where(valid, (a >= cut).astype(float), np.nan)
        cm = ListedColormap(["#b77b49", "#317c93"])
        cm.set_bad(style.MASK)
        im = style.raster_image(
            axes[0],
            np.ma.masked_invalid(classes),
            extent=(x0, x1, y0, y1),
            origin="upper",
            interpolation="nearest",
            cmap=cm,
            norm=BoundaryNorm([-0.5, 0.5, 1.5], 2),
        )
        cb = fig.colorbar(im, ax=axes[0], ticks=[0, 1], shrink=0.65)
        cb.set_ticklabels(["Below median", "At / above median"])
        cart = style.map_context(
            axes[0], g["crs"], grid=g, area=area, compact=True
        )
        for values, name, color in zip(
            counts,
            ("Below median", "At / above median"),
            ("#b77b49", "#317c93"),
        ):
            if len(values):
                x, n = np.unique(values * dx * dy, return_counts=True)
                axes[1].step(
                    x,
                    np.cumsum(n) / n.sum(),
                    where="post",
                    label=name,
                    color=color,
                )
                if len(x) == 1:
                    axes[1].scatter(x, [1.0], color=color)
        axes[1].set(
            xlabel="Connected region projected area (m²)",
            ylabel="Cumulative region fraction",
            xscale="log",
            ylim=(0, 1.05),
        )
        axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.19))
        axes[1].grid(alpha=0.2)
        return (
            _receipt(
                a,
                g,
                cartography=cart,
                median=cut,
                region_counts=[len(c) for c in counts],
                region_cells=[int(c.sum()) for c in counts],
                region_area_digest=atlas._digest(region_area),
            ),
            "Median-defined four-connected regions and exact native projected region area spectrum. Ties remain in the at-or-above class; no significance inference.",
        )
    if grammar == "variance_scale":
        initial = district_size(a.shape)
        sizes = [initial, initial * 2, initial * 4, initial * 8]
        rows, total = scale_decomposition(a, sizes)
        x = [r["district_cells"] for r in rows]
        ax.stackplot(
            x,
            [r["within_variance"] for r in rows],
            [r["between_variance"] for r in rows],
            labels=["Within districts", "Between districts"],
            colors=["#76b6c6", "#d8ac70"],
        )
        ax.axhline(
            total,
            color="#263746",
            linestyle="--",
            label="Total population variance",
        )
        ax.set(
            xlabel="District side length (native cells)",
            ylabel=u + " squared",
            xticks=x,
        )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2)
        ax.grid(alpha=0.2)
        return (
            _receipt(a, g, scales=rows, total_variance=total),
            "Exact population variance decomposition on identical finite support; district scale is native cell count, not an inferred physical process scale.",
        )
    if grammar == "value_concentration":
        _need(
            np.all(v >= 0), "Concentration requires nonnegative source values"
        )
        s = np.sort(v)
        total = float(s.sum())
        if not math.isfinite(total):
            raise ValueError("Nonfinite concentration denominator")
        x, y, gini = concentration_curve(v)
        if y is not None:
            ax.plot(x, y, color="#286d98")
            ax.plot([0, 1], [0, 1], "--", color="#778b98")
        else:
            ax.text(
                0.5,
                0.5,
                "All supported values are zero",
                transform=ax.transAxes,
                ha="center",
            )
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1.02),
            xlabel="Cumulative equal-area native cell fraction",
            ylabel="Cumulative nonnegative value share",
        )
        ax.grid(alpha=0.2)
        return (
            _receipt(
                a, g, concentration_gini=gini, nonnegative_value_sum=total
            ),
            "Descriptive concentration of nonnegative cell values, not additive physical mass or statistically independent observations. Zero total has undefined concentration.",
        )
    if grammar == "orthogonal_transects":
        row = int(np.argmax(valid.sum(axis=1)))
        col = int(np.argmax(valid.sum(axis=0)))
        fig.clear()
        gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1])
        mapax = fig.add_subplot(gs[:, 0])
        r_ax = fig.add_subplot(gs[0, 1])
        c_ax = fig.add_subplot(gs[1, 1])
        cart = _map(
            mapax,
            fig,
            a,
            g,
            area,
            "Native cross-section locations",
            u,
            "viridis",
            True,
        )
        mapax.axhline(y1 - (row + 0.5) * dy, color="#d48439", linewidth=1.5)
        mapax.axvline(x0 + (col + 0.5) * dx, color="#4a9bb3", linewidth=1.5)
        r_ax.plot((np.arange(w) + 0.5) * dx, a[row], color="#d48439")
        r_ax.set(
            xlabel="Eastward distance (m)", ylabel=u, title="East–west row"
        )
        c_ax.plot((np.arange(h) + 0.5) * dy, a[:, col], color="#317c93")
        c_ax.set(
            xlabel="Southward distance (m)",
            ylabel=u,
            title="North–south column",
        )
        for axis in (r_ax, c_ax):
            axis.grid(alpha=0.2)
        return (
            _receipt(
                a,
                g,
                cartography=cart,
                row=row,
                column=col,
                row_values=_json_array(a[row : row + 1])[0],
                column_values=_json_array(a[:, col : col + 1].T)[0],
            ),
            "Row and column selected by greatest finite support (first index resolves ties); real native center positions, no diagonal interpolation or filled gaps.",
        )
    raise ValueError("Unknown spatial publication grammar")


def figure_size(grammar):
    if grammar in ("district_robust", "neighbor_density", "median_regions"):
        return (13.0, 6.5)
    if grammar in ("coordinate_envelopes", "orthogonal_transects"):
        return (12.0, 8.0)
    return (9.0, 6.5)
