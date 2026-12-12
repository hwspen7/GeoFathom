"""Typed renderers for approved scientific evidence, not model-generated numbers."""

import math
import numpy as np
from . import research_figure_style as style


def _numbers(values):
    if any(
        isinstance(x, bool)
        or not isinstance(x, (int, float))
        or not math.isfinite(x)
        for x in values
    ):
        raise ValueError("Non-finite or nonnumeric figure evidence.")
    return list(values)


def _bars(ax, labels, values, unit):
    values = _numbers(values)
    if len(labels) != len(values) or len(labels) > 128:
        raise ValueError("Invalid chart series dimensions.")
    if not values:
        ax.text(
            0.5,
            0.5,
            "No observed items",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    else:
        y = np.arange(len(labels))
        bars = ax.barh(
            y,
            values,
            color=[style.BLUE if v >= 0 else style.ORANGE for v in values],
            height=0.62,
        )
        ax.set_yticks(y, labels=[style.human_label(x) for x in labels])
        ax.invert_yaxis()
        ax.axvline(0, color=style.MUTED, linewidth=0.7)
        ax.grid(axis="x")
        ax.margins(x=0.18)
        if len(values) <= 16:
            ax.bar_label(
                bars,
                labels=[style.fmt(v) for v in values],
                padding=4,
                fontsize=8,
            )
    ax.set_xlabel(unit)
    return {"labels": list(labels), "values": values, "unit": unit}


def stable_histogram(values, bins):
    """Count every observation using strictly increasing representable edges.

    Near-constant populations can span fewer floating-point values than the
    requested bin count (e.g. DEM common-offset slope realizations). Use
    explicit, deduplicated edges rather than padding or perturbing the data.
    A constant population has one display bin, not artificial uncertainty.
    """
    a = np.asarray(values, dtype=np.float64).ravel()
    if (
        not a.size
        or not np.isfinite(a).all()
        or type(bins) is not int
        or not 1 <= bins <= 256
    ):
        raise ValueError("Invalid histogram population or bin budget.")
    lo, hi = float(a.min()), float(a.max())
    if lo == hi:
        span = max(abs(lo) * 1e-6, 1e-12)
        left, right = lo - span, hi + span
        edges = np.array(
            [
                left if np.isfinite(left) else lo,
                right if np.isfinite(right) else hi,
            ]
        )
    else:
        t = np.linspace(0.0, 1.0, bins + 1)
        edges = np.unique(np.clip((1.0 - t) * lo + t * hi, lo, hi))
    counts, edges = np.histogram(a, bins=edges)
    if (
        len(edges) < 2
        or not np.all(edges[1:] > edges[:-1])
        or int(counts.sum()) != a.size
    ):
        raise ValueError("Histogram population or interval mismatch.")
    return counts, edges


def capture_histogram(values):
    a = np.asarray(values)
    a = a[np.isfinite(a)]
    if not len(a):
        raise ValueError("Empty point-cloud figure population.")
    counts, edges = stable_histogram(a, 40)
    return {
        "counts": counts.tolist(),
        "edges": edges.tolist(),
        "population": int(len(a)),
    }


def capture_cloud(points, epsg):
    indices = np.linspace(
        0, len(points) - 1, min(12000, len(points)), dtype=int
    )
    return {
        "points": points[indices, :3].tolist(),
        "population": int(len(points)),
        "epsg": epsg,
        "sampling": "deterministic row-order sample; not a density estimator",
    }


def _vector(ax, document, result, key):
    from shapely.geometry import shape
    from shapely.ops import transform
    from pyproj import CRS, Transformer

    area = shape(document["context"]["area"])
    center = area.representative_point()
    crs = CRS.from_proj4(
        f"+proj=aeqd +lat_0={center.y} +lon_0={center.x} +datum=WGS84 +units=m +no_defs"
    )
    forward = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform

    def draw(g, color):
        if g.is_empty:
            return
        if g.geom_type == "Polygon":
            x, y = g.exterior.xy
            ax.plot(x, y, color=color, linewidth=0.8)
            for ring in g.interiors:
                x, y = ring.xy
                ax.plot(x, y, color=color, linewidth=0.6)
        elif g.geom_type in ("LineString", "LinearRing"):
            x, y = g.xy
            ax.plot(x, y, color=color, linewidth=0.8)
        elif g.geom_type == "Point":
            ax.scatter([g.x], [g.y], s=12, color=color)
        elif hasattr(g, "geoms"):
            for part in g.geoms:
                draw(part, color)

    draw(transform(forward, area), "#414141")
    rows = [] if key == "area" else result[key]
    if isinstance(rows, dict):
        rows = rows["features"]
    if len(rows) > 50000:
        raise ValueError("Vector figure exceeds feature budget.")
    for item in rows:
        draw(transform(forward, shape(item["geometry"])), "#2166ac")
    ax.set(
        xlabel="Local easting (m)", ylabel="Local northing (m)", aspect="equal"
    )
    ax.grid(alpha=0.15)
    cartography = style.map_context(ax, crs)
    return (
        {
            "feature_count": len(rows),
            "projection": crs.to_string(),
            "source": key,
            "cartography": cartography,
        },
        "Approved AOI and actual returned geometries; a truncated result is not a complete inventory.",
    )


def render_recipe(ax, fig, recipe, document, result, metrics):
    _, _, family, arg = recipe
    if family in ("metric", "optional_metric", "prefix"):
        unit, keys = arg
        if family == "prefix":
            keys = sorted(k for k in metrics if k.startswith(keys))
        if family == "optional_metric":
            keys = [k for k in keys if k in metrics]
        if family == "prefix" and not keys:
            raise ValueError("No registered metric series.")
        return (
            _bars(ax, list(keys), [metrics[k] for k in keys], unit),
            "Verified numerical metrics; bars are separate quantities, not necessarily a partition.",
        )
    if family == "coverage":
        value = metrics[arg[0]]
        return (
            _bars(
                ax,
                ["Retained footprint union", "Remaining AOI"],
                [value, 1 - value],
                "AOI fraction",
            ),
            "Coverage of retained candidates, not an independently verified building census.",
        )
    if family == "counts":
        data = result[arg]
        return (
            _bars(ax, sorted(data), [data[k] for k in sorted(data)], "count"),
            "Counts on the recorded result population; missing or truncated input is not inferred.",
        )
    if family == "class_rows":
        rows = result["classes"]
        return (
            _bars(ax, [r["class"] for r in rows], [r[arg] for r in rows], arg),
            "Native class codes on verified common support.",
        )
    if family == "histogram":
        key, unit = arg
        values = _numbers(result[key])
        counts, edges = stable_histogram(values, 30)
        detail = style.distribution(
            ax,
            values,
            counts,
            edges,
            unit,
            label="Observed realization",
            quantity="Realization count",
        )
        return (
            {
                "edges": edges.tolist(),
                "counts": counts.tolist(),
                "unit": unit,
                "population": len(values),
                "requested_bins": 30,
                "actual_bins": len(counts),
                **detail,
            },
            "Recorded numerical realizations under the approved error model; not observed field accuracy. Bin count is limited by representable numeric intervals for constant or near-constant data.",
        )
    if family == "vector":
        return _vector(ax, document, result, arg)
    if family in ("preview", "field", "preview_hist"):
        from .research_preview import validate_preview, native_preview_values

        p = (
            result["figure_fields"][arg]
            if family == "field"
            else result["preview"]
        )
        validate_preview(p, metrics["valid_pixels"])
        grid = p["grid"]
        a = grid["affine"]
        if a[1] != 0 or a[3] != 0:
            raise ValueError("Rotated preview grid unsupported.")
        xx = a[2] + np.asarray(p["column_edges"]) * a[0]
        yy = a[5] + np.asarray(p["row_edges"]) * a[4]
        values = np.array(
            [np.nan if v is None else v for v in p["means"]], float
        ).reshape(p["rows"], p["cols"])
        native = "native_values" in p
        if native:
            values = native_preview_values(p, metrics["valid_pixels"])
            h, w = values.shape
            xx = a[2] + np.arange(w + 1) * a[0]
            yy = a[5] + np.arange(h + 1) * a[4]
        elif family != "preview":
            raise ValueError("Native values unavailable; recompute the result.")
        if family == "preview_hist":
            finite = values[np.isfinite(values)]
            counts, edges = stable_histogram(finite, 40)
            detail = style.distribution(
                ax, finite, counts, edges, p["unit"], label=p["quantity"]
            )
            return {
                "counts": counts.tolist(),
                "edges": edges.tolist(),
                "population": int(len(finite)),
                "unit": p["unit"],
                **detail,
            }, "All finite native result cells; no spatial resampling."
        quantity = p["quantity"].lower()
        name = (
            "RdBu_r"
            if "residual" in quantity or "change" in quantity
            else "cividis"
        )
        limits = {}
        # Binary membership may only use discrete colours on actual native
        # 0/1 cells. Aggregated blocks are continuous proportions.
        finite = values[np.isfinite(values)]
        binary = (
            native
            and recipe[0] == "hydrology_network"
            and np.all(np.isin(finite, [0.0, 1.0]))
        )
        if binary:
            from matplotlib.colors import ListedColormap, BoundaryNorm

            cmap = ListedColormap(["#d6dfe4", style.TEAL])
            cmap.set_bad(style.MASK)
            limits = {"norm": BoundaryNorm([-0.5, 0.5, 1.5], 2)}
        else:
            cmap = style.masked_cmap(name)
        if name == "RdBu_r":
            bound = float(np.nanmax(np.abs(values)))
            if bound > 0:
                limits = {"vmin": -bound, "vmax": bound}
        import os

        if (
            native
            and a[0] > 0
            and a[4] < 0
            and os.getenv("GEOFATHOM_ATLAS_NUMERIC_BACKEND")
            in ("cpp", "cpp-cuda")
        ):
            # A regular native grid has exactly the same cell footprint as
            # the edge mesh. Irregular block means retain pcolormesh.
            im = style.raster_image(
                ax,
                np.ma.masked_invalid(values),
                extent=[xx[0], xx[-1], yy[-1], yy[0]],
                origin="upper",
                interpolation="nearest",
                cmap=cmap,
                **limits,
            )
        else:
            im = ax.pcolormesh(
                xx,
                yy,
                np.ma.masked_invalid(values),
                shading="flat",
                cmap=cmap,
                rasterized=True,
                **limits,
            )
        cb = fig.colorbar(im, ax=ax, label=p["unit"], shrink=0.85, pad=0.03)
        if binary:
            cb.set_ticks([0, 1], labels=["Outside", "Inside"])
        cartography = style.map_context(
            ax, grid["crs"], grid=grid, area=document["context"].get("area")
        )
        receipt = {k: v for k, v in p.items() if k != "native_values"}
        receipt["native_resolution"] = native
        receipt["cartography"] = cartography
        receipt["display_color_limits"] = list(map(float, im.get_clim()))
        receipt["display_semantics"] = (
            "native_binary_membership"
            if binary
            else "native_continuous"
            if native
            else "block_mean_display"
        )
        return receipt, (
            "Native finite result cells; NoData masked; " + grid["crs"]
            if native
            else "Block means of native finite cells; display-only, not per-pixel values; "
            + grid["crs"]
        )
    if family in ("transition", "matrix"):
        if family == "transition":
            rows = result["transitions"]
            labels = sorted({x for r in rows for x in r[:2]})
            index = {x: i for i, x in enumerate(labels)}
            matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
            for a, b, n, _, _ in rows:
                matrix[index[a], index[b]] = n
            x, y = "After class", "Before class"
        else:
            labels = result["classes"]
            matrix = np.asarray(result[arg])
            x, y = "Predicted / comparison class", "Reference class"
        if (
            not 1 <= len(labels) <= 64
            or matrix.shape != (len(labels), len(labels))
            or not np.isfinite(matrix).all()
            or np.any(matrix < 0)
        ):
            raise ValueError("Invalid categorical evidence matrix.")
        im = style.raster_image(
            ax, matrix, cmap="Blues", interpolation="nearest", vmin=0
        )
        fig.colorbar(im, ax=ax, label="Native cell count")
        ticks = np.arange(len(labels))
        ax.set_xticks(
            ticks, labels=labels, rotation=90 if len(labels) > 8 else 0
        )
        ax.set_yticks(ticks, labels=labels)
        ax.set(xlabel=x, ylabel=y)
        if len(labels) <= 8:
            for i in ticks:
                for j in ticks:
                    ax.text(
                        j,
                        i,
                        str(int(matrix[i, j])),
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white"
                        if matrix[i, j] > 0.55 * matrix.max()
                        else style.INK,
                    )
        return (
            {
                "classes": list(labels),
                "matrix": matrix.tolist(),
                "row_axis": y,
                "column_axis": x,
            },
            "Exact recorded class counts; comparison or out-of-fold assessment is not independent geographic accuracy.",
        )
    if family == "hindcast":
        rows = result["hindcast_rows"]
        x = _numbers([r[0] for r in rows])
        error = _numbers([r[2] for r in rows])
        base = _numbers([r[3] for r in rows])
        ax.plot(x, error, "o-", label="Model")
        ax.plot(x, base, "s-", label="Persistence")
        ax.set(xlabel="Approved time (days)", ylabel="RMSE (source units)")
        ax.legend()
        ax.grid(alpha=0.2)
        return (
            {"rows": rows},
            "Strictly future expanding-window hindcasts on approved dates; not an independent forecast guarantee.",
        )
    if family == "fold_rmse":
        rows = result["fold_results"]
        x = [r["fold"] for r in rows]
        error = [math.sqrt(r["sse"] / r["test"]) for r in rows]
        base = [math.sqrt(r["baseline_sse"] / r["test"]) for r in rows]
        ax.plot(x, error, "o-", label="Model")
        ax.plot(x, base, "s-", label="Baseline")
        ax.set(xlabel="Spatial fold", ylabel="RMSE")
        ax.legend()
        ax.grid(alpha=0.2)
        return (
            {"folds": x, "rmse": error, "baseline_rmse": base},
            "Spatially buffered within-scene validation; no causal or independent geographic inference.",
        )
    if family == "coefficients":
        values = _numbers(result["coefficients"])
        se = _numbers(result["conditional_coefficient_se"])
        if len(values) != len(se) or any(x < 0 for x in se):
            raise ValueError("Invalid coefficient uncertainty.")
        x = np.arange(len(values))
        ax.errorbar(x, values, yerr=se, fmt="o", capsize=3)
        ax.axhline(0, color=".5")
        ax.set(
            xlabel="Coefficient index",
            ylabel="Coefficient (predictor-specific units)",
            xticks=x,
        )
        return (
            {"coefficients": values, "conditional_standard_errors": se},
            "Conditional standard errors, not independent validation; coefficient scales depend on predictor units.",
        )
    if family == "cloud_hist":
        d = result["cloud_figure_data"][arg]
        counts = _numbers(d["counts"])
        edges = _numbers(d["edges"])
        if (
            len(edges) != len(counts) + 1
            or sum(counts) != d["population"]
            or any(x < 0 for x in counts)
        ):
            raise ValueError("LiDAR histogram support mismatch.")
        expected = (
            metrics["input_points"]
            if arg == "elevation"
            else metrics["valid_neighborhoods"]
        )
        if expected != d["population"]:
            raise ValueError(
                "LiDAR histogram differs from verified point support."
            )
        ax.stairs(
            counts,
            edges,
            fill=True,
            facecolor=style.BLUE,
            edgecolor=style.BLUE,
            alpha=0.82,
        )
        ax.set(xlabel=arg.capitalize() + " (m)", ylabel="Return count")
        ax.grid(axis="y")
        return (
            dict(d),
            "Full recorded finite point population, no sampled histogram.",
        )
    if family == "cloud_map":
        d = result["cloud_figure_data"]["point_map"]
        points = np.asarray(d["points"], float)
        if (
            d["population"] != metrics["input_points"]
            or points.ndim != 2
            or points.shape[1] != 3
            or not 1 <= len(points) <= 12000
            or not np.isfinite(points).all()
        ):
            raise ValueError("Invalid LiDAR display point sample.")
        im = ax.scatter(
            points[:, 0], points[:, 1], c=points[:, 2], s=3, cmap="terrain"
        )
        fig.colorbar(im, ax=ax, label="Elevation (m)")
        ax.set(xlabel="Easting (m)", ylabel="Northing (m)", aspect="equal")
        cartography = style.map_context(ax, "EPSG:" + str(d["epsg"]))
        return {
            "population": d["population"],
            "displayed": len(points),
            "epsg": d["epsg"],
            "sampling": d["sampling"],
            "cartography": cartography,
        }, "EPSG:" + str(
            d["epsg"]
        ) + "; deterministic display sample, not point density or complete coverage."
    raise ValueError("Unregistered scientific rendering family.")
