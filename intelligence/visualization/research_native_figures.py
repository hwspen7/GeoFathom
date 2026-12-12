"""Evidence-bound module-native visualization, with explicit physical semantics."""

import numpy as np
from . import research_atlas as atlas
from . import research_figure_style as style
from .research_native_catalog import NATIVE
from .research_figure_renderers import _numbers


def need(ok, message):
    if not ok:
        raise atlas.SpatialSupportError(message)


def field(key, doc, result, m, step, cache):
    if (
        key.startswith(("surface_", "horizon_", "variogram_", "persistence_"))
        or key in result.get("figure_fields", {})
        or key
        in (
            "conditioning_delta",
            "landscape_class",
            "landcover_before",
            "landcover_after",
            "landcover_changed",
            "association_x",
            "association_y",
            "trend_sen",
            "trend_ols",
            "trend_difference",
            "seasonal_break",
            "hotspot_cluster",
            "temporal_q",
            "temporal_significant",
        )
    ):
        from .research_preview import native_preview_values

        p = result.get("figure_fields", {}).get(key)
        need(
            p is not None,
            "Native field evidence unavailable; rerun the updated source tool",
        )
        a = native_preview_values(p, m["valid_pixels"])
        atlas._grid(p["grid"], a)
        return a, p["grid"], p["quantity"], p["unit"]
    return atlas.field_values(key, result, m, doc, step, cache)


def meta(a, g, **kw):
    return {
        "grid": g,
        "valid_pixels": int(np.isfinite(a).sum()),
        "derived_digest": atlas._digest(a),
        **kw,
    }


def category(ax, fig, a, g, area, labels, colors):
    from matplotlib.colors import ListedColormap, BoundaryNorm

    cm = ListedColormap(colors)
    cm.set_bad(style.MASK)
    im = style.raster_image(
        ax,
        np.ma.masked_invalid(a),
        extent=atlas._extent(g),
        origin="upper",
        interpolation="nearest",
        cmap=cm,
        norm=BoundaryNorm(np.arange(len(labels) + 1) - 0.5, len(labels)),
    )
    fig.colorbar(
        im, ax=ax, ticks=np.arange(len(labels)), shrink=0.8
    ).set_ticklabels(labels)
    return style.map_context(ax, g["crs"], grid=g, area=area)


def boundaries(ax, c, g):
    from matplotlib.collections import LineCollection

    x0, _, _, y1 = atlas._extent(g)
    dx, dy = atlas._grid(g, c)
    parts = []
    for a, b, vertical in (
        (c[:, :-1], c[:, 1:], True),
        (c[:-1, :], c[1:, :], False),
    ):
        r, k = np.nonzero(np.isfinite(a) & np.isfinite(b) & (a != b))
        need(len(r) <= 250000, "Class boundaries exceed display budget")
        x = x0 + (k + int(vertical)) * dx
        y = y1 - (r + int(not vertical)) * dy
        parts.append(
            np.stack(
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
        )
    seg = np.concatenate(parts)
    if len(seg):
        ax.add_collection(
            LineCollection(
                seg, colors="#27384b", linewidths=0.25, rasterized=True
            )
        )
    return len(seg)


def curve(ax, values, unit, exceed=False, cell=None):
    v = np.sort(np.asarray(values, float))
    need(len(v) > 0, "Empty population")
    if not np.isfinite(v).all():
        raise ValueError("Nonfinite curve")
    x, n = np.unique(v, return_counts=True)
    cum = np.cumsum(n)
    y = len(v) - cum + n if exceed else cum
    ax.step(
        x,
        y * cell if cell is not None else y / len(v),
        where="pre" if exceed else "post",
        color="#176e89",
    )
    ax.set(
        xlabel=unit,
        ylabel="Projected area (m²)"
        if cell is not None
        else ("Fraction at or above" if exceed else "Cumulative fraction"),
    )
    ax.grid(alpha=0.2)
    if cell is None:
        ax.set_ylim(0, 1.03)
    return {
        "population": len(v),
        "unique_values": len(x),
        "minimum": float(v[0]),
        "maximum": float(v[-1]),
        "curve_digest": atlas._digest(np.column_stack((x, y))),
    }


def partition(ax, total, values, labels, unit):
    need(total > 0, "Zero recorded denominator")
    if min(values) < 0 or sum(values) > total + max(1e-9, total * 1e-10):
        raise ValueError("Partition exceeds denominator")
    v = [*values, max(0.0, total - sum(values))]
    names = [*labels, "Remaining"]
    left = 0.0
    for i, (name, n) in enumerate(zip(names, v)):
        if n > 0:
            ax.barh(
                [0],
                [n / total],
                left=left,
                height=0.42,
                color=["#177f94", "#d18b43", "#8b9dab", "#dce3e9"][i % 4],
                label=style.human_label(name) + f" ({n/total:.1%})",
            )
        left += n / total
    ax.set(
        xlim=(0, 1),
        ylim=(-1, 1),
        yticks=[],
        xlabel="Fraction of recorded " + unit,
    )
    ax.legend(loc="lower center", fontsize=8, ncol=2)
    return {"total": total, "counts": v, "labels": names, "unit": unit}


def vector(ax, fig, doc, result, key, mode):
    from shapely.geometry import shape
    from shapely.ops import transform
    from pyproj import CRS, Transformer
    from matplotlib.collections import LineCollection

    a = shape(doc["context"]["area"])
    center = a.representative_point()
    crs = CRS.from_proj4(
        f"+proj=laea +lat_0={center.y} +lon_0={center.x} +datum=WGS84 +units=m +no_defs"
    )
    f = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
    local = transform(f, a)
    rows = [] if key == "area" else result[key]
    if isinstance(rows, dict):
        rows = rows["features"]
    if len(rows) > 50000:
        raise ValueError("Vector display budget exceeded")
    geoms = [transform(f, shape(r["geometry"])) for r in rows]
    if mode == "geometry_area":
        return curve(
            ax,
            [
                g.area
                for g in geoms
                if g.geom_type in ("Polygon", "MultiPolygon") and not g.is_empty
            ],
            "Projected footprint area (m²)",
        )
    lines = []
    lengths = []
    points = []
    counts = {}

    def draw(g, outline=False):
        if g.is_empty:
            return
        if g.geom_type == "Polygon":
            # Preserve holes; do not invent filled land interiors.
            for ring in (g.exterior, *g.interiors):
                ax.plot(
                    *ring.xy,
                    color="#455b69" if outline else "#187f92",
                    linewidth=0.8,
                )
        elif g.geom_type in ("LineString", "LinearRing"):
            if outline:
                ax.plot(*g.xy, color="#455b69", linewidth=0.8)
            else:
                lines.append(np.asarray(g.coords)[:, :2])
                lengths.append(g.length)
        elif g.geom_type == "Point":
            points.append((g.x, g.y))
        elif hasattr(g, "geoms"):
            for part in g.geoms:
                draw(part, outline)

    draw(local, True)
    for g in geoms:
        counts[g.geom_type] = counts.get(g.geom_type, 0) + 1
        draw(g)
    if lines:
        lc = (
            LineCollection(
                lines, array=np.asarray(lengths), cmap="viridis", linewidths=1.4
            )
            if mode == "edge_length"
            else LineCollection(lines, colors="#965a27", linewidths=1.15)
        )
        ax.add_collection(lc)
        if mode == "edge_length":
            fig.colorbar(lc, ax=ax, label="Projected edge length (m)")
    if points:
        p = np.array(points)
        ax.scatter(p[:, 0], p[:, 1], s=12, c="#ad4d44")
    if key == "area":
        from matplotlib.patches import Rectangle

        x0, y0, x1, y1 = local.bounds
        ax.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                linestyle="--",
                edgecolor="#b76b34",
            )
        )
    ax.autoscale_view()
    cart = style.map_context(ax, crs)
    return {
        "feature_count": len(rows),
        "geometry_types": counts,
        "cartography": cart,
        "projected_area_m2": float(local.area),
        "projected_bounds": list(local.bounds),
    }


def render(ax, fig, kind, doc, result, m, step, cache):
    tool, title, f, arg = NATIVE[kind]
    area = doc["context"].get("area")
    cap = "Derived from verified source evidence; not independent geographic accuracy."
    if f in (
        "horizon_polar",
        "variogram_curve",
        "variogram_pairs",
        "persistence_timeline",
        "persistence_matrix",
    ):
        if f == "horizon_polar":
            rows = result["horizon_directions"]
            angles = np.radians([r["azimuth_grid_deg"] for r in rows])
            v = [r["mean_horizon_deg"] for r in rows]
            fig.clear()
            axis = fig.add_subplot(111, projection="polar")
            axis.set_theta_zero_location("N")
            axis.set_theta_direction(-1)
            axis.plot(
                np.r_[angles, angles[0]], v + [v[0]], "o-", color=style.BLUE
            )
            axis.set_ylim(0, 90)
            axis.set_title("Mean sampled horizon elevation (degrees)")
            return (
                {"directions": rows},
                cap
                + " Discrete grid rays; connecting lines are visual guides only.",
            )
        if f in ("variogram_curve", "variogram_pairs"):
            rows = result["variogram_rows"]
            key = "semivariance" if f == "variogram_curve" else "pairs"
            for name in ("east", "north", "northeast", "northwest"):
                rr = [r for r in rows if r["direction"] == name]
                if rr:
                    ax.plot(
                        [r["distance_m"] for r in rr],
                        [r[key] for r in rr],
                        "o-",
                        label=name.capitalize(),
                    )
            ax.set(
                xlabel="Physical lag distance (m)",
                ylabel=result["variogram_unit"]
                if f == "variogram_curve"
                else "Finite native pairs",
            )
            ax.grid(alpha=0.25)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2)
            return (
                {"rows": rows, "ordinate": key},
                cap
                + " No fitted covariance or independent-pair confidence interval.",
            )
        if f == "persistence_timeline":
            rows = result["state_timeline"]
            frac = [r["selected_pixels"] / m["valid_pixels"] for r in rows]
            ax.scatter([r["day"] for r in rows], frac, color=style.BLUE)
            ax.set(
                xlabel="Approved acquisition day",
                ylabel="Selected native-cell fraction",
                ylim=(-0.02, 1.02),
            )
            ax.grid(alpha=0.25)
            return {
                "timeline": rows,
                "fraction": frac,
            }, cap + " Observed acquisition states only."
        mat = np.asarray(result["state_transition_matrix"], float)
        im = style.raster_image(ax, mat, cmap=style.masked_cmap("Blues"))
        fig.colorbar(im, ax=ax, label="Adjacent observed state pairs")
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{int(mat[i,j]):,}",
                    ha="center",
                    va="center",
                    color="white"
                    if mat[i, j] > mat.max() * 0.55
                    else style.INK,
                )
        ax.set_xticks([0, 1], labels=["Not selected", "Selected"])
        ax.set_yticks([0, 1], labels=["Not selected", "Selected"])
        ax.set(xlabel="Next acquisition", ylabel="Previous acquisition")
        return {
            "state_transition_matrix": result["state_transition_matrix"]
        }, cap + " Counts conserve adjacent state pairs."
    if f in ("geometry", "geometry_area", "edge_length"):
        return (
            vector(ax, fig, doc, result, arg, f),
            cap
            + " Local equal-area projection; returned features may be incomplete.",
        )
    if f in ("range", "paired", "balance", "signed_axis"):
        if f == "signed_axis":
            v = _numbers([m[arg]])[0]
            if not -1 <= v <= 1:
                raise ValueError("Invalid correlation")
            ax.axvspan(-1, 0, color="#f1e1d4")
            ax.axvspan(0, 1, color="#dcebef")
            ax.axvline(0, color=".5")
            ax.scatter([v], [0], s=110, color="#225e7c")
            ax.set(xlim=(-1, 1), ylim=(-1, 1), yticks=[], xlabel="Pearson r")
            return {"value": v, "domain": [-1, 1]}, cap
        unit, *keys = arg
        v = _numbers([m[k] for k in keys])
        if f == "range":
            lo, mid, hi = v
            if not lo <= mid <= hi:
                raise ValueError("Invalid range")
            ax.hlines(0, lo, hi, color="#7f9eac", linewidth=8)
            ax.scatter(
                v, [0] * 3, c=["#526e7c", "#c17a32", "#526e7c"], s=[45, 110, 45]
            )
            ax.set(yticks=[], xlabel=unit, ylim=(-1, 1))
        elif f == "balance":
            ax.bar(
                [0, 1, 2],
                [v[0], -abs(v[1]), v[2]],
                color=["#277e91", "#b6673c", "#526e7c"],
            )
            ax.axhline(0, color=".5")
            ax.set_xticks(
                [0, 1, 2], labels=["Gain", "Loss (negative)", "Reported net"]
            )
            ax.set_ylabel(unit)
        else:
            ax.plot([0, 1], v, "o-", color="#277e91", markersize=9)
            ax.set_xticks([0, 1], labels=[style.human_label(k) for k in keys])
            ax.set_ylabel(unit)
            ax.grid(axis="y", alpha=0.2)
        return {"values": v, "keys": list(keys), "unit": unit}, cap
    if f == "partition":
        unit, total, *keys = arg
        den = m.get(total)
        if den is None and tool == "lidar_canopy":
            den = m["supported_returns"] + m["unsupported_returns"]
        v = _numbers([den, *[m[k] for k in keys]])
        return partition(ax, v[0], v[1:], keys, unit), cap
    if f == "overlap":
        tp, fp, fn = _numbers([m[k] for k in arg])
        return (
            partition(
                ax,
                tp + fp + fn,
                [tp, fp],
                ["Matched", "Prediction only"],
                "objects",
            ),
            cap + " Remaining = reference only.",
        )
    if f in ("pareto", "class_pareto"):
        d = (
            result[arg]
            if f == "pareto"
            else {r["class"]: r[arg] for r in result["classes"]}
        )
        labels = sorted(d, key=lambda k: (-d[k], str(k)))
        need(len(labels) > 0, "No categories")
        v = np.asarray(_numbers([d[k] for k in labels]))
        x = np.arange(len(v))
        ax.bar(x, v, color="#326c91")
        ax.set_xticks(x, labels=labels, rotation=45, ha="right")
        ax.set_ylabel("Count")
        if v.sum() > 0:
            other = ax.twinx()
            other.plot(x, np.cumsum(v) / v.sum(), "o-", color="#bd7132")
            other.set(ylim=(0, 1.05), ylabel="Cumulative fraction")
        return {"labels": labels, "counts": v.tolist()}, cap
    if f == "ecdf":
        k, u = arg
        return curve(ax, _numbers(result[k]), u), cap
    if f == "hist_cumulative":
        d = result["cloud_figure_data"][arg]
        n = np.asarray(d["counts"], float)
        e = np.asarray(d["edges"], float)
        if (
            len(e) != len(n) + 1
            or not np.isfinite(n).all()
            or np.any(n < 0)
            or n.sum() != d["population"]
            or not d["population"]
        ):
            raise ValueError("Invalid full histogram")
        ax.stairs(np.cumsum(n) / n.sum(), e)
        ax.set(
            xlabel=arg + " (m)",
            ylabel="Cumulative bin fraction",
            ylim=(0, 1.03),
        )
        return {
            "counts": n.tolist(),
            "edges": e.tolist(),
            "population": d["population"],
        }, cap + " Cumulative histogram at recorded bin edges."
    if f == "scale":
        r = result["scales"]
        x = _numbers([v["radius_east_m"] for v in r])
        y = _numbers([v["tpi_mean_m"] for v in r])
        sd = _numbers([v["tpi_sd_m"] for v in r])
        if min(sd) < 0:
            raise ValueError("Negative spread")
        ax.errorbar(x, y, yerr=sd, fmt="o-", capsize=4, color="#287b93")
        ax.axhline(0, color=".6")
        ax.set(xlabel="Eastward radius (m)", ylabel="TPI (m)")
        return {
            "scales": r,
            "common_pixels": result["common_pixels"],
        }, cap + " Error bars are population SD, not confidence intervals."
    if f == "null":
        need(
            "permutation_null" in result,
            "Rerun source tool for permutation null evidence",
        )
        from .research_figure_renderers import stable_histogram

        v = _numbers(result["permutation_null"])
        obs = m[arg]
        if len(v) != result["permutations"]:
            raise ValueError("Permutation support mismatch")
        n, e = stable_histogram(v, min(30, len(v)))
        ax.stairs(n, e, fill=True, alpha=0.65)
        ax.axvline(obs, color="#b65036", label="Observed")
        ax.axvline(
            result["expected"],
            color="#334155",
            linestyle="--",
            label="Expected",
        )
        ax.legend()
        ax.set(
            xlabel="Moran I"
            if tool == "terrain_autocorrelation"
            else "Approved spatial statistic",
            ylabel="Permutation count",
        )
        return {
            "observed": obs,
            "expected": result["expected"],
            "counts": n.tolist(),
            "edges": e.tolist(),
            "p_two_sided": m["p_two_sided"],
        }, cap
    if f == "fold_skill":
        rows = result["fold_results"]
        pairs = [
            (r["fold"], 1 - r["sse"] / r["baseline_sse"])
            for r in rows
            if r["baseline_sse"] > 0
        ]
        need(len(pairs) > 0, "No nonzero baseline fold")
        x, y = zip(*pairs)
        ax.scatter(x, y, c=["#297d91" if s >= 0 else "#b66b42" for s in y])
        ax.axhline(0, color=".5")
        ax.set(xlabel="Spatial fold", ylabel="1 − model SSE / baseline SSE")
        return {
            "folds": list(x),
            "skill": list(y),
            "omitted_zero_baseline": len(rows) - len(pairs),
        }, cap
    if f in ("alluvial", "normalized_matrix"):
        if f == "alluvial":
            rows = result["transitions"]
            labels = sorted({v for r in rows for v in r[:2]})
            idx = {v: i for i, v in enumerate(labels)}
            matrix = np.zeros((len(labels), len(labels)))
            for a, b, n, *_ in rows:
                matrix[idx[a], idx[b]] += n
        else:
            labels = result["classes"]
            matrix = np.asarray(result[arg], float)
        if (
            not 1 <= len(labels) <= 64
            or matrix.shape != (len(labels), len(labels))
            or not np.isfinite(matrix).all()
            or np.any(matrix < 0)
        ):
            raise ValueError("Invalid class matrix")
        if f == "normalized_matrix":
            sums = matrix.sum(axis=1, keepdims=True)
            v = np.divide(
                matrix, sums, out=np.full_like(matrix, np.nan), where=sums > 0
            )
            im = style.raster_image(
                ax,
                np.ma.masked_invalid(v),
                cmap=style.masked_cmap("Blues"),
                vmin=0,
                vmax=1,
            )
            fig.colorbar(im, ax=ax, label="Reference class fraction")
            ax.set_xticks(range(len(labels)), labels=labels, rotation=45)
            ax.set_yticks(range(len(labels)), labels=labels)
            ax.set(xlabel="Comparison class", ylabel="Reference class")
            return {
                "classes": labels,
                "matrix": matrix.tolist(),
                "row_normalized": [
                    [float(x) if np.isfinite(x) else None for x in r] for r in v
                ],
            }, cap
        from matplotlib.path import Path
        from matplotlib.patches import PathPatch
        from matplotlib import colormaps

        total = float(matrix.sum())
        need(
            total > 0 and len(labels) <= 24,
            "No transitions or class display budget exceeded",
        )
        l = np.r_[0, np.cumsum(matrix.sum(axis=1))] / total
        r = np.r_[0, np.cumsum(matrix.sum(axis=0))] / total
        lc = l[:-1].copy()
        rc = r[:-1].copy()
        for i in range(len(labels)):
            for j in range(len(labels)):
                h = matrix[i, j] / total
                if not h:
                    continue
                a, b = lc[i], rc[j]
                lc[i] += h
                rc[j] += h
                p = Path(
                    [
                        (0, a),
                        (0.4, a),
                        (0.6, b),
                        (1, b),
                        (1, b + h),
                        (0.6, b + h),
                        (0.4, a + h),
                        (0, a + h),
                        (0, a),
                    ],
                    [
                        Path.MOVETO,
                        Path.CURVE4,
                        Path.CURVE4,
                        Path.CURVE4,
                        Path.LINETO,
                        Path.CURVE4,
                        Path.CURVE4,
                        Path.CURVE4,
                        Path.CLOSEPOLY,
                    ],
                )
                ax.add_patch(
                    PathPatch(
                        p,
                        facecolor=colormaps["tab20"](i % 20),
                        edgecolor="none",
                        alpha=0.65,
                    )
                )
        for i, label in enumerate(labels):
            if l[i + 1] > l[i]:
                ax.text(
                    -0.03,
                    (l[i] + l[i + 1]) / 2,
                    str(label),
                    ha="right",
                    va="center",
                    fontsize=8,
                )
            if r[i + 1] > r[i]:
                ax.text(
                    1.03,
                    (r[i] + r[i + 1]) / 2,
                    str(label),
                    ha="left",
                    va="center",
                    fontsize=8,
                )
        ax.set(
            xlim=(-0.16, 1.16),
            ylim=(0, 1),
            xticks=[0, 1],
            xticklabels=["Before", "After"],
            yticks=[],
        )
        return {
            "classes": labels,
            "matrix": matrix.tolist(),
            "population": total,
        }, cap + " Ribbon widths conserve recorded transitions."
    if f in ("cloud_hex", "cloud_sections"):
        d = result["cloud_figure_data"]["point_map"]
        p = np.asarray(d["points"], float)
        if (
            p.ndim != 2
            or p.shape[1] != 3
            or not 1 <= len(p) <= 12000
            or not np.isfinite(p).all()
            or d["population"] != m["input_points"]
        ):
            raise ValueError("Invalid point sample")
        info = {
            "population": d["population"],
            "displayed": len(p),
            "sample_digest": atlas._digest(p),
        }
        if f == "cloud_hex":
            im = ax.hexbin(
                p[:, 0], p[:, 1], gridsize=40, mincnt=1, cmap="magma"
            )
            fig.colorbar(im, ax=ax, label="Displayed sample count")
            info["cartography"] = style.map_context(
                ax, "EPSG:" + str(d["epsg"])
            )
        else:
            fig.clear()
            axes = fig.subplots(1, 2)
            for i, a in enumerate(axes):
                im = a.hexbin(
                    p[:, i], p[:, 2], gridsize=35, mincnt=1, cmap="cividis"
                )
                fig.colorbar(im, ax=a, label="Sample count")
                a.set(
                    xlabel=["Easting (m)", "Northing (m)"][i],
                    ylabel="Elevation (m)",
                )
        return (
            info,
            cap
            + " Sample counts are not full-cloud density or narrow transects.",
        )
    if f == "channels":
        from .research_preview import native_preview_values
        from .research_atlas_routing import graph
        from matplotlib.collections import LineCollection

        p = result.get("figure_fields", {}).get("channel_direction")
        need(p is not None, "Rerun for channel receiver evidence")
        a = native_preview_values(p, m["valid_pixels"])
        g = p["grid"]
        atlas._grid(g, a)
        x, y, path, info = graph(
            a,
            g,
            expected_edges=m["channel_edges"],
            expected_length=m["channel_length_m"],
        )
        style.raster_image(
            ax,
            np.ma.masked_invalid(np.where(np.isfinite(a), 0.0, np.nan)),
            extent=atlas._extent(g),
            origin="upper",
            cmap=style.masked_cmap("Greys"),
            vmin=0,
            vmax=1,
        )
        if len(x):
            ax.add_collection(
                LineCollection(
                    np.stack((x, y), axis=1),
                    colors="#2b7f9b",
                    linewidths=0.65,
                    rasterized=True,
                )
            )
        if len(path) > 1:
            ax.plot(
                *path.T,
                color="#c76e35",
                linewidth=1.4,
                label="Longest connected path",
            )
            ax.legend()
        if len(x):
            k = np.linspace(0, len(x) - 1, min(180, len(x)), dtype=int)
            ax.quiver(
                x[k, 0],
                x[k, 1],
                y[k, 0] - x[k, 0],
                y[k, 1] - x[k, 1],
                angles="xy",
                scale_units="xy",
                scale=1,
                color="#173a52",
                width=0.002,
            )
        return (
            meta(
                a,
                g,
                cartography=style.map_context(ax, g["crs"], grid=g, area=area),
                **info,
            ),
            cap + " All recorded edges; arrow subset for legibility.",
        )
    if f in ("routing_plate", "terminal_map"):
        from .research_preview import native_preview_values

        keys = (
            ("routing_d8_dinf", "routing_d8_mfd", "routing_dinf_mfd")
            if f == "routing_plate"
            else ("terminal_before", "terminal_after")
        )
        arrays = []
        grids = []
        for k in keys:
            p = result.get("figure_fields", {}).get(k)
            need(p is not None, "Rerun for native comparison evidence")
            arrays.append(native_preview_values(p, m["valid_pixels"]))
            grids.append(p["grid"])
        g = grids[0]
        if any(h != g for h in grids):
            raise ValueError("Comparison grids differ")
        common = np.logical_and.reduce([np.isfinite(a) for a in arrays])
        need(common.any(), "No common native support")
        fig.clear()
        axes = fig.subplots(1, len(keys))
        if f == "routing_plate":
            lim = max(float(np.abs(a[common]).max()) for a in arrays) or 1.0
            for axis, a, k in zip(axes, arrays, keys):
                im = style.raster_image(
                    axis,
                    np.ma.masked_invalid(np.where(common, a, np.nan)),
                    extent=atlas._extent(g),
                    origin="upper",
                    interpolation="nearest",
                    cmap=style.masked_cmap("RdBu_r"),
                    vmin=-lim,
                    vmax=lim,
                )
                axis.set_title(k.replace("routing_", "").replace("_", " / "))
                style.map_context(
                    axis, g["crs"], grid=g, area=area, compact=True
                )
            fig.colorbar(
                im,
                ax=list(axes),
                label="Log contributing-cell difference",
                shrink=0.75,
            )
        else:
            for axis, a, k in zip(axes, arrays, keys):
                if not np.isin(a[common], [0, 1]).all():
                    raise ValueError("Invalid terminal code")
                category(
                    axis,
                    fig,
                    np.where(common, a, np.nan),
                    g,
                    area,
                    ["Nonterminal", "Terminal"],
                    ["#e1e8e8", "#a84d38"],
                )
                axis.set_title(k.replace("terminal_", "").title())
        return {
            "grid": g,
            "valid_pixels": int(common.sum()),
            "panel_digests": [atlas._digest(a) for a in arrays],
        }, cap
    if f in ("joint", "support_pair"):
        left, right = arg.split("|")
        a, g, q, u = field(left, doc, result, m, step, cache)
        b, h, r, v = field(right, doc, result, m, step, cache)
        if g != h:
            raise ValueError("No implicit grid alignment")
        common = np.isfinite(a) & np.isfinite(b)
        need(common.any(), "No common native cells")
        if f == "joint":
            im = ax.hexbin(
                a[common], b[common], gridsize=45, mincnt=1, cmap="magma"
            )
            fig.colorbar(im, ax=ax, label="Native cell count")
            ax.set(xlabel=q + " (" + u + ")", ylabel=r + " (" + v + ")")
            return {
                "grid": g,
                "valid_pixels": int(common.sum()),
                "panel_digests": [atlas._digest(a), atlas._digest(b)],
            }, cap + " Every common cell contributes once."
        c = np.where(np.isfinite(a), common.astype(float), np.nan)
        return (
            meta(
                c,
                g,
                cartography=category(
                    ax,
                    fig,
                    c,
                    g,
                    area,
                    ["Elevation only", "Complete gradient"],
                    ["#b87c4b", "#26828e"],
                ),
            ),
            cap + " NoData remains masked.",
        )
    if f == "class_pair":
        x, y = arg.split("|")
        a, g, _, _ = field(x, doc, result, m, step, cache)
        b, h, _, _ = field(y, doc, result, m, step, cache)
        if g != h or not np.array_equal(np.isfinite(a), np.isfinite(b)):
            raise ValueError("Class comparison support differs")
        codes = np.union1d(a[np.isfinite(a)], b[np.isfinite(b)])
        need(
            1 <= len(codes) <= 24,
            "Readable categorical display supports 1–24 classes",
        )
        from matplotlib import colormaps

        colors = [
            colormaps["tab20"](i % 20) if i < 20 else colormaps["Set3"](i - 20)
            for i in range(len(codes))
        ]
        fig.clear()
        axes = fig.subplots(1, 2)
        for ax1, z, label in zip(axes, (a, b), ("Before", "After")):
            c = np.where(np.isfinite(z), np.searchsorted(codes, z), np.nan)
            category(ax1, fig, c, g, area, [str(int(k)) for k in codes], colors)
            ax1.set_title(label)
            boundaries(ax1, c, g)
        return {
            "grid": g,
            "valid_pixels": int(np.isfinite(a).sum()),
            "classes": codes.tolist(),
            "panel_digests": [atlas._digest(a), atlas._digest(b)],
        }, cap + " Identical class colors and common native support."
    a, g, q, u = field(arg, doc, result, m, step, cache)
    finite = np.isfinite(a)
    v = a[finite]
    dx, dy = atlas._grid(g, a)
    if f == "field_map":
        cart = atlas._map(ax, fig, a, g, area, q, u, "cividis")
        return meta(a, g, cartography=cart), cap
    if f == "field_ecdf":
        return {
            **curve(ax, v, q + " (" + u + ")"),
            "grid": g,
            "valid_pixels": len(v),
        }, cap
    if f == "fixed_map":
        if not np.all((v >= 0) & (v <= 1)):
            raise ValueError("Adjusted probabilities must lie in [0,1]")
        im = style.raster_image(
            ax,
            np.ma.masked_invalid(a),
            extent=atlas._extent(g),
            origin="upper",
            interpolation="nearest",
            cmap=style.masked_cmap("cividis"),
            vmin=0,
            vmax=1,
        )
        fig.colorbar(im, ax=ax, label=u)
        return (
            meta(
                a,
                g,
                cartography=style.map_context(ax, g["crs"], grid=g, area=area),
                display_limits=[0.0, 1.0],
            ),
            cap,
        )
    if f == "class_map":
        from matplotlib import colormaps

        if not np.all(v == np.floor(v)):
            raise ValueError("Noninteger class evidence")
        codes = np.unique(v)
        need(
            1 <= len(codes) <= 24,
            "Readable categorical display supports 1–24 classes",
        )
        names = {
            "landcover_changed": {
                0: "Unchanged / agrees",
                1: "Changed / differs",
            },
            "seasonal_break": {0: "No break", 1: "Break"},
            "temporal_significant": {0: "Not significant", 1: "Significant"},
            "hotspot_cluster": {
                int(k): v for k, v in result.get("cluster_codes", {}).items()
            },
        }.get(arg, {})
        c = np.where(finite, np.searchsorted(codes, a), np.nan)
        colors = [
            colormaps["tab20"](i % 20) if i < 20 else colormaps["Set3"](i - 20)
            for i in range(len(codes))
        ]
        if arg != "landscape_class":
            colors = [
                (
                    "#dce5e4"
                    if k == 0
                    else "#bd6c45"
                    if k == 1
                    else "#277d98"
                    if k == 2
                    else "#7a5295"
                    if k == 3
                    else "#d5a83d"
                )
                for k in codes
            ]
        cart = category(
            ax,
            fig,
            c,
            g,
            area,
            [names.get(int(k), str(int(k))) for k in codes],
            colors,
        )
        return (
            meta(
                a,
                g,
                cartography=cart,
                classes=codes.tolist(),
                class_cells=[int((a == k).sum()) for k in codes],
                native_boundary_segments=boundaries(ax, c, g),
            ),
            cap + " Recorded integer class codes; exact cell boundaries.",
        )

    if f in ("exceedance", "hypsometry"):
        d = curve(
            ax,
            v,
            q + " (" + u + ")",
            True,
            dx * dy if f == "exceedance" else None,
        )
        if f == "hypsometry":
            span = float(v.max() - v.min())
            d["hypsometric_integral"] = (
                float((v.mean() - v.min()) / span) if span else None
            )
        return (
            {**d, "grid": g, "valid_pixels": len(v)},
            cap
            + " Projected cell-center support, not fractional boundary area.",
        )
    if f == "log_map":
        from matplotlib.colors import LogNorm

        need(
            np.all(v > 0) and v.max() > v.min(),
            "No positive nonconstant log support",
        )
        lo, hi = float(v.min()), float(v.max())
        im = style.raster_image(
            ax,
            np.ma.masked_invalid(a),
            extent=atlas._extent(g),
            origin="upper",
            interpolation="nearest",
            cmap=style.masked_cmap("magma"),
            norm=LogNorm(lo, hi),
        )
        fig.colorbar(im, ax=ax, label=u)
        return (
            meta(
                a,
                g,
                cartography=style.map_context(ax, g["crs"], grid=g, area=area),
                display_limits=[lo, hi],
            ),
            cap + " Log color scale; original values unchanged.",
        )
    if f == "signed_map":
        cart = atlas._map(ax, fig, a, g, area, q, u, "RdBu_r", symmetric=True)
        return meta(a, g, cartography=cart), cap
    if f in ("zones", "sign_map", "wet_map"):
        extra = {}
        if f == "zones":
            breaks = np.unique(np.quantile(v, [0.2, 0.4, 0.6, 0.8]))
            breaks = breaks[(breaks > v.min()) & (breaks < v.max())]
            if len(breaks) == 0:
                # Quantiles may coincide with extrema, including constant
                # fields. Show observed categories, never fabricate breaks.
                codes = np.unique(v)
                if len(codes) == 1:
                    c = np.where(finite, 0.0, np.nan)
                    labels = [f"Constant: {codes[0]:.8g}"]
                    extra["class_values"] = codes.tolist()
                    cap += " Constant field: one observed class."
                elif len(codes) <= 5:
                    c = np.where(finite, np.searchsorted(codes, a), np.nan)
                    labels = [format(x, ".8g") for x in codes]
                    extra["class_values"] = codes.tolist()
                    cap += " Discrete observed values; quantile cut points coincide with extrema."
                else:
                    # A coincident quantile is a valid observed cut point;
                    # separate the minimum population from all higher values.
                    cuts = np.unique(np.quantile(v, [0.2, 0.4, 0.6, 0.8]))
                    cuts = cuts[cuts > v.min()]
                    if len(cuts):
                        breaks = cuts
                        c = np.where(
                            finite,
                            np.searchsorted(breaks, a, side="right"),
                            np.nan,
                        )
                        labels = (
                            [f"Below {breaks[0]:.8g}"]
                            + [
                                f"{lo:.8g} to < {hi:.8g}"
                                for lo, hi in zip(breaks[:-1], breaks[1:])
                            ]
                            + [f"At least {breaks[-1]:.8g}"]
                        )
                    else:
                        c = np.where(
                            finite, (a > v.min()).astype(float), np.nan
                        )
                        labels = [
                            f"Equal to {v.min():.8g}",
                            f"Above {v.min():.8g}",
                        ]
                        extra["minimum_separation"] = float(v.min())
                    cap += " Tied quantiles; only supported observed separations are shown."
            else:
                c = np.where(
                    finite, np.searchsorted(breaks, a, side="right"), np.nan
                )
                labels = (
                    [f"Below {breaks[0]:.8g}"]
                    + [
                        f"{lo:.8g} to < {hi:.8g}"
                        for lo, hi in zip(breaks[:-1], breaks[1:])
                    ]
                    + [f"At least {breaks[-1]:.8g}"]
                )
            colors = ["#edf1d1", "#b6d7a8", "#70b7a3", "#3c819d", "#374a82"][
                : len(labels)
            ]
            extra["breaks"] = breaks.tolist()
            extra["unit"] = u
            cap += " Empirical classes, not physical thresholds."
        else:
            c = np.where(
                finite,
                np.sign(a) + 1 if f == "sign_map" else (a > 0).astype(float),
                np.nan,
            )
            labels = (
                ["Negative", "Zero", "Positive"]
                if f == "sign_map"
                else ["Zero depth", "Positive depth"]
            )
            colors = (
                ["#bd6c45", "#e3e9e8", "#277d98"]
                if f == "sign_map"
                else ["#eee9d8", "#176e89"]
            )
        cart = category(ax, fig, c, g, area, labels, colors)
        n = boundaries(ax, c, g)
        return (
            meta(
                c,
                g,
                cartography=cart,
                class_cells=[int((c == i).sum()) for i in range(len(labels))],
                native_boundary_segments=n,
                **extra,
            ),
            cap + " Exact shared cell edges; no subpixel boundary claim.",
        )
    if f == "support_map":
        from rasterio.features import geometry_mask
        from rasterio.warp import transform_geom
        from affine import Affine

        inside = geometry_mask(
            [transform_geom("EPSG:4326", g["crs"], area)],
            out_shape=a.shape,
            transform=Affine(*g["affine"][:6]),
            invert=True,
        )
        need(inside.any(), "No AOI cell centers")
        c = np.where(inside, finite.astype(float), np.nan)
        cart = category(
            ax,
            fig,
            c,
            g,
            area,
            ["Invalid / unavailable", "Valid"],
            ["#b56748", "#2a8390"],
        )
        return (
            meta(
                c,
                g,
                cartography=cart,
                valid_source_cells=int((inside & finite).sum()),
            ),
            cap + " Invalid AOI cells are distinct from outside AOI.",
        )
    raise ValueError("Unimplemented module-native grammar: " + f)


def figure_size(kind):
    return (
        (14.0, 6.0)
        if NATIVE[kind][2]
        in ("routing_plate", "terminal_map", "cloud_sections", "class_pair")
        else (9.0, 6.0)
    )
