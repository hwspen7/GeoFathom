"""Composite scientific plates using exact co-registered evidence and bounded display meshes."""

import math
import numpy as np
from . import research_atlas as base
from . import research_figure_style as style


def bivariate_classes(a, b):
    """Empirical tertile ranks on the intersection of the two native supports."""
    common = np.isfinite(a) & np.isfinite(b)
    if not common.any():
        raise base.SpatialSupportError("No common bivariate cells")
    out = np.full(a.shape, np.nan)
    parts = []
    thresholds = []
    for v in (a, b):
        x = v[common]
        u, inv, c = np.unique(x, return_inverse=True, return_counts=True)
        rank = (np.cumsum(c)[inv] - 0.5 * c[inv]) / len(x)
        parts.append(np.minimum(2, np.floor(3 * rank)).astype(int))
        thresholds.append(np.quantile(x, [1 / 3, 2 / 3]).tolist())
    out[common] = parts[0] + 3 * parts[1]
    return out, {
        "common_pixels": int(common.sum()),
        "tertile_reference_values": thresholds,
        "class_counts": [int((out == k).sum()) for k in range(9)],
    }


def mesh_faces(z, grid, max_faces=18000):
    """Cell-center quads; reject every sampled face crossing any invalid cell."""
    base._grid(grid, z)
    h, w = z.shape
    stride = max(1, math.ceil(math.sqrt(max(1, (h - 1) * (w - 1)) / max_faces)))
    ys = np.unique(np.r_[np.arange(0, h, stride), h - 1])
    xs = np.unique(np.r_[np.arange(0, w, stride), w - 1])
    while (len(ys) - 1) * (len(xs) - 1) > max_faces:
        stride += 1
        ys = np.unique(np.r_[np.arange(0, h, stride), h - 1])
        xs = np.unique(np.r_[np.arange(0, w, stride), w - 1])
    bad = (
        np.pad((~np.isfinite(z)).astype(np.int64), ((1, 0), (1, 0)))
        .cumsum(0)
        .cumsum(1)
    )
    y0, y1 = ys[:-1, None], ys[1:, None]
    x0, x1 = xs[None, :-1], xs[None, 1:]
    count = (
        bad[y1 + 1, x1 + 1] - bad[y0, x1 + 1] - bad[y1 + 1, x0] + bad[y0, x0]
    )
    i, j = np.nonzero(count == 0)
    if not len(i):
        raise base.SpatialSupportError("No complete surface mesh faces")
    rr = np.column_stack((ys[i], ys[i], ys[i + 1], ys[i + 1]))
    cc = np.column_stack((xs[j], xs[j + 1], xs[j + 1], xs[j]))
    f = grid["affine"]
    faces = np.stack(
        (f[2] + (cc + 0.5) * f[0], f[5] + (rr + 0.5) * f[4], z[rr, cc]), axis=-1
    )
    return faces, stride


def _paired(ax, fig, a, b, grid, area, labels):
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Rectangle

    out, meta = bivariate_classes(a, b)
    colors = [
        "#e8e8e8",
        "#ace4e4",
        "#5ac8c8",
        "#dfb0d6",
        "#a5add3",
        "#5698b9",
        "#be64ac",
        "#8c62aa",
        "#3b4994",
    ]
    cmap = ListedColormap(colors)
    cmap.set_bad(style.MASK)
    style.raster_image(
        ax,
        np.ma.masked_invalid(out),
        extent=base._extent(grid),
        origin="upper",
        interpolation="nearest",
        cmap=cmap,
        norm=BoundaryNorm(np.arange(10) - 0.5, 9),
    )
    cart = style.map_context(ax, grid["crs"], grid=grid, area=area)
    from .research_figure_layout import external_panel

    legend = external_panel(ax, width=2.1, height=1.8, role="bivariate_legend")
    legend.set_facecolor("white")
    for j in range(3):
        for i in range(3):
            legend.add_patch(
                Rectangle(
                    (i, j), 1, 1, facecolor=colors[i + 3 * j], edgecolor="white"
                )
            )
    legend.set(
        xlim=(0, 3),
        ylim=(0, 3),
        xticks=[0.5, 2.5],
        yticks=[0.5, 2.5],
        xticklabels=["Low", "High"],
        yticklabels=["Low", "High"],
        xlabel=labels[0],
        ylabel=labels[1],
        aspect="equal",
    )
    legend.tick_params(labelsize=6, length=0)
    legend.xaxis.label.set_size(7)
    legend.yaxis.label.set_size(7)
    meta.update(
        grid=grid,
        cartography=cart,
        derived_digest=base._digest(out),
        variables=list(labels),
        source_digests=[base._digest(a), base._digest(b)],
    )
    return (
        meta,
        "Bivariate empirical midrank classes on common native support; the 3 × 3 legend encodes two variables, not correlation significance or risk.",
    )


def _preview(result, metrics, key=None):
    from .research_preview import native_preview_values

    p = (
        result.get("preview")
        if key is None
        else result.get("figure_fields", {}).get(key)
    )
    if not p or "native_values" not in p:
        raise base.SpatialSupportError(
            "Native source field unavailable; a new run may be required"
        )
    return (
        native_preview_values(p, metrics["valid_pixels"]),
        p["grid"],
        p["quantity"],
        p["unit"],
    )


def _same(a, b):
    if a != b:
        raise ValueError(
            "Composite fields require identical native grids; no implicit alignment"
        )


def render(ax, fig, op, document, result, metrics, step, cache):
    area = document["context"].get("area")
    if op.startswith("terrain_"):
        z, slope, grid, method = base._terrain(
            result, metrics, document, step, cache
        )
        dx, dy = base._grid(grid, z)
        f = grid["affine"]
        h, w = z.shape
        x = f[2] + (np.arange(w) + 0.5) * dx
        y = f[5] - (np.arange(h) + 0.5) * dy
        meta = {
            "grid": grid,
            "source_digest": base._digest(z),
            "gradient_method": method,
        }
        if op == "terrain_bivariate":
            return _paired(
                ax, fig, z, slope, grid, area, ("Elevation", "Slope")
            )
        if op == "terrain_mesh":
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection
            from matplotlib.colors import Normalize
            from matplotlib.cm import ScalarMappable

            faces, stride = mesh_faces(z, grid)
            fig.clear()
            axis = fig.add_subplot(111, projection="3d")
            norm = Normalize(float(np.nanmin(z)), float(np.nanmax(z)))
            mapper = ScalarMappable(norm=norm, cmap="terrain")
            collection = Poly3DCollection(
                faces,
                facecolors=mapper.to_rgba(faces[:, :, 2].mean(axis=1)),
                edgecolors="none",
                rasterized=True,
            )
            axis.add_collection3d(collection)
            low = faces.min(axis=(0, 1))
            high = faces.max(axis=(0, 1))
            high = np.maximum(high, low + 1e-9)
            axis.set(
                xlim=(low[0], high[0]),
                ylim=(low[1], high[1]),
                zlim=(low[2], high[2]),
                xlabel="Easting (m)",
                ylabel="Northing (m)",
                zlabel="Elevation (m)",
            )
            axis.set_box_aspect(np.maximum(high - low, 1.0))
            axis.view_init(elev=34, azim=-130)
            fig.colorbar(
                mapper, ax=axis, label="Elevation (m)", shrink=0.6, pad=0.12
            )
            meta.update(
                face_count=len(faces),
                display_stride_cells=stride,
                mesh_digest=base._digest(faces),
                vertical_exaggeration=1.0,
            )
            return (
                meta,
                "Cell-center surface mesh with equal physical axis scale. Display faces are sampled and never bridge a source NoData cell; not an interpolated measurement product.",
            )
        if op == "terrain_sections":
            valid = np.isfinite(z)
            rc = valid.sum(axis=1)
            cc = valid.sum(axis=0)
            rows = np.flatnonzero(rc == rc.max())
            cols = np.flatnonzero(cc == cc.max())
            r = int(rows[np.argmin(abs(rows - (h - 1) / 2))])
            c = int(cols[np.argmin(abs(cols - (w - 1) / 2))])
            axes = base._panels(fig, (1, 3))
            cart = base._map(
                axes[0],
                fig,
                z,
                grid,
                area,
                "Native elevation and transects",
                "m",
                "terrain",
                compact=True,
            )
            axes[0].axhline(y[r], color="#d43d2c", linewidth=1)
            axes[0].axvline(x[c], color="#2668bb", linewidth=1)
            axes[1].plot(x - x[0], z[r, :], color="#d43d2c")
            axes[1].set(
                xlabel="Eastward distance (m)",
                ylabel="Elevation (m)",
                title="West–east section",
            )
            axes[2].plot(y[0] - y, z[:, c], color="#2668bb")
            axes[2].set(
                xlabel="Southward distance (m)",
                ylabel="Elevation (m)",
                title="North–south section",
            )
            for a in axes[1:]:
                a.grid(alpha=0.3)
            meta.update(
                cartography=cart,
                row=r,
                column=c,
                row_count=int(rc[r]),
                column_count=int(cc[c]),
                section_digests=[base._digest(z[r, :]), base._digest(z[:, c])],
            )
            return (
                meta,
                "Exact native row and column transects, selected by maximum valid support with center tie-break. Gaps remain gaps; no synthetic subsurface layers.",
            )
        if op == "terrain_vectors":
            east, _ = base._terrain_field(
                "east", result, metrics, document, step, cache
            )
            north, _ = base._terrain_field(
                "north", result, metrics, document, step, cache
            )
            cart = base._map(
                ax,
                fig,
                slope,
                grid,
                area,
                "Down-gradient directions",
                "degrees",
                "viridis",
            )
            stride = max(1, math.ceil(math.sqrt(z.size / 650)))
            u = -east[::stride, ::stride]
            v = -north[::stride, ::stride]
            mag = np.hypot(u, v)
            good = np.isfinite(mag) & (mag > 1e-12)
            xx, yy = np.meshgrid(x[::stride], y[::stride])
            length = 0.65 * stride * min(dx, dy)
            if not good.any():
                raise base.SpatialSupportError("No directional gradient arrows")
            ax.quiver(
                xx[good],
                yy[good],
                u[good] / mag[good] * length,
                v[good] / mag[good] * length,
                angles="xy",
                scale_units="xy",
                scale=1,
                color="#25364a",
                width=0.0028,
                pivot="mid",
            )
            meta.update(
                cartography=cart,
                arrows=int(good.sum()),
                stride_cells=stride,
                arrow_length_m=length,
                east_digest=base._digest(east),
                north_digest=base._digest(north),
            )
            return (
                meta,
                "Arrows show terrain down-gradient direction only, with equal display length. Background is verified slope; arrows are not modeled water velocity.",
            )
        if op == "terrain_inset":
            from matplotlib.patches import Rectangle

            cart = base._map(
                ax,
                fig,
                z,
                grid,
                area,
                "Elevation / steepest neighborhood detail",
                "m",
                "terrain",
            )
            finite = np.isfinite(slope)
            if not finite.any():
                raise base.SpatialSupportError("No slope support for detail")
            r, c = map(int, np.unravel_index(np.nanargmax(slope), slope.shape))
            rad = max(2, min(48, min(h, w) // 6))
            r0, r1 = max(0, r - rad), min(h, r + rad + 1)
            c0, c1 = max(0, c - rad), min(w, c + rad + 1)
            a = list(f)
            a[2] += c0 * dx
            a[5] -= r0 * dy
            sub = {"shape": [r1 - r0, c1 - c0], "affine": a, "crs": grid["crs"]}
            extent = base._extent(sub)
            ax.add_patch(
                Rectangle(
                    (extent[0], extent[2]),
                    extent[1] - extent[0],
                    extent[3] - extent[2],
                    fill=False,
                    edgecolor="#c14136",
                    linewidth=1.5,
                )
            )
            from .research_figure_layout import external_panel

            inset = external_panel(
                ax, width=2.8, height=2.3, role="scientific_detail"
            )
            style.raster_image(
                inset,
                np.ma.masked_invalid(z[r0:r1, c0:c1]),
                extent=extent,
                origin="upper",
                interpolation="nearest",
                cmap=style.masked_cmap("terrain"),
                vmin=np.nanmin(z),
                vmax=np.nanmax(z),
            )
            base._contours(inset, z[r0:r1, c0:c1], sub)
            inset.set(
                xlim=extent[:2],
                ylim=extent[2:],
                xticks=[],
                yticks=[],
                title="Steepest cell detail",
            )
            meta.update(
                cartography=cart,
                detail_window=[r0, r1, c0, c1],
                selected_cell=[int(r), int(c)],
                detail_digest=base._digest(z[r0:r1, c0:c1]),
            )
            return (
                meta,
                "Native elevation map with deterministic local zoom around maximum verified slope. Same elevation scale; inset isolines interpolate between valid cell centers.",
            )
    if op == "basin_streams":
        a, grid, _, _ = _preview(result, metrics)
        b, g, _, unit = _preview(result, metrics, "stream_order")
        _same(grid, g)
        if (
            not np.isin(a[np.isfinite(a)], [0, 1]).all()
            or np.any(b[np.isfinite(b)] < 0)
            or np.any(b[np.isfinite(b)] % 1)
        ):
            raise ValueError("Invalid basin or stream-order evidence")
        if not np.array_equal(np.isfinite(a), np.isfinite(b)):
            raise ValueError("Basin and stream support differ")
        from matplotlib.colors import ListedColormap, BoundaryNorm

        cm = ListedColormap(["#edf1ee", "#c7dce8"])
        cm.set_bad(style.MASK)
        style.raster_image(
            ax,
            np.ma.masked_invalid(a),
            extent=base._extent(grid),
            origin="upper",
            interpolation="nearest",
            cmap=cm,
            norm=BoundaryNorm([-0.5, 0.5, 1.5], 2),
        )
        stream = np.isfinite(b) & (b > 0)
        if stream.any():
            im = style.raster_image(
                ax,
                np.ma.masked_where(~stream, b),
                extent=base._extent(grid),
                origin="upper",
                interpolation="nearest",
                cmap="plasma",
            )
            fig.colorbar(im, ax=ax, label=unit, shrink=0.8)
        from matplotlib.patches import Patch

        ax.legend(
            handles=[
                Patch(facecolor="#c7dce8", label="Dominant basin"),
                Patch(facecolor="#edf1ee", label="Other cells"),
            ]
        )
        cart = style.map_context(ax, grid["crs"], grid=grid, area=area)
        return (
            {
                "grid": grid,
                "cartography": cart,
                "stream_cells": int(stream.sum()),
                "basin_cells": int((a == 1).sum()),
                "layer_digests": [base._digest(a), base._digest(b)],
            },
            "Actual native thresholded D8 stream order over dominant basin membership; not surveyed hydrography.",
        )
    if op == "estimate_uncertainty":
        a, grid, q, u = _preview(result, metrics)
        b, g, q2, u2 = _preview(result, metrics, "uncertainty")
        _same(grid, g)
        if np.nanmin(b) < 0:
            raise ValueError("Negative standard uncertainty")
        return _paired(ax, fig, a, b, grid, area, ("Estimate", "Uncertainty"))
    if op in ("optical_before_after", "forecast_plate", "forecast_cube"):
        from .research_atlas_evidence import read_frames

        data = result.get("atlas_frames")
        if not data:
            raise base.SpatialSupportError(
                "Original temporal fields were not retained; rerun the scientific task"
            )
        fields, grid = read_frames(data, metrics["valid_pixels"])
        labels = data["labels"]
        unit = data["unit"]
        for field in fields:
            base._grid(grid, field)
        values = np.concatenate([a[np.isfinite(a)] for a in fields])
        lo = float(values.min())
        hi = float(values.max())
        meta = {
            "grid": grid,
            "valid_pixels": data["common_pixels"],
            "frame_digests": [base._digest(a) for a in fields],
            "labels": labels,
            "times_days": data["times"],
            "common_color_limits": [lo, hi],
        }
        if op == "forecast_cube":
            from matplotlib.colors import Normalize
            from matplotlib.cm import ScalarMappable

            if data["times"] is None:
                raise ValueError("Missing actual temporal coordinates")
            fig.clear()
            axis = fig.add_subplot(111, projection="3d")
            t = np.asarray(data["times"], float)
            f = grid["affine"]
            h, w = fields[0].shape
            stride = max(1, math.ceil(math.sqrt(h * w / 10000)))
            x = f[2] + (np.arange(0, w, stride) + 0.5) * f[0]
            y = f[5] + (np.arange(0, h, stride) + 0.5) * f[4]
            xx, yy = np.meshgrid(x, y)
            mapper = ScalarMappable(norm=Normalize(lo, hi), cmap="viridis")
            counts = []
            for k, (time, a) in enumerate(zip(t, fields)):
                v = a[::stride, ::stride]
                m = np.isfinite(v)
                counts.append(int(m.sum()))
                axis.scatter(
                    xx[m],
                    yy[m],
                    np.full(int(m.sum()), time),
                    c=v[m],
                    norm=mapper.norm,
                    cmap=mapper.cmap,
                    marker="^" if k == len(fields) - 1 else "s",
                    s=5 if k == len(fields) - 1 else 3,
                    depthshade=False,
                    rasterized=True,
                )
            from matplotlib.lines import Line2D

            axis.legend(
                handles=[
                    Line2D(
                        [],
                        [],
                        marker="s",
                        linestyle="",
                        color=style.MUTED,
                        label="Observation",
                    ),
                    Line2D(
                        [],
                        [],
                        marker="^",
                        linestyle="",
                        color=style.MUTED,
                        label="Forecast",
                    ),
                ],
                loc="upper center",
                bbox_to_anchor=(0.5, -0.12),
                ncol=2,
            )
            axis.set(
                xlabel="Easting (m)",
                ylabel="Northing (m)",
                zlabel="Approved time (days)",
            )
            axis.view_init(elev=26, azim=-65)
            fig.colorbar(mapper, ax=axis, label=unit, shrink=0.6, pad=0.12)
            meta.update(display_stride_cells=stride, display_counts=counts)
            return (
                meta,
                "Discrete native observation slices and a separately labeled forecast time on the approved time axis; sampled cell centers, no interpolation between dates.",
            )
        if op == "optical_before_after":
            if len(fields) != 2:
                raise ValueError(
                    "Optical comparison requires exactly two fields"
                )
            delta = fields[1] - fields[0]
            p, g, _, _ = _preview(result, metrics)
            _same(grid, g)
            if not np.allclose(
                delta, p, equal_nan=True, rtol=1e-10, atol=1e-12
            ):
                raise ValueError(
                    "Paired optical fields disagree with verified change"
                )
            axes = base._panels(fig, (1, 3))
            all_fields = [*fields, delta]
            all_labels = [*labels, "After minus before"]
        else:
            p, g, _, _ = _preview(result, metrics)
            _same(grid, g)
            mask = np.isfinite(fields[-1])
            if not np.allclose(
                fields[-1][mask], p[mask], rtol=1e-10, atol=1e-12
            ):
                raise ValueError("Forecast slice differs from result")
            axes = base._panels(fig, (2, 2))
            all_fields = fields
            all_labels = labels
        for i, (axis, a, label) in enumerate(zip(axes, all_fields, all_labels)):
            signed = op == "optical_before_after" and i == 2
            cart = base._map(
                axis,
                fig,
                a,
                grid,
                area,
                label,
                unit,
                "RdBu_r" if signed else "viridis",
                signed,
                True,
            )
            if not signed:
                axis.images[0].set_clim(lo, hi)
        for axis in axes[len(all_fields) :]:
            axis.set_axis_off()
        meta["cartography"] = cart
        return (
            meta,
            "Common-support native fields with shared physical color limits; signed difference uses a separate centered scale. Observation and model output are labeled separately.",
        )
    raise ValueError("Unknown composite atlas recipe")


def figure_size(op):
    if op in ("terrain_mesh", "forecast_cube"):
        return (10.0, 7.5)
    if op in ("terrain_sections", "optical_before_after"):
        return (14.0, 5.8)
    if op == "forecast_plate":
        return (12.0, 10.0)
    return (9.2, 6.8)
