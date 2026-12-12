"""Collection-level scientific composition. Native comparison is distinct from display alignment."""

from dataclasses import dataclass
import math
import numpy as np

from . import research_atlas as atlas
from . import research_figure_style as style
from .research_atlas_composition import mesh_faces, _paired
from orchestration.reproducibility import canonical_hash

# These are separate collection-level products, not single-step FigureRequests.
PRODUCTS = {
    "slope_method_plate": "Horn and Zevenbergen–Thorne slope comparison",
    "routing_method_plate": "D8, D-infinity and MFD routing comparison",
    "terrain_hydrology_plate": "Terrain and drainage scientific overview",
    "terrain_optical_plate": "Terrain and optical index overview",
    "terrain_optical_drape": "Optical index draped on three-dimensional terrain",
    "terrain_optical_bivariate": "Elevation and optical index joint spatial classes",
    "native_path_profile": "Native-grid path transect",
    "directed_channel_network": "Directed native D8 channel network and longest routed path",
}


@dataclass
class Layer:
    values: np.ndarray
    grid: dict
    quantity: str
    unit: str
    source: dict

    def __post_init__(self):
        self.values = np.asarray(self.values, dtype=np.float64)
        atlas._grid(self.grid, self.values)
        if np.isinf(self.values).any():
            raise ValueError("Infinite native evidence")
        if not isinstance(self.quantity, str) or not isinstance(self.unit, str):
            raise ValueError("Missing layer semantics")

    def receipt(self):
        return {
            "quantity": self.quantity,
            "unit": self.unit,
            "grid": self.grid,
            "native_digest": atlas._digest(self.values),
            "native_valid_pixels": int(np.isfinite(self.values).sum()),
            "source": self.source,
        }


def same_grid(a, b):
    from pyproj import CRS

    return (
        a["shape"] == b["shape"]
        and a["affine"] == b["affine"]
        and CRS.from_user_input(a["crs"]) == CRS.from_user_input(b["crs"])
    )


def common_native(layers):
    if not layers or any(
        not same_grid(layers[0].grid, x.grid) for x in layers[1:]
    ):
        raise atlas.SpatialSupportError(
            "Pixel comparisons require exactly matching native grids"
        )
    mask = np.logical_and.reduce([np.isfinite(l.values) for l in layers])
    if not mask.any():
        raise atlas.SpatialSupportError("No common native support")
    return [np.where(mask, l.values, np.nan) for l in layers], mask


def display_align(layer, target):
    """Nearest source-cell assignment for visualization only; no scientific fusion."""
    if same_grid(layer.grid, target):
        return layer.values.copy(), {
            "method": "native_identity",
            "source_grid": layer.grid,
            "target_grid": target,
        }
    from rasterio.warp import reproject, Resampling
    from affine import Affine

    out = np.full(target["shape"], np.nan, dtype=np.float64)
    reproject(
        layer.values,
        out,
        src_transform=Affine(*layer.grid["affine"][:6]),
        src_crs=layer.grid["crs"],
        src_nodata=np.nan,
        dst_transform=Affine(*target["affine"][:6]),
        dst_crs=target["crs"],
        dst_nodata=np.nan,
        resampling=Resampling.nearest,
        init_dest_nodata=True,
        num_threads=1,
    )
    return out, {
        "method": "nearest_source_cell_display_only",
        "source_grid": layer.grid,
        "target_grid": target,
        "qualification": "Not a new scientific observation, interpolation, or resolution improvement.",
    }


def aggregate_nested(layer, target):
    """Exact area-weighted means for complete, integer-nested metre-grid cells."""
    from pyproj import CRS

    a, b = layer.grid, target
    if CRS.from_user_input(a["crs"]) != CRS.from_user_input(b["crs"]):
        raise atlas.SpatialSupportError(
            "Quantitative aggregation requires the same projected CRS"
        )
    f, g = a["affine"], b["affine"]
    rx, ry = g[0] / f[0], g[4] / f[4]
    ox, oy = (g[2] - f[2]) / f[0], (g[5] - f[5]) / f[4]
    exact = lambda v: abs(v - round(v)) <= 1e-8
    if not all(exact(v) for v in (rx, ry, ox, oy)) or not (
        1 <= round(rx) <= 64 and 1 <= round(ry) <= 64
    ):
        raise atlas.SpatialSupportError(
            "Grids are not integer-nested on exact source-cell edges"
        )
    rx, ry, ox, oy = map(lambda v: int(round(v)), (rx, ry, ox, oy))
    # Coarse cells must be entirely inside the source grid, and every fine
    # cell must be valid. Partial coverage is never silently averaged.
    h, w = b["shape"]
    sh, sw = a["shape"]
    x0 = max(0, math.ceil(-ox / rx))
    x1 = min(w, math.floor((sw - ox) / rx))
    y0 = max(0, math.ceil(-oy / ry))
    y1 = min(h, math.floor((sh - oy) / ry))
    out = np.full((h, w), np.nan)
    side = max(1, min(128, math.isqrt(max(1, 250000 // (rx * ry)))))
    for y in range(y0, y1, side):
        for x in range(x0, x1, side):
            ye, xe = min(y + side, y1), min(x + side, x1)
            block = layer.values[
                oy + y * ry : oy + ye * ry, ox + x * rx : ox + xe * rx
            ]
            cells = block.reshape(ye - y, ry, xe - x, rx)
            good = np.isfinite(cells).all(axis=(1, 3))
            out[y:ye, x:xe] = np.where(
                good,
                np.where(np.isfinite(cells), cells, 0).mean(axis=(1, 3)),
                np.nan,
            )
    if not np.isfinite(out).any():
        raise atlas.SpatialSupportError(
            "No fully supported nested aggregate cells"
        )
    return out, {
        "method": "exact_nested_area_mean",
        "source_grid": a,
        "target_grid": b,
        "fine_cells_per_target": rx * ry,
        "minimum_valid_fraction": 1.0,
        "aggregated_digest": atlas._digest(out),
        "valid_pixels": int(np.isfinite(out).sum()),
    }


def automatic_vertices(layer):
    """Span the supported AOI along its longer projected dimension."""
    valid = np.isfinite(layer.values)
    rows, cols = np.nonzero(valid)
    if len(rows) < 2:
        raise atlas.SpatialSupportError(
            "Too few cells for an automatic transect"
        )
    f = layer.grid["affine"]
    if (cols.max() - cols.min()) * f[0] >= (rows.max() - rows.min()) * (-f[4]):
        mid = (rows.min() + rows.max()) / 2
        ids = [
            np.argmin(np.where(cols == edge, abs(rows - mid), np.inf))
            for edge in (cols.min(), cols.max())
        ]
    else:
        mid = (cols.min() + cols.max()) / 2
        ids = [
            np.argmin(np.where(rows == edge, abs(cols - mid), np.inf))
            for edge in (rows.min(), rows.max())
        ]
    return [
        [
            float(f[2] + (cols[i] + 0.5) * f[0]),
            float(f[5] + (rows[i] + 0.5) * f[4]),
        ]
        for i in ids
    ]


def path_cells(vertices, grid, max_intervals=20000):
    """Exact grid-edge partition of a projected polyline, retaining outside intervals.

    A line exactly on a grid boundary uses the half-open floor convention.
    Lengths are projected distances, not geodesic lengths. No raster interpolation.
    """
    v = np.asarray(vertices, dtype=np.float64)
    if (
        v.ndim != 2
        or v.shape[1] != 2
        or not 2 <= len(v) <= 256
        or not np.isfinite(v).all()
    ):
        raise ValueError("Invalid projected transect vertices")
    h, w = grid["shape"]
    a = grid["affine"]
    dx, dy = a[0], -a[4]
    pix = np.column_stack(((v[:, 0] - a[2]) / dx, (a[5] - v[:, 1]) / dy))
    rows = []
    distance = 0.0
    for i, (p, q) in enumerate(zip(pix[:-1], pix[1:])):
        d = q - p
        length = float(np.linalg.norm(v[i + 1] - v[i]))
        if not length:
            continue
        cuts = [0.0, 1.0]
        for axis, limit in ((0, w), (1, h)):
            if d[axis] == 0:
                continue
            lo = max(0, math.ceil(min(p[axis], q[axis])))
            hi = min(limit, math.floor(max(p[axis], q[axis])))
            if hi - lo + 1 > max_intervals:
                raise ValueError("Transect interval budget exceeded")
            cuts.extend(
                float(t)
                for edge in range(lo, hi + 1)
                if 0 < (t := (edge - p[axis]) / d[axis]) < 1
            )
        # Coincident corner intersections may differ by a few ulps.
        unique = []
        for t in sorted(cuts):
            if not unique or t - unique[-1] > 1e-12:
                unique.append(t)
        unique[0] = 0.0
        unique[-1] = 1.0
        for left, right in zip(unique[:-1], unique[1:]):
            x, y = p + (left + right) * 0.5 * d
            c, r = math.floor(x), math.floor(y)
            rows.append(
                (distance + left * length, distance + right * length, r, c)
                if 0 <= r < h and 0 <= c < w
                else (
                    distance + left * length,
                    distance + right * length,
                    -1,
                    -1,
                )
            )
            if len(rows) > max_intervals:
                raise ValueError("Transect interval budget exceeded")
        distance += length
    if not rows:
        raise ValueError("Transect has zero length")
    return rows, distance


def profile_values(layer, vertices):
    rows, total = path_cells(vertices, layer.grid)
    values = np.asarray(
        [layer.values[r, c] if r >= 0 else np.nan for _, _, r, c in rows]
    )
    lengths = np.asarray([end - start for start, end, _, _ in rows])
    valid = np.isfinite(values)
    return (
        rows,
        values,
        {
            "length_m": total,
            "supported_length_m": float(lengths[valid].sum()),
            "unsupported_length_m": float(lengths[~valid].sum()),
            "interval_count": len(rows),
            "value_digest": atlas._digest(values),
        },
    )


def _panels(fig, n, cols):
    fig.clear()
    fig.get_layout_engine().set(
        rect=(0.02, 0.075, 0.97, 0.90), w_pad=0.10, h_pad=0.10
    )
    axes = fig.subplots(math.ceil(n / cols), cols, squeeze=False).ravel()
    for ax in axes[n:]:
        ax.set_axis_off()
    return axes[:n]


def _map(
    axis, fig, l, area, title=None, *, values=None, signed=False, limits=None
):
    a = l.values if values is None else values
    cart = atlas._map(
        axis,
        fig,
        a,
        l.grid,
        area,
        title or l.quantity,
        l.unit,
        "RdBu_r" if signed else "viridis",
        signed,
        True,
    )
    if limits is not None:
        axis.images[0].set_clim(*limits)
    return cart


def _native_difference_plate(fig, layers, area, log=False):
    from itertools import combinations

    values, mask = common_native(layers)
    n = len(layers)
    if len({l.unit for l in layers}) != 1:
        raise ValueError("Comparison field units differ")
    if log and any(np.nanmin(a) < 0 for a in values):
        raise ValueError("Contributing area must be nonnegative")
    if log:
        values = [np.log1p(a) for a in values]
    pairs = list(combinations(range(n), 2))
    axes = _panels(fig, n + len(pairs), n)
    low = min(float(np.nanmin(a)) for a in values)
    high = max(float(np.nanmax(a)) for a in values)
    unit = "log(1 + area / 1 m²)" if log else layers[0].unit
    cart = None
    delta = []
    for j, (l, v) in enumerate(zip(layers, values)):
        temp = Layer(v, l.grid, l.quantity, unit, l.source)
        cart = _map(axes[j], fig, temp, area, limits=(low, high))
    differences = [values[i] - values[j] for i, j in pairs]
    lim = max(1e-12, max(float(np.nanmax(np.abs(a))) for a in differences))
    for k, ((i, j), a) in enumerate(zip(pairs, differences), n):
        temp = Layer(
            a,
            layers[0].grid,
            layers[i].quantity + " minus " + layers[j].quantity,
            unit,
            {},
        )
        _map(axes[k], fig, temp, area, signed=True, limits=(-lim, lim))
        delta.append(
            {
                "pair": [i, j],
                "digest": atlas._digest(a),
                "mean": float(np.nanmean(a)),
                "mean_absolute": float(np.nanmean(np.abs(a))),
                "rmse": float(np.sqrt(np.nanmean(a * a))),
            }
        )
    return (
        {
            "cartography": cart,
            "common_pixels": int(mask.sum()),
            "shared_limits": [low, high],
            "difference_limits": [-lim, lim],
            "differences": delta,
            "unit": unit,
        },
        "Common-support native-grid algorithm comparison; shared color scales and explicit signed differences. No resampling or independent accuracy claim.",
    )


def _drape(fig, terrain, optical, area):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable

    mapped, alignment = display_align(optical, terrain.grid)
    mask = np.isfinite(terrain.values) & np.isfinite(mapped)
    z = np.where(mask, terrain.values, np.nan)
    faces, stride = mesh_faces(z, terrain.grid)
    f = terrain.grid["affine"]
    rr = np.rint((faces[:, :, 1] - f[5]) / f[4] - 0.5).astype(int)
    cc = np.rint((faces[:, :, 0] - f[2]) / f[0] - 0.5).astype(int)
    color = mapped[rr, cc].mean(axis=1)
    norm = Normalize(
        float(np.nanmin(mapped[mask])), float(np.nanmax(mapped[mask]))
    )
    mapper = ScalarMappable(norm=norm, cmap="viridis")
    fig.clear()
    axis = fig.add_subplot(111, projection="3d")
    axis.add_collection3d(
        Poly3DCollection(
            faces,
            facecolors=mapper.to_rgba(color),
            edgecolors="none",
            rasterized=True,
        )
    )
    low = faces.min(axis=(0, 1))
    high = np.maximum(faces.max(axis=(0, 1)), low + 1e-9)
    axis.set(
        xlim=(low[0], high[0]),
        ylim=(low[1], high[1]),
        zlim=(low[2], high[2]),
        xlabel="Easting (m)",
        ylabel="Northing (m)",
        zlabel="Elevation (m)",
    )
    axis.set_box_aspect(np.maximum(high - low, 1.0))
    axis.view_init(elev=34, azim=-125)
    fig.colorbar(
        mapper,
        ax=axis,
        label=optical.quantity + " (" + optical.unit + ")",
        shrink=0.65,
        pad=0.1,
    )
    return (
        {
            "alignment": alignment,
            "common_pixels": int(mask.sum()),
            "face_count": len(faces),
            "display_stride_cells": stride,
            "vertical_exaggeration": 1.0,
            "mesh_digest": atlas._digest(faces),
            "color_digest": atlas._digest(color),
        },
        "Native terrain mesh colored by the measured optical index assigned to terrain cell centers. Display alignment only; no satellite RGB texture, invented building heights or quantitative fusion.",
    )


def render_plate(kind, layers, area, *, vertices=None):
    from matplotlib.figure import Figure
    from matplotlib import rc_context
    from .research_figures import _save, _RENDER_LOCK

    if kind not in PRODUCTS:
        raise ValueError("Unknown collection cartography product")
    size = (14.0, 9.0) if kind == "routing_method_plate" else (13.0, 7.4)
    with _RENDER_LOCK, rc_context(style.rc()):
        fig = Figure(figsize=size, layout="constrained")
        fig.get_layout_engine().set(
            rect=(0.02, 0.075, 0.97, 0.90), w_pad=0.08, h_pad=0.08
        )
        if kind in ("slope_method_plate", "routing_method_plate"):
            count = 2 if kind == "slope_method_plate" else 3
            if len(layers) != count:
                raise ValueError("Incorrect method comparison count")
            data, caption = _native_difference_plate(
                fig, layers, area, log=kind == "routing_method_plate"
            )
        elif kind in ("terrain_hydrology_plate", "terrain_optical_plate"):
            if not 2 <= len(layers) <= 4:
                raise ValueError("Overview requires two to four layers")
            axes = _panels(fig, len(layers), 2)
            maps = [_map(ax, fig, l, area) for ax, l in zip(axes, layers)]
            data = {"panels": maps, "native_grids": [l.grid for l in layers]}
            caption = "Co-located scientific overview: each panel retains its own native grid, units and mask. Not a pixel-level correlation or fusion."
        elif kind == "terrain_optical_drape":
            if len(layers) != 2 or layers[0].unit != "m":
                raise ValueError("Drape needs elevation and one optical field")
            data, caption = _drape(fig, *layers, area)
        elif kind == "terrain_optical_bivariate":
            if len(layers) != 2:
                raise ValueError("Bivariate plate requires two layers")
            a, b = layers
            if same_grid(a.grid, b.grid):
                av, bv, g = a.values, b.values, a.grid
                alignment = {"method": "native_identity", "grid": g}
            elif a.grid["affine"][0] >= b.grid["affine"][0] and abs(
                a.grid["affine"][4]
            ) >= abs(b.grid["affine"][4]):
                from .research_atlas_overlap import remap_intensive

                bv, alignment = remap_intensive(b, a.grid)
                av, g = a.values, a.grid
            else:
                from .research_atlas_overlap import remap_intensive

                av, alignment = remap_intensive(a, b.grid)
                bv, g = b.values, b.grid
            ax = fig.add_subplot(111)
            data, caption = _paired(
                ax, fig, av, bv, g, area, ("Elevation", b.quantity)
            )
            data["alignment"] = alignment
            caption += " Coarser-grid quantitative aggregation uses exact projected rectangle overlaps, a piecewise-constant source-cell model and complete target-cell support."
        elif kind == "directed_channel_network":
            if len(layers) != 2 or not same_grid(
                layers[0].grid, layers[1].grid
            ):
                raise ValueError(
                    "Channel map requires aligned basin and direction fields"
                )
            from .research_atlas_routing import graph
            from matplotlib.collections import LineCollection

            basin, codes = layers
            if basin.source.get("output_sha256") != codes.source.get(
                "output_sha256"
            ):
                raise atlas.SpatialSupportError(
                    "Basin and channel edges must originate from the same verified network result"
                )
            start, end, path, data = graph(
                codes.values,
                codes.grid,
                expected_edges=codes.source.get("channel_edges"),
                expected_length=codes.source.get("channel_length_m"),
            )
            if not len(start):
                raise atlas.SpatialSupportError("No directed channel edges")
            ax = fig.add_subplot(111)
            cart = _map(
                ax, fig, basin, area, "Dominant basin and D8 channel network"
            )
            ax.add_collection(
                LineCollection(
                    np.stack((start, end), axis=1),
                    colors="#326d91",
                    linewidths=0.65,
                    zorder=7,
                    rasterized=True,
                )
            )
            if len(path) > 1:
                ax.plot(
                    path[:, 0],
                    path[:, 1],
                    color="#e6a13b",
                    linewidth=1.5,
                    zorder=8,
                    label="Longest routed channel path",
                )
            stride = max(1, math.ceil(len(start) / 650))
            p = start[::stride]
            delta = end[::stride] - p
            ax.quiver(
                p[:, 0],
                p[:, 1],
                delta[:, 0],
                delta[:, 1],
                angles="xy",
                scale_units="xy",
                scale=1,
                color="#173f57",
                width=0.002,
                zorder=9,
            )
            data.update(
                cartography=cart,
                display_arrow_stride=stride,
                path_digest=atlas._digest(path),
            )
            caption = "Every line is a verified thresholded D8 receiver edge; sampled arrows indicate downstream direction. Highlighted path is the longest connected graph path, not a measured river or water velocity."
        elif kind == "native_path_profile":
            if len(layers) != 1 or vertices is None:
                raise ValueError(
                    "Path profile requires one layer and projected vertices"
                )
            l = layers[0]
            axes = _panels(fig, 2, 2)
            cart = _map(axes[0], fig, l, area)
            v = np.asarray(vertices)
            axes[0].plot(v[:, 0], v[:, 1], color="#c13c35", linewidth=1.3)
            rows, values, data = profile_values(l, vertices)
            if not data["supported_length_m"] > 0:
                raise atlas.SpatialSupportError(
                    "No valid cells intersect the selected path"
                )
            segments = [
                [(a, y), (b, y)]
                for (a, b, _, _), y in zip(rows, values)
                if np.isfinite(y)
            ]
            from matplotlib.collections import LineCollection

            axes[1].add_collection(
                LineCollection(segments, colors=style.BLUE, linewidths=1.2)
            )
            axes[1].autoscale_view()
            axes[1].set_xlim(0, data["length_m"])
            axes[1].set(
                xlabel="Projected path distance (m)",
                ylabel=l.unit,
                title="Native cell intervals",
            )
            axes[1].grid(alpha=0.25)
            data.update(
                cartography=cart, vertices_projected=v.tolist(), grid=l.grid
            )
            caption = "Exact projected polyline/grid intersections. Each horizontal segment is the original value in one native cell; unsupported intervals are gaps, not interpolated surfaces."
        else:
            raise ValueError("Unknown product")
        data["source_layers"] = [l.receipt() for l in layers]
        identity = canonical_hash(data["source_layers"])
        data["source_hash_prefix"] = identity[:12]
        fig.suptitle(
            PRODUCTS[kind],
            x=0.025,
            ha="left",
            fontsize=15,
            fontweight="semibold",
        )
        style.footer(
            fig, kind=kind, step="collection", caption=caption, plot_data=data
        )
        png, svg = _save(fig, 200)
        quality = {
            **style.validate_artifacts(png, svg),
            "dpi": 200,
            **style.native_color_receipt(fig),
        }
        return (
            png,
            svg,
            {
                "kind": kind,
                "title": PRODUCTS[kind],
                "caption": caption,
                "status": "rendered",
                "source_layers_sha256": identity,
                "data": data,
                "render_quality": quality,
            },
        )
