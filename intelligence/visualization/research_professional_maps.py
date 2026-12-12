"""Professional map sheets on verified geographic context and native scientific evidence."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import math
import json

import numpy as np

from . import research_atlas as atlas
from . import research_figure_style as style
from .research_atlas_collection import Layer
from .research_basemap import project, ATTRIBUTION
from orchestration.reproducibility import canonical_hash

LAYOUTS = {
    "a4-landscape": (11.69, 8.27),
    "a3-landscape": (16.54, 11.69),
    "a4-portrait": (8.27, 11.69),
}
THEMES = {
    "reference": {
        "background": "#eef3f5",
        "water": "#b7dce9",
        "park": "#dce9d3",
        "coastline": "#3b839e",
        "waterway": "#599cba",
        "boundary": "#9278a4",
        "major_road": "#b77d40",
        "local_road": "#89969c",
    },
    "terrain": {
        "background": "#f1efe7",
        "water": "#bfdce8",
        "park": "#cbdcb9",
        "coastline": "#477b93",
        "waterway": "#5795af",
        "boundary": "#9b8491",
        "major_road": "#976f48",
        "local_road": "#a09b8e",
    },
    "engineering": {
        "background": "#f4f4f2",
        "water": "#c2dbe6",
        "park": "#dce1d7",
        "coastline": "#456e84",
        "waterway": "#56899d",
        "boundary": "#666c7a",
        "major_road": "#976a3f",
        "local_road": "#8b9296",
    },
    "imagery": {
        "background": "#e5e8eb",
        "water": "#b9d9e8",
        "park": "#c4d8bf",
        "coastline": "#c9f0ff",
        "waterway": "#a9dcef",
        "boundary": "#b9a2d2",
        "major_road": "#f2d49a",
        "local_road": "#e8e8e8",
    },
}
MAX_RGB_BYTES = 256 * 1024**2


def file_digest(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


@dataclass
class RGBSource:
    path: Path
    digest: str
    bands: dict
    attribution: str
    date: str

    @classmethod
    def load(cls, manifest):
        from datetime import date

        p = Path(manifest)
        with p.open("rb") as f:
            raw = f.read(16001)
        if len(raw) > 16000:
            raise ValueError("RGB manifest too large")
        d = json.loads(raw)
        if d.get("reflectance_confirmed") is not True:
            raise ValueError(
                "Explicit calibrated reflectance confirmation required"
            )
        file = Path(d["path"])
        file = file if file.is_absolute() else p.parent / file
        bands = d["bands"]
        roles = {"red", "green", "blue", "nir", "swir1", "swir2"}
        if (
            not {"red", "green", "blue"} <= set(bands) <= roles
            or any(type(v) is not int or v < 1 for v in bands.values())
            or len(set(bands.values())) != len(bands)
        ):
            raise ValueError("Invalid RGB band roles")
        if (
            not isinstance(d["attribution"], str)
            or not 1 <= len(d["attribution"]) <= 240
            or date.fromisoformat(d["date"]).isoformat() != d["date"]
        ):
            raise ValueError("Missing RGB source date or attribution")
        if (
            not file.is_file()
            or not 0 < file.stat().st_size <= MAX_RGB_BYTES
            or file_digest(file) != d["sha256"]
        ):
            raise ValueError("RGB source byte identity differs")
        return cls(file, d["sha256"], bands, d["attribution"], d["date"])

    def display(self, crs, extent, roles):
        import rasterio
        from rasterio.transform import from_bounds
        from rasterio.warp import reproject, Resampling

        if not set(roles) <= set(self.bands):
            raise atlas.SpatialSupportError(
                "Required RGB spectral roles unavailable"
            )
        if file_digest(self.path) != self.digest:
            raise ValueError("RGB source changed")
        x, X, y, Y = extent
        w = max(1, round(1600 * (X - x) / max(X - x, Y - y)))
        h = max(1, round(1600 * (Y - y) / max(X - x, Y - y)))
        transform = from_bounds(x, y, X, Y, w, h)
        rgb = []
        with rasterio.open(self.path) as ds:
            if (
                ds.driver != "GTiff"
                or ds.crs is None
                or ds.gcps[0]
                or ds.rpcs
                or len(ds.files) != 1
                or ds.width * ds.height > 16_000_000
            ):
                raise ValueError(
                    "RGB requires a bounded self-contained georeferenced GeoTIFF"
                )
            for role in roles:
                i = self.bands[role]
                if not 1 <= i <= ds.count:
                    raise ValueError("Missing approved RGB band")
                scale, offset = ds.scales[i - 1], ds.offsets[i - 1]
                if not (
                    math.isfinite(scale) and scale > 0 and math.isfinite(offset)
                ):
                    raise ValueError("Invalid RGB calibration")
                src = ds.read(i, masked=True).astype(np.float32).filled(np.nan)
                src = src * scale + offset
                src[(src < 0) | (src > 1) | ~np.isfinite(src)] = np.nan
                out = np.full((h, w), np.nan, np.float32)
                reproject(
                    src,
                    out,
                    src_transform=ds.transform,
                    src_crs=ds.crs,
                    src_nodata=np.nan,
                    dst_transform=transform,
                    dst_crs=crs,
                    dst_nodata=np.nan,
                    resampling=Resampling.nearest,
                    num_threads=1,
                )
                rgb.append(out)
        if file_digest(self.path) != self.digest:
            raise ValueError("RGB source changed during rendering")
        a = np.stack(rgb, axis=-1)
        valid = np.isfinite(a).all(axis=-1)
        if not valid.any():
            raise atlas.SpatialSupportError("No RGB coverage on display extent")
        out = np.zeros((h, w, 4), np.float32)
        out[:, :, :3] = np.where(
            valid[:, :, None], np.clip(a / 0.3, 0, 1) ** (1 / 2.2), 0
        )
        out[:, :, 3] = valid
        return out, {
            "source_sha256": self.digest,
            "roles": list(roles),
            "date": self.date,
            "attribution": self.attribution,
            "display_shape": [h, w],
            "display_affine": list(transform),
            "display_valid_pixels": int(valid.sum()),
            "stretch_reflectance": [0, 0.3],
            "gamma": 2.2,
            "resampling": "nearest_display_only",
        }


def _polygon_patch(poly, color):
    from matplotlib.path import Path as MPath
    from matplotlib.patches import PathPatch
    from shapely.geometry.polygon import orient

    p = orient(poly, sign=1.0)
    rings = [p.exterior, *p.interiors]
    v = []
    c = []
    for ring in rings:
        a = np.asarray(ring.coords)
        v.extend(a.tolist())
        c.extend(
            [MPath.MOVETO] + [MPath.LINETO] * (len(a) - 2) + [MPath.CLOSEPOLY]
        )
    return PathPatch(MPath(v, c), facecolor=color, edgecolor="none", zorder=1)


def _background(ax, projected, theme, foreground=False):
    from matplotlib.collections import LineCollection

    lines, polys, _ = projected
    c = THEMES[theme]
    if not foreground:
        ax.set_facecolor(c["background"])
        for k, parts in polys.items():
            for p in parts:
                ax.add_patch(_polygon_patch(p, c[k]))
    widths = {
        "coastline": 1.15,
        "water": 0.65,
        "waterway": 0.65,
        "boundary": 0.7,
        "major_road": 1.15,
        "local_road": 0.35,
    }
    counts = {}
    for k in widths:
        if k not in lines or (
            foreground
            and k not in ("coastline", "major_road", "waterway", "boundary")
        ):
            continue
        ax.add_collection(
            LineCollection(
                lines[k],
                colors=c[k],
                linewidths=widths[k],
                linestyles="dashed" if k == "boundary" else "solid",
                alpha=0.85 if foreground else 0.75,
                zorder=5 if foreground else 1.5,
                rasterized=True,
            )
        )
        counts[k] = len(lines[k])
    return counts


def _labels(ax, labels, limit=18):
    from matplotlib import patheffects
    from matplotlib.font_manager import findfont, FontProperties
    from matplotlib.ft2font import FT2Font
    from matplotlib.transforms import Bbox

    font = FT2Font(findfont(FontProperties(family="DejaVu Sans")))
    chars = font.get_charmap()
    ax.figure.canvas.draw()
    frame = ax.get_window_extent()
    occupied = []
    names = set()
    drawn = []
    unsupported = 0
    for f in labels:
        name = f["name"]
        if any(ord(c) not in chars for c in name):
            unsupported += 1
            continue
        if name in names or len(drawn) >= limit:
            continue
        for dx, dy in ((4, 5), (4, -9), (-4, 5), (-4, -9)):
            t = ax.annotate(
                name,
                f["xy"],
                xytext=(dx, dy),
                textcoords="offset points",
                ha="left" if dx > 0 else "right",
                va="bottom" if dy > 0 else "top",
                fontsize=7,
                clip_on=True,
                zorder=10,
                color="#263746",
                path_effects=[
                    patheffects.withStroke(linewidth=2.4, foreground="white")
                ],
            )
            b = t.get_window_extent(ax.figure.canvas.get_renderer()).expanded(
                1.12, 1.2
            )
            if not (
                frame.contains(b.x0, b.y0) and frame.contains(b.x1, b.y1)
            ) or any(b.overlaps(k) for k in occupied):
                t.remove()
                continue
            occupied.append(b)
            names.add(name)
            drawn.append(f["id"])
            break
    return {
        "label_ids": drawn,
        "labels_drawn": len(drawn),
        "unsupported_font_labels": unsupported,
        "candidate_labels": len(labels),
    }


def _graticule(ax, crs, extent):
    from pyproj import Transformer
    from matplotlib.collections import LineCollection

    inv = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    fwd = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x, X, y, Y = extent
    lon, lat = inv.transform([x, x, X, X], [y, Y, y, Y])
    lo, hi = min(lon), max(lon)
    bot, top = min(lat), max(lat)
    if hi - lo > 180 or not np.isfinite([lo, hi, bot, top]).all():
        return {"graticule": "unsupported"}
    d = max(hi - lo, top - bot) / 4
    if d <= 0:
        return {"graticule": "unsupported"}
    power = 10 ** math.floor(math.log10(d))
    step = min(v * power for v in (1, 2, 5, 10) if v * power >= d)
    mer = np.arange(math.ceil(lo / step), math.floor(hi / step) + 1) * step
    par = np.arange(math.ceil(bot / step), math.floor(top / step) + 1) * step
    segments = []
    for a in mer:
        xx, yy = fwd.transform(np.full(81, a), np.linspace(bot, top, 81))
        segments.append(np.column_stack((xx, yy)))
    for a in par:
        xx, yy = fwd.transform(np.linspace(lo, hi, 81), np.full(81, a))
        segments.append(np.column_stack((xx, yy)))
    if segments and all(np.isfinite(s).all() for s in segments):
        ax.add_collection(
            LineCollection(
                segments,
                colors="#687d8b",
                linewidths=0.45,
                linestyles="dotted",
                alpha=0.65,
                zorder=6,
            )
        )
    return {
        "graticule": "WGS84 geographic lines",
        "interval_degrees": step,
        "meridians": mer.tolist(),
        "parallels": par.tolist(),
    }


def _orientation(ax, crs, extent):
    from pyproj import Geod, Transformer
    from .research_figure_layout import map_frame, orientation

    map_frame(ax)
    x, X, y, Y = extent
    width = X - x
    height = Y - y
    target = width * 0.18
    power = 10 ** math.floor(math.log10(target))
    scale = max(
        v * power for v in (0.1, 0.2, 0.5, 1, 2, 5) if v * power <= target
    )
    inv = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    fwd = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    px, py = x + 0.91 * width, y + 0.85 * height
    lon, lat = inv.transform(px, py)
    lon2, lat2, _ = Geod(ellps="WGS84").fwd(lon, lat, 0, 100)
    xx, yy = fwd.transform(lon2, lat2)
    d = np.array([xx - px, yy - py])
    norm = np.linalg.norm(d)
    if not norm > 0 or not np.isfinite(d).all():
        raise ValueError("True north direction unavailable")
    d = d / norm * min(width, height) * 0.07
    orientation(
        ax,
        scale,
        tuple(d),
        label="N",
        scale_label=(f"{scale/1000:g} km" if scale >= 1000 else f"{scale:g} m")
        + " (grid)",
    )
    return {
        "grid_scale_bar_m": scale,
        "north": "true_north_at_arrow_position",
        "north_vector_projected": d.tolist(),
        "placement": "external_margin",
    }


def _aoi(ax, area, crs):
    from shapely.geometry import shape
    from shapely.ops import transform
    from pyproj import Transformer

    g = transform(
        Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform,
        shape(area),
    )
    for p in ([g] if g.geom_type == "Polygon" else g.geoms):
        for ring in (p.exterior, *p.interiors):
            ax.plot(*ring.xy, color="white", linewidth=2, zorder=7)
            ax.plot(
                *ring.xy,
                color="#263746",
                linewidth=0.95,
                linestyle="--",
                zorder=8,
            )
    return g


def _theme(tool, has_rgb):
    if has_rgb:
        return "imagery"
    if tool.startswith(("terrain", "hydrology", "distributed_runoff")):
        return "terrain"
    if tool.startswith(("building", "network", "spatial_select")):
        return "engineering"
    return "reference"


def _raster(ax, fig, layer, extent, alpha):
    from matplotlib.colors import LogNorm, ListedColormap, BoundaryNorm
    from matplotlib import colormaps

    a = layer.values
    v = a[np.isfinite(a)]
    q = layer.quantity.lower()
    key = layer.source.get("field", "")
    args = {}
    cmap = "viridis"
    kind = "continuous"
    labels = None
    ticks = None
    if key in (
        "landscape_class",
        "landcover_before",
        "landcover_after",
        "landcover_changed",
        "seasonal_break",
        "hotspot_cluster",
        "temporal_significant",
        "stream_order",
        "terminal_before",
        "terminal_after",
    ) or layer.unit in ("class", "code", "order"):
        codes = np.unique(v)
        if len(codes) > 64:
            raise atlas.SpatialSupportError(
                "Categorical palette exceeds 64 verified codes"
            )
        values = np.where(np.isfinite(a), np.searchsorted(codes, a), np.nan)
        cmap = ListedColormap(
            [
                colormaps["tab20"](i % 20)
                if i < 20
                else colormaps["gist_ncar"](i / len(codes))
                for i in range(len(codes))
            ]
        )
        cmap.set_bad((0, 0, 0, 0))
        args = {
            "norm": BoundaryNorm(np.arange(len(codes) + 1) - 0.5, len(codes))
        }
        ticks = np.arange(len(codes))
        labels = [
            str(int(c)) if c == int(c) else format(c, ".5g") for c in codes
        ]
        kind = "native_categorical"
        a = values
    elif key == "elevation":
        cmap = "terrain"
    elif "slope" in q and "error" not in q and "difference" not in q:
        cmap = "YlOrBr"
    elif "contributing area" in q and v.min() > 0 and v.max() > v.min():
        cmap = "magma"
        args = {"norm": LogNorm(float(v.min()), float(v.max()))}
        kind = "log"
    elif any(
        x in q
        for x in (
            "change",
            "difference",
            "residual",
            "laplacian",
            "curvature",
            "departure",
            "gradient",
            "trend",
            "slope error",
        )
    ):
        lim = max(float(np.max(np.abs(v))), 1e-12)
        args = {"vmin": -lim, "vmax": lim}
        cmap = "RdBu_r"
        kind = "signed_symmetric"
    elif layer.unit in ("probability", "fraction") or "coherence" in q:
        args = {"vmin": 0.0, "vmax": 1.0}
        cmap = "cividis"
        kind = "fixed_0_1"
    elif "water depth" in q or "drainage" in q or "runoff" in q:
        cmap = "YlGnBu"
    elif "uncertainty" in q or "standard deviation" in q:
        cmap = "magma"
    if isinstance(cmap, str):
        cmap = colormaps[cmap].copy()
        cmap.set_bad((0, 0, 0, 0))
    im = style.raster_image(
        ax,
        np.ma.masked_invalid(a),
        extent=atlas._extent(layer.grid),
        origin="upper",
        interpolation="nearest",
        cmap=cmap,
        alpha=alpha,
        zorder=3,
        **args,
    )
    cax = fig.add_axes([0.82, 0.39, 0.022, 0.34])
    cb = fig.colorbar(im, cax=cax, ticks=ticks)
    if labels:
        cb.set_ticklabels(labels)
    cb.set_label(layer.unit, fontsize=8)
    return {
        "grammar": kind,
        "native_value_limits": [float(v.min()), float(v.max())],
        "display_limits": list(map(float, im.get_clim())),
        "opacity": alpha,
        "class_codes": labels,
    }


def render_sheet(
    area,
    context,
    *,
    layer=None,
    features=None,
    cloud=None,
    rgb=None,
    rgb_roles=None,
    title="Study area reference map",
    layout="a4-landscape",
    theme=None,
    relief=None,
):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib import rc_context
    from pyproj import CRS, Transformer
    from shapely.geometry import shape
    from shapely.ops import transform
    from .research_figures import _save, _RENDER_LOCK, json_plot_data

    if layout not in LAYOUTS:
        raise ValueError("Unknown professional sheet layout")
    if sum(x is not None for x in (layer, features, cloud, rgb_roles)) > 1:
        raise ValueError("Select one thematic content source")
    if layer is not None:
        crs = CRS.from_user_input(layer.grid["crs"])
        extent = atlas._extent(layer.grid)
    else:
        p = shape(area).representative_point()
        crs = CRS.from_proj4(
            f"+proj=aeqd +lat_0={p.y} +lon_0={p.x} +datum=WGS84 +units=m +no_defs"
        )
        g = transform(
            Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform,
            shape(area),
        )
        x, y, X, Y = g.bounds
        extent = [x, X, y, Y]
    x, X, y, Y = extent
    margin = 0.055 * max(X - x, Y - y)
    extent = [x - margin, X + margin, y - margin, Y + margin]
    theme = theme or _theme(
        layer.source.get("tool", "") if layer else "", rgb is not None
    )
    if theme not in THEMES:
        raise ValueError("Unknown geographic style")
    projected = project(context, crs, extent)
    rgb_receipt = None
    with _RENDER_LOCK, rc_context(style.rc()):
        fig = Figure(figsize=LAYOUTS[layout], facecolor="white")
        FigureCanvasAgg(fig)
        fig._geofathom_fixed_sheet = True
        ax = fig.add_axes([0.075, 0.22, 0.69, 0.66])
        ax.set_xlim(extent[:2])
        ax.set_ylim(extent[2:])
        ax.set_aspect("equal", adjustable="box")
        base_counts = _background(ax, projected, theme)
        if rgb is not None:
            rgba, rgb_receipt = rgb.display(
                crs, extent, rgb_roles or ("red", "green", "blue")
            )
            style.raster_image(
                ax,
                rgba,
                extent=extent,
                origin="upper",
                interpolation="nearest",
                zorder=2,
            )
        data = {
            "schema": "geofathom-professional-sheet-1",
            "layout": layout,
            "theme": theme,
            "basemap": context.receipt,
            "display_extent": extent,
            "display_crs": crs.to_string(),
        }
        if layer is not None:
            data["scientific_layer"] = layer.receipt()
            data["symbology"] = _raster(ax, fig, layer, extent, 0.72)
            if relief is not None:
                if (
                    relief.shape != layer.values.shape
                    or np.any(np.isfinite(relief) & ~np.isfinite(layer.values))
                    or not np.isfinite(relief).any()
                ):
                    raise ValueError(
                        "Relief support differs from elevation grid"
                    )
                # Native cell-center synthetic illumination, not measured radiance.
                cm = __import__("matplotlib").colormaps["gray"].copy()
                cm.set_bad((0, 0, 0, 0))
                style.raster_image(
                    ax,
                    np.ma.masked_invalid(relief),
                    extent=atlas._extent(layer.grid),
                    origin="upper",
                    interpolation="nearest",
                    cmap=cm,
                    vmin=0,
                    vmax=1,
                    alpha=0.40,
                    zorder=4,
                )
                levels = atlas._contours(
                    ax, layer.values, layer.grid, "#234c60"
                )
                data["relief"] = {
                    "derived_digest": atlas._digest(relief),
                    "azimuths_deg": [45, 135, 225, 315],
                    "altitude_deg": 45,
                    "contour_levels_m": levels,
                    "qualification": "Synthetic illumination on approved native terrain gradients.",
                }
        elif features is not None:
            from matplotlib.collections import LineCollection

            tr = Transformer.from_crs(
                "EPSG:4326", crs, always_xy=True
            ).transform
            lines = []
            points = []

            def add(g):
                if g.is_empty:
                    return
                if g.geom_type == "Polygon":
                    for ring in (g.exterior, *g.interiors):
                        lines.append(np.asarray(ring.coords)[:, :2])
                elif g.geom_type in ("LineString", "LinearRing"):
                    lines.append(np.asarray(g.coords)[:, :2])
                elif g.geom_type == "Point":
                    points.append((g.x, g.y))
                elif hasattr(g, "geoms"):
                    for part in g.geoms:
                        add(part)

            if len(features) > 50000:
                raise ValueError("Feature display budget exceeded")
            for f in features:
                add(transform(tr, shape(f["geometry"])))
            if lines:
                ax.add_collection(
                    LineCollection(
                        lines,
                        colors="#a33d38",
                        linewidths=1.2,
                        zorder=6,
                        rasterized=True,
                    )
                )
            if points:
                p = np.asarray(points)
                ax.scatter(*p.T, s=14, c="#a33d38", zorder=6)
            data["returned_feature_count"] = len(features)
        elif cloud is not None:
            p = np.asarray(cloud["points"], float)
            if (
                p.ndim != 2
                or p.shape[1] != 3
                or not 1 <= len(p) <= 12000
                or not np.isfinite(p).all()
            ):
                raise ValueError("Invalid point sample")
            tr = Transformer.from_crs(
                "EPSG:" + str(cloud["epsg"]), crs, always_xy=True
            )
            xx, yy = tr.transform(p[:, 0], p[:, 1])
            im = ax.scatter(
                xx,
                yy,
                c=p[:, 2],
                s=3,
                cmap="terrain",
                zorder=6,
                rasterized=True,
            )
            fig.colorbar(
                im,
                cax=fig.add_axes([0.82, 0.39, 0.022, 0.34]),
                label="Elevation (m)",
            )
            data["point_sample"] = {
                "displayed": len(p),
                "population": cloud["population"],
                "sampling": cloud["sampling"],
            }
        data["rgb"] = rgb_receipt
        _background(ax, projected, theme, foreground=True)
        _aoi(ax, area, crs)
        ax.set_xlim(extent[:2])
        ax.set_ylim(extent[2:])
        ax.set_xlabel("Projected easting (m)")
        ax.set_ylabel("Projected northing (m)")
        data["graticule"] = _graticule(ax, crs, extent)
        data["orientation"] = _orientation(ax, crs, extent)
        data["background_segments"] = base_counts
        data["labels"] = _labels(ax, projected[2])
        fig.text(
            0.79,
            0.14,
            "CRS: "
            + (
                crs.to_authority()[0] + ":" + crs.to_authority()[1]
                if crs.to_authority()
                else "Local AEQD"
            ),
            fontsize=7,
        )
        from matplotlib.lines import Line2D

        legend = [
            Line2D(
                [0],
                [0],
                color="#263746",
                linestyle="--",
                label="Study boundary",
            )
        ]
        for k in (
            "coastline",
            "waterway",
            "major_road",
            "local_road",
            "boundary",
        ):
            if k in base_counts:
                legend.append(
                    Line2D(
                        [0],
                        [0],
                        color=THEMES[theme][k],
                        label=k.replace("_", " ").title(),
                    )
                )
        if features is not None:
            legend.append(
                Line2D([0], [0], color="#a33d38", label="Returned features")
            )
        fig.legend(
            handles=legend,
            loc="upper left",
            bbox_to_anchor=(0.79, 0.90),
            frameon=False,
            fontsize=8,
        )
        fig.text(
            0.075,
            0.94,
            title[:150],
            fontsize=16,
            fontweight="semibold",
            ha="left",
        )
        fig.text(
            0.075,
            0.905,
            "GEOFATHOM   /   PROFESSIONAL SCIENTIFIC CARTOGRAPHY",
            fontsize=8,
            color=style.MUTED,
        )
        fig.text(0.075, 0.085, ATTRIBUTION, fontsize=8)
        if rgb_receipt:
            fig.text(
                0.075,
                0.062,
                rgb_receipt["attribution"]
                + " · "
                + rgb_receipt["date"]
                + " · RGB display only",
                fontsize=7,
            )
        fig.text(
            0.075,
            0.039,
            "Native thematic values retained; geographic background is contextual. Grid scale is projected distance.",
            fontsize=7,
            color=style.MUTED,
        )
        if layer is not None:
            fig.text(
                0.79, 0.28, "Native grid", fontsize=9, fontweight="semibold"
            )
            a = layer.grid["affine"]
            fig.text(0.79, 0.25, f"{a[0]:g} × {-a[4]:g} m", fontsize=8)
            fig.text(
                0.79,
                0.225,
                f"{int(np.isfinite(layer.values).sum()):,} valid cells",
                fontsize=8,
            )
            fig.text(
                0.79,
                0.20,
                "Evidence " + str(layer.source["output_sha256"])[:12],
                fontsize=7,
            )
        png, svg = _save(fig, 240)
        quality = {
            **style.validate_artifacts(png, svg),
            "dpi": 240,
            **style.native_color_receipt(fig),
        }
        return (
            png,
            svg,
            {
                "title": title,
                "data": json_plot_data(data),
                "render_quality": quality,
            },
        )
