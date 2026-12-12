"""Publication rendering primitives. All displayed values derive from verified evidence.

Grid north is explicitly distinguished from true north. No interpolated
scientific values, external basemaps or inferred uncertainty are introduced.
"""

import io
import math
import xml.etree.ElementTree as ET

import numpy as np

PROFILE = "geofathom-publication-v4"
INK = "#263746"
MUTED = "#586b78"
BLUE = "#286d98"
ORANGE = "#b65b25"
TEAL = "#178579"
MASK = "#e3e7ea"
RC = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 12,
    "axes.titleweight": "semibold",
    "axes.edgecolor": "#82939d",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.65,
    "grid.color": "#ced8df",
    "grid.linewidth": 0.55,
    "grid.alpha": 0.65,
    "axes.prop_cycle": None,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "legend.frameon": False,
    "legend.fontsize": 8,
    "lines.linewidth": 1.5,
    "svg.fonttype": "none",
    "svg.hashsalt": PROFILE,
    "axes.unicode_minus": True,
}


# A valid cycler is constructed at runtime rather than changing global rcParams.
def rc():
    from cycler import cycler

    return {
        **RC,
        "axes.prop_cycle": cycler(
            color=[BLUE, ORANGE, TEAL, "#785b9d", "#8b7747", "#4f777e"]
        ),
    }


def figure_size(kind, family=None):
    if kind == "aspect_rose":
        return (7.4, 5.7)
    if kind == "slope_map":
        return (12.2, 6.0)
    if kind.endswith("_map") or family in (
        "vector",
        "preview",
        "field",
        "cloud_map",
    ):
        return (8.3, 5.8)
    if family in ("matrix", "transition"):
        return (8.3, 6.0)
    return (8.3, 4.8)


def style_axes(ax, title):
    ax.set_title(title, loc="left", pad=12)
    if ax.name == "polar":
        ax.spines["polar"].set_color("#a4b2bc")
        ax.grid(color="#c8d3dc", alpha=0.8)
    else:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(length=3, width=0.65)
        ax.set_axisbelow(True)


def human_label(key):
    labels = {
        "elevation_min_m": "Minimum elevation",
        "elevation_mean_m": "Mean elevation",
        "elevation_max_m": "Maximum elevation",
        "mean_slope_deg": "Mean slope",
        "maximum_slope_deg": "Maximum slope",
        "horn_mean_slope_deg": "Horn",
        "zt_mean_slope_deg": "Zevenbergen–Thorne",
    }
    return labels.get(str(key), str(key).replace("_", " "))


def fmt(value):
    return f"{value:,.4g}" if value != 0 else "0"


def masked_cmap(name):
    import matplotlib

    cmap = matplotlib.colormaps[name].copy()
    cmap.set_bad(MASK)
    return cmap


def map_context(ax, crs_input, *, grid=None, area=None, compact=False):
    """Decorate a projected map without changing extent or data resolution."""
    from pyproj import CRS, Transformer
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter
    from shapely.geometry import shape
    from shapely.ops import transform
    from .research_figure_layout import map_frame, orientation

    map_frame(ax)
    crs = CRS.from_user_input(crs_input)
    metric = (
        crs.is_projected
        and len(crs.axis_info) >= 2
        and all(
            abs(axis.unit_conversion_factor - 1) < 1e-9
            for axis in crs.axis_info[:2]
        )
    )
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    ax.set_facecolor(MASK if grid is not None else "white")
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MaxNLocator(3 if compact else 5))
    ax.yaxis.set_major_locator(MaxNLocator(4 if compact else 5))
    if metric:
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set(xlabel="Easting (m)", ylabel="Northing (m)")
    elif crs.is_geographic:
        ax.set(xlabel="Longitude (°)", ylabel="Latitude (°)")
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.4f}"))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.4f}"))
    else:
        ax.set(xlabel="Grid X", ylabel="Grid Y")
    handles = []
    if area is not None:
        geometry = transform(
            Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform,
            shape(area),
        )

        def outline(g):
            if g.is_empty:
                return
            if g.geom_type == "Polygon":
                outline(g.exterior)
                for ring in g.interiors:
                    outline(ring)
            elif g.geom_type in ("LineString", "LinearRing"):
                x, y = g.xy
                ax.plot(
                    x, y, color="white", linewidth=1.7, zorder=5, clip_on=True
                )
                ax.plot(
                    x,
                    y,
                    color=INK,
                    linewidth=0.75,
                    linestyle="--",
                    zorder=6,
                    clip_on=True,
                )
            elif hasattr(g, "geoms"):
                for part in g.geoms:
                    outline(part)

        outline(geometry)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        handles.append(
            Line2D([0], [0], color=INK, linestyle="--", label="Approved AOI")
        )
    if grid is not None:
        handles.append(
            Patch(
                facecolor=MASK, edgecolor="#aeb9c0", label="Masked / no support"
            )
        )
    scale = None
    if metric and xmax > xmin:
        target = (xmax - xmin) * 0.23
        power = 10 ** math.floor(math.log10(target))
        scale = max(
            v * power for v in (0.1, 0.2, 0.5, 1, 2, 5) if v * power <= target
        )
        orientation(ax, scale)
    if handles:
        existing = ax.get_legend()
        if existing is not None:
            for h, t in zip(existing.legend_handles, existing.get_texts()):
                h.set_label(t.get_text())
                handles.append(h)
            existing.remove()
        ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.20),
            ncol=min(2, len(handles)),
            frameon=False,
            fontsize=6.5 if compact else 8,
            borderaxespad=0.0,
        )
    return {
        "crs": crs.to_string(),
        "scale_bar_m": scale,
        "north": "grid_north" if scale is not None else None,
        "native_cell_size": (
            [abs(grid["affine"][0]), abs(grid["affine"][4])]
            if grid is not None
            else None
        ),
        "aoi_outline": area is not None,
        "masked_color": MASK if grid is not None else None,
        "legend_placement": "external_margin" if handles else None,
        "orientation_placement": "external_margin"
        if scale is not None
        else None,
    }


SLOPE_EDGES = (0.0, 2.0, 5.0, 10.0, 15.0, 25.0, 45.0, 90.0)
SLOPE_COLORS = (
    "#f1edca",
    "#c8dda0",
    "#8bc6a2",
    "#4fa3a6",
    "#387f9e",
    "#515b92",
    "#803e72",
)


def slope_classes(values):
    a = np.asarray(values, dtype=float)
    if (
        not a.size
        or not np.isfinite(a).all()
        or np.any(a < 0)
        or np.any(a > 90)
    ):
        raise ValueError("Invalid slope class population.")
    counts, _ = np.histogram(a, bins=SLOPE_EDGES)
    if counts.sum() != a.size:
        raise ValueError("Slope class support mismatch.")
    return {
        "edges_deg": list(SLOPE_EDGES),
        "counts": counts.tolist(),
        "percent": [float(n * 100 / a.size) for n in counts],
        "qualification": "Left-closed, right-open degree intervals except the final interval includes 90°. Descriptive classes, not regulatory or hazard classes.",
    }


def distribution(
    ax,
    values,
    counts,
    edges,
    unit,
    *,
    label,
    quantity="Native cell count",
    slope=False,
):
    """Exact histogram counts, exact quantiles and binned cumulative mass."""
    a = np.asarray(values, dtype=np.float64).ravel()
    n = np.asarray(counts, dtype=np.int64)
    e = np.asarray(edges, dtype=float)
    if not len(a) or not np.isfinite(a).all() or n.sum() != len(a):
        raise ValueError("Distribution support mismatch.")
    # Scale before moments to avoid intermediate overflow for large finite inputs.
    scale = max(float(np.max(np.abs(a))), np.finfo(float).tiny)
    normalized = a / scale
    probs = [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]
    quantiles = (np.quantile(normalized, probs) * scale).tolist()
    stats = {
        "count": int(len(a)),
        "mean": float(normalized.mean() * scale),
        "population_sd": float(min(1.0, normalized.std()) * scale),
        "quantiles": dict(
            zip(("min", "p05", "p25", "median", "p75", "p95", "max"), quantiles)
        ),
    }
    ax.stairs(
        n,
        e,
        fill=True,
        facecolor=BLUE,
        edgecolor=BLUE,
        alpha=0.82,
        linewidth=0.8,
    )
    ax.set(xlabel=f"{label} ({unit})", ylabel=quantity)
    ax.grid(axis="y")
    ax.set_ylim(bottom=0)
    ax.axvline(
        stats["mean"], color=INK, linestyle="--", linewidth=1.05, label="Mean"
    )
    ax.axvline(
        stats["quantiles"]["median"],
        color=TEAL,
        linestyle=":",
        linewidth=1.35,
        label="Median",
    )
    cumulative = np.r_[0.0, np.cumsum(n) / len(a) * 100.0]
    twin = ax.twinx()
    twin.step(
        e,
        cumulative,
        where="post",
        color=ORANGE,
        linewidth=1.3,
        label="Cumulative at bin edges",
    )
    twin.set(
        ylabel="Cumulative (%)", ylim=(0, 105), yticks=[0, 25, 50, 75, 100]
    )
    twin.spines["top"].set_visible(False)
    twin.spines["left"].set_visible(False)
    twin.tick_params(axis="y", colors=ORANGE)
    twin.yaxis.label.set_color(ORANGE)
    handles, labels = ax.get_legend_handles_labels()
    h2, l2 = twin.get_legend_handles_labels()
    ax.legend(
        handles + h2,
        labels + l2,
        loc="upper right",
        fontsize=7.5,
        frameon=True,
        facecolor="white",
    )
    result = {
        "summary": stats,
        "cumulative_percent": cumulative.tolist(),
        "cumulative_semantics": "Exact cumulative histogram counts at recorded bin boundaries; not a smoothed ECDF.",
    }
    if slope:
        result["slope_classes"] = slope_classes(a)
    return result


def footer(fig, *, kind, step, caption, plot_data):
    """Compact, machine-derived context inside every standalone figure."""
    lines = [f"GeoFathom  /  {step}"]
    if plot_data.get("source_hash_prefix"):
        lines.append("Evidence " + plot_data["source_hash_prefix"])
    cartography = plot_data.get("cartography")
    if cartography:
        crs_text = str(cartography["crs"])
        lines.append(
            crs_text
            if len(crs_text) <= 30
            else "Local projected CRS (see receipt)"
        )
        size = cartography.get("native_cell_size")
        if size:
            unit = (
                "m"
                if cartography.get("north") == "grid_north"
                else "coordinate units"
            )
            lines.append(f"Native grid {size[0]:g} × {size[1]:g} {unit}")
    if "valid_pixels" in plot_data:
        lines.append(f"Valid cells: {plot_data['valid_pixels']:,}")
    elif "population" in plot_data:
        lines.append(f"Population: {plot_data['population']:,}")
    summary = plot_data.get("summary")
    if summary:
        unit = plot_data.get("unit", "")
        lines.extend(
            [
                f"n={summary['count']:,}",
                f"Mean {fmt(summary['mean'])} {unit}",
                f"Median {fmt(summary['quantiles']['median'])} {unit}",
                f"SD {fmt(summary['population_sd'])} {unit}",
            ]
        )
    # Keep context separate from numeric statistics so small and portrait figures
    # do not lose footer text outside the page.
    import textwrap

    content = "  |  ".join(lines)
    width = max(60, int(fig.get_figwidth() * 15))
    fig.text(
        0.025,
        0.018,
        "\n".join(textwrap.wrap(content, width=width, break_long_words=False)),
        fontsize=7,
        color=MUTED,
        ha="left",
        va="bottom",
        linespacing=1.2,
    )
    # Source captions and full numeric support are kept in receipts/report.
    engine = fig.get_layout_engine()
    if (
        engine is not None
        and type(engine).__name__ == "ConstrainedLayoutEngine"
    ):
        engine.set(rect=(0, 0.055, 1, 0.945))


def validate_artifacts(png, svg):
    """Fail closed on corrupt, tiny or visually blank standalone images."""
    from PIL import Image

    with Image.open(io.BytesIO(png)) as image:
        if image.format != "PNG" or image.width < 1000 or image.height < 650:
            raise ValueError("Publication PNG resolution insufficient.")
        dimensions = [image.width, image.height]
        image.verify()
    with Image.open(io.BytesIO(png)) as image:
        rgb = image.convert("RGB")
        rgb.thumbnail((256, 256))
        a = np.asarray(rgb, dtype=np.int16)
        if (
            np.std(a.astype(float)) < 2
            or np.unique(a.reshape(-1, 3), axis=0).shape[0] < 8
        ):
            raise ValueError(
                "Publication image has insufficient visible content."
            )
    root = ET.fromstring(svg)
    if root.tag != "{http://www.w3.org/2000/svg}svg":
        raise ValueError("Invalid vector document.")
    box = [float(v) for v in root.attrib["viewBox"].split()]
    if (
        len(box) != 4
        or not all(math.isfinite(v) for v in box)
        or min(box[2:]) <= 0
    ):
        raise ValueError("Invalid SVG viewBox.")
    return {
        "profile": PROFILE,
        "png_pixels": dimensions,
        "svg_viewbox": box,
        "checks": [
            "png_decode",
            "visible_content",
            "svg_parse",
            "positive_viewbox",
        ],
    }


def raster_image(ax, values, **kwargs):
    """Use the native color stage only where it preserves Matplotlib semantics.

    Keep the original ScalarMappable, normalization, colorbar, interpolation,
    projection, mask, and alpha contracts. Unsupported norms and RGB images
    retain the reference implementation; no categorical approximation.
    """
    import os

    backend = os.getenv("GEOFATHOM_ATLAS_NUMERIC_BACKEND", "cpu")
    image = ax.imshow(values, **kwargs)
    if backend not in ("cpp", "cpp-cuda"):
        return image
    from matplotlib.colors import Normalize
    from geometry.figure_native import rgba

    original = image.to_rgba
    stats = {
        "native_calls": 0,
        "native_pixels": 0,
        "reference_calls": 0,
        "backend": backend,
    }
    image._geofathom_color_stats = stats
    # Figure-level record survives figure.clear() after publication.
    fig = ax.figure
    if not hasattr(fig, "_geofathom_color_stats"):
        fig._geofathom_color_stats = []
    fig._geofathom_color_stats.append(stats)

    def mapped(x, alpha=None, bytes=False, norm=True):
        a = np.ma.asarray(x)
        if a.ndim != 2:
            return original(x, alpha=alpha, bytes=bytes, norm=norm)
        # Only linear FP64 scalar mappings use the fused native stage.
        # In the data-stage renderer, x is already normalized and must
        # not be normalized a second time.
        if (
            a.dtype != np.float64
            or alpha is not None
            or not 0 < a.size <= 4_000_000
            or (norm and type(image.norm) is not Normalize)
        ):
            stats["reference_calls"] += 1
            return original(x, alpha=alpha, bytes=bytes, norm=norm)
        if norm:
            image.norm.autoscale_None(a)
            lo = image.norm.vmin
            hi = image.norm.vmax
            clip = image.norm.clip
        else:
            lo, hi, clip = 0.0, 1.0, False
        if lo is None or hi is None or not np.isfinite([lo, hi, hi - lo]).all():
            stats["reference_calls"] += 1
            return original(x, alpha=alpha, bytes=bytes, norm=norm)
        # Use exact colormap entries (including special colors). A bytes
        # lookup is generated by the reference colormap itself to avoid
        # quantization changes at byte boundaries.
        cm = image.cmap
        n = cm.N
        if n > 65536:
            stats["reference_calls"] += 1
            return original(x, alpha=alpha, bytes=bytes, norm=norm)
        regular = cm(np.arange(n), bytes=bytes)
        specials = cm(
            np.ma.array([-1.0, 2.0, 0.0], mask=[False, False, True]),
            bytes=bytes,
        )
        data = np.asarray(a.filled(np.nan), dtype=np.float64)
        if np.isinf(data).any():
            stats["reference_calls"] += 1
            return original(x, alpha=alpha, bytes=bytes, norm=norm)
        result = rgba(
            data,
            float(lo),
            float(hi),
            bool(clip),
            np.concatenate((regular, specials)),
            backend,
        )
        stats["native_calls"] += 1
        stats["native_pixels"] += a.size
        return result.astype(np.uint8) if bytes else result

    image.to_rgba = mapped
    return image


def native_color_receipt(fig):
    rows = getattr(fig, "_geofathom_color_stats", [])
    return {
        "native_raster_color_calls": sum(r["native_calls"] for r in rows),
        "native_raster_color_pixels": sum(r["native_pixels"] for r in rows),
        "reference_scalar_color_calls": sum(r["reference_calls"] for r in rows),
        "native_raster_color_backend": rows[0]["backend"] if rows else None,
        "final_artifact_renderer": "matplotlib_cpu",
        "external_layout": getattr(fig, "_geofathom_layout_receipt", None),
    }
