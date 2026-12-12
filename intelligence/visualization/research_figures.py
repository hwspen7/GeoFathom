"""Bounded scientific figure registry and rendering from verified native evidence.

The LLM selects kinds and source step IDs only. Rendering never executes model code,
downloads data, reads arbitrary paths, or accepts model-supplied numeric values.
"""

import base64
from copy import deepcopy
import io
import math
import threading
import zlib

import numpy as np

from .research_figure_catalog import REGISTRY, RECIPES, resolved_specs
from . import research_figure_style as style
from geometry.research_grid import MAX_OPTICAL_EVIDENCE_CELLS

MAX_CELLS = MAX_OPTICAL_EVIDENCE_CELLS
_RENDER_LOCK = threading.Lock()


def _pack(values):
    a = np.asarray(values, dtype="<f8")
    return base64.b64encode(zlib.compress(a.tobytes(order="C"), 6)).decode(
        "ascii"
    )


def _unpack(encoded, shape):
    size = math.prod(shape) * 8
    if (
        not 0 < size <= MAX_CELLS * 8
        or not isinstance(encoded, str)
        or len(encoded) > 32_000_000
    ):
        raise ValueError("Invalid figure array budget.")
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(
            base64.b64decode(encoded, validate=True), size + 1
        )
    except (ValueError, zlib.error) as error:
        raise ValueError("Invalid figure array encoding.") from error
    if (
        len(raw) != size
        or not decoder.eof
        or decoder.unused_data
        or decoder.unconsumed_tail
    ):
        raise ValueError("Invalid figure array length.")
    a = np.frombuffer(raw, dtype="<f8").reshape(shape)
    if np.isinf(a).any():
        raise ValueError("Infinite figure values.")
    return a


def capture_morphology(z, valid, slope, aspect, grid):
    shape = tuple(z.shape)
    if len(shape) != 2 or not 0 < math.prod(shape) <= MAX_CELLS:
        raise ValueError(
            "Figure native grid exceeds the bounded terrain budget."
        )
    elevation = np.where(valid, z, np.nan)
    # Directional slopes exclude flats, as in the morphology kernel.
    directional = aspect[np.isfinite(aspect)]
    counts = np.histogram(
        (directional + 11.25) % 360, bins=np.arange(17) * 22.5
    )[0]
    return {
        "protocol": "native_terrain_figures_v1",
        "grid": grid,
        "elevation": _pack(elevation),
        "slope": _pack(slope),
        "aspect_counts": counts.tolist(),
    }


def _native(result, metrics):
    data = result.get("figure_data")
    if (
        not isinstance(data, dict)
        or data.get("protocol") != "native_terrain_figures_v1"
    ):
        raise ValueError(
            "Native figure evidence unavailable; execute a new terrain morphology run."
        )
    grid = data["grid"]
    shape = grid["shape"]
    if len(shape) != 2 or any(type(v) is not int or v <= 0 for v in shape):
        raise ValueError("Invalid figure grid shape.")
    a = grid["affine"]
    if (
        len(a) < 6
        or not all(math.isfinite(v) for v in a)
        or a[1] != 0
        or a[3] != 0
        or a[0] <= 0
        or a[4] >= 0
    ):
        raise ValueError("Unsupported native figure transform.")
    from pyproj import CRS

    crs = CRS.from_user_input(grid["crs"])
    if not crs.is_projected or any(
        abs(axis.unit_conversion_factor - 1) > 1e-9
        for axis in crs.axis_info[:2]
    ):
        raise ValueError("Figure requires a projected metre grid.")
    elevation = _unpack(data["elevation"], shape)
    slope = _unpack(data["slope"], shape)
    valid = np.isfinite(elevation)
    from orchestration.reproducibility import canonical_hash

    support = canonical_hash(
        {
            "shape": list(shape),
            "affine": a,
            "crs": grid["crs"],
            "mask": np.packbits(valid).tobytes().hex(),
        }
    )
    if support != result["support_sha256"] or np.any(
        np.isfinite(slope) & ~valid
    ):
        raise ValueError("Figure native grid differs from scientific support.")
    z = elevation[valid]
    s = slope[np.isfinite(slope)]
    counts = data["aspect_counts"]
    if (
        len(z) != result["valid_pixels"]
        or len(s) != metrics["gradient_pixels"]
        or not len(s)
        or not np.isfinite(z).all()
        or np.any(s < 0)
        or np.any(s > 90)
        or not np.isclose(
            s.mean(), metrics["mean_slope_deg"], rtol=1e-6, atol=1e-7
        )
        or not np.isclose(
            s.max(), metrics["maximum_slope_deg"], rtol=1e-6, atol=1e-7
        )
        or len(counts) != 16
        or any(type(v) is not int or v < 0 for v in counts)
        or sum(counts) != metrics["directional_pixels"]
    ):
        raise ValueError(
            "Figure data differ from verified morphology support or metrics."
        )
    return elevation, slope, counts, grid


def _save(fig, dpi=300, *, transparent_variants=False):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    png, svg = io.BytesIO(), io.BytesIO()
    FigureCanvasAgg(fig)
    from .research_figure_layout import finalize

    finalize(fig)
    fig.savefig(
        png,
        format="png",
        dpi=dpi,
        metadata={"Software": "GeoFathom", "Description": style.PROFILE},
    )
    fig.savefig(
        svg,
        format="svg",
        dpi=dpi,
        metadata={"Date": None, "Description": style.PROFILE},
    )
    extra = ()
    if transparent_variants:
        from .research_figure_transparency import transparent_artists

        tp, ts = io.BytesIO(), io.BytesIO()
        with transparent_artists(fig):
            fig.savefig(
                tp,
                format="png",
                dpi=dpi,
                transparent=True,
                facecolor="none",
                edgecolor="none",
                metadata={
                    "Software": "GeoFathom",
                    "Description": style.PROFILE + " / transparent",
                },
            )
            fig.savefig(
                ts,
                format="svg",
                dpi=dpi,
                transparent=True,
                facecolor="none",
                edgecolor="none",
                metadata={
                    "Date": None,
                    "Description": style.PROFILE + " / transparent",
                },
            )
        extra = (tp.getvalue(), ts.getvalue())
    fig.clear()
    return (png.getvalue(), svg.getvalue(), *extra)


def _json_plot_scalar(value):
    """Convert numerical scalar metadata without stringifying evidence."""
    if isinstance(value, np.generic):
        item = value.item()
        if type(item) in (int, float, bool, str):
            return item
    raise TypeError("Unsupported figure receipt value: " + type(value).__name__)


def json_plot_data(value):
    import json

    return json.loads(
        json.dumps(value, default=_json_plot_scalar, allow_nan=False)
    )


def render(document, evidence, *, transparent_variants=False):
    """Render approved, completed dependencies; fail closed on missing evidence."""
    from matplotlib.figure import Figure
    from matplotlib import rc_context
    from orchestration.reproducibility import canonical_hash

    specs = resolved_specs(document["plan"])
    if not specs:
        return {}, []
    if not document["complete"] or document["status"] != "completed":
        raise ValueError(
            "Illustrated research export requires a completed run."
        )
    sections = {s["step"]: s for s in document["sections"]}
    from .research_atlas_catalog import ATLAS
    from . import research_atlas, research_native_figures
    from .research_native_catalog import NATIVE

    files, receipts, native = {}, [], {}
    atlas_cache = {}
    atlas_step = None
    dpi = 300 if len(specs) <= 12 else 240 if len(specs) <= 40 else 180
    with _RENDER_LOCK, rc_context(style.rc()):
        for index, spec in enumerate(specs, 1):
            kind, step = spec["kind"], spec["source_step"]
            expected, title = REGISTRY[kind]
            section = sections.get(step)
            result = evidence.get(step)
            if (
                section
                and section["tool"] == expected
                and section["status"] == "not_applicable"
            ):
                receipts.append(
                    {
                        "kind": kind,
                        "source_step": step,
                        "title": title,
                        "status": "not_applicable",
                        "reason": section.get(
                            "reason", "Approved branch not applicable."
                        ),
                    }
                )
                continue
            if (
                not section
                or section["tool"] != expected
                or section["status"] != "completed"
                or section.get("verification")
                != "contract_and_input_identity_checked"
                or not result
                or canonical_hash(result) != section["output_sha256"]
            ):
                raise ValueError(
                    f"Figure dependency missing or differs from verified evidence: {kind}/{step}."
                )
            # Renderers receive private working data, never mutable scientific evidence.
            result = deepcopy(result)
            source_digest = section["output_sha256"]
            metrics = section["metrics"]
            family = RECIPES[kind][2] if kind in RECIPES else None
            fig = Figure(
                figsize=research_native_figures.figure_size(kind)
                if kind in NATIVE
                else research_atlas.figure_size(kind)
                if kind in ATLAS
                else style.figure_size(kind, family),
                layout="constrained",
            )
            fig.get_layout_engine().set(
                rect=(0.015, 0.065, 0.97, 0.925), w_pad=0.06, h_pad=0.06
            )
            ax = fig.add_subplot(
                121 if kind == "slope_map" else 111,
                projection="polar" if kind == "aspect_rose" else None,
            )
            if kind in ATLAS:
                if step != atlas_step:
                    atlas_cache.clear()
                    atlas_step = step
                plot_data, caption = research_atlas.render_atlas(
                    ax, fig, kind, document, result, metrics, step, atlas_cache
                )
            elif kind in NATIVE:
                if step != atlas_step:
                    atlas_cache.clear()
                    atlas_step = step
                plot_data, caption = research_native_figures.render(
                    ax, fig, kind, document, result, metrics, step, atlas_cache
                )
            elif kind in RECIPES:
                from .research_figure_renderers import render_recipe

                plot_data, caption = render_recipe(
                    ax, fig, RECIPES[kind], document, result, metrics
                )
            elif kind == "multiscale_comparison":
                rows = result["scales"]
                if len(rows) < 2:
                    raise ValueError(
                        "Insufficient verified scale observations."
                    )
                for row in rows:
                    for key in ("tri_mean_m", "tpi_mean_m", "tpi_sd_m"):
                        if row[key] != metrics[f"{key}_r{row['radius']}"]:
                            raise ValueError(
                                "Scale plot differs from verified statistics."
                            )
                radii = [row["radius"] for row in rows]
                ax.plot(
                    radii,
                    [row["tri_mean_m"] for row in rows],
                    "o-",
                    label="Mean TRI",
                )
                ax.plot(
                    radii,
                    [row["tpi_mean_m"] for row in rows],
                    "s-",
                    label="Mean TPI",
                )
                ax.set(
                    xlabel="Neighborhood radius (cells)",
                    ylabel="Elevation difference (m)",
                    xticks=radii,
                )
                ax.legend()
                ax.grid(alpha=0.25)
                plot_data = {
                    "scales": rows,
                    "common_pixels": result["common_pixels"],
                }
                caption = "TRI and TPI on identical valid center cells; neighborhood sensitivity, not accuracy."
            else:
                if step not in native:
                    native[step] = _native(result, metrics)
                elevation, slope, counts, grid = native[step]
                is_elevation = kind.startswith("elevation")
                array = elevation if is_elevation else slope
                unit = "m" if is_elevation else "degrees"
                values = array[np.isfinite(array)]
                if kind.endswith("_map"):
                    a = grid["affine"]
                    h, w = array.shape
                    extent = [a[2], a[2] + a[0] * w, a[5] + a[4] * h, a[5]]
                    if is_elevation:
                        image = style.raster_image(
                            ax,
                            np.ma.masked_invalid(array),
                            extent=extent,
                            origin="upper",
                            interpolation="nearest",
                            cmap=style.masked_cmap("cividis"),
                        )
                        fig.colorbar(
                            image,
                            ax=ax,
                            label="Elevation (m)",
                            shrink=0.85,
                            pad=0.03,
                        )
                    else:
                        from matplotlib.colors import BoundaryNorm, ListedColormap

                        cmap = ListedColormap(style.SLOPE_COLORS)
                        cmap.set_bad(style.MASK)
                        edges = style.SLOPE_EDGES
                        image = style.raster_image(
                            ax,
                            np.ma.masked_invalid(array),
                            extent=extent,
                            origin="upper",
                            interpolation="nearest",
                            cmap=cmap,
                            norm=BoundaryNorm(edges, cmap.N, clip=True),
                        )
                        cb = fig.colorbar(
                            image,
                            ax=ax,
                            shrink=0.85,
                            pad=0.03,
                            spacing="uniform",
                            ticks=[
                                (a + b) / 2
                                for a, b in zip(edges[:-1], edges[1:])
                            ],
                        )
                        cb.set_ticklabels(
                            [
                                f"{a:g}–{b:g}°"
                                for a, b in zip(edges[:-1], edges[1:])
                            ]
                        )
                        cb.set_label("Slope class (degrees)")
                        continuous = fig.add_subplot(122)
                        raw = style.raster_image(
                            continuous,
                            np.ma.masked_invalid(array),
                            extent=extent,
                            origin="upper",
                            interpolation="nearest",
                            cmap=style.masked_cmap("viridis"),
                            vmin=0,
                            vmax=max(float(values.max()), 1e-9),
                        )
                        fig.colorbar(
                            raw,
                            ax=continuous,
                            label="Slope (°)",
                            shrink=0.85,
                            pad=0.03,
                        )
                        style.map_context(
                            continuous,
                            grid["crs"],
                            grid=grid,
                            area=document["context"].get("area"),
                            compact=True,
                        )
                        style.style_axes(continuous, "Continuous slope")
                        title = "Classified slope"
                    cartography = style.map_context(
                        ax,
                        grid["crs"],
                        grid=grid,
                        area=document["context"].get("area"),
                        compact=not is_elevation,
                    )
                    plot_data = {
                        "grid": grid,
                        "valid_pixels": int(len(values)),
                        "minimum": float(values.min()),
                        "maximum": float(values.max()),
                        "cartography": cartography,
                    }
                    if not is_elevation:
                        classes = style.slope_classes(values)
                        classes["projected_area_m2"] = [
                            float(n * abs(a[0] * a[4]))
                            for n in classes["counts"]
                        ]
                        classes["area_semantics"] = (
                            "Native projected cell area; no fractional AOI clipping."
                        )
                        plot_data["slope_classes"] = classes
                        plot_data["continuous_color_limits"] = [
                            0.0,
                            max(float(values.max()), 1e-9),
                        ]
                        plot_data["panels"] = ["classified", "continuous"]
                    caption = f"Native AOI cells, {grid['crs']}; masked cells have no displayed support. Units: {unit}. No spatial interpolation."
                    if not is_elevation:
                        caption += " Fixed descriptive slope intervals, not a hazard or regulatory classification."
                elif kind.endswith("_distribution"):
                    from .research_figure_renderers import stable_histogram

                    n, edges = stable_histogram(values, 30)
                    plot_data = {
                        "edges": edges.tolist(),
                        "counts": n.tolist(),
                        "unit": unit,
                        **style.distribution(
                            ax,
                            values,
                            n,
                            edges,
                            unit,
                            label="Elevation" if is_elevation else "Slope",
                            slope=not is_elevation,
                        ),
                    }
                    caption = f"Distribution of {len(values):,} finite native cells; population statistics and cumulative bin counts, no spatial resampling."
                else:
                    centers = np.arange(16) * 22.5
                    total = sum(counts)
                    percent = (
                        np.asarray(counts) * 100 / total
                        if total
                        else np.zeros(16)
                    )
                    ax.bar(
                        np.deg2rad(centers),
                        percent,
                        width=np.deg2rad(21),
                        color=style.BLUE,
                        edgecolor="white",
                        linewidth=0.7,
                    )
                    ax.set_theta_zero_location("N")
                    ax.set_theta_direction(-1)
                    ax.set_thetagrids(
                        np.arange(0, 360, 45),
                        labels=["N", "NE", "E", "SE", "S", "SW", "W", "NW"],
                    )
                    from matplotlib.ticker import PercentFormatter

                    ax.yaxis.set_major_formatter(
                        PercentFormatter(100, decimals=0)
                    )
                    ax.set_rlabel_position(67.5)
                    if not sum(counts):
                        ax.text(
                            0.5,
                            0.5,
                            "No directional cells",
                            transform=ax.transAxes,
                            ha="center",
                        )
                    plot_data = {
                        "centers_deg": centers.tolist(),
                        "counts": counts,
                        "percent": percent.tolist(),
                        "directional_cells": total,
                        "population": total,
                        "aspect_reference": "Recorded kernel aspect convention; compass sectors.",
                    }
                    caption = f"Sixteen compass sectors; {sum(counts):,} directional cells. Flats excluded."
            plot_data = deepcopy(plot_data)
            plot_data["source_hash_prefix"] = source_digest[:12]
            if canonical_hash(result) != source_digest:
                raise ValueError(
                    f"Renderer mutated its scientific input: {kind}/{step}."
                )
            if kind in ATLAS or kind in NATIVE:
                if ax in fig.axes:
                    style.style_axes(ax, title)
                else:
                    fig.suptitle(
                        title,
                        x=0.025,
                        ha="left",
                        fontsize=14,
                        fontweight="semibold",
                    )
            else:
                style.style_axes(ax, title)
            style.footer(
                fig, kind=kind, step=step, caption=caption, plot_data=plot_data
            )
            stem = f"figures/{index:02d}-{kind.replace('_','-')}"
            render_dpi = (
                min(dpi, 240)
                if kind in NATIVE
                else min(dpi, 200)
                if kind in ATLAS
                else dpi
            )
            png, svg, *variants = _save(
                fig, render_dpi, transparent_variants=transparent_variants
            )
            color_receipt = style.native_color_receipt(fig)
            quality = {**style.validate_artifacts(png, svg), "dpi": render_dpi}
            variant_paths = {}
            if transparent_variants:
                from .research_figure_transparency import validate

                quality["transparency"] = validate(*variants, quality)
                variant_paths = {
                    "transparent_png": stem + "-transparent.png",
                    "transparent_svg": stem + "-transparent.svg",
                }
            if (
                sum(map(len, files.values()))
                + len(png)
                + len(svg)
                + sum(map(len, variants))
                > 32_000_000
            ):
                raise ValueError(
                    "Rendered figures exceed the bounded publication image budget."
                )
            files[stem + ".png"], files[stem + ".svg"] = png, svg
            files.update(zip(variant_paths.values(), variants))
            receipts.append(
                {
                    "kind": kind,
                    "source_step": step,
                    "source_output_sha256": section["output_sha256"],
                    "status": "rendered",
                    "png": stem + ".png",
                    "svg": stem + ".svg",
                    **variant_paths,
                    "title": REGISTRY[kind][1],
                    "caption": caption,
                    "data": json_plot_data(plot_data),
                    "render_quality": json_plot_data(
                        {**quality, **color_receipt}
                    ),
                }
            )
    return files, receipts
