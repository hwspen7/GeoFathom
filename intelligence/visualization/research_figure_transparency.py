"""Transparent publication variants without altering scientific values.

Only background patches and colormap bad colors change. Valid white pixels,
categorical colors, normalization, source arrays, and geometry stay intact.
"""

import io
import xml.etree.ElementTree as ET
from contextlib import contextmanager

import numpy as np

PROFILE = "transparent-publication-1"
FORMATS = ("png", "svg", "transparent_png", "transparent_svg")
NS = {"s": "http://www.w3.org/2000/svg"}


@contextmanager
def transparent_artists(fig):
    from matplotlib.cm import ScalarMappable
    from matplotlib.patches import Patch

    restore = []
    try:
        for ax in fig.axes:
            if getattr(ax, "_colorbar", None) is not None:
                continue
            for artist in [*ax.images, *ax.collections]:
                if not isinstance(artist, ScalarMappable):
                    continue
                original = artist.get_cmap()
                if original is None or original.get_bad()[3] == 0:
                    continue
                # Change only the bad color, never the valid palette or norm.
                cmap = original.copy()
                cmap.set_bad((0, 0, 0, 0))
                artist.set_cmap(cmap)
                restore.append(lambda a=artist, c=original: a.set_cmap(c))
            if ax.name == "3d":
                for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                    pane = axis.pane
                    old = pane.get_alpha()
                    pane.set_alpha(0)
                    restore.append(lambda p=pane, c=old: p.set_alpha(c))
        legends = [
            *fig.legends,
            *[a.get_legend() for a in fig.axes if a.get_legend() is not None],
        ]
        for legend in legends:
            frame = legend.get_frame()
            old = frame.get_alpha()
            frame.set_alpha(0)
            restore.append(lambda f=frame, c=old: f.set_alpha(c))
            for handle, label in zip(legend.legend_handles, legend.get_texts()):
                if label.get_text() == "Masked / no support" and isinstance(
                    handle, Patch
                ):
                    original = handle.get_facecolor()
                    handle.set_facecolor((0, 0, 0, 0))
                    restore.append(
                        lambda a=handle, c=original: a.set_facecolor(c)
                    )
        yield
    finally:
        for callback in reversed(restore):
            callback()


def _svg_background_is_clear(root):
    # Matplotlib's first figure-level patch is the entire canvas.
    figure = root.find(".//s:g[@id='figure_1']", NS)
    if figure is None:
        return False
    patch = figure.find("s:g[@id='patch_1']/s:path", NS)
    if patch is None:
        return False
    css = dict(
        part.strip().split(":", 1)
        for part in patch.get("style", "").split(";")
        if ":" in part
    )
    return (
        css.get("fill", "").strip() == "none"
        or css.get("fill-opacity", "").strip() == "0"
    )


def validate(png, svg, standard_quality):
    from PIL import Image

    with Image.open(io.BytesIO(png)) as im:
        if (
            im.format != "PNG"
            or im.mode != "RGBA"
            or list(im.size) != standard_quality["png_pixels"]
        ):
            raise ValueError(
                "Transparent PNG geometry or alpha channel differs"
            )
        alpha = np.asarray(im.getchannel("A"))
        clear = int((alpha == 0).sum())
        visible = int((alpha > 0).sum())
        if not clear or not visible:
            raise ValueError(
                "Transparent PNG lacks both clear and visible pixels"
            )
        if any(
            alpha[y, x] != 0 for y, x in ((0, 0), (0, -1), (-1, 0), (-1, -1))
        ):
            raise ValueError("Transparent PNG has an opaque canvas corner")
    root = ET.fromstring(svg)
    if (
        root.tag != "{http://www.w3.org/2000/svg}svg"
        or not _svg_background_is_clear(root)
    ):
        raise ValueError("Transparent SVG canvas is opaque")
    if [float(v) for v in root.attrib["viewBox"].split()] != standard_quality[
        "svg_viewbox"
    ]:
        raise ValueError(
            "Transparent SVG geometry differs from standard figure"
        )
    return {
        "profile": PROFILE,
        "png_clear_pixels": clear,
        "png_visible_pixels": visible,
        "png_pixels": standard_quality["png_pixels"],
        "svg_viewbox": standard_quality["svg_viewbox"],
        "checks": [
            "rgba_alpha",
            "clear_canvas_corners",
            "visible_content",
            "svg_clear_canvas",
            "matching_geometry",
        ],
        "mask_policy": "transparent_bad_values; valid palette and source geometry retained",
    }
