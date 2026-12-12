"""Physical, external cartographic furniture for every publication renderer.

Freeze the actual Matplotlib layout before allocating a separate margin.
Preserve the map's physical dimensions, aspect, bounds and data transform.
The margin is part of the exported PNG/SVG canvas, never a map overlay.
"""

import math

PROFILE = "external-cartography-1"


def orientation(ax, scale, north=(0.0, 1.0), label="GN", scale_label=None):
    fig = ax.figure
    if not hasattr(fig, "_geofathom_orientations"):
        fig._geofathom_orientations = {}
    fig._geofathom_orientations[ax] = (
        float(scale),
        tuple(float(v) for v in north),
        label,
        scale_label,
    )


def map_frame(ax):
    ax._geofathom_map_frame = True


def external_panel(ax, *, width=2.4, height=2.1, role="legend"):
    fig = ax.figure
    panel = fig.add_axes([0, 0, 0.1, 0.1])
    panel.set_in_layout(False)
    if not hasattr(fig, "_geofathom_external_panels"):
        fig._geofathom_external_panels = []
    fig._geofathom_external_panels.append((panel, width, height, role))
    return panel


def _box(b, dpi):
    return [float(v / dpi) for v in (b.x0, b.y0, b.x1, b.y1)]


def _overlap(a, b, tol=0.005):
    return (
        min(a[2], b[2]) - max(a[0], b[0]) > tol
        and min(a[3], b[3]) - max(a[1], b[1]) > tol
    )


def _contained(a, w, h, tol=0.015):
    return a[0] >= -tol and a[1] >= -tol and a[2] <= w + tol and a[3] <= h + tol


def finalize(fig):
    """Move decorative artists to a dedicated physical side column and audit.

    Equal physical display scales and identical north direction may share
    furniture. Different scales/directions are explicitly panel-specific.
    Separate colorbars remain attached to their existing external axes.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch
    from matplotlib.transforms import Bbox

    if hasattr(fig, "_geofathom_layout_receipt"):
        return fig._geofathom_layout_receipt
    orientations = getattr(fig, "_geofathom_orientations", {})
    panels = getattr(fig, "_geofathom_external_panels", [])
    panel_axes = {a for a, *_ in panels}
    maps = [a for a in fig.axes if getattr(a, "_geofathom_map_frame", False)]
    legends = []
    # Only decorations are moved. Data annotations, matrix cell values,
    # geographic feature geometry and analytical overlays stay untouched.
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is not None and legend.get_visible():
            legend.set_in_layout(False)
            legends.append((ax, legend))
    fixed = bool(getattr(fig, "_geofathom_fixed_sheet", False))
    for legend in fig.legends:
        if legend.get_visible() and not fixed:
            legend.set_in_layout(False)
            legends.append((None, legend))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    dpi = fig.dpi
    w, h = map(float, fig.get_size_inches())
    original_axes = [a for a in fig.axes if a not in panel_axes]
    positions = {
        a: _box(a.get_window_extent(renderer), dpi) for a in original_axes
    }
    limits = {a: (a.get_xlim(), a.get_ylim()) for a in maps}
    old_text = [
        (t, t.get_position())
        for t in fig.texts
        if t.get_transform() == fig.transFigure
    ]
    items = []
    # Legend bounds measured with the actual font renderer.
    # Deduplicate repeated map legends only if both labels and swatches agree.
    seen = set()
    for owner, legend in legends:
        labels = tuple(t.get_text() for t in legend.get_texts())
        handles = tuple(
            (
                type(a).__name__,
                str(getattr(a, "get_color", lambda: None)()),
                str(getattr(a, "get_facecolor", lambda: None)()),
                str(getattr(a, "get_linestyle", lambda: None)()),
            )
            for a in legend.legend_handles
        )
        key = (labels, handles, legend.get_title().get_text())
        if owner in maps and key in seen:
            legend.remove()
            continue
        if owner in maps:
            seen.add(key)
        b = legend.get_window_extent(renderer)
        items.append(
            (
                "legend",
                max(0.2, b.width / dpi),
                max(0.18, b.height / dpi),
                legend,
            )
        )
    # Group by actual physical distance per projected metre, not merely CRS.
    scales = []
    norths = []
    for index, ax in enumerate(maps, 1):
        if ax not in orientations:
            continue
        distance, vector, label, scale_label = orientations[ax]
        x0, x1 = ax.get_xlim()
        inches_per_m = (positions[ax][2] - positions[ax][0]) / abs(x1 - x0)
        length = distance * inches_per_m
        norm = math.hypot(*vector)
        if not math.isfinite(length) or length <= 0 or not norm > 0:
            raise ValueError("Invalid external map orientation")
        direction = (vector[0] / norm, vector[1] / norm)
        caption = scale_label or (
            f"{distance/1000:g} km" if distance >= 1000 else f"{distance:g} m"
        )

        def group(rows, key, value):
            for row in rows:
                if row[0] == key:
                    row[2].append(index)
                    return
            rows.append([key, value, [index]])

        group(
            scales,
            (round(inches_per_m, 12), distance, caption),
            (length, caption),
        )
        group(
            norths,
            (label, round(direction[0], 7), round(direction[1], 7)),
            (direction, label),
        )
    for _, (length, caption), ids in scales:
        items.append(
            ("scale_bar", max(length + 0.16, 1.7), 0.55, (length, caption, ids))
        )
    for _, (direction, label), ids in norths:
        items.append(("north_arrow", 1.7, 0.72, (direction, label, ids)))
    for ax, pw, ph, role in panels:
        items.append((role, pw + 0.48, ph + 0.55, (ax, pw, ph)))
    # Expand canvas only when necessary; no shrinking or resampling of maps.
    if fixed:
        # The professional sheet has an explicitly reserved bottom margin.
        # Preserve its advertised physical A-series paper dimensions.
        if (
            panels
            or legends
            or len(maps) != 1
            or len(scales) != 1
            or len(norths) != 1
        ):
            raise ValueError(
                "Fixed sheet must have one map and reserved furniture"
            )
        W, H = w, h
        furniture = []
        _, (length, caption), _ = scales[0]
        _, ((vx, vy), label), _ = norths[0]
        x = 0.075 * W
        y = 0.145 * H

        def sheet_line(x0, y0, x1, y1, **kw):
            art = Line2D(
                [x0 / W, x1 / W],
                [y0 / H, y1 / H],
                transform=fig.transFigure,
                **kw,
            )
            fig.add_artist(art)
            return art

        bar = [sheet_line(x, y, x + length, y, color="#263746", linewidth=1.6)]
        for xx in (x, x + length):
            bar.append(
                sheet_line(
                    xx, y - 0.04, xx, y + 0.04, color="#263746", linewidth=1.1
                )
            )
        bar.append(
            fig.text(
                (x + length / 2) / W,
                (y - 0.08) / H,
                caption,
                fontsize=8,
                ha="center",
                va="top",
            )
        )
        furniture.append(("scale_bar", bar))
        cx = 0.66 * W
        cy = 0.15 * H
        half = 0.14
        arrow = FancyArrowPatch(
            ((cx - half * vx) / W, (cy - half * vy) / H),
            ((cx + half * vx) / W, (cy + half * vy) / H),
            transform=fig.transFigure,
            arrowstyle="-|>",
            mutation_scale=12,
            color="#263746",
            linewidth=1.2,
        )
        fig.add_artist(arrow)
        furniture.append(
            (
                "north_arrow",
                [
                    arrow,
                    fig.text(
                        (cx + 0.25) / W,
                        cy / H,
                        label,
                        fontsize=8,
                        fontweight="bold",
                        va="center",
                    ),
                ],
            )
        )
        furniture.extend(
            ("legend", [a]) for a in fig.legends if a.get_visible()
        )
    elif items:
        pad = 0.30
        gap = 0.22
        sidebar = max(2.0, max(i[1] for i in items)) + 2 * pad
        stack = (
            sum(i[2] for i in items) + gap * max(0, len(items) - 1) + 2 * pad
        )
        W = w + sidebar
        H = max(h, stack)
        dy = (H - h) / 2
        fig.set_layout_engine(None)
        fig.set_size_inches(W, H, forward=False)
        for ax, (x0, y0, x1, y1) in positions.items():
            ax.set_axes_locator(None)
            ax.set_position(
                [x0 / W, (y0 + dy) / H, (x1 - x0) / W, (y1 - y0) / H]
            )
        for t, (x, y) in old_text:
            t.set_position((x * w / W, (y * h + dy) / H))
        cursor = H - pad
        furniture = []

        def text(x, y, s, **kw):
            return fig.text(x / W, y / H, s, transform=fig.transFigure, **kw)

        def line(x0, y0, x1, y1, **kw):
            a = Line2D(
                [x0 / W, x1 / W],
                [y0 / H, y1 / H],
                transform=fig.transFigure,
                **kw,
            )
            fig.add_artist(a)
            return a

        def panel_label(ids):
            if len(maps) <= 1:
                return ""
            return "Map " + ", ".join(str(i) for i in ids)

        for role, iw, ih, value in items:
            x = w + pad
            y = cursor
            artists = []
            if role == "legend":
                legend = value
                legend.set_loc("upper left")
                legend.set_bbox_to_anchor(
                    (x / W, y / H), transform=fig.transFigure
                )
                legend.borderaxespad = 0
                artists = [legend]
            elif role == "scale_bar":
                length, caption, ids = value
                label = panel_label(ids)
                if label:
                    artists.append(text(x, y, label, fontsize=7, va="top"))
                artists.append(
                    line(
                        x,
                        y - 0.23,
                        x + length,
                        y - 0.23,
                        color="#263746",
                        linewidth=1.6,
                    )
                )
                for a in (x, x + length):
                    artists.append(
                        line(
                            a,
                            y - 0.27,
                            a,
                            y - 0.19,
                            color="#263746",
                            linewidth=1.1,
                        )
                    )
                artists.append(
                    text(
                        x + length / 2,
                        y - 0.32,
                        caption,
                        fontsize=8,
                        ha="center",
                        va="top",
                    )
                )
            elif role == "north_arrow":
                (vx, vy), label, ids = value
                name = panel_label(ids)
                if name:
                    artists.append(text(x, y, name, fontsize=7, va="top"))
                cx = x + 0.36
                cy = y - 0.39
                half = 0.14
                a = FancyArrowPatch(
                    ((cx - half * vx) / W, (cy - half * vy) / H),
                    ((cx + half * vx) / W, (cy + half * vy) / H),
                    transform=fig.transFigure,
                    arrowstyle="-|>",
                    mutation_scale=12,
                    color="#263746",
                    linewidth=1.2,
                )
                fig.add_artist(a)
                artists.append(a)
                artists.append(
                    text(
                        x + 0.70,
                        cy,
                        label,
                        fontsize=8,
                        fontweight="bold",
                        va="center",
                    )
                )
            else:
                ax, pw, ph = value
                ax.set_position(
                    [(x + 0.15) / W, (y - ph - 0.12) / H, pw / W, ph / H]
                )
                artists = [ax]
            furniture.append((role, artists))
            cursor -= ih + gap
    else:
        W, H = w, h
        furniture = []
        # Freeze constrained layout for deterministic PNG and SVG geometry.
        fig.set_layout_engine(None)
        for ax, (x0, y0, x1, y1) in positions.items():
            ax.set_axes_locator(None)
            ax.set_position([x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    dpi = fig.dpi
    frames = [_box(ax.get_window_extent(renderer), dpi) for ax in maps]
    records = []

    def check(role, box):
        if not _contained(box, W, H):
            raise ValueError(
                "External " + role + " is clipped by publication canvas"
            )
        if any(_overlap(box, frame) for frame in frames):
            raise ValueError("External " + role + " overlaps a map frame")
        records.append({"role": role, "bounds_inches": box})

    for role, artists in furniture:
        boxes = []
        for a in artists:
            b = (
                a.get_tightbbox(renderer)
                if a in panel_axes
                else a.get_window_extent(renderer)
            )
            if b is not None:
                boxes.append(b)
        if boxes:
            check(role, _box(Bbox.union(boxes), dpi))
    for ax in original_axes:
        if getattr(ax, "_colorbar", None) is not None:
            check("colorbar", _box(ax.get_tightbbox(renderer), dpi))
    for t in fig.texts:
        if (
            t.get_visible()
            and t.get_text()
            and not any(t in artists for _, artists in furniture)
        ):
            box = _box(t.get_window_extent(renderer), dpi)
            if any(_overlap(box, frame) for frame in frames):
                raise ValueError("Figure annotation overlaps a map frame")
    for ax in maps:
        if limits[ax] != (ax.get_xlim(), ax.get_ylim()):
            raise ValueError("Layout changed map extent")
    receipt = {
        "profile": PROFILE,
        "canvas_inches": [W, H],
        "map_frames_inches": frames,
        "auxiliary_elements": records,
        "checks": [
            "external_furniture",
            "map_extent_preserved",
            "canvas_containment",
        ],
        "north_arrow_count": len(norths),
        "scale_bar_count": len(scales),
    }
    fig._geofathom_layout_receipt = receipt
    return receipt
