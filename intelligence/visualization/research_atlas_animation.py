"""Fixed-duration scientific animation of verified discrete native temporal frames."""

from hashlib import sha256
import io
import numpy as np

from . import research_atlas as atlas
from . import research_figure_style as style
from .research_atlas_evidence import read_frames


def render_animation(result, metrics, area, tool):
    from .research_atlas_composition import _preview, _same

    data = result.get("atlas_frames")
    if not data:
        raise atlas.SpatialSupportError(
            "Original native temporal frames not retained"
        )
    arrays, grid = read_frames(data, metrics["valid_pixels"])
    for a in arrays:
        atlas._grid(grid, a)
    final, g, _, _ = _preview(result, metrics)
    _same(grid, g)
    if tool == "optical_change":
        if len(arrays) != 2 or not np.allclose(
            arrays[1] - arrays[0], final, equal_nan=True, rtol=1e-10, atol=1e-12
        ):
            raise ValueError("Animation frames disagree with optical change")
    elif tool == "raster_forecast":
        m = np.isfinite(arrays[-1])
        if data["times"] is None or not np.allclose(
            arrays[-1][m], final[m], rtol=1e-10, atol=1e-12
        ):
            raise ValueError("Animation frames disagree with forecast")
    else:
        raise ValueError("Unregistered temporal animation source")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib import rc_context
    from PIL import Image
    from .research_figures import _RENDER_LOCK

    lo = min(float(np.nanmin(a)) for a in arrays)
    hi = max(float(np.nanmax(a)) for a in arrays)
    if lo == hi:
        pad = max(1e-9, abs(lo) * 1e-9)
        lo -= pad
        hi += pad
    frames = []
    with _RENDER_LOCK, rc_context(style.rc()):
        for k, (a, label) in enumerate(zip(arrays, data["labels"])):
            fig = Figure(figsize=(9.0, 6.5), dpi=130, layout="constrained")
            fig.get_layout_engine().set(rect=(0.02, 0.07, 0.97, 0.91))
            canvas = FigureCanvasAgg(fig)
            ax = fig.add_subplot(111)
            cart = atlas._map(
                ax, fig, a, grid, area, label, data["unit"], compact=False
            )
            ax.images[0].set_clim(lo, hi)
            fig.suptitle(
                "Optical observations"
                if tool == "optical_change"
                else "Observations and forecast",
                x=0.025,
                ha="left",
            )
            fig.text(
                0.025,
                0.02,
                f"Frame {k+1}/{len(arrays)}  |  Discrete observations / forecast; equal playback duration, not elapsed time",
                fontsize=8,
            )
            canvas.draw()
            frames.append(
                Image.fromarray(np.asarray(canvas.buffer_rgba()).copy())
                .convert("RGB")
                .quantize(colors=256)
            )
            fig.clear()
    out = io.BytesIO()
    frames[0].save(
        out,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=1200,
        loop=0,
        disposal=2,
        optimize=False,
    )
    blob = out.getvalue()
    if len(blob) > 12_000_000:
        raise ValueError("Temporal animation byte budget exceeded")
    with Image.open(io.BytesIO(blob)) as gif:
        if (
            gif.format != "GIF"
            or gif.n_frames != len(arrays)
            or gif.width < 1000
            or gif.height < 650
        ):
            raise ValueError("Invalid temporal animation artifact")
        for i in range(gif.n_frames):
            gif.seek(i)
            gif.load()
            if gif.info.get("duration") != 1200:
                raise ValueError("Animation playback interval differs")
    return blob, {
        "status": "rendered",
        "kind": "temporal_animation",
        "frame_count": len(arrays),
        "labels": data["labels"],
        "times_days": data["times"],
        "duration_per_frame_ms": 1200,
        "grid": grid,
        "common_pixels": data["common_pixels"],
        "color_limits": [lo, hi],
        "native_frame_digests": [atlas._digest(a) for a in arrays],
        "gif_sha256": sha256(blob).hexdigest(),
        "qualification": "Discrete native observation/model frames, constant playback interval; no interpolation or implied continuous time dynamics.",
    }
