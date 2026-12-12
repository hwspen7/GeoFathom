"""Publication style regressions; numeric fixtures are not geographic accuracy."""

import io

import numpy as np
import pytest

from intelligence import research_figure_style as style


def test_slope_classes_partition_native_population():
    values = np.array([0.0, 1.9, 2.0, 4.9, 5.0, 10.0, 15.0, 25.0, 45.0, 90.0])
    result = style.slope_classes(values)
    assert result["counts"] == [2, 2, 1, 1, 1, 1, 2]
    assert sum(result["percent"]) == pytest.approx(100.0)
    with pytest.raises(ValueError):
        style.slope_classes([-1, 2])


def test_distribution_preserves_counts_and_moments():
    from matplotlib.figure import Figure
    from intelligence.research_figure_renderers import stable_histogram

    data = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 8.0])
    n, e = stable_histogram(data, 5)
    fig = Figure()
    ax = fig.add_subplot()
    receipt = style.distribution(
        ax, data, n, e, "degrees", label="Slope", slope=True
    )
    assert receipt["summary"]["count"] == 6
    assert receipt["summary"]["mean"] == pytest.approx(data.mean())
    assert receipt["summary"]["population_sd"] == pytest.approx(data.std())
    assert receipt["summary"]["quantiles"]["median"] == pytest.approx(
        np.median(data)
    )
    assert receipt["cumulative_percent"][-1] == 100
    assert np.all(np.diff(receipt["cumulative_percent"]) >= 0)


def test_map_decorations_preserve_extent_and_units():
    from matplotlib.figure import Figure

    fig = Figure()
    ax = fig.add_subplot()
    ax.set(xlim=(320000, 322000), ylim=(4432000, 4434000))
    original = (ax.get_xlim(), ax.get_ylim())
    data = style.map_context(
        ax, "EPSG:32617", grid={"affine": [30, 0, 320000, 0, -30, 4434000]}
    )
    assert data["native_cell_size"] == [30, 30]
    assert data["north"] == "grid_north"
    assert 0 < data["scale_bar_m"] <= 460
    assert (ax.get_xlim(), ax.get_ylim()) == original
    geo = Figure().add_subplot()
    geo.set(xlim=(-83.2, -83), ylim=(40, 40.2))
    assert style.map_context(geo, "EPSG:4326")["scale_bar_m"] is None


def test_artifact_gate_rejects_blank_and_corrupt_files():
    from PIL import Image
    from matplotlib.figure import Figure
    from intelligence.research_figures import _save

    png = io.BytesIO()
    Image.new("RGB", (1800, 1000), "white").save(png, format="PNG")
    with pytest.raises(ValueError):
        style.validate_artifacts(png.getvalue(), b"<svg/>")
    fig = Figure(figsize=(8, 5))
    ax = fig.add_subplot()
    ax.plot([1, 2, 3], [3, 1, 4])
    ax.set_title("Verified fixture")
    png_bytes, svg_bytes = _save(fig, 240)
    quality = style.validate_artifacts(png_bytes, svg_bytes)
    assert quality["profile"] == style.PROFILE and quality["png_pixels"] == [
        1920,
        1200,
    ]
    with pytest.raises(Exception):
        style.validate_artifacts(png_bytes, b"not svg")


def test_render_multiple_figures_cannot_mutate_cloud_evidence():
    from copy import deepcopy
    from orchestration.reproducibility import canonical_hash
    from intelligence.research_figures import render

    cloud = {
        "cloud_figure_data": {
            "elevation": {
                "counts": [4],
                "edges": [11.9, 12.1],
                "population": 4,
            },
            "point_map": {
                "points": [
                    [500000, 4500000, 12],
                    [500001, 4500000, 12],
                    [500000, 4500001, 12],
                    [500001, 4500001, 12],
                ],
                "population": 4,
                "epsg": 32617,
                "sampling": "all recorded points",
            },
        }
    }
    evidence = {"quality": cloud}
    document = {
        "complete": True,
        "status": "completed",
        "context": {},
        "plan": {
            "figure_policy": "all_steps",
            "steps": [{"id": "quality", "tool": "lidar_quality"}],
        },
        "sections": [
            {
                "step": "quality",
                "tool": "lidar_quality",
                "status": "completed",
                "verification": "contract_and_input_identity_checked",
                "output_sha256": canonical_hash(cloud),
                "metrics": {"input_points": 4},
            }
        ],
    }
    original = deepcopy(evidence)
    files, receipts = render(document, evidence)
    assert len(files) == 4 and len(receipts) == 2
    assert evidence == original
    assert all(
        r["source_output_sha256"] == canonical_hash(cloud) for r in receipts
    )
    # Returned receipts must not expose a mutable reference to original data.
    receipts[0]["data"]["counts"][0] = 999
    assert evidence == original


def test_save_default_dpi_preserves_existing_callers():
    from matplotlib.figure import Figure
    from intelligence.research_figures import _save

    fig = Figure(figsize=(6, 4))
    fig.add_subplot().plot([1, 2], [2, 1])
    png, svg = _save(fig)
    assert style.validate_artifacts(png, svg)["png_pixels"] == [1800, 1200]


def test_blind_five_rejects_reused_geography_and_tasks():
    from copy import deepcopy
    from uuid import UUID
    from tooling.research_live_acceptance import validate_blind_five

    tools = [
        "terrain_summary",
        "hydrology_flow",
        "optical_profile",
        "lidar_quality",
        "building_extraction",
    ]
    cases = []
    for i, tool in enumerate(tools):
        x = float(i * 2)
        cases.append(
            {
                "name": str(i),
                "project_id": str(UUID(int=i + 1)),
                "question": "Scientific study",
                "context": {
                    "area": {
                        "type": "Polygon",
                        "coordinates": [
                            [[x, 0], [x + 1, 0], [x + 1, 1], [x, 1], [x, 0]]
                        ],
                    }
                },
                "task_family": tool,
                "cohort": str(i),
                "reference_source": "fixture validation only",
                "source_sha256": {"input": f"{i+1:064x}"},
                "expected_steps": [
                    {"tool": tool, "params": {}, "metrics": {"fixture": [0, 1]}}
                ],
            }
        )
    validate_blind_five(cases)
    bad = deepcopy(cases)
    bad[1]["context"] = bad[0]["context"]
    with pytest.raises(ValueError, match="overlap"):
        validate_blind_five(bad)
    bad = deepcopy(cases)
    bad[1]["expected_steps"] = bad[0]["expected_steps"]
    with pytest.raises(ValueError, match="tool sets"):
        validate_blind_five(bad)
    with pytest.raises(ValueError, match="five"):
        validate_blind_five(cases[:4])


def test_geographic_legend_outside_map():
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = Figure(figsize=(8, 6), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    ax.set(xlim=(500000, 502000), ylim=(4500000, 4502000))
    data = style.map_context(
        ax, "EPSG:32617", grid={"affine": [30, 0, 500000, 0, -30, 4502000]}
    )
    fig.canvas.draw()
    legend = ax.get_legend().get_window_extent(fig.canvas.get_renderer())
    assert data["legend_placement"] == "external_margin"
    assert legend.y1 < ax.get_window_extent().y0 and legend.y0 >= 0


def test_external_map_furniture_preserves_physical_scale_and_shared_orientation():
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from intelligence.research_figure_layout import finalize, _overlap

    fig = Figure(figsize=(10, 5), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    for ax in axes:
        ax.imshow(
            np.arange(100).reshape(10, 10),
            extent=(500000, 502000, 4500000, 4502000),
        )
        style.map_context(
            ax,
            "EPSG:32617",
            grid={"affine": [200, 0, 500000, 0, -200, 4502000]},
        )
        fig.colorbar(ax.images[0], ax=ax)
    limits = [(a.get_xlim(), a.get_ylim()) for a in axes]
    receipt = finalize(fig)
    assert receipt["north_arrow_count"] == 1
    assert receipt["scale_bar_count"] == 1
    assert receipt["map_frames_inches"] and receipt["auxiliary_elements"]
    assert all(
        not _overlap(e["bounds_inches"], frame)
        for e in receipt["auxiliary_elements"]
        for frame in receipt["map_frames_inches"]
    )
    assert [(a.get_xlim(), a.get_ylim()) for a in axes] == limits
    bars = [
        e for e in receipt["auxiliary_elements"] if e["role"] == "scale_bar"
    ]
    assert len(bars) == 1
    from intelligence.research_figures import _save

    png, svg = _save(fig, 200)
    assert style.validate_artifacts(png, svg)["profile"] == style.PROFILE
    assert b"GN" in svg


def test_external_bivariate_legend_and_detail_panel():
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from intelligence.research_figure_layout import external_panel, finalize, _overlap

    fig = Figure(figsize=(7, 5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    ax.imshow(np.arange(100).reshape(10, 10), extent=(0, 1000, 0, 1000))
    style.map_context(ax, "EPSG:32617")
    for role in ("bivariate_legend", "scientific_detail"):
        panel = external_panel(ax, role=role)
        panel.imshow(np.arange(9).reshape(3, 3))
        panel.set(
            xlabel="Native quantity", ylabel="Second quantity", title=role
        )
    r = finalize(fig)
    assert {
        "bivariate_legend",
        "scientific_detail",
        "north_arrow",
        "scale_bar",
    } <= {e["role"] for e in r["auxiliary_elements"]}
    assert all(
        not _overlap(e["bounds_inches"], frame)
        for e in r["auxiliary_elements"]
        for frame in r["map_frames_inches"]
    )


def test_external_layout_different_scales_do_not_share_bar():
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from intelligence.research_figure_layout import finalize

    fig = Figure(figsize=(8, 5), layout="constrained")
    FigureCanvasAgg(fig)
    for ax, width in zip(fig.subplots(1, 2), (1000, 2000)):
        ax.imshow(np.ones((5, 5)), extent=(0, width, 0, width))
        style.map_context(ax, "EPSG:32617")
    receipt = finalize(fig)
    assert receipt["north_arrow_count"] == 1 and receipt["scale_bar_count"] == 2


def test_transparent_publication_keeps_valid_white_and_removes_only_masked_cells():
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from PIL import Image
    from intelligence.research_figures import _save
    from intelligence.research_figure_transparency import validate
    import base64
    import xml.etree.ElementTree as ET

    fig = Figure(figsize=(8, 5))
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.25, 0.15, 0.5, 0.7])
    values = np.ma.masked_invalid([[0.0, np.nan], [1.0, 0.0]])
    cmap = ListedColormap(["white", "#2468a0"])
    cmap.set_bad(style.MASK)
    im = style.raster_image(
        ax,
        values,
        cmap=cmap,
        norm=BoundaryNorm([-0.5, 0.5, 1.5], 2),
        interpolation="nearest",
        extent=(0, 2, 0, 2),
        origin="upper",
    )
    ax.set_axis_off()
    fig.canvas.draw()
    xy = [
        ax.transData.transform(p) / fig.dpi * 200
        for p in ((0.5, 1.5), (1.5, 1.5), (0.5, 0.5))
    ]
    png, svg, tp, ts = _save(fig, 200, transparent_variants=True)
    quality = style.validate_artifacts(png, svg)
    result = validate(tp, ts, quality)
    assert result["png_clear_pixels"] > 0
    with (
        Image.open(io.BytesIO(png)) as standard,
        Image.open(io.BytesIO(tp)) as transparent,
    ):

        def at(image, p):
            x, y = map(int, p)
            return image.getpixel((x, image.height - 1 - y))

        assert at(transparent, xy[0]) == (255, 255, 255, 255)
        assert at(transparent, xy[1])[3] == 0
        assert at(standard, xy[1])[:3] == (227, 231, 234)
        assert at(standard, xy[2]) == at(transparent, xy[2])
    assert np.ma.allequal(im.get_array(), values)
    assert im.get_cmap() is cmap
    root = ET.fromstring(ts)
    ns = {"s": "http://www.w3.org/2000/svg"}
    embedded = root.find(".//s:image", ns)
    with Image.open(
        io.BytesIO(
            base64.b64decode(
                embedded.attrib["{http://www.w3.org/1999/xlink}href"].split(
                    ",", 1
                )[1]
            )
        )
    ) as raster:
        assert raster.convert("RGBA").getchannel("A").getextrema() == (0, 255)
    with pytest.raises(ValueError, match="opaque"):
        validate(tp, svg, quality)


def test_transparency_keeps_original_standard_export_contract():
    from matplotlib.figure import Figure
    from intelligence.research_figures import _save

    fig = Figure(figsize=(8, 5))
    fig.add_subplot().plot([1, 2, 3], [2, 4, 1])
    assert len(_save(fig, 200)) == 2
