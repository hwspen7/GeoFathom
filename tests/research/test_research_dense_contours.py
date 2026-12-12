"""Exercise fragmented real-size contour geometry through production publication."""

import io
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from intelligence.research_atlas import _contours
from intelligence.research_figures import render
from intelligence.research_preview import make_preview
from tooling.qualify_scientific_atlas import fixture_document
from orchestration.reproducibility import canonical_hash


def grid(a):
    return {
        "shape": list(a.shape),
        "affine": [10.0, 0.0, 500000.0, 0.0, -10.0, 2700000.0, 0.0, 0.0, 1.0],
        "crs": "EPSG:32650",
    }


def test_sparse_contours_remain_vector_and_flat_field_is_supported():
    y, x = np.indices((32, 34), dtype=float)
    a = x + y
    fig = Figure()
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    meta = {}
    levels = _contours(ax, a, grid(a), diagnostics=meta)
    assert len(levels) == 9 and meta["encoding"] == "vector_contours"
    assert meta["path_count"] > 0 and meta["vertex_count"] > 0
    assert len(meta["geometry_sha256"]) == 64
    empty = {}
    assert _contours(ax, np.ones_like(a), grid(a), diagnostics=empty) == []
    assert empty["encoding"] == "none"


def test_dense_optical_change_production_png_svg_bounded():
    from pyproj import Transformer
    from shapely.geometry import box, mapping
    from shapely.ops import transform

    rng = np.random.default_rng(287)
    a = rng.uniform(-0.5, 0.5, size=(400, 400))
    a[::13, ::17] = np.nan
    g = grid(a)
    reverse = Transformer.from_crs(
        g["crs"], "EPSG:4326", always_xy=True
    ).transform
    area = mapping(transform(reverse, box(500000, 2696000, 504000, 2700000)))
    result = {"preview": make_preview(a, g, "Optical index change", "index")}
    metrics = {"valid_pixels": int(np.isfinite(a).sum())}
    before = canonical_hash(result)
    doc = fixture_document(
        "optical_change",
        area,
        result,
        metrics,
        ["atlas_optical_change_contours"],
    )
    files, receipts = render(doc, {"atlas": result})
    assert canonical_hash(result) == before
    r = receipts[0]
    meta = r["data"]["contour_publication"]
    assert meta["encoding"] == "rasterized_contour_layer"
    assert meta["vertex_count"] > 120000 and not meta["inline_labels"]
    assert meta["scientific_resampling"] is False
    np.testing.assert_allclose(
        r["data"]["contour_levels"],
        np.quantile(a[np.isfinite(a)], np.linspace(0.1, 0.9, 9)),
    )
    png, svg = files[r["png"]], files[r["svg"]]
    assert len(png) + len(svg) < 32_000_000
    with Image.open(io.BytesIO(png)) as im:
        assert im.width >= 1000 and im.height >= 650
    root = ET.fromstring(svg)
    ns = {"s": "http://www.w3.org/2000/svg"}
    assert len(root.findall(".//s:image", ns)) >= 1
    assert root.findall(".//s:path", ns)  # map furniture retains vector paths
