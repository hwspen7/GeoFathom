import json
import re
import numpy as np
import pytest
from intelligence.research_atlas_collection import Layer
from intelligence.research_atlas_overlap import remap_intensive
from intelligence.research_atlas_routing import capture, graph
from intelligence.research_atlas_scene import render_scene
from intelligence.research_atlas import SpatialSupportError


def grid(shape, cell=10.0, x=500000.0, y=2700000.0):
    return {
        "shape": list(shape),
        "affine": [cell, 0.0, x, 0.0, -cell, y, 0.0, 0.0, 1.0],
        "crs": "EPSG:32650",
    }


def layer(a, g=None, quantity="Elevation"):
    return Layer(
        np.asarray(a, float),
        g or grid(a.shape),
        quantity,
        "m",
        {"output_sha256": "a" * 64},
    )


def test_shifted_overlap_exact_area_mean_and_mask():
    a = np.arange(36.0).reshape(6, 6)
    target = grid((2, 2), 20.0, 500005.0, 2699995.0)
    b, receipt = remap_intensive(layer(a), target)
    weights = np.array([0.5, 1.0, 0.5]) / 2
    expected = np.array(
        [
            [weights @ a[y : y + 3, x : x + 3] @ weights for x in (0, 2)]
            for y in (0, 2)
        ]
    )
    np.testing.assert_allclose(b, expected, rtol=1e-12)
    a[0, 0] = np.nan
    b, _ = remap_intensive(layer(a), target)
    assert np.isnan(b[0, 0]) and np.isfinite(b).sum() == 3
    assert receipt["method"] == "exact_rectangular_overlap_area_mean"
    with pytest.raises(SpatialSupportError):
        remap_intensive(layer(a), grid((6, 6), 5.0))


def test_noninteger_overlap_conserves_integral_over_full_extent():
    a = np.arange(36.0).reshape(6, 6)
    b, _ = remap_intensive(layer(a), grid((4, 4), 15.0))
    assert np.sum(b) * 225 == pytest.approx(np.sum(a) * 100)


def test_channel_graph_native_longest_path_and_cycle_gate():
    v = np.ones((4, 5), bool)
    dst = np.full(v.shape, -1, np.int64)
    dst[0, 0] = 1
    dst[0, 1] = 7
    dst[1, 2] = 13
    codes = capture(dst, v, [0, 1, 7])
    start, end, path, m = graph(
        codes,
        grid(v.shape),
        expected_edges=3,
        expected_length=10 + 20 * np.sqrt(2),
    )
    assert len(path) == 4 and m["longest_path_m"] == pytest.approx(
        10 + 20 * np.sqrt(2)
    )
    assert np.allclose(start[1], end[0])
    codes[0, 1] = 4
    with pytest.raises(ValueError, match="Cyclic"):
        graph(codes, grid(v.shape))


def test_offline_scene_payload_provenance_and_safe_markup():
    y, x = np.indices((15, 17), dtype=float)
    a = x + y
    a[4, 5] = np.nan
    z = layer(a)
    opt = layer(a + 1, quantity="</script><script>alert(1)</script>")
    blob, receipt = render_scene(z, opt)
    html = blob.decode()
    data = json.loads(re.search(r'id="evidence">(.*?)</script>', html, re.S)[1])
    assert (
        len(data["vertices"]) == receipt["face_count"]
        and data["face_count"] > 0
    )
    assert (
        "connect-src 'none'" in html and "<script>alert(1)</script>" not in html
    )
    assert (
        len(data["sources"]) == 2
        and data["mesh_digest"] == receipt["mesh_digest"]
    )
    from hashlib import sha256

    assert sha256(blob).hexdigest() == receipt["html_sha256"]


def test_directed_channel_production_map():
    from intelligence.research_atlas_collection import render_plate

    v = np.ones((8, 8), bool)
    dst = np.full(v.shape, -1, np.int64)
    dst[1, 1] = 10
    dst[1, 2] = 19
    dst[2, 3] = 28
    codes = capture(dst, v, [9, 10, 19])
    basin = layer(np.ones(v.shape))
    direction = layer(codes)
    direction.source.update(
        channel_edges=3, channel_length_m=10 + 20 * np.sqrt(2)
    )
    png, svg, r = render_plate(
        "directed_channel_network", [basin, direction], None
    )
    assert png.startswith(b"\x89PNG") and b"<svg" in svg
    assert r["data"]["edges"] == 3 and r["data"][
        "longest_path_m"
    ] == pytest.approx(10 + 20 * np.sqrt(2))
    direction.source["output_sha256"] = "b" * 64
    with pytest.raises(SpatialSupportError):
        render_plate("directed_channel_network", [basin, direction], None)
