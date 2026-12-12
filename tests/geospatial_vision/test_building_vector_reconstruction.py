"""Synthetic native reconstruction and identity invariants (not field accuracy)."""

import numpy as np
from scipy import ndimage as ndi
from shapely.geometry import Polygon
import rasterio
from rasterio.transform import from_origin
from geospatial_vision.building_candidate_pool import candidate, window, mask
from geospatial_vision.building_vector_reconstruction import (
    graph_cut,
    image_edges,
    line_fit,
    polygon_mask,
    reconstruction,
    polygon_of,
)
from geospatial_vision.building_identity_reconstruction import choose, seeded_partition
from geospatial_vision.building_urban_fusion import topology, hole_mask
from tooling.building_geometry_diagnostics import export_vectors


def example():
    truth = np.zeros((64, 64), bool)
    truth[16:40, 16:40] = True
    m = np.zeros_like(truth)
    m[16:40, 19:43] = True
    rgb = np.zeros((64, 64, 3), np.uint8)
    rgb[truth] = [220, 180, 110]
    p = np.where(truth, 0.9, 0.1).astype(np.float32)
    v = np.ones_like(truth)
    return m, truth, rgb, p, v


def test_min_cut_improves_shifted_roof_and_never_crosses_unknown():
    m, t, rgb, p, v = example()
    v[:, 41:] = False
    out = graph_cut(m, p, rgb, v, band=5)
    assert out is not None
    assert not (out & ~v).any()
    assert topology(out) == (1, 0)
    iou = lambda a, b: (a & b).sum() / (a | b).sum()
    assert iou(out, t) > iou(m, t)
    assert (out & ndi.binary_erosion(m, iterations=5) & v).sum() == (
        ndi.binary_erosion(m, iterations=5) & v
    ).sum()


def test_continuous_line_fit_and_native_vector_roundtrip():
    m, t, rgb, p, v = example()
    gx, gy, _ = image_edges(rgb)
    poly = polygon_of(m).simplify(0.8, preserve_topology=True)
    ring = line_fit(poly.exterior, gx, gy, p)
    assert ring is not None
    fit = Polygon(ring)
    assert fit.is_valid and not fit.is_empty
    assert polygon_mask(fit, m.shape).any()
    courtyard = t.copy()
    courtyard[24:30, 24:30] = False
    assert np.array_equal(
        polygon_mask(polygon_of(courtyard), t.shape), courtyard
    )


def test_reconstruction_retains_original_mask_and_exact_hole_topology():
    m, t, rgb, p, v = example()
    m[25:30, 25:30] = False
    p[25:30, 25:30] = 0.05
    c = candidate(m, family="pix", source="pix", representation="mask")
    before = list(c["runs"])
    extra, diag = reconstruction([c], p, p, v, rgb, (0.5, 0.5))
    assert c["runs"] == before and diag["accepted"] == len(extra)
    for alt in extra:
        if alt["source"] in ("reconstruct-vector", "reconstruct-cut"):
            assert topology(mask(alt)) == topology(mask(c))
            assert alt["metadata"]["rings_xy"]


def test_identity_competition_deduplicates_and_keeps_masks_disjoint():
    m, t, rgb, p, v = example()
    pool = [
        candidate(t, family=k, source=k, representation="mask")
        for k in ("pix", "sam", "lora")
    ]
    ids, info = choose(pool, p, p, v, rgb, (0.5, 0.5))
    assert len(info["selected_indices"]) == 1
    assert np.array_equal(ids > 0, t)
    assert info["rejected"]["duplicate_geometry"] == 2


def test_geodesic_partition_covers_domain_and_preserves_seeds():
    domain = np.ones((20, 30), bool)
    seeds = np.zeros(domain.shape, np.int32)
    seeds[8:12, 4:8] = 1
    seeds[8:12, 22:26] = 2
    wall = np.zeros(domain.shape)
    wall[:, 14:16] = 1
    ids = seeded_partition(domain, seeds, wall)
    assert np.array_equal(ids > 0, domain)
    assert np.array_equal(ids[seeds > 0], seeds[seeds > 0])
    assert topology(ids == 1) == topology(ids == 2) == (1, 0)


def test_vector_export_is_repeatable_and_preserves_continuous_geometry(
    tmp_path,
):
    native = Polygon([(4.2, 4.2), (25.2, 4.2), (25.2, 25.2), (4.2, 25.2)])
    m = polygon_mask(native, (32, 32))
    v = np.ones_like(m)
    c = candidate(
        m,
        family="pix",
        source="reconstruct-vector",
        representation="generated",
        metadata={"rings_xy": [list(native.exterior.coords)]},
    )
    path = tmp_path / "rgb.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=32,
        height=32,
        count=3,
        dtype="uint8",
        crs="EPSG:3857",
        transform=from_origin(1000, 2000, 0.5, 0.5),
    ) as dst:
        dst.write(np.zeros((3, 32, 32), np.uint8))
    row = {
        "id": "test",
        "image_sha256": "synthetic",
        "paths": {"image": str(path)},
    }
    prediction = (m.astype(np.int32), {"selected_indices": [0]})
    a = export_vectors(
        tmp_path, row, [0, 0, 32, 32], [0, 0, 32, 32], [c], prediction, v
    )
    b = export_vectors(
        tmp_path, row, [0, 0, 32, 32], [0, 0, 32, 32], [c], prediction, v
    )
    assert (
        a == b
        and a["counts"]["continuous"] == 1
        and a["all_nonempty_instances_exported"]
    )
