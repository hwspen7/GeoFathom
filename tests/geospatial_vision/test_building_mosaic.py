import json
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from geospatial_vision.building_mosaic import layout, core_windows, InstanceTile, stitch, semantic_mosaic
from geospatial_vision.building_geo_export import export_footprints


def test_midpoint_cores_cover_odd_grid_exactly():
    shape = (301, 509)
    tiles = layout(shape, 224, 168)
    counts = np.zeros(shape, np.uint8)
    for y, x, h, w in core_windows(tiles, shape):
        counts[y : y + h, x : x + w] += 1
    assert np.all(counts == 1)


def test_stitch_preserves_shared_wall_and_cross_tile_building():
    shape = (40, 72)
    truth = np.zeros(shape, np.int32)
    truth[8:25, 20:47] = 1
    truth[8:25, 47:62] = 2
    parts = []
    for index, (y, x, h, w) in enumerate(layout(shape, 32, 20)):
        a = truth[y : y + h, x : x + w].copy()
        a = np.where(a > 0, a + 10 + index * 3, 0).astype(np.int32)
        parts.append(InstanceTile(y, x, a))
    out, diag = stitch(parts, shape, 32, 20)
    assert np.array_equal(out > 0, truth > 0)
    assert out[10, 25] == out[10, 45] and out[10, 45] != out[10, 50]
    assert diag["instances"] == 2 and diag["accepted_links"] > 0


def test_unmatched_nearby_objects_are_not_joined():
    shape = (32, 48)
    a = np.zeros((32, 32), np.int32)
    b = a.copy()
    a[4:12, 10:19] = 1
    b[4:12, 6:15] = 1
    out, d = stitch(
        [InstanceTile(0, 0, a), InstanceTile(0, 16, b)], shape, 32, 16
    )
    assert d["accepted_links"] == 0 and d["instances"] == 2


def test_semantic_blend_masks_unobserved_pixels():
    shape = (65, 73)
    valid = np.ones(shape, bool)
    valid[4:10, 7:15] = False

    def read(y, x, h, w):
        return np.zeros((h, w, 3), np.uint8), valid[y : y + h, x : x + w]

    def predict(rgb):
        return np.full(rgb.shape[:2], 0.75, np.float32)

    fields, d = semantic_mosaic(shape, predict, read, size=32, stride=24)
    assert np.array_equal(fields["valid"], valid)
    np.testing.assert_allclose(fields["probability"][valid], 0.75, atol=1e-6)
    assert (fields["probability"][~valid] == -1).all()


def test_geographic_export_preserves_grid_and_hole(tmp_path):
    src = tmp_path / "source.tif"
    transform = from_origin(500000, 4500000, 1, 1)
    with rasterio.open(
        src,
        "w",
        driver="GTiff",
        width=48,
        height=32,
        count=3,
        dtype="uint8",
        crs="EPSG:32617",
        transform=transform,
    ) as dst:
        dst.write(np.ones((3, 32, 48), np.uint8))
    ids = np.zeros((32, 48), np.int32)
    ids[3:20, 3:20] = 1
    ids[8:12, 8:12] = 0
    ids[3:20, 20:30] = 2
    valid = np.ones(ids.shape, bool)
    valid[0] = False
    out = tmp_path / "out"
    out.mkdir()
    d = export_footprints(out, ids, valid, src)
    assert d["features"] == 2 and d["positive_area_overlap"] == 0
    with rasterio.open(out / "instances.tif") as ds:
        assert ds.transform == transform and ds.crs.to_epsg() == 32617
        np.testing.assert_array_equal(ds.read(1), np.where(valid, ids, -1))
    geo = json.loads((out / "footprints.geojson").read_text())
    assert len(geo["features"][0]["geometry"]["coordinates"]) == 2
    assert -180 < geo["features"][0]["geometry"]["coordinates"][0][0][0] < 180


def test_research_disagreement_not_confidence_and_route():
    from geospatial_vision.building_aoi_research import diagnostics, recommend

    a = np.zeros((20, 20), np.int32)
    b = a.copy()
    a[1:10, 1:10] = 1
    b[1:10, 2:11] = 1
    valid = np.ones(a.shape, bool)
    valid[0] = False
    p = np.where(valid, 0.8, -1).astype(np.float32)
    code, d = diagnostics(a, b, None, valid, p)
    assert d["disagreement_pixels"] == 18 and d["pairs"]["fast"]["matches"] == 1
    assert (code[0] == 255).all() and d["models"] == 2
    assert recommend(a.shape, "coverage")["mode"] == "fast"
    assert recommend(a.shape, "comparison", sam_available=True)[
        "required_runs"
    ] == ["fast", "precision", "sam"]


def test_invalid_native_contour_repair_exact_cells():
    from shapely.geometry import Polygon
    from rasterio.transform import Affine
    from geospatial_vision.building_geo_export import repair_native_geometry

    p = Polygon(
        [(0, 0), (2, 0), (2, 2), (4, 2), (4, 4), (2, 4), (2, 2), (0, 2), (0, 0)]
    )
    ids = np.zeros((4, 4), np.int32)
    ids[:2, :2] = 1
    ids[2:, 2:] = 1
    assert not p.is_valid
    q, status = repair_native_geometry(p, 1, ids, Affine.identity())
    assert (
        q.is_valid and q.area == 8 and status == "native_repaired_exact_support"
    )


def test_seam_subthreshold_competitor_blocks_ambiguous_link():
    from geospatial_vision.building_mosaic import overlap_matches

    a = np.ones((10, 10), np.int32)
    b = np.ones_like(a)
    b.ravel()[51:] = 2
    matches, rejected = overlap_matches(
        InstanceTile(0, 0, a), InstanceTile(0, 0, b)
    )
    assert matches == [] and rejected == 1
    b.ravel()[51:60] = 1
    matches, rejected = overlap_matches(
        InstanceTile(0, 0, a), InstanceTile(0, 0, b)
    )
    assert len(matches) == 1 and rejected == 0


def test_partition_disagreement_distinguishes_split_merge_and_missing():
    from geospatial_vision.building_disagreement import instance_disagreement

    a = np.zeros((20, 30), np.int32)
    b = a.copy()
    a[:6, :8] = 100
    b[:6, :4] = 1
    b[:6, 4:8] = 2
    a[8:14, :4] = 200
    a[8:14, 4:8] = 300
    b[8:14, :8] = 3
    a[:6, 12:18] = 400
    b[8:14, 12:18] = 4
    valid = np.ones_like(a, dtype=bool)
    d = instance_disagreement(a, b, valid)
    assert d["split_candidates"] == 1 and d["merge_candidates"] == 1
    assert d["primary"]["no_overlap"] == d["other"]["no_overlap"] == 1
    assert d["significant_edges"] == 4
    assert instance_disagreement(a, a, valid)["split_candidates"] == 0
    assert (
        instance_disagreement(a, np.zeros_like(a), valid)["primary"][
            "no_overlap"
        ]
        == 4
    )
    valid[0, 0] = False
    with pytest.raises(ValueError):
        instance_disagreement(a, b, valid)


def test_holdout_cross_manifest_source_isolation():
    from geospatial_vision.building_holdout import check_development_isolation

    dev = {
        "samples": [
            {
                "split": "validation",
                "group": "a",
                "region": "r1",
                "image_sha256": "x",
                "source_image_sha256": "source",
            }
        ]
    }
    row = {"split": "test", "group": "b", "region": "r2", "image_sha256": "y"}
    check_development_isolation({"samples": [row]}, dev)
    for conflict in (
        {"group": "a"},
        {"region": "r1"},
        {"source_image_sha256": "source"},
        {"image_sha256": "x"},
    ):
        with pytest.raises(ValueError, match="Holdout repeats development"):
            check_development_isolation({"samples": [{**row, **conflict}]}, dev)


def test_layout_rejects_pathological_stride_before_allocating(monkeypatch):
    import geospatial_vision.building_mosaic as mosaic

    def unexpected(*args):
        raise AssertionError("Must reject before materializing windows")

    monkeypatch.setattr(mosaic, "windows", unexpected)
    from imagery.raster import RasterError

    with pytest.raises(RasterError, match="tile count"):
        mosaic.layout((4096, 4096), 224, 1)


def test_semantic_mosaic_skips_fully_unknown_tiles():
    shape = (32, 32)

    def read(y, x, h, w):
        return np.zeros((h, w, 3), np.uint8), np.zeros((h, w), bool)

    def predict(rgb):
        raise AssertionError("Unknown tiles must not execute model inference")

    fields, d = semantic_mosaic(shape, predict, read, size=32, stride=24)
    assert not fields["valid"].any() and (fields["probability"] == -1).all()
    assert d["skipped_unknown_tiles"] == 1 and d["predicted_tiles"] == 0


def test_recommend_exposes_sam_workload_limit_without_silent_fallback():
    from geospatial_vision.building_aoi_research import recommend

    r = recommend((897, 18703), "comparison", sam_available=True)
    assert r["workloads"]["sam"]["runnable"] is False
    assert not r["runnable"] and r["required_runs"] == [
        "fast",
        "precision",
        "sam",
    ]
    assert r["estimated_accuracy"] is None
    small = recommend((64, 64), "comparison", sam_available=True)
    assert small["runnable"] and all(
        w["windows"] == 1 for w in small["workloads"].values()
    )


@pytest.mark.parametrize("shape", [(65, 73), (17, 19), (32, 64), (97, 101)])
def test_streaming_semantic_matches_in_memory_native_grid(shape):
    from geospatial_vision.building_stream import stream_semantic

    rng = np.random.default_rng(731)
    image = rng.integers(0, 256, (*shape, 3), dtype=np.uint8)
    valid = np.ones(shape, bool)
    valid[: min(32, shape[0]), : min(32, shape[1])] = False

    def read(y, x, h, w):
        return image[y : y + h, x : x + w], valid[y : y + h, x : x + w]

    def predict(rgb):
        # Tile-position dependent output exercises overlap weighting, not just
        # constant-field agreement.
        return (
            rgb[:, :, 0].astype(np.float32) / 255 * 0.6
            + np.arange(rgb.shape[0], dtype=np.float32)[:, None] / 100
        )

    expected, d = semantic_mosaic(shape, predict, read, size=32, stride=24)
    out = np.empty(shape, np.float32)
    support = np.zeros(shape, bool)
    emitted = []

    def write(y, p, v):
        emitted.append((y, len(p)))
        out[y : y + len(p)] = p
        support[y : y + len(p)] = v

    actual = stream_semantic(shape, predict, read, write, size=32, stride=24)
    np.testing.assert_array_equal(out, expected["probability"])
    np.testing.assert_array_equal(support, expected["valid"])
    assert actual["predicted_tiles"] == d["predicted_tiles"]
    assert actual["valid_pixels"] == int(valid.sum())
    assert [y for y, _ in emitted] == list(
        np.cumsum([0] + [n for _, n in emitted[:-1]])
    )


def test_streaming_plan_large_scene_and_budgets():
    from geospatial_vision.building_stream import stream_plan
    from imagery.raster import RasterError

    plan = stream_plan((8192, 8192))
    assert plan["accumulator_bytes"] == 2 * 512 * 8192 * 4
    assert plan["windows"] < 4096
    with pytest.raises(RasterError):
        stream_plan((100000, 100000))
    with pytest.raises(RasterError):
        stream_plan((4096, 4096), 512, 1)


def test_disk_backed_instance_stream_matches_native_partition(tmp_path):
    from geospatial_vision.building_stream_instances import stream_instances

    shape = (67, 85)
    truth = np.zeros(shape, np.int32)
    truth[8:59, 19:39] = 1
    truth[10:53, 39:64] = 2
    truth[0:5, 0:5] = 3
    truth[60:65, 70:75] = 3
    valid = np.ones(shape, bool)
    valid[30:33, 25:30] = False

    def read(y, x, h, w):
        return truth[y : y + h, x : x + w], valid[y : y + h, x : x + w]

    def predict(rgb):
        return rgb.copy()

    out = np.zeros(shape, np.int32)
    support = np.zeros(shape, bool)

    def write(y, ids, v):
        out[y : y + len(ids)] = ids
        support[y : y + len(ids)] = v

    d = stream_instances(
        shape, predict, read, write, tmp_path, size=32, stride=20
    )
    from skimage.measure import label

    parts = [
        InstanceTile(
            y,
            x,
            label(
                np.where(
                    valid[y : y + h, x : x + w], truth[y : y + h, x : x + w], 0
                ),
                background=0,
                connectivity=1,
            ).astype(np.int32),
        )
        for y, x, h, w in layout(shape, 32, 20)
    ]
    expected, _ = stitch(parts, shape, 32, 20)
    np.testing.assert_array_equal(out, expected)
    np.testing.assert_array_equal(support, valid)
    assert d["instances"] == int(expected.max()) and d["valid_pixels"] == int(
        valid.sum()
    )
    assert not list(tmp_path.iterdir())


def test_stream_vector_export_preserves_global_ids_holes_and_nodata(tmp_path):
    from geospatial_vision.building_stream_vectors import export_stream_vectors
    from rasterio.features import rasterize

    source = tmp_path / "ids.tif"
    out = tmp_path / "vectors"
    out.mkdir()
    ids = np.zeros((32, 48), np.int32)
    ids[2:20, 2:20] = 1
    ids[6:10, 6:10] = 0
    ids[2:20, 20:30] = 2
    ids[0] = -1
    transform = from_origin(500000, 4500000, 1, 1)
    with rasterio.open(
        source,
        "w",
        driver="GTiff",
        width=48,
        height=32,
        count=1,
        dtype="int32",
        crs="EPSG:32617",
        transform=transform,
        nodata=-1,
    ) as ds:
        ds.write(ids, 1)
    d = export_stream_vectors(source, out, 2)
    native = json.loads((out / "footprints-native.json").read_text())
    restored = rasterize(
        [
            (v["geometry"], v["properties"]["instance_id"])
            for v in native["features"]
        ],
        out_shape=ids.shape,
        transform=transform,
        dtype="int32",
    )
    np.testing.assert_array_equal(restored, np.maximum(ids, 0))
    assert (
        d["features"] == 2
        and len(native["features"][0]["geometry"]["coordinates"]) == 2
    )


def test_stream_topology_audit_checks_integrity_and_source_support(tmp_path):
    from geospatial_vision.building_stream_audit import audit, digest, REQUIRED
    from geospatial_vision.building_stream_vectors import export_stream_vectors
    from geospatial_vision.building_dataset import canonical_sha

    source = tmp_path / "rgb.tif"
    root = tmp_path / "result"
    root.mkdir()
    ids = np.zeros((32, 48), np.int32)
    ids[2:20, 2:20] = 1
    ids[6:10, 6:10] = 0
    ids[2:20, 20:30] = 2
    ids[0] = -1
    profile = dict(
        driver="GTiff",
        width=48,
        height=32,
        crs="EPSG:32617",
        transform=from_origin(500000, 4500000, 1, 1),
    )
    with rasterio.open(source, "w", **profile, count=3, dtype="uint8") as ds:
        ds.write(np.full((3, 32, 48), 128, np.uint8))
        ds.write_mask((ids >= 0).astype(np.uint8) * 255)
    with rasterio.open(
        root / "instances.tif",
        "w",
        **profile,
        count=1,
        dtype="int32",
        nodata=-1,
    ) as ds:
        ds.write(ids, 1)
    with rasterio.open(
        root / "mask.tif", "w", **profile, count=1, dtype="uint8", nodata=255
    ) as ds:
        ds.write(np.where(ids < 0, 255, ids > 0).astype(np.uint8), 1)
    export_stream_vectors(root / "instances.tif", root, 2)
    m = {
        "mode": "streaming_instances",
        "shape": [32, 48],
        "source_sha256": digest(source),
        "mosaic": {
            "instances": 2,
            "foreground_pixels": int((ids > 0).sum()),
            "valid_pixels": int((ids >= 0).sum()),
            "unknown_pixels": int((ids < 0).sum()),
        },
        "artifacts": {k: digest(root / k) for k in REQUIRED},
    }

    def seal():
        m.pop("sha256", None)
        m["sha256"] = canonical_sha(m)
        (root / "manifest.json").write_text(json.dumps(m))

    seal()
    report = audit(source, root)
    assert report["passed"] and report["native_overlapping_pairs"] == 0
    json.dumps(report, allow_nan=False)
    with rasterio.open(root / "mask.tif", "r+") as ds:
        wrong = ds.read(1)
        wrong[1, 1] = 1
        ds.write(wrong, 1)
    with pytest.raises(ValueError, match="checksum mismatch"):
        audit(source, root)
    m["artifacts"]["mask.tif"] = digest(root / "mask.tif")
    seal()
    report = audit(source, root)
    assert not report["passed"] and report["raster_mask_mismatch_pixels"] == 1
