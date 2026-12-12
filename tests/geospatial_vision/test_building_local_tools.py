import json
from types import SimpleNamespace

import numpy as np
import pytest

from tooling.building_columbus import center_window
from tooling.building_local import compare, checkpoint, ARTIFACTS
from tooling.building_p3 import convert_labels, validation_files
from imagery.store import file_sha256
from geospatial_vision.building_dataset import canonical_sha


def test_p3_validation_inventory_does_not_select_test_labels():
    entries = [
        SimpleNamespace(path=p, size=s)
        for p, s in (
            ("data/224/annotations/buildings/CH_val.json", 100),
            ("data/224/annotations/buildings/CH_test.json", 100),
            ("data/224/annotations/buildings/val/NZ.json", 200),
            ("data/224/annotations/buildings/val/oversize.json", 1024**3),
        )
    ]
    assert validation_files(entries) == [entries[0].path, entries[2].path]


def test_p3_overlap_crowd_and_nodata_are_unknown():
    valid = np.ones((4, 5), bool)
    valid[0, 0] = False
    a = np.zeros_like(valid)
    a[:2, :3] = True
    b = np.zeros_like(valid)
    b[1:3, 2:4] = True
    c = np.zeros_like(valid)
    c[3, :] = True
    annotations = [
        {"id": 1, "segmentation": a},
        {"id": 2, "segmentation": b},
        {"id": 3, "segmentation": c, "iscrowd": 1},
    ]
    ids, overlap = convert_labels(annotations, valid, lambda seg, h, w: seg)
    assert ids[0, 0] == ids[1, 2] == -1 and overlap.sum() == 1
    assert np.all(ids[3] == -1) and ids[0, 1] == 1 and ids[2, 3] == 2
    with pytest.raises(ValueError, match="Duplicate"):
        convert_labels(
            annotations + [annotations[0]], valid, lambda seg, h, w: seg
        )


def test_center_crop_preserves_native_window():
    w = center_window(9200, 11810, 8192)
    assert (w.col_off, w.row_off, w.width, w.height) == (504, 1809, 8192, 8192)
    with pytest.raises(ValueError):
        center_window(100, 100, 101)


def test_checkpoint_and_byte_reproducibility(tmp_path):
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"fixed")
    study = tmp_path / "study"
    bundle = study / "unibuild-full"
    bundle.mkdir(parents=True)
    model = {"name": "unibuild", "checkpoint_sha256": file_sha256(weights)}
    (bundle / "manifest.json").write_text(json.dumps({"model": model}))
    assert checkpoint(study, "fast", tmp_path) == weights.resolve()

    def result(name, payload):
        root = tmp_path / name
        root.mkdir()
        for k in ARTIFACTS["streaming_semantic"]:
            (root / k).write_bytes(payload)
        m = {
            "mode": "streaming_semantic",
            "model": model,
            "source_sha256": "source",
            "shape": [8, 8],
            "device": "cuda",
            "threshold": 0.5,
            "seconds": 1.0,
            "artifacts": {
                k: file_sha256(root / k)
                for k in ARTIFACTS["streaming_semantic"]
            },
        }
        m["sha256"] = canonical_sha(m)
        (root / "manifest.json").write_text(json.dumps(m))
        return root

    a = result("a", b"same")
    b = result("b", b"same")
    c = result("c", b"different")
    assert compare(a, b)["passed"]
    assert not compare(a, c)["passed"]
    (b / "mask.tif").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        compare(a, b)


def test_p3_chooses_annotated_image_and_never_substitutes_other_region():
    from tooling.building_p3 import annotated_validation_rows, resolve_image_path

    rows = [
        {"id": 0, "file_name": "image0_NY_val.tif"},
        {"id": 2, "file_name": "NY/0/image2_NY_val.tif"},
        {"id": 1, "file_name": "image1_NY_val.tif"},
        {"id": 3, "file_name": "image3_CH_val.tif"},
        {"id": 4, "file_name": "image4_NY_test.tif"},
    ]
    data = {
        "images": rows,
        "annotations": [{"image_id": i} for i in (2, 3, 4)]
        + [{"image_id": 1, "iscrowd": 1}],
    }
    assert annotated_validation_rows(data, "NY") == [rows[1]]
    assert annotated_validation_rows(data, "NZ") == []
    assert annotated_validation_rows(data, "CH") == [rows[3]]
    name = "image2_NY_val.tif"
    path = "data/224/images/val/NY/0/" + name
    assert (
        resolve_image_path([SimpleNamespace(path=path, size=100)], name, "NY")
        == path
    )
    with pytest.raises(ValueError, match="Missing or ambiguous"):
        resolve_image_path([], name, "NY")


def test_open_cities_inventory_pairs_only_tier1_metadata():
    from tooling.building_open_cities import inventory

    root = "https://example.org/train_tier_1/catalog.json"
    base = root.rsplit("/", 1)[0] + "/"
    collection = base + "acc/collection.json"
    image = base + "acc/a/a.json"
    label = base + "acc/a-labels/a-labels.json"
    data = {
        root: {
            "id": "train_tier_1",
            "links": [{"rel": "child", "href": "acc/collection.json"}],
        },
        collection: {
            "id": "acc",
            "links": [
                {"rel": "item", "href": "a/a.json"},
                {"rel": "item", "href": "a-labels/a-labels.json"},
                {"rel": "item", "href": "b/b.json"},
            ],
        },
        image: {
            "id": "a",
            "assets": {"image": {"href": "a.tif"}},
            "properties": {"datetime": "2019-10-29"},
        },
        label: {"id": "a-labels", "assets": {"labels": {"href": "a.geojson"}}},
    }
    report = inventory(root, lambda url: (data[url], "digest"))
    assert report["scene_counts"] == {"Accra": 1}
    assert report["collections"][0]["unpaired_ids"] == ["b"]
    assert report["scenes"][0]["acquisition_date_unverified"]
    assert report["qualified_holdout"] is False
    data[collection]["links"][0]["href"] = "../../test/a.json"
    with pytest.raises(ValueError, match="outside"):
        inventory(root, lambda url: (data[url], "digest"))


def test_open_cities_sampling_and_reference_raster_contract():
    from tooling.building_open_cities_prepare import choose_windows, raster_reference, reference_geometries
    from shapely.geometry import box, mapping
    from shapely.strtree import STRtree
    from rasterio.transform import from_origin

    a = choose_windows(1024, 1024, 256, 8, "scene")
    assert (
        a == choose_windows(1024, 1024, 256, 8, "scene")
        and len({tuple(w) for w in a}) == 8
    )
    assert all(x % 256 == y % 256 == 0 for x, y, _, _ in a)
    with pytest.raises(ValueError):
        choose_windows(20, 20, 256, 1, "scene")
    geoms = [box(1, 1, 5, 5), box(3, 3, 7, 7)]
    valid = np.ones((8, 8), bool)
    valid[0, 0] = False
    ids, overlap, n = raster_reference(
        geoms, STRtree(geoms), from_origin(0, 8, 1, 1), (8, 8), valid
    )
    assert n == 2 and overlap == 4 and (ids < 0).sum() == 5
    assert set(np.unique(ids)) == {-1, 0, 1, 2}
    data = {
        "type": "FeatureCollection",
        "features": [{"geometry": mapping(box(-0.1, 51, 0.1, 51.1))}],
    }
    result = reference_geometries(data, "EPSG:32630")
    assert len(result) == 1 and result[0].is_valid
    data["features"][0]["geometry"] = mapping(box(1000, 1000, 1001, 1001))
    with pytest.raises(ValueError, match="longitude"):
        reference_geometries(data, "EPSG:32630")


def test_open_cities_invalid_polygon_is_quarantined_not_repaired():
    from tooling.building_open_cities_prepare import reference_geometries, raster_reference
    from shapely.geometry import Polygon, box, mapping
    from shapely.strtree import STRtree
    from rasterio.transform import from_origin

    bad = Polygon([(7, 7), (9, 9), (7, 9), (9, 7), (7, 7)])
    good = box(1, 1, 4, 4)
    data = {
        "type": "FeatureCollection",
        "crs": {"properties": {"name": "EPSG:32630"}},
        "features": [{"geometry": mapping(good)}, {"geometry": mapping(bad)}],
    }
    assert not bad.is_valid
    with pytest.raises(ValueError, match="Invalid reference polygon"):
        reference_geometries(data, "EPSG:32630")
    geoms, envelopes, issues = reference_geometries(
        data, "EPSG:32630", quarantine=True
    )
    assert len(geoms) == len(envelopes) == len(issues) == 1
    assert issues[0]["feature_index"] == 2
    ids, overlap, n, suspect = raster_reference(
        geoms,
        STRtree(geoms),
        from_origin(0, 12, 1, 1),
        (12, 12),
        np.ones((12, 12), bool),
        suspect_tree=STRtree(envelopes),
        return_audit=True,
    )
    assert ids[4, 8] == -1 and ids[9, 2] == 1 and ids[0, 0] == 0
    assert suspect > 4 and overlap == 0 and n == 1
    data["features"].append({"geometry": None})
    with pytest.raises(ValueError, match="Unlocatable reference feature 3"):
        reference_geometries(data, "EPSG:32630", quarantine=True)


def test_open_cities_quarantine_uses_new_transform_and_handles_degenerate_geometry():
    from tooling.building_open_cities_prepare import reference_geometries
    from shapely.geometry import box, Point, mapping

    data = {
        "type": "FeatureCollection",
        "features": [
            {"geometry": mapping(box(-0.1, 51, 0.1, 51.1))},
            {"geometry": mapping(Point(0, 51))},
        ],
    }
    geoms, envelopes, issues = reference_geometries(
        data, "EPSG:32630", quarantine=True
    )
    assert geoms[0].is_valid and envelopes[0].geom_type == "Point"
    assert issues[0]["action"] == "mask_envelope_plus_one_pixel"


def test_incremental_reference_scan_preserves_late_crs_and_filters_planned_regions(
    tmp_path,
):
    from tooling.building_open_cities_prepare import collect_reference
    from tooling.building_reference_io import feature_collection_header, feature_records
    from shapely.geometry import box, Polygon, mapping

    near = box(1, 1, 4, 4)
    far = box(100, 100, 110, 110)
    bad = Polygon([(6, 6), (8, 8), (6, 8), (8, 6), (6, 6)])
    path = tmp_path / "reference.geojson"
    path.write_text(
        json.dumps(
            {
                "features": [
                    {"geometry": mapping(g)} for g in (near, far, bad)
                ],
                "type": "FeatureCollection",
                "crs": {"properties": {"name": "EPSG:32630"}},
            }
        )
    )
    source = feature_collection_header(path)
    assert source == "EPSG:32630"
    geoms, suspect, audit = collect_reference(
        feature_records(path),
        source,
        "EPSG:32630",
        quarantine=True,
        regions=[box(0, 0, 10, 10)],
        scene_extent=box(0, 0, 200, 200),
    )
    assert len(geoms) == len(suspect) == 1 and geoms[0].equals(near)
    assert (
        audit["reference_features"] == 3
        and audit["valid_reference_features"] == 2
    )
    assert audit["quarantined_reference_features"] == 1
    geoms, suspect, audit = collect_reference(
        feature_records(path),
        source,
        "EPSG:32630",
        quarantine=True,
        regions=[box(50, 50, 60, 60)],
        scene_extent=box(0, 0, 200, 200),
    )
    assert not geoms and not suspect and audit["valid_reference_features"] == 2


def test_reference_cache_reuses_bytes_and_rejects_tampering(tmp_path):
    from tooling.building_reference_io import cached_reference

    cache = tmp_path / "cache"
    calls = []

    def fetch(url, dest):
        calls.append(url)
        dest.write_bytes(b"reference")

    a = tmp_path / "a.geojson"
    b = tmp_path / "b.geojson"
    first = cached_reference(
        "https://example.org/labels.geojson",
        "meta",
        cache,
        a,
        max_bytes=100,
        fetch=fetch,
    )
    second = cached_reference(
        "https://example.org/labels.geojson",
        "meta",
        cache,
        b,
        max_bytes=100,
        fetch=fetch,
    )
    assert (
        first == second and len(calls) == 1 and a.read_bytes() == b.read_bytes()
    )
    with pytest.raises(ValueError, match="byte budget"):
        cached_reference(
            "https://example.org/labels.geojson",
            "meta",
            cache,
            tmp_path / "small",
            max_bytes=2,
            fetch=fetch,
        )
    next(cache.glob("*/reference.geojson")).write_bytes(b"tampered!")
    with pytest.raises(ValueError, match="integrity"):
        cached_reference(
            "https://example.org/labels.geojson",
            "meta",
            cache,
            tmp_path / "c",
            max_bytes=100,
            fetch=fetch,
        )


def test_candidate_audit_native_grid_unknown_and_tamper(tmp_path):
    import rasterio
    from rasterio.transform import from_origin
    from tooling.building_candidate_audit import audit_chip

    t = from_origin(10, 20, 1, 1)
    crs = rasterio.crs.CRS.from_epsg(32630)
    valid = np.ones((32, 32), bool)
    valid[0, 0] = False
    labels = np.zeros((32, 32), np.uint8)
    labels[:2, :2] = 1
    labels[0, 0] = 255
    ids = (labels == 1).astype(np.int32)
    row = {
        "id": "test",
        "source_window": [0, 0, 32, 32],
        "foreground_pixels": 3,
        "unknown_pixels": 1,
        "overlap_pixels": 0,
        "suspect_reference_pixels": 0,
    }
    for key, values, nodata in (
        ("image", np.zeros((3, 32, 32), np.uint8), None),
        ("labels", labels[None], 255),
        ("instances", ids[None], None),
    ):
        path = tmp_path / (key + ".tif")
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                width=32,
                height=32,
                count=len(values),
                dtype=values.dtype,
                crs=crs,
                transform=t,
                nodata=nodata,
            ) as dst:
                dst.write(values)
                if key == "image":
                    dst.write_mask(valid.astype(np.uint8) * 255)
        row[key] = path.name
        row[key + "_sha256"] = file_sha256(path)
    scene = {"grid": {"crs": crs.to_wkt(), "transform": list(t)}}
    stats = audit_chip(tmp_path, row, scene)
    assert (
        stats["foreground_pixels"] == 3
        and stats["unknown_pixels"] == 1
        and stats["reference_instances"] == 1
    )
    row["source_window"] = [1, 0, 32, 32]
    with pytest.raises(ValueError, match="grid mismatch"):
        audit_chip(tmp_path, row, scene)
    row["source_window"] = [0, 0, 32, 32]
    (tmp_path / "labels.tif").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        audit_chip(tmp_path, row, scene)
