"""Independent native point-cloud union and survey-identity oracles."""

import pytest
from imagery.research_lidar_mosaic import candidates, manifest, crop_tiles


def tile(uid, bounds, *, year=2020, project="survey"):
    return {
        "bbox": bounds,
        "manifest": {
            "id": uid,
            "item": uid,
            "collection": "3dep-lidar-copc",
            "href": f"https://usgslidareuwest.blob.core.windows.net/usgs-3dep-copc/{project}/copc/{uid}.copc.laz",
            "start_datetime": f"{year}-01-01T00:00:00Z",
            "end_datetime": f"{year}-12-31T23:59:59Z",
        },
    }


def test_same_survey_partial_union_and_incompatible_date():
    bbox = [-84, 39, -83, 40]
    a = tile("a", [-84, 39, -83.5, 40])
    b = tile("b", [-83.5, 39, -83, 40])
    rows, coverage = candidates(bbox, [a, b])
    assert len(rows) == 1 and rows[0] == manifest(bbox, [b, a])
    assert coverage[0]["catalog_covers_aoi"]
    assert not candidates(bbox, [a, tile("b", b["bbox"], year=2021)])[0]
    assert not candidates(bbox, [a, tile("b", b["bbox"], project="other")])[0]
    with pytest.raises(ValueError, match="same verified survey"):
        manifest(bbox, [a, tile("b", b["bbox"], project="other")])
    assert not candidates(bbox, [a, tile("gap", [-83.4, 39, -83, 40])])[0]


def write_tile(path, left, *, shift=0, vertical=5703):
    import laspy
    import numpy as np
    from pyproj import CRS

    h = laspy.LasHeader(point_format=6, version="1.4")
    h.scales = [0.01, 0.01, 0.01]
    h.offsets = [left + shift, 4400000, 0]
    h.add_crs(CRS.from_user_input(f"EPSG:26917+{vertical}"))
    cloud = laspy.LasData(h)
    x, y = np.meshgrid(np.arange(left, left + 11), np.arange(4400000, 4400011))
    x = x.ravel()
    y = y.ravel()
    z = 100 + (x - 500000) * 0.1
    cloud.x = x
    cloud.y = y
    cloud.z = z
    cloud.gps_time = 1000000 + (x - 500000) * 100 + (y - 4400000)
    cloud.classification = np.where((y - 4400000) % 2 == 0, 2, 1)
    cloud.return_number = np.ones(len(x), np.uint8)
    cloud.number_of_returns = np.ones(len(x), np.uint8)
    cloud.write(path)
    return path


def area():
    from rasterio.warp import transform_geom
    from shapely.geometry import box, mapping

    return transform_geom(
        "EPSG:26917",
        "EPSG:4326",
        mapping(box(500000.1, 4400000.1, 500019.9, 4400009.9)),
    )


def test_exact_native_multi_tile_crop_deduplicates_cross_tile_returns(tmp_path):
    import laspy
    import numpy as np

    a = write_tile(tmp_path / "a.las", 500000)
    b = write_tile(tmp_path / "b.las", 500010)
    main, ground, epsg, datum, count, g, receipt = crop_tiles(
        [a, b], area(), tmp_path, True
    )
    assert epsg == 26917 and "NAVD88" in datum
    assert count == 19 * 9 and g == 19 * 4
    assert receipt["cross_tile_exact_duplicates"] == 9
    result = laspy.read(main)
    assert len(result.points) == count and len(laspy.read(ground).points) == g
    assert np.unique(np.asarray(result.gps_time)).size == count
    assert receipt["input_aoi_returns"] == count + 9


def test_multi_tile_crop_rejects_fractional_coordinate_lattice(tmp_path):
    a = write_tile(tmp_path / "a.las", 500000)
    b = write_tile(tmp_path / "b.las", 500010, shift=0.005)
    with pytest.raises(ValueError, match="exact coordinate lattice"):
        crop_tiles([a, b], area(), tmp_path, True)
    assert not (tmp_path / "returns.las").exists()


def test_single_tile_survey_foot_lattice_preserves_native_records(tmp_path):
    import laspy
    import numpy as np
    from pyproj import CRS, Transformer
    from shapely.geometry import box, mapping
    from intelligence.research_public_adapters import crop_lidar

    h = laspy.LasHeader(point_format=6, version="1.4")
    h.scales = [0.01, 0.01, 0.01]
    h.offsets = [6500000, 2000000, 0]
    h.add_crs(CRS.from_user_input("EPSG:2227+6360"))
    data = laspy.LasData(h)
    x, y = np.meshgrid(np.arange(6500000, 6500011), np.arange(2000000, 2000011))
    data.x = x.ravel()
    data.y = y.ravel()
    data.z = np.full(x.size, 100.0)
    data.gps_time = np.arange(x.size, dtype=float) + 1
    data.classification = np.where((y.ravel() - 2000000) % 2 == 0, 2, 1)
    source = tmp_path / "source.las"
    data.write(source)
    from shapely.ops import transform

    geom = mapping(
        transform(
            Transformer.from_crs(2227, 4326, always_xy=True).transform,
            box(6500000.1, 2000000.1, 6500009.9, 2000009.9),
        )
    )
    receipt = {}
    main, ground, epsg, datum, n, g = crop_lidar(
        source, geom, tmp_path, True, normalization_receipt=receipt
    )
    assert epsg == 26943 and "NAVD88" in datum and n == 81 and g == 36
    out = laspy.read(main)
    keep = (
        (x.ravel() > 6500000)
        & (x.ravel() < 6500010)
        & (y.ravel() > 2000000)
        & (y.ravel() < 2000010)
    )
    assert np.array_equal(out.X, data.X[keep]) and np.array_equal(
        out.Z, data.Z[keep]
    )
    tx, ty = Transformer.from_crs(2227, 26943, always_xy=True).transform(
        x.ravel()[keep], y.ravel()[keep]
    )
    assert np.allclose(out.x, tx, rtol=0, atol=1e-6) and np.allclose(
        out.y, ty, rtol=0, atol=1e-6
    )
    assert np.allclose(out.z, 100 * 1200 / 3937, rtol=0, atol=1e-9)
    assert (
        receipt["source_horizontal_epsg"] == 2227
        and receipt["source_vertical_epsg"] == 6360
    )
    assert (
        receipt["output_vertical_epsg"] == 5703
        and receipt["resampling"] == "none"
    )


def test_missing_vertical_datum_is_never_inferred():
    from types import SimpleNamespace
    from pyproj import CRS
    from imagery.research_lidar_crs import metric_lattice

    with pytest.raises(ValueError, match="vertical datum"):
        metric_lattice(SimpleNamespace(parse_crs=lambda: CRS.from_epsg(2227)))


def test_vendor_vertical_geoid_label_uses_exact_authoritative_identity():
    from pyproj import CRS
    from imagery.research_lidar_crs import metric_counterpart, metric_lattice
    from pyproj.crs import CompoundCRS
    from types import SimpleNamespace
    import numpy as np

    official = CRS.from_epsg(8228)
    definition = official.to_json_dict()
    definition["name"] = "NAVD88 height - Geoid12B (foot)"
    source = CRS.from_json_dict(definition)
    assert source.name != official.name and source.equals(
        official, ignore_axis_order=True
    )
    assert metric_counterpart(source).to_epsg() == 5703
    compound = CompoundCRS(
        name="Native vendor CRS", components=[CRS.from_epsg(26917), source]
    )
    lattice = metric_lattice(SimpleNamespace(parse_crs=lambda: compound))
    assert lattice.target_vertical.to_epsg() == 5703
    assert np.allclose(lattice.factors, [1.0, 1.0, 0.3048], rtol=0, atol=1e-12)
    assert lattice.evidence()["source_vertical_crs"] == source.name
    assert lattice.evidence()["source_vertical_epsg"] == 8228
    assert lattice.evidence()["output_vertical_epsg"] == 5703
    # The vendor label alone cannot determine the linear unit.
    wrong = CRS.from_epsg(6360).to_json_dict()
    wrong["name"] = definition["name"]
    assert metric_counterpart(CRS.from_json_dict(wrong)).to_epsg() == 5703
    assert (
        CRS.from_json_dict(wrong).axis_info[0].unit_conversion_factor
        != source.axis_info[0].unit_conversion_factor
    )


def test_multi_tile_foot_lattice_normalizes_without_resampling(tmp_path):
    import laspy
    import numpy as np
    from pyproj import CRS, Transformer
    from shapely.geometry import box, mapping
    from shapely.ops import transform

    paths = []
    for i in range(2):
        left = 6500000 + i * 10
        h = laspy.LasHeader(point_format=6, version="1.4")
        h.scales = [0.01, 0.01, 0.01]
        h.offsets = [left, 2000000, 0]
        h.add_crs(CRS.from_user_input("EPSG:2227+6360"))
        data = laspy.LasData(h)
        x, y = np.meshgrid(
            np.arange(left, left + 11), np.arange(2000000, 2000011)
        )
        data.x = x.ravel()
        data.y = y.ravel()
        data.z = np.full(x.size, 100.0)
        data.gps_time = (
            (x.ravel() - 6500000) * 100 + (y.ravel() - 2000000) + 1.0
        )
        data.classification = np.where((y.ravel() - 2000000) % 2 == 0, 2, 1)
        path = tmp_path / f"source-{i}.las"
        data.write(path)
        paths.append(path)
    area = mapping(
        transform(
            Transformer.from_crs(2227, 4326, always_xy=True).transform,
            box(6500000.1, 2000000.1, 6500019.9, 2000009.9),
        )
    )
    main, ground, epsg, datum, count, g, receipt = crop_tiles(
        paths, area, tmp_path, True
    )
    assert epsg == 26943 and "NAVD88" in datum and count == 171 and g == 76
    assert receipt["cross_tile_exact_duplicates"] == 9
    assert receipt["coordinate_normalization"]["output_vertical_epsg"] == 5703
    assert np.allclose(laspy.read(main).z, 100 * 1200 / 3937, rtol=0, atol=1e-9)


def test_dense_native_crop_preserves_every_return_above_legacy_cap(tmp_path):
    import laspy
    import numpy as np
    from pyproj import CRS, Transformer
    from shapely.geometry import mapping, box
    from shapely.ops import transform
    from intelligence.research_public_adapters import crop_lidar
    from intelligence.research_cloud import MAX_DENSE_POINTS

    h = laspy.LasHeader(point_format=6, version="1.4")
    h.scales = [0.001, 0.001, 0.001]
    h.offsets = [500000, 4400000, 0]
    h.add_crs(CRS.from_user_input("EPSG:26917+5703"))
    data = laspy.LasData(h)
    x, y = np.meshgrid(
        np.arange(324) * 0.05 + 500000, np.arange(324) * 0.05 + 4400000
    )
    data.x = x.ravel()
    data.y = y.ravel()
    data.z = np.full(x.size, 100.0)
    data.classification = np.where(np.arange(x.size) % 2 == 0, 2, 1)
    source = tmp_path / "dense-native.las"
    data.write(source)
    geometry = mapping(
        transform(
            Transformer.from_crs(26917, 4326, always_xy=True).transform,
            box(500000.025, 4400000.025, 500016.125, 4400016.125),
        )
    )
    output = tmp_path / "legacy"
    output.mkdir()
    with pytest.raises(
        ValueError, match="Exact point crop exceeds tool budget"
    ):
        crop_lidar(source, geometry, output, True)
    output = tmp_path / "dense"
    output.mkdir()
    main, ground, epsg, datum, n, g = crop_lidar(
        source, geometry, output, True, max_points=MAX_DENSE_POINTS
    )
    assert n == 322**2 and n > 100000 and g == n // 2
    cropped = laspy.read(main)
    keep = (
        (x.ravel() > 500000.025)
        & (x.ravel() < 500016.125)
        & (y.ravel() > 4400000.025)
        & (y.ravel() < 4400016.125)
    )
    assert np.array_equal(cropped.points.array, data.points.array[keep])
    assert len(laspy.read(ground).points) == g
