"""Numerical DEM fixtures for the new interactive terrain operations."""

import numpy as np
import rasterio
from rasterio.transform import from_origin
from pyproj import Transformer
import pytest
from terrain.advanced import run_terrain, _watershed, _visibility
from imagery.raster import RasterError


@pytest.fixture
def dem(tmp_path):
    path = tmp_path / "plane.tif"
    affine = from_origin(500000, 4500000, 10, 10)
    z = np.tile(np.arange(20, dtype=np.float32) + 100, (20, 1))
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=20,
        height=20,
        count=1,
        dtype="float32",
        crs="EPSG:32617",
        transform=affine,
        nodata=-9999,
    ) as ds:
        ds.write(z, 1)
    t = Transformer.from_crs("EPSG:32617", "EPSG:4326", always_xy=True)
    ring = [
        t.transform(x, y)
        for x, y in [
            (500020, 4499980),
            (500180, 4499980),
            (500180, 4499820),
            (500020, 4499820),
            (500020, 4499980),
        ]
    ]
    return path, {"type": "Polygon", "coordinates": [ring]}


def test_cut_fill_known_projected_cells(dem):
    path, polygon = dem
    result = run_terrain(path, polygon, "volume", reference=110)
    assert result["valid_cells"] == 256
    assert result["metrics"]["cut_m3"] == pytest.approx(
        sum(range(1, 8)) * 16 * 100
    )
    assert result["metrics"]["fill_m3"] == pytest.approx(
        sum(range(1, 9)) * 16 * 100
    )


def test_contours_and_mesh_are_real_dem_outputs(dem):
    path, polygon = dem
    result = run_terrain(path, polygon, "contours", interval=5)
    assert {f["properties"]["elevation_m"] for f in result["features"]} == {
        105,
        110,
        115,
    }
    assert all(
        f["geometry"]["type"] == "LineString" for f in result["features"]
    )
    mesh = run_terrain(path, polygon, "mesh")["mesh"]
    assert len(mesh["heights"]) == mesh["rows"] * mesh["cols"]
    assert min(v for v in mesh["heights"] if v is not None) == 102


def test_d8_plane_flows_only_to_same_row_outlet():
    z = np.tile(np.arange(5, dtype=float), (5, 1))
    mask = _watershed(
        z, np.ones_like(z, bool), (2, 0), from_origin(0, 50, 10, 10)
    )
    assert mask.sum() == 5 and mask[2].all()


def test_visibility_ridge_blocks_cells_beyond_it():
    z = np.zeros((5, 5), float)
    z[:, 2] = 30
    visible, known = _visibility(
        z, np.ones_like(z, bool), (2, 0), from_origin(0, 50, 10, 10), 1.7, 0
    )
    assert known.all() and visible[2, 1] and not visible[2, 4]


def test_visibility_and_watershed_require_valid_origin(dem):
    path, polygon = dem
    with pytest.raises(RasterError, match="Observer/outlet"):
        run_terrain(path, polygon, "visibility", point=[0, 0])


def test_contours_preserve_more_than_100_disconnected_paths():
    from shapely.geometry import box, shape
    from terrain.advanced import _contours
    # Same raster dimensions as a real 219x140, 30-m DEM acceptance case.
    # Isolated hills produce hundreds of legitimate contours at 10 m.
    z = np.full((140, 219), 100.0)
    z[3:-3:8, 3:-3:8] = 120.0
    affine = from_origin(500000, 4500000, 30, 30)
    result = _contours(
        z,
        np.ones_like(z, bool),
        affine,
        "EPSG:32617",
        box(500000, 4500000 - 140 * 30, 500000 + 219 * 30, 4500000),
        10,
    )
    expected = len(range(3, 137, 8)) * len(range(3, 216, 8))
    assert expected > 100
    assert (
        sum(f["properties"]["contour_path_count"] for f in result) == expected
    )
    assert len(result) == 1
    assert result[0]["geometry"]["type"] == "MultiLineString"
    assert len(shape(result[0]["geometry"]).geoms) == expected
    assert all(line.is_closed for line in shape(result[0]["geometry"]).geoms)


def test_long_contours_split_without_losing_segments():
    from shapely.geometry import LineString
    from terrain.advanced import _contour_groups

    line = LineString([(i, 0) for i in range(25001)])
    groups = list(_contour_groups([line]))
    assert len(groups) == 3
    assert all(len(g.coords) <= 10000 for g in groups)
    assert sum(g.length for g in groups) == line.length
    assert all(a.coords[-1] == b.coords[0] for a, b in zip(groups, groups[1:]))


def test_visibility_over_128_and_exact_ray_parity():
    # A flat plane is fully visible from any cell; a masked path is unknown.
    affine = from_origin(0, 1500, 10, 10)
    z = np.zeros((150, 160), float)
    valid = np.ones_like(z, dtype=bool)
    seen, known = _visibility(z, valid, (75, 80), affine, 1.7, 0.0)
    assert seen.all() and known.all()
    valid[:, 90] = False
    seen, known = _visibility(z, valid, (75, 80), affine, 1.7, 0.0)
    assert not known[75, 100] and not seen[75, 100] and seen[75, 85]


def test_coverage_reports_partial_footprint(dem):
    path, _ = dem
    convert = Transformer.from_crs("EPSG:32617", "EPSG:4326", always_xy=True)
    polygon = {
        "type": "Polygon",
        "coordinates": [
            [
                convert.transform(x, y)
                for x, y in [
                    (499900, 4500000),
                    (500100, 4500000),
                    (500100, 4499800),
                    (499900, 4499800),
                    (499900, 4500000),
                ]
            ]
        ],
    }
    result = run_terrain(path, polygon, "volume", reference=105)
    assert result["metrics"]["dataset_overlap_pct"] == pytest.approx(
        50, abs=0.01
    )
    assert result["metrics"]["valid_grid_pct"] == 100
    assert "intersection only" in result["warning"]


def test_elevation_distribution_preserves_full_grid_and_area(dem):
    path, polygon = dem
    result = run_terrain(path, polygon, "distribution")
    bins = result["distribution"]
    assert sum(b["cells"] for b in bins) == result["valid_cells"] == 256
    assert sum(b["area_m2"] for b in bins) == pytest.approx(25600)
    assert bins[-1]["cumulative_pct"] == 100
    assert all(
        a["cumulative_pct"] <= b["cumulative_pct"]
        for a, b in zip(bins, bins[1:])
    )
    assert result["metrics"]["minimum_m"] == 102
    assert result["metrics"]["maximum_m"] == 117
    assert result["metrics"]["median_m"] == 109.5
    assert result["metrics"]["hypsometric_integral"] == pytest.approx(0.5)


def test_flat_distribution_excludes_nodata_and_avoids_division_by_zero(dem):
    path, polygon = dem
    with rasterio.open(path, "r+") as ds:
        z = np.full((20, 20), 42, dtype=np.float32)
        z[4, 4] = -9999
        ds.write(z, 1)
    result = run_terrain(path, polygon, "distribution")
    assert result["valid_cells"] == 255 and result["missing_cells"] == 1
    assert result["distribution"] == [
        {
            "lower_m": 42.0,
            "upper_m": 42.0,
            "cells": 255,
            "area_m2": 25500.0,
            "cumulative_pct": 100.0,
        }
    ]
    assert result["metrics"]["stddev_m"] == 0
    assert "hypsometric_integral" not in result["metrics"]


@pytest.mark.parametrize(
    "operation",
    [
        "elevation",
        "slope_map",
        "aspect_map",
        "hillshade",
        "tri",
        "tpi",
        "curvature",
        "flow_direction",
        "flow_accumulation",
        "streams",
        "suitability",
        "cutfill_map",
    ],
)
def test_professional_surface_products(dem, operation):
    path, polygon = dem
    result = run_terrain(
        path, polygon, operation, reference=110, stream_cells=2
    )
    assert result["operation"] == operation
    assert result["raster"]["valid_cells"] > 0
    assert len(result["raster"]["corners"]) == 4
    assert (
        sum(b["cells"] for b in result["raster"]["legend"])
        == result["raster"]["valid_cells"]
    )
    if operation == "cutfill_map":
        assert result["metrics"]["cut_m3"] == pytest.approx(44800)
        assert result["metrics"]["fill_m3"] == pytest.approx(57600)


def test_least_cost_projected_route(dem):
    path, polygon = dem
    t = Transformer.from_crs("EPSG:32617", "EPSG:4326", always_xy=True)
    result = run_terrain(
        path,
        polygon,
        "least_cost",
        point=t.transform(500035, 4499965),
        end_point=t.transform(500145, 4499855),
        max_slope=45,
    )
    assert result["metrics"]["route_length_m"] > 0
    assert result["features"][0]["geometry"]["type"] == "LineString"


def test_cross_sections_and_rgb_texture(dem, tmp_path):
    path, polygon = dem
    t = Transformer.from_crs("EPSG:32617", "EPSG:4326", always_xy=True)
    line = {
        "type": "LineString",
        "coordinates": [
            t.transform(500050, 4499950),
            t.transform(500150, 4499850),
        ],
    }
    result = run_terrain(
        path, line, "cross_sections", section_spacing=50, section_width=10
    )
    assert len(result["sections"]) == 4 and result["valid_cells"] > 0
    assert result["sections"][0]["samples"][20]["offset_m"] == 0
    rgb = tmp_path / "rgb.tif"
    with rasterio.open(
        rgb,
        "w",
        driver="GTiff",
        width=20,
        height=20,
        count=3,
        dtype="uint8",
        crs="EPSG:32617",
        transform=from_origin(500000, 4500000, 10, 10),
    ) as ds:
        ds.write(np.full((3, 20, 20), 128, dtype=np.uint8))
    mesh = run_terrain(path, polygon, "mesh", texture_path=rgb)["mesh"]
    assert mesh["texture"]["coverage_pct"] == pytest.approx(100)
    assert mesh["texture"]["png"].startswith("data:image/png;base64,")


def test_flat_aspect_and_out_of_bounds_profile(dem):
    from terrain.engine import elevation_profile

    path, polygon = dem
    with rasterio.open(path, "r+") as ds:
        ds.write(np.full((20, 20), 42, dtype=np.float32), 1)
    result = run_terrain(path, polygon, "aspect_map")
    assert result["metrics"]["directional_cells"] == 0
    assert result["metrics"]["flat_cells"] > 0
    t = Transformer.from_crs("EPSG:32617", "EPSG:4326", always_xy=True)
    line = {
        "type": "LineString",
        "coordinates": [
            t.transform(499900, 4499900),
            t.transform(500100, 4499900),
        ],
    }
    samples = elevation_profile(path, line, 10)["samples"]
    assert (
        samples[0]["elevation_m"] is None and samples[-1]["elevation_m"] == 42
    )


def test_slope_product_handles_over_one_million_pixels_end_to_end(tmp_path):
    # Regression: downloading a larger DEM is not useful if its normal slope
    # operation still refuses the historical 1024x1024 analysis window.
    from pyproj import Transformer

    side = 1040
    cell_m = 10
    west, north = 500000, 4500000
    path = tmp_path / "large-flat-terrain.tif"
    affine = from_origin(west, north, cell_m, cell_m)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=side,
        height=side,
        count=1,
        dtype="float32",
        crs="EPSG:32617",
        transform=affine,
        nodata=-9999,
        compress="deflate",
    ) as target:
        target.write(np.full((side, side), 220, dtype=np.float32), 1)
    conv = Transformer.from_crs("EPSG:32617", "EPSG:4326", always_xy=True)
    margin = 4
    coords = [
        (west + margin, north - margin),
        (west + side * cell_m - margin, north - margin),
        (west + side * cell_m - margin, north - side * cell_m + margin),
        (west + margin, north - side * cell_m + margin),
        (west + margin, north - margin),
    ]
    polygon = {
        "type": "Polygon",
        "coordinates": [[conv.transform(x, y) for x, y in coords]],
    }
    result = run_terrain(path, polygon, "slope_map")
    assert result["valid_cells"] > 1_000_000
    assert result["raster"]["valid_cells"] > 1_000_000
    assert result["metrics"]["product_max"] == pytest.approx(0, abs=1e-6)
    assert result["raster"]["width"] >= 1024


def test_surface_output_datum_is_declared_not_assumed(dem):
    import base64
    from rasterio.io import MemoryFile

    path, polygon = dem
    first = run_terrain(path, polygon, "elevation")
    assert first["source_vertical_datum"] is None
    with MemoryFile(base64.b64decode(first["raster"]["geotiff"])) as mem:
        with mem.open() as product:
            assert (
                product.tags()["TERRAIN_SOURCE_VERTICAL_DATUM"]
                == "not_declared"
            )
    with rasterio.open(path, "r+") as source:
        source.update_tags(VERTICAL_DATUM="NAVD 88")
    second = run_terrain(path, polygon, "slope_map")
    assert second["source_vertical_datum"] == "NAVD88"
    with MemoryFile(base64.b64decode(second["raster"]["geotiff"])) as mem:
        with mem.open() as product:
            assert product.tags()["TERRAIN_UNIT"] == "degree"
            assert product.tags()["TERRAIN_SOURCE_VERTICAL_DATUM"] == "NAVD88"


def test_multi_observer_visibility_counts_and_nodata_match_single_ray_model(
    dem,
):
    import base64
    from rasterio.io import MemoryFile
    from terrain.advanced import _window, _origin, _visibility

    path, polygon = dem
    t = Transformer.from_crs("EPSG:32617", "EPSG:4326", always_xy=True)
    observers = [t.transform(500035, 4499965), t.transform(500165, 4499835)]
    result = run_terrain(
        path, polygon, "viewshed_multi", observer_points=observers
    )
    assert result["metrics"]["observer_count"] == 2
    assert result["raster"]["unit"] == "observer_count"
    values, mask, _, affine, crs, _, _ = _window(path, polygon, 512, 262144)
    first = _origin(observers[0], crs, affine, mask)
    second = _origin(observers[1], crs, affine, mask)
    visible_a, known_a = _visibility(values, mask, first, affine, 1.7, 0.0)
    visible_b, known_b = _visibility(values, mask, second, affine, 1.7, 0.0)
    expected = np.where(
        known_a & known_b,
        visible_a.astype(float) + visible_b.astype(float),
        np.nan,
    )
    with MemoryFile(base64.b64decode(result["raster"]["geotiff"])) as mem:
        with mem.open() as dst:
            actual = dst.read(1)
            np.testing.assert_allclose(
                actual, expected, rtol=0, atol=0, equal_nan=True
            )
            assert dst.tags()["TERRAIN_UNIT"] == "observer_count"
    assert result["metrics"]["visible_cells"] == int(
        np.count_nonzero((visible_a | visible_b) & known_a & known_b)
    )
    assert result["metrics"]["visible_any_known_cells"] == int(
        np.count_nonzero(visible_a | visible_b)
    )
    assert result["metrics"]["visible_by_all_cells"] == int(
        np.count_nonzero(visible_a & visible_b)
    )
    assert result["metrics"]["unknown_cells"] == int(
        np.count_nonzero(mask & ~(known_a & known_b))
    )


def test_multi_viewshed_rejects_unusable_observer_inputs(dem):
    path, polygon = dem
    t = Transformer.from_crs("EPSG:32617", "EPSG:4326", always_xy=True)
    point = t.transform(500035, 4499965)
    with pytest.raises(RasterError, match="2–4"):
        run_terrain(path, polygon, "viewshed_multi", observer_points=[point])
    with pytest.raises(RasterError, match="distinct DEM cells"):
        run_terrain(
            path, polygon, "viewshed_multi", observer_points=[point, point]
        )
    with pytest.raises(RasterError, match="not point"):
        run_terrain(
            path,
            polygon,
            "viewshed_multi",
            point=point,
            observer_points=[point, t.transform(500165, 4499835)],
        )
    with pytest.raises(RasterError, match="valid selected DEM cell"):
        run_terrain(
            path, polygon, "viewshed_multi", observer_points=[point, (0.0, 0.0)]
        )


def test_multi_observer_count_api_and_request_validation(
    dem, tmp_path, monkeypatch
):
    from shutil import copyfile
    from fastapi.testclient import TestClient
    from core.main import app
    from imagery.store import store_upload

    path, polygon = dem
    root = tmp_path / "multi-catalog"
    monkeypatch.setenv("GEOFATHOM_IMAGERY_DIR", str(root))
    copied = tmp_path / "visibility-api.tif"
    copyfile(path, copied)
    image = store_upload(copied, "visibility-api.tif")
    t = Transformer.from_crs("EPSG:32617", "EPSG:4326", always_xy=True)
    a = t.transform(500035, 4499965)
    b = t.transform(500165, 4499835)
    client = TestClient(app)
    request = {
        "image_id": image["id"],
        "geometry": polygon,
        "operation": "viewshed_multi",
        "observer_points": [a, b],
    }
    response = client.post("/terrain/advanced", json=request)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["raster"]["unit"] == "observer_count"
    assert body["metrics"]["observer_count"] == 2
    assert body["source_crs"] == "EPSG:32617"
    too_few = client.post(
        "/terrain/advanced", json={**request, "observer_points": [a]}
    )
    assert too_few.status_code == 422
    too_many = client.post(
        "/terrain/advanced",
        json={**request, "observer_points": [a, b, a, b, a]},
    )
    assert too_many.status_code == 422


def test_multi_viewshed_partial_ray_never_becomes_false_aggregate_visibility(
    dem,
):
    import base64
    from rasterio.io import MemoryFile

    path, polygon = dem
    t = Transformer.from_crs("EPSG:32617", "EPSG:4326", always_xy=True)
    observers = [t.transform(500035, 4499965), t.transform(500165, 4499835)]
    with rasterio.open(path, "r+") as source:
        array = source.read(1)
        array[10, 10] = -9999
        source.write(array, 1)
    result = run_terrain(
        path, polygon, "viewshed_multi", observer_points=observers
    )
    assert result["metrics"]["unknown_cells"] > 0
    # These three categories must partition the known selected DEM grid.
    visible = result["metrics"]["visible_cells"]
    unknown = result["metrics"]["unknown_cells"]
    hidden = result["valid_cells"] - visible - unknown
    assert hidden >= 0 and visible + hidden + unknown == result["valid_cells"]
    assert result["metrics"]["visible_any_known_cells"] >= visible
    with MemoryFile(base64.b64decode(result["raster"]["geotiff"])) as mem:
        with mem.open() as output:
            sampled = output.read(1)
    # The raster must not claim a count when any observer ray is blocked
    # by unknown data. Confirm there is genuine NoData in the result.
    assert np.isnan(sampled).any()


def test_gradient_and_class_options_propagate_through_real_terrain_run(dem):
    import base64
    from rasterio.io import MemoryFile

    path, polygon = dem
    standard = run_terrain(
        path,
        polygon,
        "slope_map",
        gradient_method="horn",
        slope_classes="standard",
    )
    alternative = run_terrain(
        path,
        polygon,
        "slope_map",
        gradient_method="zevenbergen_thorne",
        slope_classes="detailed",
    )
    assert standard["algorithm_options"]["gradient_method"] == "horn"
    assert alternative["algorithm_options"]["slope_classes"] == "detailed"
    assert len(standard["raster"]["legend"]) == 6
    assert len(alternative["raster"]["legend"]) == 8
    assert alternative["metrics"]["product_p10"] == pytest.approx(
        standard["metrics"]["product_p10"]
    )
    assert alternative["metrics"]["product_p50"] == pytest.approx(
        standard["metrics"]["product_p50"]
    )
    assert alternative["metrics"]["product_p90"] == pytest.approx(
        standard["metrics"]["product_p90"]
    )
    assert alternative["metrics"]["product_std"] >= 0.0
    # Display classification cannot overwrite source-grade float32 pixels.
    with MemoryFile(base64.b64decode(alternative["raster"]["geotiff"])) as mem:
        with mem.open() as source:
            heights = source.read(1)
            assert source.crs.to_epsg() == 32617
            assert np.nanmedian(heights) == pytest.approx(
                alternative["metrics"]["product_p50"], rel=1e-6
            )


def test_viewshed_distance_and_direction_exclude_known_outside_sector():
    from terrain.advanced import _visibility

    z = np.zeros((9, 9), float)
    valid = np.ones_like(z, bool)
    affine = from_origin(0, 90, 10, 10)
    seen, known = _visibility(
        z,
        valid,
        (4, 4),
        affine,
        1.7,
        0,
        max_distance_m=25,
        view_azimuth=0,
        view_width=90,
    )
    assert seen[4, 4] and seen[2, 4] and not seen[6, 4] and not seen[4, 1]
    assert known[6, 4] and known[4, 1]
    assert known.all()
    with pytest.raises(RasterError, match="range"):
        run_terrain(
            "unused",
            {"type": "Polygon", "coordinates": []},
            "visibility",
            max_distance_m=-1,
        )


def test_least_cost_mode_has_distinct_nonnegative_physical_costs():
    from terrain.professional import least_cost

    grid = np.tile(np.arange(6, dtype=float) * 2, (6, 1))
    valid = np.ones_like(grid, bool)
    start, end = (2, 0), (2, 5)
    route_distance, cost_distance = least_cost(
        grid, valid, start, end, 10, 10, 80, route_model="distance"
    )
    route_surface, cost_surface = least_cost(
        grid, valid, start, end, 10, 10, 80, route_model="surface"
    )
    route_gentle, cost_gentle = least_cost(
        grid, valid, start, end, 10, 10, 80, route_model="gentle"
    )
    assert cost_distance > 0 and cost_surface > cost_distance
    assert cost_gentle > cost_distance
    assert route_distance[0] == start and route_gentle[-1] == end
    with pytest.raises(RasterError, match="cost model"):
        least_cost(grid, valid, start, end, 10, 10, 80, route_model="invented")


def test_mesh_resolution_controls_actual_sampling_grid(dem):
    path, polygon = dem
    a = run_terrain(path, polygon, "mesh", mesh_samples=64)
    b = run_terrain(path, polygon, "mesh", mesh_samples=512)
    assert a["algorithm_options"]["mesh_samples"] == 64
    assert b["algorithm_options"]["mesh_samples"] == 512
    assert a["metrics"]["mesh_vertices"] > 0
    assert b["quality"]["reference_validation"] == "not_performed"
