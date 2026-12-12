"""Independent GIS network face-detection acceptance tests."""

import pytest
from geometry.measure import GeometryError
from geometry.polygonize import polygonize_network


def edge(a, b):
    return {"type": "LineString", "coordinates": [a, b]}


def three_adjacent_areas(offset=0.0):
    """Three adjacent one-kilometre polygons, topologically shared edges."""
    d = 0.01
    return [
        edge([0, 0], [3 * d, 0]),
        edge([3 * d, 0], [3 * d, d]),
        edge([3 * d, d], [0, d]),
        edge([0, d], [0, 0]),
        edge([d, offset], [d, d]),
        edge([2 * d, 0], [2 * d, d]),
    ]


def test_shared_line_network_produces_three_distinct_measurable_faces():
    out = polygonize_network(three_adjacent_areas())
    assert out["count"] == 3
    assert out["dangles"] == 0 and out["cuts"] == 0
    assert len({round(f["measurement"]["area_m2"]) for f in out["faces"]}) <= 2
    assert all(f["geometry"]["type"] == "Polygon" for f in out["faces"])
    assert all(f["measurement"]["perimeter_m"] > 0 for f in out["faces"])
    assert sum(
        f["measurement"]["area_m2"] for f in out["faces"]
    ) == pytest.approx(out["area_m2"])
    assert all(
        f["properties"]["source_type"] == "polygonized_network"
        for f in out["faces"]
    )


def test_crossing_lines_are_noded_not_silently_discarded():
    shell = {
        "type": "Polygon",
        "coordinates": [[[0, 0], [0.02, 0], [0.02, 0.02], [0, 0.02], [0, 0]]],
    }
    cuts = [edge([0.01, 0], [0.01, 0.02]), edge([0, 0.01], [0.02, 0.01])]
    out = polygonize_network([shell, *cuts])
    assert out["count"] == 4
    assert out["dangles"] == 0 and out["invalid_rings"] == 0
    assert all(f["measurement"]["area_m2"] > 10000 for f in out["faces"])


def test_open_lines_report_no_area_and_dangling_geometry():
    out = polygonize_network(
        [edge([0, 0], [0.01, 0]), edge([0.02, 0.01], [0.03, 0.01])]
    )
    assert out["count"] == 0
    assert out["area_m2"] == 0
    assert out["dangles"] + out["cuts"] >= 1


def test_t_junction_snap_tolerance_is_explicit_and_restores_faces():
    d = 0.01
    paths = three_adjacent_areas()
    paths[4] = edge([d, 0.0000002], [d, d])  # 2 cm offset at shared boundary
    unsnapped = polygonize_network(paths, tolerance_m=0)
    snapped = polygonize_network(paths, tolerance_m=1)
    assert unsnapped["count"] < 3
    assert snapped["count"] == 3


def test_line_network_does_not_change_original_inputs():
    inputs = three_adjacent_areas()
    import copy

    before = copy.deepcopy(inputs)
    polygonize_network(inputs)
    assert inputs == before


@pytest.mark.parametrize(
    "options",
    [
        {"tolerance_m": -1},
        {"tolerance_m": 21},
        {"tolerance_m": float("nan")},
        {"minimum_area_m2": float("inf")},
        {"max_faces": 0},
    ],
)
def test_invalid_numeric_controls_fail_closed(options):
    with pytest.raises(GeometryError):
        polygonize_network(three_adjacent_areas(), **options)


def test_face_limit_fails_rather_than_silently_truncating_results():
    with pytest.raises(GeometryError, match="Detected"):
        polygonize_network(three_adjacent_areas(), max_faces=2)


def test_point_anchors_are_not_misrepresented_as_closed_areas():
    point = {"type": "Point", "coordinates": [1, 1]}
    out = polygonize_network([point, edge([0, 0], [0.01, 0])])
    assert out["count"] == 0
    with pytest.raises(GeometryError, match="no edges"):
        polygonize_network([point])


def test_network_endpoint_rejects_unknown_types_and_unbounded_coordinates():
    with pytest.raises(GeometryError):
        polygonize_network([{"type": "GeometryCollection", "geometries": []}])
    with pytest.raises(GeometryError, match="WGS84"):
        polygonize_network([edge([190, 0], [191, 1])])


def test_polygonize_api_returns_exact_measurements_and_rejects_invalid_payloads():
    from fastapi.testclient import TestClient
    from core.main import app

    client = TestClient(app)
    response = client.post(
        "/edit/polygonize",
        json={
            "geometries": three_adjacent_areas(),
            "tolerance_m": 1,
            "minimum_area_m2": 1.0,
            "max_faces": 300,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["count"] == 3
    assert all(len(face["label_anchor"]) == 2 for face in body["faces"])
    assert sum(
        face["measurement"]["area_m2"] for face in body["faces"]
    ) == pytest.approx(body["area_m2"])
    malformed = client.post(
        "/edit/polygonize",
        json={
            "geometries": three_adjacent_areas(),
            "tolerance_m": 25,
        },
    )
    assert malformed.status_code == 422
    bogus = client.post(
        "/edit/polygonize",
        json={
            "geometries": [edge([181, 0], [182, 0])],
        },
    )
    assert bogus.status_code == 422
    missing = client.post("/edit/polygonize", json={"geometries": []})
    assert missing.status_code == 422


def test_workspace_does_not_recreate_existing_polygons():
    shell = {
        "type": "Polygon",
        "coordinates": [[[0, 0], [0.02, 0], [0.02, 0.02], [0, 0.02], [0, 0]]],
    }
    other = {
        "type": "Polygon",
        "coordinates": [
            [[0.03, 0], [0.04, 0], [0.04, 0.01], [0.03, 0.01], [0.03, 0]]
        ],
    }
    assert (
        polygonize_network([shell, other], exclude_existing=True)["count"] == 0
    )
    assert polygonize_network([shell, other])["count"] == 2
    # Splitting an existing polygon still creates real, distinct new faces.
    assert (
        polygonize_network(
            [shell, edge([0.01, 0], [0.01, 0.02])], exclude_existing=True
        )["count"]
        == 2
    )


def test_materialized_line_face_is_not_repeated_in_workspace():
    lines = three_adjacent_areas()
    original = polygonize_network(lines)
    kept = original["faces"][0]["geometry"]
    # Ring orientation and starting vertex are irrelevant.
    ring = list(reversed(kept["coordinates"][0][:-1]))
    ring = ring[1:] + ring[:1]
    retained = {"type": "Polygon", "coordinates": [ring + [ring[0]]]}
    result = polygonize_network(
        lines, exclude_existing=True, existing_areas=[retained]
    )
    assert result["count"] == 2
    assert {f["id"] for f in result["faces"]} == {
        f["id"] for f in original["faces"][1:]
    }
    assert result["area_m2"] == pytest.approx(
        original["area_m2"] - original["faces"][0]["measurement"]["area_m2"]
    )
