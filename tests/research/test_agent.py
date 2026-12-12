import pytest
from fastapi.testclient import TestClient

from core.main import app
from intelligence.agent import _area_filters, _category

client = TestClient(app)


def test_area_filters_are_in_square_meters():
    assert (
        _area_filters(
            "\u5bfb\u627e\u9762\u79ef\u8d85\u8fc72\u516c\u9877\u7684\u5efa\u7b51"
        )[0]
        == 20_000
    )
    assert (
        _area_filters("find buildings at least 5000 square meters")[0] == 5000
    )
    assert (
        _area_filters(
            "\u5bfb\u627e\u9762\u79ef\u6700\u591a1\u5e73\u65b9\u516c\u91cc\u7684\u7eff\u5730"
        )[1]
        == 1_000_000
    )


def test_feature_classification():
    assert _category("\u5bfb\u627e\u6c34\u57df") == "water"
    assert _category("Find buildings above 1 ha") == "building"
    assert _category("\u5bfb\u627e\u7eff\u5730") == "landuse"


def test_agent_needs_viewport_for_discovery():
    response = client.post(
        "/assistant",
        json={
            "message": "\u5bfb\u627e\u9762\u79ef\u8d85\u8fc720000\u5e73\u65b9\u7c73\u7684\u5efa\u7b51"
        },
    )
    assert response.status_code == 200
    assert response.json()["status"] == "not_supported"
    assert response.json()["results"] == []


def test_agent_invalid_large_viewport_does_not_search():
    response = client.post(
        "/assistant",
        json={
            "message": "\u5bfb\u627e\u9762\u79ef\u8d85\u8fc720000\u5e73\u65b9\u7c73\u7684\u5efa\u7b51",
            "bbox": [-1, -1, 1, 1],
        },
    )
    assert response.status_code == 200
    assert response.json()["status"] == "needs_viewport"


def test_agent_proximity_filter_is_not_misrepresented():
    response = client.post(
        "/assistant",
        json={
            "message": "\u5bfb\u627e\u8ddd\u79bb\u516c\u8def2\u516c\u91cc\u4ee5\u5185\u7684\u5efa\u7b51",
            "bbox": [0, 0, 0.01, 0.01],
        },
    )
    assert response.json()["status"] == "not_supported"


def test_agent_queries_bounded_spatial_search(monkeypatch):
    requests = []

    async def fake_discover(bbox, category, minimum, maximum, settings):
        requests.append((bbox, category, minimum, maximum))
        return {
            "results": [],
            "source": "OpenStreetMap via Overpass",
            "warning": "Not exhaustive.",
            "truncated": False,
        }

    monkeypatch.setattr("intelligence.agent.discover_features", fake_discover)
    response = client.post(
        "/assistant",
        json={
            "message": "\u5bfb\u627e\u9762\u79ef\u8d85\u8fc75000\u5e73\u65b9\u7c73\u7684\u5efa\u7b51",
            "bbox": [0, 0, 0.01, 0.01],
        },
    )
    assert response.status_code == 200
    assert response.json()["status"] == "not_found"
    assert requests[0][1:3] == ("building", 5000)
    assert response.json()["steps"][-1]["tool"] == "discover_features"


def test_tools_announce_vision_unavailable():
    response = client.get("/assistant/tools")
    assert response.status_code == 200
    assert any(
        item["name"] == "satellite_segmentation" and not item["ready"]
        for item in response.json()["tools"]
    )
