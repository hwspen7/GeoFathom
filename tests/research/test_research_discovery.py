from datetime import date
import itertools
import pytest
from intelligence.research_discovery import screen

START, END = date(2026, 1, 1), date(2026, 2, 1)
BOX = [-83, 39, -82, 40]
COL = "sentinel-2-l2a"


def scene(key="a", **changes):
    return {
        "id": key,
        "collection": COL,
        "datetime": "2026-01-20T00:00:00Z",
        "bbox": BOX,
        "cloud_cover": 10,
        **changes,
    }


def run(items, **kwargs):
    return screen(
        items,
        kwargs.pop("bbox", BOX),
        kwargs.pop("collection", COL),
        kwargs.pop("start", START),
        kwargs.pop("end", END),
        **kwargs,
    )


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"id": ""}, "invalid_id"),
        ({"id": 3}, "invalid_id"),
        ({"collection": "other"}, "collection_mismatch"),
        ({"datetime": None}, "invalid_timestamp"),
        ({"datetime": "2026-01-20"}, "invalid_timestamp"),
        ({"datetime": "bad"}, "invalid_timestamp"),
        ({"datetime": "2025-12-31T23:59:59Z"}, "outside_date_range"),
        ({"datetime": "2026-02-01T23:30:00-02:00"}, "outside_date_range"),
        ({"bbox": None}, "invalid_bbox"),
        ({"bbox": [-83, 39, -82]}, "invalid_bbox"),
        ({"bbox": [-83, 39, float('nan'), 40]}, "invalid_bbox"),
        ({"bbox": [179, 39, -179, 40]}, "invalid_bbox"),
        ({"bbox": [-82, 39, -81, 40]}, "insufficient_bbox_overlap"),
        ({"bbox": [-83, 39, -82.5, 40]}, "insufficient_bbox_overlap"),
        ({"cloud_cover": None}, "unknown_cloud_cover"),
        ({"cloud_cover": True}, "unknown_cloud_cover"),
        ({"cloud_cover": float('inf')}, "unknown_cloud_cover"),
        ({"cloud_cover": -1}, "unknown_cloud_cover"),
        ({"cloud_cover": 101}, "unknown_cloud_cover"),
        ({"cloud_cover": "2"}, "unknown_cloud_cover"),
        ({"cloud_cover": 20.01}, "excessive_cloud_cover"),
    ],
)
def test_rejects_invalid_metadata(changes, reason):
    result = run([dict(scene(), **changes)])
    assert (
        not result["candidates"] and reason in result["rejected"][0]["reasons"]
    )
    assert result["asset_approval"] is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bbox": [0, 0, 4, 1]},
        {"bbox": [179, 0, -179, 1]},
        {"bbox": [0, 0, 0, 1]},
        {"bbox": [0, 0, True, 1]},
        {"bbox": [0, 0, 1e-300, 1e-300]},
        {"bbox": [0, 0, 10**1000, 1]},
        {"collection": "unknown"},
        {"start": END, "end": START},
        {"end": date(2028, 1, 1)},
        {"min_coverage": 0},
        {"min_coverage": 1.01},
        {"min_coverage": float('nan')},
        {"max_cloud": -1},
        {"max_cloud": 101},
        {"max_cloud": True},
    ],
)
def test_request_bounds(kwargs):
    with pytest.raises(ValueError):
        run([], **kwargs)


def test_ranking_determinism_and_boundary():
    items = [
        scene("a", cloud_cover=20),
        scene("b", cloud_cover=0),
        scene("c", cloud_cover=0, datetime="2026-02-01T23:59:59Z"),
        scene("d", bbox=[-83, 39, -82.04, 40], cloud_cover=0),
    ]
    for order in itertools.permutations(items):
        result = run(list(order))
        assert [r["id"] for r in result["candidates"]] == ["c", "b", "a", "d"]
        assert result["asset_approval"] is False


def test_duplicate_and_malformed_items():
    result = run([scene(), scene(), None, scene("b")])
    assert [r["id"] for r in result["candidates"]] == ["b"]
    assert len(result["rejected"]) == 3
    assert result["rejected"][0]["reasons"] == ["duplicate_id"]
    with pytest.raises(ValueError):
        run([scene(str(i)) for i in range(13)])


def test_sar_does_not_use_optical_cloud_gate():
    result = run(
        [scene(collection="sentinel-1-grd", cloud_cover=None)],
        collection="sentinel-1-grd",
    )
    assert len(result["candidates"]) == 1
    assert result["policy"]["max_reported_cloud_percent"] is None


def test_empty_page_is_not_successful_data_acquisition():
    result = run([])
    assert result["status"] == "no_qualified_metadata"
    assert result["scenes_examined"] == 0 and result["asset_approval"] is False
