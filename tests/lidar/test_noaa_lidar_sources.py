from datetime import date
from shapely.geometry import box, mapping
import pytest
from imagery import noaa_lidar_sources as n

START = date(2020, 1, 1)
END = date(2020, 12, 31)
URL = n.BASE + "geoid18/123/stac/collection.json"
TARGET = box(-84, 39, -83.9, 39.1)


def fixture():
    collection = {
        "type": "Collection",
        "id": "DigitalCoast_DAV:id_123",
        "extent": {
            "spatial": {"bbox": [[-85, 38, -83, 40]]},
            "temporal": {
                "interval": [["2020-05-01T00:00:00Z", "2020-05-03T00:00:00Z"]]
            },
        },
    }
    item = {
        "type": "Feature",
        "id": "tile.copc.laz",
        "collection": collection["id"],
        "geometry": mapping(box(-85, 38, -83, 40)),
        "properties": {"datetime": "2020-05-02T00:00:00Z", "pc:count": 123},
        "assets": {"data": {"href": "../tile.copc.laz"}},
    }
    return collection, item


def test_noaa_link_selection_and_exact_origin():
    raw = f'<table><tr><td>2020 Regional Survey Example</td><td><a href="{URL}">collection.json</a></td></tr></table>'.encode()
    assert n.collection_links(raw, ["2020 Regional Survey Example"]) == [URL]
    assert not n.collection_links(raw, ["2010 Different Site"])
    c, i = fixture()
    row = n.item_manifest(i, c, URL, TARGET, START, END)
    assert row["href"] == n.BASE + "geoid18/123/tile.copc.laz"
    assert row["metadata"]["pc:count"] == 123
    i["assets"]["data"]["href"] = "https://evil.invalid/tile.copc.laz"
    with pytest.raises(ValueError):
        n.item_manifest(i, c, URL, TARGET, START, END)


def test_noaa_strict_date_and_complete_coverage():
    c, i = fixture()
    i["properties"]["datetime"] = "2021-05-02T00:00:00Z"
    with pytest.raises(ValueError, match="dates"):
        n.item_manifest(i, c, URL, TARGET, START, END)
    c, i = fixture()
    i["geometry"] = mapping(box(-84, 39, -83.95, 39.1))
    with pytest.raises(ValueError, match="footprint"):
        n.item_manifest(i, c, URL, TARGET, START, END)


def test_known_tile_hint_uses_published_item_link_without_aggregate_download(
    monkeypatch,
):
    import json

    c, i = fixture()
    i["id"] = "survey_123456.copc.laz"
    i["assets"]["data"]["href"] = "../survey_123456.copc.laz"
    c["links"] = [
        {"rel": "item", "href": "./survey_123456.copc.laz.json"},
        {
            "rel": "item",
            "href": "https://evil.invalid/survey_123456.copc.laz.json",
        },
    ]
    calls = []

    def get(session, url, limit):
        calls.append(url)
        if url == URL:
            # A published collection can exceed the HTML index allowance;
            # collection, individual item and link-count caps stay separate.
            raw = json.dumps(c).encode()
            raw += b" " * (22_182_562 - len(raw))
            assert (
                n.MAX_INDEX
                < len(raw)
                <= limit
                == n.MAX_COLLECTION
                == 32 * 1024**2
            )
            return raw
        if url == URL.rsplit("/", 1)[0] + "/survey_123456.copc.laz.json":
            return json.dumps(i).encode()
        raise AssertionError("Unexpected or fabricated catalog link")

    monkeypatch.setattr(n, "get", get)
    rows = n.scan_collection(
        None, URL, list(TARGET.bounds), START, END, hints=["native_123456"]
    )
    assert len(rows) == 1 and rows[0]["item"] == i["id"] and len(calls) == 2
    assert (
        n.scan_collection(
            None, URL, list(TARGET.bounds), START, END, selected_item=i["id"]
        )
        == rows
    )
