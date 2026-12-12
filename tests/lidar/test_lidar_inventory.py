"""Project footprints are not native tile or execution approval."""

import json
from datetime import date, datetime, timezone
from urllib.parse import parse_qs, urlsplit
from shapely.geometry import box, mapping
from imagery import lidar_inventory as i


def stamp(day):
    return int(
        datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()
        * 1000
    )


def test_independent_inventory_keeps_dates_and_native_admission_separate(
    monkeypatch,
):
    bbox = [-84, 39, -83.9, 39.1]
    calls = []

    def stream(session, url, budget, buffer, **kwargs):
        calls.append(url)
        assert parse_qs(urlsplit(url).query)["geometry"] == [
            ",".join(map(str, bbox))
        ]
        attrs = (
            {
                "project": "verified inventory",
                "workunit": "unit",
                "collect_start": stamp("2020-05-01"),
                "collect_end": stamp("2020-05-04"),
            }
            if url.startswith(i.USGS)
            else {"ID": 2, "Title": "regional project", "collectionyear": 2019}
        )
        doc = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": attrs,
                    "geometry": mapping(box(-85, 38, -83, 40)),
                }
            ],
        }
        buffer.write(json.dumps(doc).encode())

    monkeypatch.setattr(i, "_stream", stream)
    result = i.discover(None, bbox, date(2020, 1, 1), date(2020, 12, 31))
    assert len(calls) == 2 and all(
        r["status"] == "project_metadata_found" for r in result
    )
    usgs, noaa = [r["projects"][0] for r in result]
    assert (
        usgs["interval_inside_request"] is True
        and noaa["interval_inside_request"] is None
    )
    assert all(
        row["requires_native_tile_verification"]
        and not row["execution_authorized"]
        for row in (usgs, noaa)
    )


def test_unavailable_inventory_does_not_create_source(monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("Catalog unavailable")

    monkeypatch.setattr(i, "_stream", fail)
    result = i.discover(
        None, [-84, 39, -83.9, 39.1], date(2020, 1, 1), date(2020, 12, 31)
    )
    assert len(result) == 2 and all(
        r["status"] == "unavailable" and "projects" not in r for r in result
    )
