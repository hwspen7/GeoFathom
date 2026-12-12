"""Source preparation and geographic case admission regressions."""

import json
import pytest
from shapely.geometry import shape
from tooling import research_public_sources as p
from tooling.research_real_campaign import validate_source


def test_fixed_metric_study_area():
    area = p.metric_area(p.OHIO, 350)
    assert shape(area).is_valid and shape(area).geom_type == "Polygon"
    assert shape(area).bounds[0] < p.OHIO[0] < shape(area).bounds[2]


def test_source_spec_pins_actual_file(tmp_path):
    path = tmp_path / "data.tif"
    path.write_bytes(b"test bytes")
    source = p.spec(path, "raster", "Verified fixture file")
    validate_source("image", source)
    assert len(source["sha256"]) == 64 and source["path"] == str(path.resolve())


def test_public_provider_failure_isolated_and_prepared_cases_retained(
    monkeypatch, tmp_path
):
    def partial(client, folder, identity):
        yield p.case("road-case", "area", p.metric_area(p.OHIO, 20), {})
        raise ValueError("source unavailable")

    def second(client, folder, identity):
        yield p.case("second-case", "area", p.metric_area(p.LAND, 20), {})

    monkeypatch.setattr(p, "PROVIDERS", {"first": partial, "second": second})
    cases, events = p.prepare(None, tmp_path, {})
    assert [c["name"] for c in cases] == ["road-case", "second-case"]
    assert [r["status"] for r in events] == [
        "PREPARED",
        "ACQUISITION_BLOCKED",
        "PREPARED",
    ]
    assert (
        len(
            json.loads((tmp_path / "prepared-manifest.json").read_text())[
                "cases"
            ]
        )
        == 2
    )


def test_missing_vertical_datum_not_assumed():
    from pyproj import CRS

    class Header:

        def parse_crs(self):
            return CRS.from_epsg(26917)

    with pytest.raises(ValueError, match="vertical datum"):
        p.cloud_crs(Header())


def test_shared_landcover_legend_does_not_promote_unknown_classes(tmp_path):
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    src = tmp_path / "source.tif"
    out = tmp_path / "mapped.tif"
    with rasterio.open(
        src,
        "w",
        driver="GTiff",
        height=1,
        width=4,
        count=1,
        dtype="uint8",
        crs="EPSG:26917",
        transform=from_origin(500000, 4400000, 10, 10),
    ) as ds:
        ds.write(np.array([[1, 2, 10, 11]], dtype=np.uint8), 1)
    p.recode(src, out, {1: 1, 2: 2})
    with rasterio.open(out) as ds:
        values = ds.read(1)
    np.testing.assert_array_equal(values[:, :2], [[1.0, 2.0]])
    assert np.isnan(values[:, 2:]).all()


def test_opera_pair_requires_same_burst_and_distinct_dates():
    from tooling.research_public_specialty import choose_opera_pair

    def item(burst, day):
        name = f"OPERA_L2_CSLC-S1_{burst}_{day}T123456Z_20250101T000000Z_S1A_VV_v1.1"
        return {
            "producer_granule_id": name,
            "id": name,
            "links": [
                {
                    "href": "https://cumulus.asf.earthdatacloud.nasa.gov/data/"
                    + name
                    + ".h5"
                }
            ],
        }

    a = item("T034-071121-IW2", "20240711")
    b = item("T034-071121-IW2", "20240723")
    other = item("T035-071121-IW2", "20240723")
    with pytest.raises(ValueError, match="No same-burst"):
        choose_opera_pair([a, other])
    key, pair = choose_opera_pair([a, a, other, b])
    assert (
        key == ("T034-071121-IW2", "v1.1")
        and len({r["date"] for r in pair}) == 2
    )


def test_erddap_grid_validates_date_and_uncertainty_units():
    from tooling.research_public_specialty import csv_grid
    from datetime import date

    raw = "time,latitude,longitude,sst,err\nUTC,degrees_north,degrees_east,degree_C,degree_C\n"
    raw += "".join(
        f"2024-07-15T12:00:00Z,{y},{x},25,0.3\n"
        for y in (1.125, 1.375, 1.625)
        for x in (2.125, 2.375, 2.625)
    )
    xs, ys, a, when = csv_grid(raw.encode(), ("sst", "err"), date(2024, 7, 15))
    assert a.shape == (2, 3, 3) and a[1, 0, 0] == 0.3
    with pytest.raises(ValueError, match="observation day"):
        csv_grid(raw.encode(), ("sst", "err"), date(2024, 7, 16))


def test_public_registry_exact_remaining_targets():
    expected = set(
        """building_extraction building_reference_validation building_sensitivity
    building_statistics building_terrain distributed_runoff hyperspectral_absorption
    landcover_agreement landcover_classification landcover_transition landscape_metrics
    lidar_canopy lidar_covariance_change lidar_geometry lidar_quality lidar_registration
    lidar_stream_radius lidar_surface_change network_topology raster_forecast raster_kriging
    raster_seasonal_break raster_temporal_inference raster_temporal_persistence raster_trend
    sar_coherence sensor_fusion spatial_select spatial_statistics topology_qa""".split()
    )
    rows = p.public_catalog()
    assert set(rows) == set(p.PROVIDERS)
    assert {tool for tools in rows.values() for tool in tools} == expected
    assert sum(map(len, rows.values())) == 30


def test_blocked_source_is_visible_in_coverage():
    from tooling.research_real_campaign import aggregate

    event = {
        "group": "sar",
        "status": "ACQUISITION_BLOCKED",
        "tools": ["sar_coherence"],
        "detail": "Authorization required",
    }
    report = aggregate([], [event])
    row = next(r for r in report["coverage"] if r["tool"] == "sar_coherence")
    assert row["status"] == "NOT_EXECUTED" and row["source_events"] == [event]
    assert report["verified_tools"] == 0 and not report["complete"]


def test_modis_already_scaled_float_not_scaled_twice():
    import numpy as np

    assert (
        p.modis_scale(np.array([0.2, 0.5]), "float32", 1.0, 0.0, 0.0001, 0.0001)
        == 1.0
    )
    assert (
        p.modis_scale(np.array([0.2, 0.5]), "float32", 1.0, 0.0, 0.0001, 1.0)
        == 1.0
    )
    assert (
        p.modis_scale(np.array([2000, 5000]), "int16", 1.0, 0.0, 0.0001, 0.0001)
        == 0.0001
    )
    assert (
        p.modis_scale(
            np.array([2000, 5000]), "float32", 0.0001, 0.0, 0.0001, 0.0001
        )
        == 0.0001
    )
    with pytest.raises(ValueError, match="Unexpected MODIS"):
        p.modis_scale(np.array([2.5, 3.5]), "float32", 1.0, 0.0, 0.0001, 0.0001)


def test_modis_reciprocal_encoding_and_annual_identity():
    import numpy as np

    assert (
        p.modis_scale(
            np.array([-3000, 2000, 5000]), "int16", 10000.0, 0.0, 0.0001, 0.0001
        )
        == 0.0001
    )
    assert (
        p.modis_scale(
            np.array([2000, 5000]), "int16", 10000.0, 0.0, 0.0001, 10000.0
        )
        == 0.0001
    )
    with pytest.raises(ValueError, match="reciprocal"):
        p.modis_scale(
            np.array([0.2, 0.5]), "float32", 10000.0, 0.0, 0.0001, 0.0001
        )
    assert (
        p.annual_product_year(
            {
                "collection": "io-lulc-annual-v02",
                "id": "17T-2020",
                "properties": {"datetime": "2021-01-01T00:00:00Z"},
            }
        )
        == 2020
    )
    with pytest.raises(ValueError):
        p.annual_product_year(
            {"collection": "io-lulc-annual-v02", "id": "unknown"}
        )


def test_neon_rgb_weather_mask():
    import numpy as np
    from tooling.research_public_specialty import neon_clear_weather

    rgb = np.array([[[0, 255, 0], [255, 255, 0]], [[255, 0, 0], [0, 0, 0]]])
    np.testing.assert_array_equal(
        neon_clear_weather(rgb, (2, 2)), [[True, False], [False, False]]
    )
    np.testing.assert_array_equal(
        neon_clear_weather(np.array([[1, 2], [3, 0]]), (2, 2)),
        [[True, False], [False, False]],
    )
    with pytest.raises(ValueError, match="shape"):
        neon_clear_weather(np.zeros((2, 2, 4)), (2, 2))


def test_nasa_redirect_only_explicit_auth_origins_and_no_token_on_cdn():
    import httpx
    from tooling.research_public_specialty import resolve_range

    calls = []
    urls = [
        "https://datapool.asf.alaska.edu/file.h5",
        "https://cumulus.asf.alaska.edu/file.h5",
        "https://urs.earthdata.nasa.gov/oauth/authorize",
        "https://example.cloudfront.net/file.h5?signature=example",
    ]

    def handler(req):
        calls.append((req.url.host, req.headers.get("authorization")))
        i = urls.index(str(req.url))
        if i < 3:
            return httpx.Response(302, headers={"Location": urls[i + 1]})
        return httpx.Response(
            206, headers={"Content-Range": "bytes 0-0/10"}, content=b"x"
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        url, headers = resolve_range(client, urls[0], "test-token")
    assert url == urls[-1] and headers == {}
    assert (
        all(v == "Bearer test-token" for _, v in calls[:3])
        and calls[-1][1] is None
    )
    from tooling.research_public_specialty import nasa_redirect

    with pytest.raises(ValueError, match="Unapproved"):
        nasa_redirect("https://urs.earthdata.nasa.gov.example.org/path")


def test_annual_catalog_search_does_not_prefilter_by_representative_time():
    interval = "2020-01-01T00:00:00Z/2020-12-31T23:59:59Z"
    bounds = [-83.09, 40.10, -83.08, 40.11]
    annual = p.catalog_search_parameters("io-lulc-annual-v02", bounds, interval)
    assert annual["collections"] == "io-lulc-annual-v02"
    assert "datetime" not in annual and annual["limit"] == 100
    modis = p.catalog_search_parameters(
        "modis-13Q1-061", bounds, interval, "h12v04-2020001"
    )
    assert modis["datetime"] != interval and modis["ids"] == "h12v04-2020001"
    assert (
        modis["limit"] == 12
        and "+" not in modis["datetime"]
        and modis["datetime"].endswith("Z")
    )
    other = p.catalog_search_parameters("esa-worldcover", bounds, interval)
    assert other["datetime"] == interval and other["limit"] == 12


def test_modis_product_day_uses_granule_not_representative_timestamp():
    from datetime import date

    item = {
        "collection": "modis-13Q1-061",
        "id": "MOD13Q1.A2020001.h08v05.061.2020019000000",
        "properties": {
            "start_datetime": "2019-12-31T00:00:00Z",
            "datetime": "2020-01-08T00:00:00Z",
        },
    }
    assert p.modis_product_day(item) == date(2020, 1, 1)
    assert p.modis_product_day(
        {**item, "id": "MOD13Q1.A2020353.h08v05.061"}
    ) == date(2020, 12, 18)
    with pytest.raises(ValueError):
        p.modis_product_day({**item, "id": "MOD13Q1.A2020002.h08v05.061"})
    with pytest.raises(ValueError):
        p.modis_product_day({**item, "id": "MOD13Q1.A2019366.h08v05.061"})


def test_modland_projection_and_strict_source_contract(tmp_path):
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from pyproj import CRS, Transformer
    from imagery.modis_grid import verified_crs, lonlat_to_native, CANONICAL_CRS, RADIUS
    from imagery.harmonize import align

    crs = verified_crs(CANONICAL_CRS)
    lon, lat = -110.90, 32.12
    x, y = lonlat_to_native(lon, lat)
    np.testing.assert_allclose(
        [x, y],
        [
            RADIUS * np.deg2rad(lon) * np.cos(np.deg2rad(lat)),
            RADIUS * np.deg2rad(lat),
        ],
        atol=1e-7,
    )
    with pytest.raises(ValueError):
        verified_crs("EPSG:32612")
    with pytest.raises(ValueError):
        verified_crs("+proj=sinu +R=6378137 +units=m +no_defs")
    src = tmp_path / "src.tif"
    template = tmp_path / "template.tif"
    out = tmp_path / "out.tif"
    with rasterio.open(
        src,
        "w",
        driver="GTiff",
        height=8,
        width=8,
        count=1,
        dtype="float64",
        crs=crs.to_wkt(),
        transform=from_origin(float(x) - 1000, float(y) + 1000, 250, 250),
        nodata=np.nan,
    ) as ds:
        ds.write(np.full((8, 8), 0.5), 1)
        ds.update_tags(
            SOURCE_COLLECTION="modis-13Q1-061", ACQUISITION_DATE="2020-01-01"
        )
    tx, ty = Transformer.from_crs(4326, 32612, always_xy=True).transform(
        lon, lat
    )
    with rasterio.open(
        template,
        "w",
        driver="GTiff",
        height=4,
        width=4,
        count=1,
        dtype="uint8",
        crs="EPSG:32612",
        transform=from_origin(tx - 500, ty + 500, 250, 250),
    ) as ds:
        ds.write(np.ones((4, 4), np.uint8), 1)
    receipt = align(
        src,
        template,
        out,
        kind="continuous",
        method="nearest",
        source_grid="modland-sinusoidal",
    )
    assert (
        receipt["valid_fraction"] == 1
        and "MODLAND" in receipt["coordinate_operation"]
    )
    with rasterio.open(out) as ds:
        np.testing.assert_allclose(ds.read(1), 0.5)
        assert ds.tags()["ACQUISITION_DATE"] == "2020-01-01"


def test_cookie_only_nasa_range_never_emits_bearer():
    import httpx
    from tooling.research_public_specialty import resolve_range

    def handler(req):
        assert "authorization" not in req.headers
        return httpx.Response(
            206, headers={"Content-Range": "bytes 0-0/10"}, content=b"x"
        )

    url = "https://cumulus.asf.alaska.edu/file.h5"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert resolve_range(client, url, None) == (url, {})


def test_opera_identity_checks_internal_observation(tmp_path):
    import h5py
    from tooling.research_public_specialty import opera_identity

    item = {
        "name": "OPERA_L2_CSLC-S1_T034-071121-IW2_20240711T123456Z_20250101T000000Z_S1A_VV_v1.1",
        "date": "20240711T123456Z",
    }
    with h5py.File(tmp_path / "identity.h5", "w") as h:
        group = h.create_group("identification")
        group["burst_id"] = b"t034_071121_iw2"
        group["zero_doppler_start_time"] = b"2024-07-11 12:34:56.123456"
        assert opera_identity(h, item) == {
            "burst": "T034-071121-IW2",
            "date": "20240711T123456Z",
        }
        del group["zero_doppler_start_time"]
        group["zero_doppler_start_time"] = b"2024-07-12 12:34:56"
        with pytest.raises(ValueError, match="differs"):
            opera_identity(h, item)


def test_metadata_retry_and_safe_http_diagnostics(monkeypatch):
    import httpx
    import time
    from imagery.trusted_sources import document
    from imagery.research_acquisition import PublicResponseError

    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    calls = []

    def handler(req):
        calls.append(req)
        return httpx.Response(
            503 if len(calls) < 3 else 200,
            stream=httpx.ByteStream(b'{"ok":true}'),
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert document(
            client, "https://example.test/api/search?token=secret"
        ) == {"ok": True}
    assert len(calls) == 3
    with httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(403))
    ) as client:
        with pytest.raises(
            PublicResponseError, match="HTTP 403 at example.test/api/search"
        ) as exc:
            document(client, "https://example.test/api/search?token=secret")
    assert "secret" not in str(exc.value)


def test_oisst_actual_dates_and_missing_frame_rejection():
    from datetime import date, timedelta
    from tooling.research_public_temporal import dates_for, query_for, parse_series
    import numpy as np

    dates = dates_for("regular")
    assert len(dates) == 16 and all(
        (b - a).days == 16 for a, b in zip(dates, dates[1:])
    )
    assert ":16:" in query_for(dates)
    seasonal = dates_for("seasonal")
    assert (
        len(seasonal) == 16 and (seasonal[-1] - seasonal[0]).days > 2 * 365.25
    )
    header = "time,latitude,longitude,sst,err\nUTC,degrees_north,degrees_east,degree_C,degree_C\n"
    days = [date(2022, 4, 1) + timedelta(days=i * 16) for i in range(2)]
    rows = [
        "".join(
            f"{day}T12:00:00Z,{y},{x},{25+i},0.3\n"
            for y in (1.125, 1.375, 1.625)
            for x in (-2.625, -2.375, -2.125)
        )
        for i, day in enumerate(days)
    ]
    grid, stack = parse_series((header + "".join(rows)).encode(), days)
    assert stack.shape == (2, 3, 3)
    np.testing.assert_allclose(stack[:, 0, 0], [25, 26])
    with pytest.raises(ValueError, match="Missing NOAA observation"):
        parse_series((header + rows[0]).encode(), days)


def test_temporal_fallback_only_unprepared_tools(monkeypatch, tmp_path):
    import tooling.research_public_temporal as alt

    def modis(client, folder, identity):
        yield {
            "name": "modis-trend",
            "profile": "temporal",
            "tools": ["raster_trend"],
        }
        raise ValueError("catalog unavailable")

    def oisst(client, folder, identity, pending):
        assert "raster_trend" not in pending
        yield {
            "name": "oisst-regular",
            "profile": "temporal",
            "tools": [
                "raster_trend",
                "raster_forecast",
                "raster_temporal_persistence",
            ],
        }
        yield {
            "name": "oisst-seasonal",
            "profile": "seasonal",
            "tools": ["raster_seasonal_break", "raster_temporal_inference"],
        }

    monkeypatch.setattr(p, "modis_temporal_cases", modis)
    monkeypatch.setattr(alt, "oisst_temporal_cases", oisst)
    rows = list(p.temporal_cases(None, tmp_path, {}))
    assert [r["name"] for r in rows] == [
        "modis-trend",
        "oisst-regular",
        "oisst-seasonal",
    ]
    assert {k for r in rows for k in r["tools"]} == set(
        p.PUBLIC_TARGETS["temporal"]
    )
    assert sum(len(r["tools"]) for r in rows) == 5
    assert (
        json.loads((tmp_path / "provider-selection.json").read_text())[
            "remaining"
        ]
        == []
    )


def test_sst_multiscale_admission_uses_larger_extent_not_finer_cells(tmp_path):
    import numpy as np
    from rasterio.transform import from_origin
    from tooling.research_public_specialty import (
        SST_CENTER,
        SST_SIDE,
        SST_CELL,
        SST_EPSG,
        SST_QUERY_BOUNDS,
        write_grid,
        project_bands,
        complete_multiscale_support,
    )
    from tooling.research_public_temporal import dates_for, query_for
    from intelligence.research_atlas import analyze
    import rasterio

    assert SST_SIDE / SST_CELL == 12 and SST_CELL == 28000
    assert SST_QUERY_BOUNDS in query_for(dates_for("regular"))
    # Numerical regression fixture only; public acquisition remains mandatory.
    y, x = np.indices((16, 16), dtype=float)
    raw = tmp_path / "fixture.tif"
    projected = tmp_path / "derived.tif"
    write_grid(
        raw,
        np.stack([24 + x * 0.1 + y * 0.2, 0.2 + x * 0.001]),
        "EPSG:4326",
        from_origin(-52.5, 12.5, 0.25, 0.25),
        ["sst", "error"],
    )
    project_bands(
        raw,
        projected,
        SST_CENTER,
        SST_SIDE,
        SST_CELL,
        SST_EPSG,
        ["sst", "error"],
    )
    receipt = complete_multiscale_support(projected)
    assert (
        receipt["grid_shape"] == [12, 12]
        and receipt["complete_9x9_centers"] == 16
    )
    with rasterio.open(projected) as ds:
        grid = {
            "shape": list(ds.shape),
            "affine": list(ds.transform),
            "crs": ds.crs.to_string(),
        }
        for band in ds.read():
            result, meta = analyze(band, grid, "multiscale")
            assert meta["window_cells"] == [3, 9] and meta["valid_pixels"] == 16
    old = tmp_path / "old.tif"
    project_bands(
        raw, old, SST_CENTER, 224000, SST_CELL, SST_EPSG, ["sst", "error"]
    )
    with pytest.raises(ValueError, match="at least 9x9"):
        complete_multiscale_support(old)
    gap = tmp_path / "gap.tif"
    values = np.ones((2, 12, 12))
    values[1, 5, :] = np.nan
    write_grid(
        gap,
        values,
        "EPSG:32622",
        from_origin(500000, 1500000, SST_CELL, SST_CELL),
        ["a", "b"],
    )
    with pytest.raises(ValueError, match="Insufficient complete 9x9"):
        complete_multiscale_support(gap)
