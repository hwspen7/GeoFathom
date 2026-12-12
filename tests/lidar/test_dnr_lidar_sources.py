"""DNR public archive contracts; no live service or invented production data."""

from datetime import date
from io import BytesIO
import json
from urllib.parse import parse_qs
import zipfile

import httpx
import pytest

from imagery import dnr_lidar_sources as dnr

BBOX = [
    -122.4792439918233,
    48.75413142789516,
    -122.4784280081767,
    48.75467097209214,
]
START, END = date(2013, 1, 1), date(2013, 12, 31)


def fixture():
    # Deliberately synthetic IDs; project labels do not establish dates.
    projects = [
        {
            "name": "Example 2013 survey",
            "datasets": [
                {"ID": 17, "name": "Metadata"},
                {"ID": 25, "name": "Point Cloud"},
                {"ID": 26, "name": "DTM"},
            ],
        },
        {
            "name": "Example 2021 survey",
            "datasets": [{"ID": 51, "name": "Point Cloud"}],
        },
    ]
    rows = [
        {
            "dataset_id": 17,
            "dataset_name": "Metadata",
            "files": 1,
            "bytes": 100,
        },
        {
            "dataset_id": 25,
            "dataset_name": "Point Cloud",
            "files": 1,
            "bytes": 200,
        },
        {"dataset_id": 26, "dataset_name": "DTM", "files": 1, "bytes": 400},
        {
            "dataset_id": 51,
            "dataset_name": "Point Cloud",
            "files": 1,
            "bytes": 100,
        },
    ]
    return projects, rows


def test_catalog_join_outward_rounding_and_no_implied_authorization():
    p, r = fixture()
    records = dnr.catalog_rows(p, r, BBOX, START, END)
    assert records[0]["project"] == "Example 2013 survey"
    assert records[0]["label_matches_requested_year"]
    assert not records[1]["label_matches_requested_year"]
    assert {x["dataset_id"] for x in records[0]["datasets"]} == {"17", "25"}
    assert all(
        not x["acquisition_dates_verified"]
        and not x["crs_verified"]
        and not x["native_coverage_verified"]
        and not x["execution_authorized"]
        for x in records
    )
    coords = dnr.query_geometry(BBOX)["coordinates"][0]
    assert coords == [
        [-122.4793, 48.7541],
        [-122.4784, 48.7541],
        [-122.4784, 48.7547],
        [-122.4793, 48.7547],
        [-122.4793, 48.7541],
    ]


def test_reject_duplicate_or_inconsistent_catalog_identity():
    p, r = fixture()
    with pytest.raises(ValueError, match="Ambiguous"):
        dnr.catalog_rows(p, r + [r[0]], BBOX, START, END)
    r[0]["dataset_name"] = "Point Cloud"
    with pytest.raises(ValueError, match="disagree"):
        dnr.catalog_rows(p, r, BBOX, START, END)


def response_json(obj):
    return httpx.Response(
        200, stream=httpx.ByteStream(json.dumps(obj).encode())
    )


def test_actual_get_post_contract_and_failure_isolation():
    p, r = fixture()
    calls = []

    def handler(request):
        calls.append((request.method, request.url.path))
        assert request.url.host == "lidarportal.dnr.wa.gov"
        if request.url.path == "/project":
            return response_json(p)
        assert request.method == "POST" and request.url.path == "/query"
        assert json.loads(
            parse_qs(request.content.decode())["geojson"][0]
        ) == dnr.query_geometry(BBOX)
        return response_json(r)

    with httpx.Client(transport=httpx.MockTransport(handler)) as session:
        result = dnr.discover(session, BBOX, START, END)
        assert result["status"] == "native_archive_discovered_unverified"
        assert (
            len(result["projects"]) == 2 and not result["execution_authorized"]
        )
        assert (
            dnr.discover(session, [-84, 39, -83, 40], START, END)["status"]
            == "outside_service_region"
        )
    assert calls == [("GET", "/project"), ("POST", "/query")]
    with httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(403))
    ) as session:
        result = dnr.discover(session, BBOX, START, END)
        assert (
            result["status"] == "provider_access_denied"
            and result["http_status"] == 403
        )
        assert not result["projects"]


def make_archive(name, raw):
    stream = BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        z.writestr(name, raw)
    return stream.getvalue()


def test_reviewed_download_exact_identity_and_native_signature(
    tmp_path, monkeypatch
):
    p, r = fixture()
    reviewed = dnr.catalog_rows(p, r, BBOX, START, END)[0]
    payload = make_archive("survey/tile.laz", b"LASF" + b"test fixture")
    calls = []

    def handler(request):
        calls.append(request.url.path)
        if request.url.path == "/project":
            return response_json(p)
        if request.url.path == "/query":
            return response_json(r)
        assert request.url.path == "/download"
        assert request.url.params["ids"] == "25"
        assert json.loads(request.url.params["geojson"]) == dnr.query_geometry(
            BBOX
        )
        return httpx.Response(200, stream=httpx.ByteStream(payload))

    from hashlib import sha256
    # Exercise transport and archive checks without persisting provider health.
    from imagery.research_acquisition import _stream_bytes

    monkeypatch.setattr(dnr, "_stream", _stream_bytes)
    output = tmp_path / "native.zip"
    with httpx.Client(
        transport=httpx.MockTransport(handler), follow_redirects=False
    ) as session:
        with pytest.raises(ValueError, match="approval"):
            dnr.download(session, reviewed, "25", output)
        assert not calls and not output.exists()
        with pytest.raises(ValueError, match="not in"):
            dnr.download(session, reviewed, "51", output, confirm=True)
        assert not output.exists()
        receipt = dnr.download(session, reviewed, "25", output, confirm=True)
        assert receipt["sha256"] == sha256(payload).hexdigest()
        assert receipt["members"][0]["member"] == "survey/tile.laz"
        assert (
            not receipt["execution_authorized"]
            and not receipt["native_crs_verified"]
        )


@pytest.mark.parametrize(
    "name,raw", [("../tile.laz", b"LASF"), ("tile.laz", b"HTML")]
)
def test_archive_rejects_unsafe_paths_and_invalid_native_bytes(
    tmp_path, name, raw
):
    path = tmp_path / "bad.zip"
    path.write_bytes(make_archive(name, raw))
    with pytest.raises(ValueError):
        dnr.archive_members(path, "point cloud")


def test_capability_does_not_claim_operational_native_readiness():
    from imagery.research_source_capabilities import availability

    result = availability(
        [
            {
                "role": "cloud",
                "mode": "native_lidar",
                "status": "no_verified_candidate",
                "provider_diagnostics": [
                    {
                        "provider": "washington_dnr",
                        "status": "native_archive_discovered_unverified",
                    }
                ],
            }
        ]
    )
    assert not result["all_roles_ready"] and not result["execution_authorized"]
    provider = next(
        p
        for p in result["roles"][0]["providers"]
        if p["provider"] == "washington_dnr"
    )
    assert not provider["automatic_execution_eligible"]


def test_agent_retains_dnr_provisional_records_without_approving_them(
    monkeypatch,
):
    from contextlib import nullcontext
    from intelligence import research_public_adapters as public

    monkeypatch.setattr(
        "imagery.research_acquisition.client", lambda: nullcontext(None)
    )
    empty = {
        "rejected": [],
        "candidates": [],
        "catalog_items": 0,
        "pages": 1,
        "continuation": "none",
    }
    monkeypatch.setattr(
        "imagery.trusted_sources.search", lambda *a, **kw: empty
    )
    monkeypatch.setattr(
        "imagery.usgs_lidar_sources.discover",
        lambda *a: {
            "candidates": [],
            "rejected": [],
            "attempt": {"mode": "tnm"},
        },
    )
    monkeypatch.setattr("imagery.lidar_inventory.discover", lambda *a: [])
    monkeypatch.setattr(
        "imagery.noaa_lidar_sources.discover",
        lambda *a, **kw: (
            [],
            {"provider": "noaa_digital_coast", "status": "unavailable"},
        ),
    )
    monkeypatch.setattr(
        "imagery.regional_lidar_sources.discover", lambda *a: []
    )
    p, r = fixture()
    provisional = {
        "provider": dnr.PROVIDER,
        "status": "native_archive_discovered_unverified",
        "projects": dnr.catalog_rows(p, r, BBOX, START, END),
        "execution_authorized": False,
    }
    monkeypatch.setattr(dnr, "discover", lambda *a: provisional)
    monkeypatch.setattr(
        "imagery.dnr_lidar_registration.discover_verified",
        lambda *a: (
            [],
            {"provider": "washington_dnr", "status": "no_verified_candidate"},
        ),
    )
    result = public.discover_lidar(BBOX, START, END)
    assert provisional in result["provider_diagnostics"]
    assert (
        result["status"] == "no_verified_candidate" and not result["candidates"]
    )


def test_dnr_denial_does_not_discard_independent_registered_candidate(
    monkeypatch,
):
    from contextlib import nullcontext
    from intelligence import research_public_adapters as public

    monkeypatch.setattr(
        "imagery.research_acquisition.client", lambda: nullcontext(None)
    )
    monkeypatch.setattr(
        "imagery.trusted_sources.search",
        lambda *a, **kw: {"rejected": [], "candidates": []},
    )
    monkeypatch.setattr(
        "imagery.usgs_lidar_sources.discover",
        lambda *a: {"candidates": [], "rejected": [], "attempt": {}},
    )
    monkeypatch.setattr("imagery.lidar_inventory.discover", lambda *a: [])
    monkeypatch.setattr(
        "imagery.noaa_lidar_sources.discover",
        lambda *a, **kw: (
            [],
            {"provider": "noaa_digital_coast", "status": "unavailable"},
        ),
    )
    denial = {
        "provider": dnr.PROVIDER,
        "status": "provider_access_denied",
        "http_status": 403,
    }
    monkeypatch.setattr(dnr, "discover", lambda *a: denial)
    approved = {
        "id": "registered-example",
        "collection": "regional-native-lidar",
    }
    monkeypatch.setattr(
        "imagery.regional_lidar_sources.discover", lambda *a: [approved]
    )
    result = public.discover_lidar(BBOX, START, END)
    assert denial in result["provider_diagnostics"]
    assert (
        result["candidates"] == [approved]
        and result["status"] == "candidates_found"
    )


def fgdc_fixture():
    return b"""<metadata><idinfo><timeperd><timeinfo><rngdates><begdate>20130326</begdate>
    <enddate>20130416</enddate></rngdates></timeinfo><current>ground condition</current></timeperd></idinfo>
    <spref><horizsys><geodetic><horizdn>NAD83(HARN)</horizdn></geodetic>
    <planar><gridsys><gridsysn>State Plane Coordinate System 1983</gridsysn>
    <spcs><spcszone>4602</spcszone></spcs></gridsys><planci><plandu>US Survey Feet</plandu>
    </planci></planar></horizsys><vertdef><altsys><altdatum>NAVD88</altdatum>
    <altunits>US Survey Feet</altunits></altsys></vertdef></spref></metadata>"""


def test_fgdc_crs_requires_matching_datum_zone_and_units():
    from imagery.dnr_lidar_registration import verify_fgdc_crs
    from pyproj import CRS
    from pyproj.crs import CompoundCRS

    def wkt(h, v):
        return CompoundCRS(
            name="Test", components=[CRS.from_epsg(h), CRS.from_epsg(v)]
        ).to_wkt()

    raw = fgdc_fixture()
    assert verify_fgdc_crs(raw, wkt(2927, 6360))["horizontal_epsg"] == 2927
    for codes in [(2286, 6360), (2926, 6360), (2927, 5703)]:
        with pytest.raises(ValueError):
            verify_fgdc_crs(raw, wkt(*codes))
    with pytest.raises(ValueError, match="ambiguous"):
        verify_fgdc_crs(
            raw.replace(b"US Survey Feet", b"feet"), wkt(2927, 6360)
        )


def test_dnr_date_verified_candidate_then_native_validation(
    tmp_path, monkeypatch
):
    from imagery import dnr_lidar_registration as pipeline
    from hashlib import sha256

    p, r = fixture()
    project = dnr.catalog_rows(p, r, BBOX, START, END)[0]
    raw = fgdc_fixture()
    calls = []

    def download(session, reviewed, dataset_id, output, **kwargs):
        calls.append(dataset_id)
        assert kwargs["confirm"] is True
        name, payload = (
            ("survey.xml", raw)
            if dataset_id == "17"
            else ("tile.laz", b"LASF fixture")
        )
        output.write_bytes(make_archive(name, payload))
        return {
            "dataset_name": "metadata" if dataset_id == "17" else "point cloud",
            "members": [
                {
                    "member": name,
                    "bytes": len(payload),
                    "sha256": sha256(payload).hexdigest(),
                }
            ],
        }

    monkeypatch.setattr(dnr, "download", download)
    rows, diagnostic = pipeline.discover_verified(None, {"projects": [project]})
    assert (
        calls == ["17"]
        and len(rows) == 1
        and rows[0]["native_validation_required"]
    )
    assert not rows[0]["execution_authorized"]
    from pyproj import CRS
    from pyproj.crs import CompoundCRS

    wkt = CompoundCRS(
        name="Test", components=[CRS.from_epsg(2927), CRS.from_epsg(6360)]
    ).to_wkt()
    monkeypatch.setattr(
        pipeline.regional,
        "native_header",
        lambda *a, **kw: {
            "crs_wkt": wkt,
            "points": 100,
            "bbox": [-123, 48, -122, 49],
        },
    )
    paths, receipt = pipeline.acquire_verified(
        None, rows[0], BBOX, START, END, tmp_path
    )
    assert calls == ["17", "17", "25"]
    assert paths[0].read_bytes() == b"LASF fixture"
    assert receipt["metadata_crs_crosscheck"][0][
        "coordinate_metadata_crosschecked"
    ]
    assert not receipt["research_approval"]
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.setattr(
        pipeline.regional,
        "native_header",
        lambda *a, **kw: {
            "crs_wkt": CompoundCRS(
                name="Test",
                components=[CRS.from_epsg(2286), CRS.from_epsg(6360)],
            ).to_wkt(),
            "points": 100,
            "bbox": [-123, 48, -122, 49],
        },
    )
    with pytest.raises(ValueError, match="datum"):
        pipeline.acquire_verified(None, rows[0], BBOX, START, END, other)


def test_dnr_pdf_only_metadata_never_admitted(monkeypatch):
    from imagery import dnr_lidar_registration as pipeline

    p, r = fixture()
    project = dnr.catalog_rows(p, r, BBOX, START, END)[0]
    monkeypatch.setattr(
        dnr,
        "download",
        lambda *a, **kw: {"members": [{"member": "survey.pdf"}]},
    )
    rows, diagnostic = pipeline.discover_verified(None, {"projects": [project]})
    assert not rows and diagnostic["status"] == "no_verified_candidate"
