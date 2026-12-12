"""Source preparation is task-driven, bounded and cannot approve execution."""

import asyncio
from datetime import date
import pytest
from intelligence.research_source_preparation import schedule, discover_optical, SourceRequest, SourceApproval, approved_selection, preview
from intelligence.research_plan import Plan, ResearchContext, TOOLS
from orchestration.reproducibility import canonical_hash

AREA = {
    "type": "Polygon",
    "coordinates": [
        [
            [-83.1, 40.1],
            [-83.0, 40.1],
            [-83.0, 40.2],
            [-83.1, 40.2],
            [-83.1, 40.1],
        ]
    ],
}


def plan(*rows):
    return Plan.model_validate(
        {
            "title": "Scientific study",
            "steps": [{"id": "s" + str(i), **r} for i, r in enumerate(rows)],
        }
    )


def test_source_schedule_derives_all_roles_without_assuming_data():
    ctx = ResearchContext(area=AREA)
    study = plan(
        {"tool": "terrain_summary"},
        {"tool": "optical_profile", "params": {"index": "ndvi"}},
        {"tool": "terrain_optical_association", "params": {"index": "mndwi"}},
    )
    tasks = schedule(study, ctx)
    assert not tasks["execution_authorized"]
    dem, optical = tasks["actions"]
    assert dem["mode"] == "public_dem"
    assert optical["mode"] == "single_optical_scene" and optical[
        "band_roles"
    ] == ["green", "nir", "red", "swir1"]
    assert "optical_role:swir1" in optical["keys"]


def test_does_not_substitute_incompatible_imagery_or_reference():
    ctx = ResearchContext(area=AREA)
    for study in (
        plan({"tool": "sar_coherence"}),
        plan({"tool": "sensor_fusion"}),
        plan({"tool": "raster_forecast"}),
    ):
        tasks = schedule(study, ctx)
        assert all(
            a["mode"] == "requires_approved_input" for a in tasks["actions"]
        )
    study = plan({"tool": "optical_profile"})
    tasks = schedule(
        study, ResearchContext(area=AREA, image_id="operator-image")
    )
    assert not any(
        a["mode"] == "single_optical_scene" for a in tasks["actions"]
    )


def test_optical_fallback_retains_original_interval_and_roles(monkeypatch):
    calls = []

    async def search(bbox, collection, limit, start, end):
        calls.append((collection, start, end, limit))
        if collection == "sentinel-2-c1-l2a":
            return {"items": []}
        return {
            "items": [
                {
                    "id": "scene",
                    "collection": collection,
                    "bbox": list(bbox),
                    "datetime": "2025-05-10T12:00:00Z",
                    "cloud_cover": 2,
                }
            ]
        }

    async def manifests(session, item, roles):
        assert roles == ["red", "nir"]
        return {
            "red": {"catalog_calibration": {"scale": 0.0001, "offset": 0}},
            "nir": {},
            "scl": {},
        }

    monkeypatch.setattr("imagery.stac.search_stac", search)
    monkeypatch.setattr(
        "intelligence.research_source_preparation._manifests", manifests
    )
    start, end = date(2025, 5, 1), date(2025, 5, 31)
    result = asyncio.run(
        discover_optical((-83.1, 40.1, -83.0, 40.2), start, end, ["red", "nir"])
    )
    assert result["status"] == "candidates_found"
    assert result["candidates"][0]["id"] == "scene"
    assert calls == [
        ("sentinel-2-c1-l2a", start, end, 12),
        ("sentinel-2-l2a", start, end, 12),
    ]


def test_preview_binding_rejects_changed_context_and_invented_actions(
    monkeypatch,
):
    from intelligence import research_source_preparation as source

    study = plan({"tool": "terrain_summary"})
    body = SourceRequest(
        question="Measure terrain.",
        plan=study,
        context=ResearchContext(area=AREA),
        dem_resolution_m=30,
    )

    def identity(project, request):
        return (
            {
                "project_id": project,
                "context": request.context.model_dump(mode="json"),
                "resolution": request.dem_resolution_m,
            },
            AREA,
            [-83.1, 40.1, -83.0, 40.2],
        )

    monkeypatch.setattr(source, "identity", identity)
    monkeypatch.setattr("imagery.public_dem._grid", lambda *_: None)
    value = asyncio.run(preview("project", body))
    core = {k: v for k, v in value.items() if k != "preview_sha256"}

    def approval(selection, sha, **changes):
        return SourceApproval.model_validate(
            {
                **body.model_dump(mode="json"),
                "selection": selection,
                "preview_sha256": sha,
                "confirm_download": True,
                "confirm_physical_semantics": True,
                **changes,
            }
        )

    assert (
        approved_selection("project", approval(core, value["preview_sha256"]))[
            2
        ][0]["mode"]
        == "public_dem"
    )
    with pytest.raises(ValueError, match="changed"):
        approved_selection(
            "project",
            approval(core, value["preview_sha256"], dem_resolution_m=90),
        )
    altered = {
        **core,
        "actions": [{**core["actions"][0], "mode": "single_optical_scene"}],
    }
    with pytest.raises(ValueError, match="differs"):
        approved_selection(
            "project", approval(altered, canonical_hash(altered))
        )


def test_paired_optical_schedule_never_replaces_existing_inputs():
    study = plan({"tool": "optical_change"})
    tasks = schedule(study, ResearchContext(area=AREA))
    assert tasks["actions"][0]["mode"] == "paired_optical_scenes"
    assert "after_image" in tasks["actions"][0]["keys"]
    for context in (
        ResearchContext(area=AREA, image_id="existing"),
        ResearchContext(area=AREA, after_image_id="existing"),
    ):
        assert not any(
            a["mode"] == "paired_optical_scenes"
            for a in schedule(study, context)["actions"]
        )


def test_paired_preview_preserves_distinct_dates(monkeypatch):
    from intelligence import research_source_preparation as source

    study = plan({"tool": "optical_change"})
    ctx = ResearchContext(area=AREA)
    monkeypatch.setattr(
        source, "identity", lambda p, b: ({}, AREA, [-83.1, 40.1, -83.0, 40.2])
    )
    calls = []

    async def discover(bbox, start, end, roles):
        calls.append((start, end, roles))
        return {
            "candidates": [
                {"id": str(start), "acquisition_day_utc": str(start)}
            ],
            "attempts": [],
            "status": "candidates_found",
        }

    monkeypatch.setattr(source, "discover_optical", discover)
    body = SourceRequest(
        question="Compare vegetation.",
        plan=study,
        context=ctx,
        optical_start="2024-06-01",
        optical_end="2024-06-30",
        optical_after_start="2025-06-01",
        optical_after_end="2025-06-30",
    )
    result = asyncio.run(preview("project", body))
    assert result["actions"][0]["pairs"] == [
        {"before": "2024-06-01", "after": "2025-06-01"}
    ]
    assert len(calls) == 2
    # Isolate overlap from the independent 366-day interval length limit.
    body.optical_after_start = "2024-06-15"
    body.optical_after_end = "2024-07-01"
    with pytest.raises(ValueError, match="disjoint"):
        asyncio.run(preview("project", body))
    assert len(calls) == 2  # Reject overlap before any catalog request.

    # Independently reject an overlong, non-overlapping interval.
    body.optical_after_start = "2025-06-01"
    body.optical_after_end = "2026-06-30"
    with pytest.raises(ValueError, match="at most 366 days"):
        asyncio.run(preview("project", body))
    assert len(calls) == 2

    # Inclusive acquisition dates cannot touch at the interval boundary.
    body.optical_after_start = "2024-06-30"
    body.optical_after_end = "2024-07-01"
    with pytest.raises(ValueError, match="disjoint"):
        asyncio.run(preview("project", body))
    assert len(calls) == 2


def test_naip_nearby_year_is_never_an_approved_candidate(monkeypatch):
    from intelligence import research_public_adapters as a
    from contextlib import nullcontext

    monkeypatch.setattr(
        "imagery.research_acquisition.client", lambda: nullcontext(None)
    )
    calls = []

    def query(session, bbox, start, end, max_pages=4):
        calls.append((start, end))
        years = (
            [2022, 2024]
            if start is None
            else [start.year]
            if start.year in (2022, 2024)
            else []
        )
        rows = [
            {
                "id": f"tile_{year}",
                "collection": "naip",
                "geometry": AREA,
                "properties": {"datetime": f"{year}-06-01T12:00:00Z"},
                "assets": {
                    "image": {
                        "href": f"https://naipblobs.blob.core.windows.net/naip/tile_{year}.tif"
                    }
                },
            }
            for year in years
        ]
        return rows, {
            "pages": 1,
            "catalog_items": len(rows),
            "continuation": "none",
        }

    monkeypatch.setattr(a, "_naip_catalog", query)
    monkeypatch.setattr(
        a,
        "_earth_search_naip_diagnostic",
        lambda *args: {
            "provider": "earth_search",
            "status": "no_matching_metadata",
        },
    )
    result = a.discover_naip(
        AREA, [-83.1, 40.1, -83.0, 40.2], date(2023, 1, 1), date(2023, 12, 31)
    )
    assert (
        result["status"] == "no_verified_candidate" and not result["candidates"]
    )
    assert {r["acquisition_day_utc"] for r in result["alternative_dates"]} == {
        "2022-06-01",
        "2024-06-01",
    }
    assert all(
        r["requires_new_date_approval"] for r in result["alternative_dates"]
    )
    assert len(calls) == 4


def test_naip_spatial_fallback_still_checks_exact_date(monkeypatch):
    from intelligence import research_public_adapters as a
    from contextlib import nullcontext

    monkeypatch.setattr(
        "imagery.research_acquisition.client", lambda: nullcontext(None)
    )

    def query(session, bbox, start, end, max_pages=4):
        rows = (
            []
            if start is not None
            else [
                {
                    "id": "tile_2023",
                    "collection": "naip",
                    "geometry": AREA,
                    "properties": {"datetime": "2023-06-01T12:00:00Z"},
                    "assets": {
                        "image": {
                            "href": "https://naipblobs.blob.core.windows.net/naip/tile_2023.tif"
                        }
                    },
                }
            ]
        )
        return rows, {
            "pages": 1,
            "catalog_items": len(rows),
            "continuation": "none",
        }

    monkeypatch.setattr(a, "_naip_catalog", query)
    result = a.discover_naip(
        AREA, [-83.1, 40.1, -83.0, 40.2], date(2023, 1, 1), date(2023, 12, 31)
    )
    assert (
        result["status"] == "candidates_found"
        and len(result["candidates"]) == 1
    )
    assert not result["alternative_dates"] and len(result["attempts"]) == 2


def test_naip_multi_tile_union_and_dates_are_verified(monkeypatch):
    from intelligence import research_public_adapters as a
    from shapely.geometry import box, mapping
    from contextlib import nullcontext

    target = mapping(box(-83.1, 40.1, -83.0, 40.2))

    def tile(uid, day, geom):
        return {
            "id": uid,
            "collection": "naip",
            "geometry": mapping(geom),
            "properties": {"datetime": day + "T12:00:00Z"},
            "assets": {
                "image": {
                    "href": f"https://naipblobs.blob.core.windows.net/naip/{uid}.tif"
                }
            },
        }

    left = tile("left", "2023-06-01", box(-83.1, 40.1, -83.05, 40.2))
    right = tile("right", "2023-06-02", box(-83.05, 40.1, -83.0, 40.2))
    foreign = tile("wrong_year", "2024-06-02", box(-83.1, 40.1, -83.0, 40.2))
    rows, coverage, rejected = a._screen_naip(
        [left, right, foreign], target, date(2023, 1, 1), date(2023, 12, 31)
    )
    assert len(rows) == 1 and rows[0]["mode"] == "native_rgb_mosaic"
    assert rows[0]["acquisition_start_day_utc"] == "2023-06-01"
    assert rows[0]["acquisition_end_day_utc"] == "2023-06-02"
    assert coverage[0]["catalog_covers_aoi"] and len(rows[0]["tiles"]) == 2
    assert rejected[0]["id"] == "wrong_year"
    rows, coverage, _ = a._screen_naip(
        [left], target, date(2023, 1, 1), date(2023, 12, 31)
    )
    assert not rows and 0.49 < coverage[0]["catalog_coverage_fraction"] < 0.51


def test_naip_metadata_provider_never_promotes_paid_access(monkeypatch):
    from intelligence import research_public_adapters as a
    from contextlib import nullcontext

    monkeypatch.setattr(
        "imagery.research_acquisition.client", lambda: nullcontext(None)
    )
    monkeypatch.setattr(
        a,
        "_naip_catalog",
        lambda *args, **kwargs: (
            [],
            {"pages": 1, "catalog_items": 0, "continuation": "none"},
        ),
    )
    monkeypatch.setattr(
        a,
        "_earth_search_naip_diagnostic",
        lambda *args: {
            "provider": "earth_search",
            "status": "operator_access_required",
            "matching_items": [{"id": "paid"}],
        },
    )
    result = a.discover_naip(
        AREA, [-83.1, 40.1, -83.0, 40.2], date(2023, 1, 1), date(2023, 12, 31)
    )
    assert (
        not result["candidates"] and result["status"] == "no_verified_candidate"
    )
    assert (
        result["provider_diagnostics"][0]["status"]
        == "operator_access_required"
    )


def test_lidar_provider_failure_does_not_prevent_independent_source(
    monkeypatch,
):
    from intelligence import research_public_adapters as a
    from contextlib import nullcontext
    import httpx

    monkeypatch.setattr(
        "imagery.research_acquisition.client", lambda: nullcontext(None)
    )

    def fail(*args, **kwargs):
        raise httpx.ConnectError("Unavailable")

    monkeypatch.setattr("imagery.trusted_sources.search", fail)
    monkeypatch.setattr(
        "imagery.usgs_lidar_sources.discover",
        lambda *args: {
            "candidates": [
                {"id": "native", "start_datetime": "2020-05-01T00:00:00Z"}
            ],
            "rejected": [],
            "attempt": {"mode": "usgs_tnm_vendor_metadata"},
        },
    )
    monkeypatch.setattr("imagery.lidar_inventory.discover", lambda *args: [])
    monkeypatch.setattr(
        "imagery.noaa_lidar_sources.discover",
        lambda *args, **kwargs: (
            [],
            {"provider": "noaa_digital_coast", "status": "unavailable"},
        ),
    )
    monkeypatch.setattr(
        "imagery.regional_lidar_sources.discover", lambda *args: []
    )
    result = a.discover_lidar(
        [-83.1, 40.1, -83.0, 40.2], date(2020, 1, 1), date(2020, 12, 31)
    )
    assert result["candidates"][0]["id"] == "native"
    assert len(result["attempts"]) == 3


def test_reviewed_fallback_never_accepts_unapproved_or_duplicate_source():
    from intelligence.research_source_preparation import reviewed_source_order

    action = {"candidates": [{"id": "first"}, {"id": "second"}]}
    assert (
        reviewed_source_order(action, "first", ["second"])
        == action["candidates"]
    )
    with pytest.raises(ValueError):
        reviewed_source_order(action, "first", ["different_date"])
    with pytest.raises(ValueError):
        reviewed_source_order(action, "first", ["first"])


def test_reviewed_fallback_retries_only_prepublication_source_failures():
    from intelligence.research_source_preparation import acquire_reviewed_candidates
    from intelligence.research_public_adapters import CandidateUnavailable

    calls = []

    def operation(row):
        calls.append(row["id"])
        if row["id"] == "first":
            raise CandidateUnavailable("Coverage failed")
        return "verified"

    result, attempts = asyncio.run(
        acquire_reviewed_candidates(
            [{"id": "first"}, {"id": "second"}], operation
        )
    )
    assert result == "verified" and calls == ["first", "second"]
    assert [r["status"] for r in attempts] == ["rejected", "acquired"]
    calls.clear()

    def storage_failure(row):
        calls.append(row["id"])
        raise OSError("Storage publication failed")

    with pytest.raises(OSError):
        asyncio.run(
            acquire_reviewed_candidates(
                [{"id": "first"}, {"id": "second"}], storage_failure
            )
        )
    assert calls == ["first"]


def test_naip_current_official_storage_account_is_accepted():
    from intelligence.research_public_adapters import naip_manifest

    item = {
        "id": "tile",
        "collection": "naip",
        "geometry": AREA,
        "properties": {"datetime": "2024-07-08T12:00:00Z"},
        "assets": {
            "image": {
                "href": "https://naipeuwest.blob.core.windows.net/naip/v002/or/2024/tile.tif"
            }
        },
    }
    assert (
        naip_manifest(item, AREA, date(2024, 1, 1), date(2024, 12, 31))["id"]
        == "tile"
    )
    item["assets"]["image"][
        "href"
    ] = "https://naipeuwest.blob.core.windows.net.evil.invalid/naip/tile.tif"
    with pytest.raises(ValueError, match="registered source origin"):
        naip_manifest(item, AREA, date(2024, 1, 1), date(2024, 12, 31))


def test_optical_high_scene_cloud_does_not_preclude_local_qa(monkeypatch):
    from intelligence import research_source_preparation as source

    async def search(bbox, collection, limit, start, end):
        return {
            "items": [
                {
                    "id": "scene",
                    "collection": collection,
                    "bbox": list(bbox),
                    "datetime": "2025-06-12T12:00:00Z",
                    "cloud_cover": 75,
                }
            ]
        }

    async def manifests(session, item, roles):
        return {"red": {}, "nir": {}, "scl": {}}

    monkeypatch.setattr("imagery.stac.search_stac", search)
    monkeypatch.setattr(source, "_manifests", manifests)
    result = asyncio.run(
        source.discover_optical(
            (-83.1, 40.1, -83.0, 40.2),
            date(2025, 6, 1),
            date(2025, 6, 30),
            ["red", "nir"],
        )
    )
    assert result["status"] == "candidates_found"
    assert result["candidates"][0]["reported_cloud_percent"] == 75
    assert "AOI SCL" in result["attempts"][0]["qa_policy"]


def test_optical_fallback_preserves_reviewed_pair_matrix():
    from intelligence.research_source_preparation import reviewed_optical_orders

    action = {
        "mode": "paired_optical_scenes",
        "candidates": [{"id": "b1"}, {"id": "b2"}],
        "after_candidates": [{"id": "a1"}, {"id": "a2"}],
        "pairs": [
            {"before": "b1", "after": "a1"},
            {"before": "b2", "after": "a1"},
        ],
    }
    before, after = reviewed_optical_orders(action, "b1", "a1", ["b2"], [])
    assert [r["id"] for r in before] == ["b1", "b2"] and after == [{"id": "a1"}]
    with pytest.raises(ValueError, match="outside the reviewed"):
        reviewed_optical_orders(action, "b1", "a1", ["b2"], ["a2"])


def test_optical_fallback_rejects_low_qa_and_keeps_storage_errors_terminal():
    from intelligence.research_source_preparation import acquire_optical_candidates
    from fastapi import HTTPException

    calls = []

    async def operation(row):
        calls.append(row["id"])
        if row["id"] == "first":
            raise HTTPException(
                422,
                "Common QA-valid reflectance support below approved minimum: 0.3",
            )
        return "verified"

    rows = [{"id": "first"}, {"id": "second"}]
    result, attempts = asyncio.run(acquire_optical_candidates(rows, operation))
    assert result == "verified" and calls == ["first", "second"]
    assert [a["status"] for a in attempts] == ["rejected", "acquired"]
    calls.clear()

    async def storage(row):
        calls.append(row["id"])
        raise HTTPException(
            422, "Insufficient assembly snapshot and output budget"
        )

    with pytest.raises(HTTPException):
        asyncio.run(acquire_optical_candidates(rows, storage))
    assert calls == ["first"]


def test_mixed_missing_rgb_and_reflectance_is_explicit_source_role_conflict():
    study = plan({"tool": "building_extraction"}, {"tool": "optical_profile"})
    tasks = schedule(study, ResearchContext(area=AREA))
    assert any(
        "separate aerial RGB and calibrated optical reflectance" in message
        for message in tasks["conflicts"]
    )
    assert not any(
        a["mode"] in ("naip_rgb", "single_optical_scene")
        for a in tasks["actions"]
    )
    # Neither the plan nor its intended physical roles is changed.
    assert [s.tool for s in study.steps] == [
        "building_extraction",
        "optical_profile",
    ]
    assert not tasks["execution_authorized"]


def test_optical_saturated_catalog_explores_approved_subintervals(monkeypatch):
    from intelligence import research_source_preparation as source
    from datetime import timedelta

    calls = []
    start = date(2023, 6, 1)
    end = date(2023, 6, 30)

    async def search(bbox, collection, limit, lo, hi):
        calls.append((lo, hi))
        count = 12 if (lo, hi) == (start, end) else 3
        return {
            "items": [
                {
                    "id": f"scene-{lo}-{i}",
                    "collection": collection,
                    "bbox": list(bbox),
                    "datetime": str(lo + timedelta(days=i)) + "T12:00:00Z",
                    "cloud_cover": float(i),
                }
                for i in range(count)
            ]
        }

    async def manifests(session, item, roles):
        return {r: {} for r in [*roles, "scl"]}

    monkeypatch.setattr("imagery.stac.search_stac", search)
    monkeypatch.setattr(source, "_manifests", manifests)
    result = asyncio.run(
        source.discover_optical(
            (-83.1, 40.1, -83.0, 40.2), start, end, ["red", "nir"]
        )
    )
    assert calls == [
        (start, end),
        (start, date(2023, 6, 15)),
        (date(2023, 6, 16), end),
    ]
    assert len(result["candidates"]) == source.MAX_OPTICAL_CANDIDATES
    assert all(
        start <= date.fromisoformat(r["acquisition_day_utc"]) <= end
        for r in result["candidates"]
    )
    assert result["attempts"][-1]["catalog_pages"] == 3


def test_six_optical_candidates_are_explicitly_reviewed_without_changing_lidar_limit():
    from intelligence.research_source_preparation import reviewed_optical_orders, reviewed_source_order

    action = {
        "mode": "single_optical_scene",
        "candidates": [{"id": str(i)} for i in range(6)],
    }
    before, after = reviewed_optical_orders(
        action, "0", None, ["1", "2", "3", "4", "5"], []
    )
    assert len(before) == 6 and not after
    with pytest.raises(ValueError):
        reviewed_source_order(action, "0", ["1", "2", "3"])
    with pytest.raises(ValueError):
        reviewed_optical_orders(action, "0", None, ["unreviewed"], [])


def test_explicit_separate_building_optical_inputs_schedule_both_sources():
    from intelligence.research_design import requirements
    from intelligence.research_intelligence import capabilities, input_requirements

    study = plan({"tool": "building_extraction"}, {"tool": "optical_profile"})
    ctx = ResearchContext(area=AREA, separate_building_image=True)
    tasks = schedule(study, ctx)
    assert not tasks["conflicts"]
    assert {(a["role"], a["mode"]) for a in tasks["actions"]} == {
        ("building_image", "naip_rgb"),
        ("image", "single_optical_scene"),
    }
    assert not tasks["execution_authorized"]
    bound = ResearchContext(
        area=AREA, separate_building_image=True, building_image_id="rgb"
    )
    missing = input_requirements(capabilities(bound))
    assert "building_image" not in missing["building_extraction"]
    assert "image" in missing["optical_profile"]
    assert not requirements(study, bound)["conflicts"]
    with pytest.raises(ValueError, match="Explicitly enable"):
        ResearchContext(area=AREA, building_image_id="rgb")
    with pytest.raises(ValueError, match="distinct assets"):
        ResearchContext(
            area=AREA,
            separate_building_image=True,
            building_image_id="rgb",
            image_id="rgb",
        )


def test_building_and_optical_worker_payloads_select_distinct_frozen_assets():
    from intelligence.research_tools import payload_for
    from intelligence.research_plan import Step

    context = {
        "area": AREA,
        "assets": {
            "building_image": {"id": "rgb", "sha256": "a" * 64},
            "image": {"id": "reflectance", "sha256": "b" * 64},
        },
        "models": [{"id": "rgb-model", "bands": [1, 2, 3]}],
        "memory_mb": 64,
        "max_pixels": 100000,
        "optical_config": {"bands": {"red": 1, "nir": 2}},
    }
    _, building = payload_for(
        Step(id="b", tool="building_extraction"), context, {}
    )
    _, optical = payload_for(Step(id="o", tool="optical_profile"), context, {})
    assert building["image_id"] == "rgb"
    assert optical["image_id"] == "reflectance" and optical[
        "source_sha256"
    ] == {"reflectance": "b" * 64}
