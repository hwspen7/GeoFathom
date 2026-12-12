"""Plan-bound, bounded public-source preparation.

The LLM cannot choose URLs, dates, a replacement AOI or physical units.
Automatic acquisition is explicitly approved; scientific execution remains a
separate sealed approval. Unsupported source families are disclosed.
"""

import asyncio
from datetime import date, datetime, timezone
import json
from typing import Literal

import httpx
from pydantic import Field
from shapely.geometry import shape

from orchestration.reproducibility import canonical_hash
from .research_plan import Strict, Plan, ResearchContext, freeze_context
from .research_design import requirements
from . import research_public_adapters as public

OPTICAL = {"optical_profile", "terrain_optical_association", "optical_change"}
IMAGE_ONLY = OPTICAL
SUPPORTED_OPTICAL = ("sentinel-2-c1-l2a", "sentinel-2-l2a")
MAX_OPTICAL_CANDIDATES = 6


class SourceRequest(Strict):
    question: str = Field(min_length=2, max_length=2000)
    plan: Plan
    context: ResearchContext
    dem_resolution_m: Literal[1, 3, 10, 30, 90] | None = None
    optical_start: str | None = Field(
        default=None, pattern=r"^\d{4}-\d{2}-\d{2}$"
    )
    optical_end: str | None = Field(
        default=None, pattern=r"^\d{4}-\d{2}-\d{2}$"
    )
    optical_after_start: str | None = Field(
        default=None, pattern=r"^\d{4}-\d{2}-\d{2}$"
    )
    optical_after_end: str | None = Field(
        default=None, pattern=r"^\d{4}-\d{2}-\d{2}$"
    )
    aerial_start: str | None = Field(
        default=None, pattern=r"^\d{4}-\d{2}-\d{2}$"
    )
    aerial_end: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    lidar_start: str | None = Field(
        default=None, pattern=r"^\d{4}-\d{2}-\d{2}$"
    )
    lidar_end: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    sst_start: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    sst_count: int = Field(default=16, ge=4, le=24)
    sst_interval_days: int = Field(default=16, ge=1, le=366)
    alignment_policy: Literal["none", "coarsest_nearest"] = "none"
    optical_temporal_composite: Literal["none", "first_clear"] = "none"
    minimum_valid_fraction: float = Field(default=0.95, ge=0.5, le=1)


class SourceApproval(SourceRequest):
    preview_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    selection: dict = Field(max_length=20)
    optical_item: str | None = Field(default=None, max_length=64)
    optical_after_item: str | None = Field(default=None, max_length=64)
    optical_fallback_items: list[str] = Field(
        default_factory=list, max_length=MAX_OPTICAL_CANDIDATES - 1
    )
    optical_after_fallback_items: list[str] = Field(
        default_factory=list, max_length=MAX_OPTICAL_CANDIDATES - 1
    )
    aerial_item: str | None = Field(default=None, max_length=250)
    lidar_item: str | None = Field(default=None, max_length=250)
    aerial_fallback_items: list[str] = Field(default_factory=list, max_length=2)
    lidar_fallback_items: list[str] = Field(default_factory=list, max_length=2)
    confirm_download: Literal[True]
    confirm_physical_semantics: Literal[True]


def schedule(plan, context, options=None):
    """Group missing roles without treating a catalog hint as approved data."""
    from .research_intelligence import input_requirements
    from .research_optical import ROLES

    missing = requirements(plan, context)
    rows = missing["requirements"]
    tools = {s.tool for s in plan.steps}
    required_inputs = input_requirements(
        {"separate_building_image": context.separate_building_image}
    )
    image_tools = {
        s.tool for s in plan.steps if "image" in required_inputs[s.tool]
    }
    building_role = (
        "building_image" if context.separate_building_image else "image"
    )
    building_missing = not (
        context.building_image_id
        if context.separate_building_image
        else context.image_id
    )
    pending = {r["key"] for r in rows if r["status"] == "missing"}
    actions = []
    if "dem" in pending:
        if context.dem_id:
            actions.append(
                {
                    "role": "dem",
                    "mode": "operator_attestation",
                    "keys": ["dem"],
                    "reason": "An elevation asset already exists; verify its vertical units rather than replace it.",
                }
            )
        else:
            actions.append(
                {
                    "role": "dem",
                    "mode": "public_dem",
                    "keys": ["dem"],
                    "physical_choices": [
                        "USGS 3DEP bare-earth DEM, requested 1/3/10 m grid",
                        "Copernicus DSM, requested 30/90 m grid",
                    ],
                }
            )
    optical = bool(tools & OPTICAL)
    paired = "optical_change" in tools
    keys = sorted(
        k
        for k in pending
        if k in ("image", "optical_config")
        or k.startswith("optical_role:")
        or (paired and k == "after_image")
    )
    if (
        optical
        and keys
        and not context.image_id
        and (not paired or not context.after_image_id)
        and image_tools <= IMAGE_ONLY
        and not missing["conflicts"]
    ):
        roles = sorted(
            {
                role
                for s in plan.steps
                if s.tool in OPTICAL
                for role in ROLES[s.params["index"]]
            }
        )
        actions.append(
            {
                "role": "image",
                "mode": "paired_optical_scenes"
                if paired
                else "single_optical_scene",
                "keys": keys,
                "band_roles": roles,
                "qa_role": "scl",
                "catalogs": list(SUPPORTED_OPTICAL),
                **(
                    {
                        "temporal_policy": "first_clear_in_reviewed_order",
                        "physical_semantics": "multi-date period composite; explicit approval required",
                    }
                    if options is not None
                    and options.optical_temporal_composite == "first_clear"
                    else {}
                ),
                "physical_choices": [
                    "Calibrated Sentinel-2 reflectance and same-acquisition QA"
                ],
            }
        )
    if (
        "building_extraction" in tools
        and (
            context.separate_building_image
            or image_tools <= public.BUILDING_TOOLS
        )
        and building_missing
    ):
        building_keys = sorted(
            k
            for k in pending
            if k in (building_role, "building_models")
            or k.startswith("building_models_at_least:")
        )
        if building_keys:
            actions.append(
                {
                    "role": building_role,
                    "mode": "naip_rgb",
                    "keys": building_keys,
                    "physical_choices": [
                        "USDA NAIP native RGB single tile or exact-grid mosaic; compatible local building models"
                    ],
                }
            )
    cloud_tools = {
        s.tool for s in plan.steps if "cloud" in required_inputs[s.tool]
    }
    if (
        cloud_tools
        and cloud_tools <= public.SINGLE_CLOUD
        and not context.cloud_id
        and not context.reference_cloud_id
    ):
        keys = sorted(k for k in pending if k in ("cloud", "reference_cloud"))
        if keys:
            actions.append(
                {
                    "role": "cloud",
                    "mode": "native_lidar",
                    "keys": keys,
                    "class_2_ground": "lidar_canopy" in cloud_tools,
                    "physical_choices": [
                        "USGS 3DEP COPC or authoritative TNM LAZ native returns; embedded metric CRS and vertical datum"
                    ],
                }
            )
    if (
        options is not None
        and options.sst_start
        and image_tools
        and image_tools <= public.TEMPORAL_TOOLS
        and not context.image_id
        and not context.raster_config
    ):
        keys = sorted(k for k in pending if k in ("image", "raster_timeseries"))
        if keys:
            actions.append(
                {
                    "role": "image",
                    "mode": "oisst_timeseries",
                    "keys": keys,
                    "physical_choices": [
                        "NOAA OISST v2.1 analysed sea surface temperature; actual regular historical observations"
                    ],
                }
            )
    assigned = {key for action in actions for key in action["keys"]}
    for row in rows:
        if row["status"] == "missing" and row["key"] not in assigned:
            actions.append(
                {
                    "role": row["key"],
                    "mode": "requires_approved_input",
                    "keys": [row["key"]],
                    "reason": "No automatic source adapter for this physical role and workflow; retain the requested method.",
                    "steps": row["steps"],
                    "catalog_hints": row["catalog_hints"],
                    "image_role_tools": sorted(image_tools),
                    "blocking_tools": [
                        s.tool for s in plan.steps if s.id in row["steps"]
                    ],
                }
            )
    return {
        "actions": actions,
        "conflicts": missing["conflicts"],
        "execution_authorized": False,
        "qualification": "Role coverage is derived from the typed plan. Metadata and acquisition are not independent accuracy or execution approval.",
    }


def identity(project, body):
    # Resolve the AOI by the same project-scoped validation as execution, but
    # without requiring the missing scientific inputs.
    minimal = ResearchContext(
        area=body.context.area, feature_id=body.context.feature_id
    )
    frozen = freeze_context(
        project,
        minimal,
        Plan.model_validate(
            {
                "title": "AOI validation",
                "steps": [{"id": "area", "tool": "measure"}],
            }
        ),
    )
    contract = body.plan.intent_requirements
    if contract:
        from .research_requirements import verify_quotes, verify_declared_tools

        verify_quotes(contract, body.question)
        verify_declared_tools(contract, body.question)
    base = {
        "project_id": project,
        "question": body.question,
        "plan": body.plan.model_dump(mode="json"),
        "context": body.context.model_dump(mode="json"),
        "area_sha256": frozen["area_sha256"],
        "software": frozen["software"],
        "dem_resolution_m": body.dem_resolution_m,
        "optical_start": body.optical_start,
        "optical_end": body.optical_end,
        "optical_after_start": body.optical_after_start,
        "optical_after_end": body.optical_after_end,
        "minimum_valid_fraction": body.minimum_valid_fraction,
        "aerial_start": body.aerial_start,
        "aerial_end": body.aerial_end,
        "lidar_start": body.lidar_start,
        "lidar_end": body.lidar_end,
        "sst_start": body.sst_start,
        "sst_count": body.sst_count,
        "sst_interval_days": body.sst_interval_days,
        "alignment_policy": body.alignment_policy,
        "optical_temporal_composite": body.optical_temporal_composite,
    }
    return base, frozen["area"], list(shape(frozen["area"]).bounds)


def optical_dates(body, after=False):
    first, last = (
        (body.optical_after_start, body.optical_after_end)
        if after
        else (body.optical_start, body.optical_end)
    )
    if not first or not last:
        raise ValueError("Explicit optical acquisition date interval required.")
    start, end = date.fromisoformat(first), date.fromisoformat(last)
    if start > end or (end - start).days > 366:
        raise ValueError(
            "Optical interval must be ordered and at most 366 days."
        )
    return start, end


async def _manifests(session, item, roles):
    from imagery.research_acquisition import item_url, manifest, MAX_METADATA

    raw = bytearray()
    async with session.stream(
        "GET", item_url(item), headers={"Accept-Encoding": "identity"}
    ) as response:
        response.raise_for_status()
        async for chunk in response.aiter_bytes():
            raw.extend(chunk)
            if len(raw) > MAX_METADATA:
                raise ValueError("Optical item metadata exceeds budget.")
    doc = json.loads(raw)
    rows = {role: manifest(item, role, doc) for role in [*roles, "scl"]}
    if any(rows[r]["catalog_calibration"] is None for r in roles):
        raise ValueError("Required reflectance calibration is absent.")
    if len({r["acquired_at"] for r in rows.values()}) != 1:
        raise ValueError("Inconsistent acquisition identity.")
    return rows


async def discover_optical(bbox, start, end, roles):
    from imagery.stac import search_stac
    from .research_discovery import screen

    attempts = []
    candidates = []
    # Same product family, unchanged time interval and coverage criteria.
    # Never substitute GRD, a different acquisition date or lower QA.
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(15, connect=8), follow_redirects=False
    ) as session:
        for collection in SUPPORTED_OPTICAL:
            try:
                from datetime import timedelta

                found = await search_stac(
                    tuple(bbox), collection, 12, start, end
                )
                pages = [found["items"]]
                # If a bounded page is saturated, divide the ORIGINAL approved
                # date interval into two disjoint queries. No extra dates or
                # guessed STAC continuation URL may enter the candidate pool.
                if len(pages[0]) == 12 and start < end:
                    middle = start + timedelta(days=(end - start).days // 2)
                    for lo, hi in (
                        (start, middle),
                        (middle + timedelta(days=1), end),
                    ):
                        try:
                            part = await search_stac(
                                tuple(bbox), collection, 12, lo, hi
                            )
                            pages.append(part["items"])
                        except (
                            ValueError,
                            TypeError,
                            KeyError,
                            httpx.HTTPError,
                        ) as error:
                            attempts.append(
                                {
                                    "collection": collection,
                                    "mode": "approved_subinterval",
                                    "start": str(lo),
                                    "end": str(hi),
                                    "status": "unavailable",
                                    "reason": type(error).__name__,
                                }
                            )
                # Keep separate screen() page limits; union only independently
                # qualified original-interval metadata. Conflicting duplicate
                # IDs cannot enter the ranked pool.
                eligible = {}
                conflicting = set()
                all_rejected = []
                for page in pages:
                    screened = screen(
                        page, bbox, collection, start, end, 0.99, 100.0
                    )
                    all_rejected.extend(screened["rejected"])
                    for row in screened["candidates"]:
                        old = eligible.get(row["id"])
                        if old is not None and old != row:
                            conflicting.add(row["id"])
                        eligible[row["id"]] = row
                ordered = sorted(
                    (
                        row
                        for uid, row in eligible.items()
                        if uid not in conflicting
                    ),
                    key=lambda row: (
                        row["reported_cloud_percent"],
                        -row["bbox_overlap_fraction"],
                        -date.fromisoformat(
                            row["acquisition_day_utc"]
                        ).toordinal(),
                        row["id"],
                    ),
                )
                ranked = {row["id"]: row for row in ordered}
                for row in ordered[:MAX_OPTICAL_CANDIDATES]:
                    try:
                        manifests = await _manifests(session, row["id"], roles)
                        candidates.append(
                            {
                                **row,
                                "manifest_sha256": canonical_hash(manifests),
                                "manifests": manifests,
                            }
                        )
                    except (
                        ValueError,
                        TypeError,
                        KeyError,
                        httpx.HTTPError,
                    ) as error:
                        attempts.append(
                            {
                                "collection": collection,
                                "item": row["id"],
                                "status": "rejected",
                                "reason": type(error).__name__,
                            }
                        )
                attempts.append(
                    {
                        "collection": collection,
                        "status": "searched",
                        "scenes_examined": sum(len(p) for p in pages),
                        "catalog_pages": len(pages),
                        "exhaustive": False,
                        "metadata_candidates": len(ranked),
                        "conflicting_ids": sorted(conflicting),
                        "rejected": all_rejected[:36],
                        "qa_policy": "scene cloud is ranking only; AOI SCL and minimum valid fraction remain mandatory",
                    }
                )
            except (ValueError, TypeError, KeyError, httpx.HTTPError) as error:
                attempts.append(
                    {
                        "collection": collection,
                        "status": "unavailable",
                        "reason": type(error).__name__,
                    }
                )
            if candidates:
                break
    return {
        "candidates": candidates,
        "attempts": attempts,
        "status": "candidates_found" if candidates else "no_verified_candidate",
    }


async def preview(project, body):
    from starlette.concurrency import run_in_threadpool

    base, area, bbox = await run_in_threadpool(identity, project, body)
    tasks = schedule(body.plan, body.context, body)
    for action in tasks["actions"]:
        if action["mode"] == "public_dem":
            if body.dem_resolution_m is None:
                action["status"] = "resolution_required"
            else:
                from imagery.public_dem import _grid

                _grid(bbox, body.dem_resolution_m)
                action["status"] = "ready_for_download_approval"
                action["resolution_m"] = body.dem_resolution_m
        elif action["mode"] in (
            "single_optical_scene",
            "paired_optical_scenes",
        ):
            paired = action["mode"] == "paired_optical_scenes"
            if (
                body.optical_start is None
                or body.optical_end is None
                or (
                    paired
                    and (
                        body.optical_after_start is None
                        or body.optical_after_end is None
                    )
                )
            ):
                action["status"] = "dates_required"
            else:
                start, end = optical_dates(body)
                try:
                    if paired:
                        later_start, later_end = optical_dates(body, True)
                        if end >= later_start:
                            raise ValueError(
                                "Before and after acquisition intervals must be disjoint and ordered."
                            )
                        before, after = await asyncio.wait_for(
                            asyncio.gather(
                                discover_optical(
                                    bbox, start, end, action["band_roles"]
                                ),
                                discover_optical(
                                    bbox,
                                    later_start,
                                    later_end,
                                    action["band_roles"],
                                ),
                            ),
                            timeout=120,
                        )
                        pairs = [
                            {"before": a["id"], "after": b["id"]}
                            for a in before["candidates"]
                            for b in after["candidates"]
                            if a["id"] != b["id"]
                            and a["acquisition_day_utc"]
                            < b["acquisition_day_utc"]
                        ]
                        action.update(
                            candidates=before["candidates"],
                            after_candidates=after["candidates"],
                            pairs=pairs,
                            attempts=before["attempts"] + after["attempts"],
                            status="candidates_found"
                            if pairs
                            else "no_verified_pair",
                        )
                    else:
                        action.update(
                            await asyncio.wait_for(
                                discover_optical(
                                    bbox, start, end, action["band_roles"]
                                ),
                                timeout=120,
                            )
                        )
                except asyncio.TimeoutError:
                    action.update(
                        status="catalog_timeout", candidates=[], attempts=[]
                    )
        elif action["mode"] == "naip_rgb":
            if not body.aerial_start or not body.aerial_end:
                action["status"] = "dates_required"
            else:
                lo, hi = public.interval(body.aerial_start, body.aerial_end)
                action["model_ids"] = await run_in_threadpool(
                    public.compatible_models, body.plan, body.context
                )
                action.update(
                    await run_in_threadpool(
                        public.discover_naip, area, bbox, lo, hi
                    )
                )
        elif action["mode"] == "native_lidar":
            if not body.lidar_start or not body.lidar_end:
                action["status"] = "dates_required"
            else:
                lo, hi = public.interval(body.lidar_start, body.lidar_end)
                action.update(
                    await run_in_threadpool(public.discover_lidar, bbox, lo, hi)
                )
        elif action["mode"] == "oisst_timeseries":
            action["observation_request"] = public.sst_request(
                bbox,
                body.sst_start,
                body.sst_count,
                body.sst_interval_days,
                body.plan,
            )
            action["status"] = "ready_for_download_approval"
        else:
            action["status"] = "operator_input_required"
    from imagery.research_source_capabilities import availability

    core = {
        "schema": "geofathom-source-preparation-1",
        "identity": base,
        "bbox": bbox,
        **tasks,
        "availability": availability(tasks["actions"]),
    }
    return {**core, "preview_sha256": canonical_hash(core)}


def approved_selection(project, body):
    base, area, bbox = identity(project, body)
    receipt = body.selection
    if len(json.dumps(receipt, allow_nan=False).encode()) > 512_000:
        raise ValueError("Source preview exceeds bounded receipt size.")
    if canonical_hash(receipt) != body.preview_sha256:
        raise ValueError("Source preview digest differs.")
    if (
        receipt.get("schema") != "geofathom-source-preparation-1"
        or receipt.get("identity") != base
        or receipt.get("bbox") != bbox
    ):
        raise ValueError("Source preview inputs or software changed.")
    current = schedule(body.plan, body.context, body)
    if current["conflicts"]:
        raise ValueError(
            "Resolve incompatible scientific input roles before acquisition."
        )
    actions = receipt.get("actions")
    if not isinstance(actions, list) or len(actions) != len(current["actions"]):
        raise ValueError("Source preparation role set differs.")
    # Download only source families supported by the independently derived
    # schedule, never a role invented by the client or LLM.
    for declared, original in zip(actions, current["actions"]):
        if any(declared.get(key) != value for key, value in original.items()):
            raise ValueError(
                "Source preparation action differs from the scientific plan."
            )
    return area, bbox, actions


def reviewed_source_order(action, primary, fallback, *, maximum=3):
    ids = [primary, *fallback]
    if (
        len(ids) > maximum
        or any(not isinstance(v, str) or not v or len(v) > 250 for v in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Invalid or duplicate approved source candidates.")
    by_id = {}
    for row in action["candidates"]:
        if row["id"] in by_id:
            raise ValueError("Ambiguous reviewed source identity.")
        by_id[row["id"]] = row
    if any(v not in by_id for v in ids):
        raise ValueError(
            "Source fallback is not in the reviewed candidate set."
        )
    return [by_id[v] for v in ids]


async def acquire_reviewed_candidates(rows, operation):
    from starlette.concurrency import run_in_threadpool
    from .research_public_adapters import CandidateUnavailable

    attempts = []
    for row in rows:
        try:
            result = await run_in_threadpool(operation, row)
            attempts.append({"id": row["id"], "status": "acquired"})
            return result, attempts
        except CandidateUnavailable as error:
            attempts.append(
                {
                    "id": row["id"],
                    "status": "rejected",
                    "reason": str(error)[:600],
                }
            )
    raise ValueError(
        "All explicitly approved source candidates unavailable: "
        + json.dumps(attempts, ensure_ascii=False)
    )


def reviewed_optical_orders(action, primary, after, fallback, after_fallback):
    before_rows = reviewed_source_order(
        action, primary, fallback, maximum=MAX_OPTICAL_CANDIDATES
    )
    if action["mode"] != "paired_optical_scenes":
        if after_fallback:
            raise ValueError("No reviewed after-scene action for fallback.")
        return before_rows, []
    after_rows = reviewed_source_order(
        {"candidates": action["after_candidates"]},
        after,
        after_fallback,
        maximum=MAX_OPTICAL_CANDIDATES,
    )
    approved = {(r["before"], r["after"]) for r in action["pairs"]}
    if any(
        (a["id"], b["id"]) not in approved or a["id"] == b["id"]
        for a in before_rows
        for b in after_rows
    ):
        raise ValueError(
            "An optical fallback pair is outside the reviewed disjoint acquisition pairs."
        )
    return before_rows, after_rows


async def acquire_optical_candidates(rows, operation, *, collect=False):
    """Retry independent, reviewed acquisitions only for candidate failures.

    Each successful assembly still enforces the original physical support
    threshold. Storage, authorization and unexpected errors are terminal.
    Verified individual band assets may remain in the managed library; no
    rejected assembly is inserted into the research context.
    """
    from fastapi import HTTPException

    attempts = []
    successes = []
    for row in rows:
        try:
            result = await operation(row)
            attempts.append({"id": row["id"], "status": "acquired"})
            if not collect:
                return result, attempts
            successes.append(result)
            continue
        except HTTPException as error:
            detail = str(error.detail)
            candidate_error = error.status_code in (429, 502, 503, 504) or (
                error.status_code == 422
                and detail.startswith(
                    (
                        "Common QA-valid reflectance support below approved minimum",
                        "Requested target envelope is outside the template",
                        "Catalog manifest changed; resolve again.",
                        "Public source did not return a complete successful response.",
                    )
                )
            )
            if not candidate_error:
                raise
            reason = detail[:500]
        except (httpx.HTTPError, asyncio.TimeoutError) as error:
            reason = type(error).__name__
        except ValueError as error:
            if str(error) not in (
                "Optical catalog identity changed; preview again.",
                "Optical observation lies outside approved interval.",
            ):
                raise
            reason = str(error)
        attempts.append(
            {"id": row["id"], "status": "rejected", "reason": reason}
        )
    if collect and successes:
        return successes, attempts
    import logging

    logging.getLogger(__name__).warning(
        "All reviewed optical candidates rejected: %s",
        json.dumps(attempts, ensure_ascii=False),
    )
    raise ValueError(
        "All explicitly approved optical scenes unavailable: "
        + json.dumps(attempts, ensure_ascii=False)
    )


async def acquire(project, body, request, token):
    from starlette.concurrency import run_in_threadpool
    from . import research_routes as routes
    from imagery.routes import DEMFetchRequest, fetch_dem

    area, bbox, actions = await run_in_threadpool(
        approved_selection, project, body
    )
    updated = body.context.model_dump(mode="json")
    receipts = []
    # Validate selections before the first download, not after acquiring DEM.
    optical_orders = None
    for action in actions:
        if (
            action["mode"] in ("single_optical_scene", "paired_optical_scenes")
            and action.get("status") == "candidates_found"
        ):
            if (
                sum(r["id"] == body.optical_item for r in action["candidates"])
                != 1
            ):
                raise ValueError("Select one reviewed optical scene.")
            if action["mode"] == "paired_optical_scenes":
                if (
                    body.optical_item == body.optical_after_item
                    or sum(
                        r["id"] == body.optical_after_item
                        for r in action["after_candidates"]
                    )
                    != 1
                ):
                    raise ValueError("Select a distinct reviewed after scene.")
                if {
                    "before": body.optical_item,
                    "after": body.optical_after_item,
                } not in action["pairs"]:
                    raise ValueError(
                        "Selected optical pair is not in the reviewed candidate set."
                    )
                if optical_dates(body)[1] >= optical_dates(body, True)[0]:
                    raise ValueError(
                        "Before and after intervals must be disjoint."
                    )
            optical_orders = reviewed_optical_orders(
                action,
                body.optical_item,
                body.optical_after_item,
                body.optical_fallback_items,
                body.optical_after_fallback_items,
            )
    if (
        body.optical_fallback_items or body.optical_after_fallback_items
    ) and optical_orders is None:
        raise ValueError("No reviewed optical source action for fallback.")
    source_orders = {}
    for action in actions:
        if (
            action["mode"] in ("naip_rgb", "native_lidar")
            and action.get("status") == "candidates_found"
        ):
            aerial = action["mode"] == "naip_rgb"
            item = body.aerial_item if aerial else body.lidar_item
            fallback = (
                body.aerial_fallback_items
                if aerial
                else body.lidar_fallback_items
            )
            source_orders[action["mode"]] = reviewed_source_order(
                action, item, fallback
            )
    if body.aerial_fallback_items and "naip_rgb" not in source_orders:
        raise ValueError("No reviewed aerial source action for fallback.")
    if body.lidar_fallback_items and "native_lidar" not in source_orders:
        raise ValueError("No reviewed point-cloud source action for fallback.")
    for action in actions:
        if (
            action["mode"] == "public_dem"
            and action.get("status") == "ready_for_download_approval"
        ):
            if (
                body.dem_resolution_m is None
                or action["resolution_m"] != body.dem_resolution_m
            ):
                raise ValueError(
                    "DEM resolution differs from the reviewed request."
                )
            result = await fetch_dem(
                DEMFetchRequest(
                    bbox=tuple(bbox), resolution_m=body.dem_resolution_m
                ),
                request,
                token,
            )
            if result["valid_coverage_pct"] / 100 < body.minimum_valid_fraction:
                raise ValueError(
                    "Elevation source coverage is below approved minimum."
                )
            updated.update(
                dem_id=result["asset"]["id"], dem_meters_confirmed=True
            )
            receipts.append({"role": "dem", "acquisition": result})
        elif (
            action["mode"] in ("single_optical_scene", "paired_optical_scenes")
            and action.get("status") == "candidates_found"
        ):

            async def before_operation(selected):
                return await _assemble_scene(
                    project,
                    body,
                    request,
                    token,
                    area,
                    bbox,
                    action,
                    selected,
                    selected["id"],
                    *optical_dates(body),
                )

            async def acquire_period(rows, operation, after=False):
                if body.optical_temporal_composite == "none":
                    return await acquire_optical_candidates(rows, operation)
                from imagery.research_optical_composite import publish

                successes, attempts = await acquire_optical_candidates(
                    rows, operation, collect=True
                )
                result = await run_in_threadpool(
                    publish,
                    successes,
                    area,
                    *optical_dates(body, after),
                    body.minimum_valid_fraction,
                )
                return result, attempts

            (result, config, details), before_attempts = await acquire_period(
                optical_orders[0], before_operation
            )
            if action["mode"] == "paired_optical_scenes":

                async def after_operation(selected):
                    return await _assemble_scene(
                        project,
                        body,
                        request,
                        token,
                        area,
                        bbox,
                        action,
                        selected,
                        selected["id"],
                        *optical_dates(body, True),
                    )

                (other, other_config, other_details), after_attempts = (
                    await acquire_period(
                        optical_orders[1], after_operation, True
                    )
                )
                if config != other_config:
                    raise ValueError(
                        "Paired optical role and QA bindings differ."
                    )
                import rasterio
                from imagery.store import image_file

                with (
                    rasterio.open(
                        image_file(result["asset"]["id"])
                    ) as first_ds,
                    rasterio.open(
                        image_file(other["asset"]["id"])
                    ) as second_ds,
                ):
                    if body.alignment_policy == "none" and (
                        first_ds.crs,
                        first_ds.transform,
                        first_ds.shape,
                    ) != (second_ds.crs, second_ds.transform, second_ds.shape):
                        raise ValueError(
                            "Paired optical source grids differ; explicit common-grid alignment is required."
                        )
                updated["after_image_id"] = other["asset"]["id"]
                receipts.append(
                    {
                        "role": "after_image",
                        **other_details,
                        "candidate_attempts": after_attempts,
                    }
                )
            updated.update(
                image_id=result["asset"]["id"], optical_config=config
            )
            if body.optical_temporal_composite == "first_clear":
                updated["optical_period_composite_confirmed"] = True
            receipts.append(
                {
                    "role": "image",
                    **details,
                    "candidate_attempts": before_attempts,
                }
            )
        elif (
            action["mode"] == "naip_rgb"
            and action.get("status") == "candidates_found"
        ):
            choices = await run_in_threadpool(
                public.compatible_models, body.plan, body.context
            )
            if choices != action["model_ids"]:
                raise ValueError("Reviewed compatible model choices changed.")

            def aerial_operation(selected):
                return public.acquire_naip(
                    area,
                    selected,
                    *public.interval(body.aerial_start, body.aerial_end),
                    body.minimum_valid_fraction,
                )

            (asset, evidence), attempts = await acquire_reviewed_candidates(
                source_orders["naip_rgb"], aerial_operation
            )
            role = action["role"]
            updated[role + "_id"] = asset["id"]
            updated["model_ids"] = choices
            receipts.append(
                {
                    "role": role,
                    "asset": asset,
                    "acquisition": evidence,
                    "candidate_attempts": attempts,
                }
            )
        elif (
            action["mode"] == "native_lidar"
            and action.get("status") == "candidates_found"
        ):
            from .research_cloud import TOOLS as CLOUD_TOOLS, MAX_DENSE_POINTS, dense_eligible

            used = {step.tool for step in body.plan.steps} & CLOUD_TOOLS
            point_budget = MAX_DENSE_POINTS if dense_eligible(used) else 100000

            def lidar_operation(selected):
                return public.acquire_lidar(
                    project,
                    area,
                    selected,
                    *public.interval(body.lidar_start, body.lidar_end),
                    action["class_2_ground"],
                    max_points=point_budget,
                )

            results, attempts = await acquire_reviewed_candidates(
                source_orders["native_lidar"], lidar_operation
            )
            for role, result in results.items():
                updated[role + "_id"] = result["asset"]["id"]
                receipts.append(
                    {"role": role, **result, "candidate_attempts": attempts}
                )
        elif (
            action["mode"] == "oisst_timeseries"
            and action.get("status") == "ready_for_download_approval"
        ):
            approved = public.sst_request(
                bbox,
                body.sst_start,
                body.sst_count,
                body.sst_interval_days,
                body.plan,
            )
            if approved != action["observation_request"]:
                raise ValueError("OISST reviewed observation request changed.")
            asset, cfg, evidence = await run_in_threadpool(
                public.acquire_sst, area, approved, body.minimum_valid_fraction
            )
            updated.update(image_id=asset["id"], raster_config=cfg)
            receipts.append(
                {"role": "image", "asset": asset, "acquisition": evidence}
            )
    if body.alignment_policy == "coarsest_nearest":
        from .research_mission_alignment import align_assets

        tools = {s.tool for s in body.plan.steps}
        roles = set()
        if "terrain_optical_association" in tools:
            roles.update(("image", "dem"))
        if "optical_change" in tools:
            roles.update(("image", "after_image"))
        if roles and all(updated.get(role + "_id") for role in roles):
            changes, evidence = await run_in_threadpool(
                align_assets,
                area,
                sorted(roles),
                updated,
                body.minimum_valid_fraction,
            )
            updated.update(changes)
            receipts.extend(evidence)
    context = ResearchContext.model_validate(updated)
    # Never execute work here. Recheck the unchanged plan with the acquired
    # assets; a remaining manual or incompatible role stays visible.
    from .research_design import Design, preview as assess

    assessment = await run_in_threadpool(
        assess,
        Design(status="designed", plan=body.plan),
        context,
        project,
        body.question,
    )
    result = {
        "schema": "geofathom-source-preparation-result-1",
        "context": context.model_dump(mode="json"),
        "source_preview_sha256": body.preview_sha256,
        "receipts": receipts,
        "assessment": assessment["assessment"],
        "execution_authorized": False,
    }
    return {**result, "receipt_sha256": canonical_hash(result)}


async def _assemble_scene(
    project,
    body,
    request,
    token,
    area,
    bbox,
    action,
    selected,
    item,
    start,
    end,
):
    from starlette.concurrency import run_in_threadpool
    from . import research_routes as routes

    roles = action["band_roles"]
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(20, connect=8), follow_redirects=False
    ) as session:
        manifests = await asyncio.wait_for(
            _manifests(session, item, roles), timeout=45
        )
    if (
        manifests != selected["manifests"]
        or canonical_hash(manifests) != selected["manifest_sha256"]
    ):
        raise ValueError("Optical catalog identity changed; preview again.")
    acquired = (
        datetime.fromisoformat(manifests["scl"]["acquired_at"])
        .astimezone(timezone.utc)
        .date()
    )
    if not start <= acquired <= end:
        raise ValueError("Optical observation lies outside approved interval.")
    downloads = {}
    bindings = {}
    for role, manifest in manifests.items():
        data = await run_in_threadpool(
            routes.download_acquisition,
            project,
            routes.AcquisitionApproval(
                item=item,
                role=role,
                manifest_sha256=manifest["manifest_sha256"],
                confirm_download=True,
            ),
            request,
            token,
        )
        downloads[role] = data
        asset = data["asset"]
        bindings[role] = {
            "image_id": asset["id"],
            "sha256": asset["sha256"],
            "band": 1,
        }
        if role != "scl":
            bindings[role].update(
                encoding="explicit", **manifest["catalog_calibration"]
            )
    qa = bindings.pop("scl")
    qa["scheme"] = "sentinel_clear"
    # Use the coarsest requested spectral band as the analysis grid;
    # QA resampling never increases reflectance source resolution.
    template = bindings[
        next((r for r in roles if r in ("rededge", "swir1", "swir2")), roles[0])
    ]
    result = await run_in_threadpool(
        routes.assemble_data,
        project,
        routes.AssemblyRequest(
            template_id=template["image_id"],
            template_sha256=template["sha256"],
            bbox=bbox,
            area=area,
            bindings=bindings,
            qa=qa,
            # A partial single-scene asset is an intermediate only under an
            # explicitly approved period composite. The final composite must
            # pass the unchanged approved threshold before binding to context.
            minimum_valid_fraction=(
                1 / 4_000_000
                if body.optical_temporal_composite == "first_clear"
                else body.minimum_valid_fraction
            ),
            acquisition_date=acquired.isoformat(),
            confirm_same_acquisition_and_calibration=True,
        ),
        request,
        token,
    )
    config = {
        **result["suggested_optical_config"],
        "reflectance_confirmed": True,
    }
    return result, config, {"downloads": downloads, "assembly": result}
