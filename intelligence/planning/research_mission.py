"""Staged autonomous research admission and evidence audit.

Every irreversible action remains explicitly approved. A model can extract
a place mention and propose a typed design; it cannot supply a remote URL,
silently move a study area, manufacture source metadata or approve execution.
"""

import asyncio
import json
import re
import time
from typing import Literal

from pydantic import Field, model_validator, ValidationError
from pyproj import Geod
from shapely.geometry import Polygon, shape, mapping
from starlette.concurrency import run_in_threadpool

from orchestration.reproducibility import canonical_hash
from .research_plan import Strict, ResearchContext, Plan, freeze_context
from .research_requirements import complete

GEOD = Geod(ellps="WGS84")
VERSION = "geofathom-autonomous-mission-1"


class MissionRequest(Strict):
    question: str = Field(min_length=2, max_length=2000)
    model_id: str | None = Field(default=None, max_length=63)
    context: ResearchContext | None = None
    radius_m: float | None = Field(default=None, ge=10, le=1000000)


class PlaceIntent(Strict):
    place_quote: str | None = Field(default=None, max_length=240)
    status: Literal["located", "clarification"]
    clarification: str | None = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def coherent(self):
        if self.status == "located" and (
            not self.place_quote or self.clarification
        ):
            raise ValueError(
                "A located question needs one explicit place mention."
            )
        if self.status == "clarification" and (
            self.place_quote is not None or not self.clarification
        ):
            raise ValueError("An unresolved place requires clarification.")
        return self


class MissionSelection(Strict):
    request: MissionRequest
    place_id: str | None = Field(default=None, max_length=100)
    place_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    location_quote: str | None = Field(default=None, max_length=240)
    confirm_area: Literal[True]


from .research_source_preparation import SourceRequest


class MissionPreparation(SourceRequest):
    model_id: str | None = Field(default=None, max_length=63)


class MissionReview(Strict):
    question: str = Field(min_length=2, max_length=2000)
    model_id: str | None = Field(default=None, max_length=63)
    allowed_tools: list[str] = Field(default_factory=list, max_length=56)
    max_new_jobs: int = Field(default=3, ge=1, le=6)
    max_model_passes: int = Field(default=0, ge=0, le=12)
    request_revision: bool = False


class MissionFollowup(Strict):
    model_id: str | None = Field(default=None, max_length=63)
    allowed_tools: list[str] = Field(min_length=1, max_length=56)
    round_limit: int = Field(default=2, ge=1, le=3)
    total_new_jobs: int = Field(default=6, ge=1, le=12)
    total_model_passes: int = Field(default=0, ge=0, le=12)
    confirm_revision: Literal[True]


def receipt(data):
    return {**data, "mission_sha256": canonical_hash(data)}


def area_candidate(place, radius_m=None):
    """Never treat a point's geocoder bounding box as an administrative boundary."""
    if radius_m is not None:
        lon, lat = place["longitude"], place["latitude"]
        if not (-180 <= lon <= 180 and -79 <= lat <= 83):
            raise ValueError(
                "Study center lies outside supported nonpolar bounds."
            )
        ring = [GEOD.fwd(lon, lat, az, radius_m)[:2] for az in range(0, 360, 5)]
        polygon = Polygon(ring)
        semantics = "explicit_geodesic_radius"
    else:
        raw = place.get("geometry")
        if not raw or raw.get("type") not in ("Polygon", "MultiPolygon"):
            raise ValueError(
                "No mapped polygon; specify an explicit study radius."
            )
        polygon = shape(raw)
        semantics = "mapped_place_boundary"
    if polygon.is_empty or not polygon.is_valid or polygon.area <= 0:
        raise ValueError("Geocoder returned invalid study geometry.")
    w, s, e, n = polygon.bounds
    if not (-180 <= w < e <= 180 and -79 <= s < n <= 83) or e - w > 170:
        raise ValueError(
            "Study area crosses the unsupported polar or antimeridian region."
        )
    area = json.loads(json.dumps(mapping(polygon), allow_nan=False))
    if len(json.dumps(area).encode()) > 48000:
        raise ValueError(
            "Mapped boundary exceeds geometry budget; explicitly select a smaller AOI."
        )
    value = {
        "place_id": place["id"],
        "name": place["display_name"],
        "source": place["source"],
        "area": area,
        "bbox": list(polygon.bounds),
        "scope": semantics,
        "radius_m": radius_m,
    }
    return {**value, "place_sha256": canonical_hash(value)}


async def locate_candidates(quote, question, radius_m):
    from geocoding.geocoding import search_places
    from core.config import get_settings

    if not quote.strip() or quote not in question:
        raise ValueError(
            "Geographic search must be grounded in the original question."
        )
    places = await asyncio.wait_for(
        search_places(quote, get_settings(), limit=5), timeout=30
    )
    candidates = []
    blocked = []
    for place in places:
        try:
            candidates.append(area_candidate(place, radius_m))
        except (ValueError, TypeError, KeyError) as error:
            blocked.append(
                {
                    "place_id": place["id"],
                    "name": place["display_name"],
                    "reason": str(error)[:240],
                }
            )
    return candidates, blocked


# Recover a unique, explicitly comma-qualified place name from the original
# text. No coordinates, catalog identities or geographic knowledge are inferred.
# Ambiguous lists of multiple qualified locations are never collapsed.
_CAP_WORD = r"[A-ZÀ-ÖØ-Þ][^\W\d_]*(?:[-'’][^\W\d_]+)*"
_NAME = _CAP_WORD + r"(?:[ \t]+" + _CAP_WORD + r")*"
_QUALIFIED = re.compile(r"(?<!\w)" + _NAME + r"(?:,[ \t]+" + _NAME + r"){1,3}")


def qualified_place_mentions(question):
    # A sentence-initial imperative or preposition is not part of its place
    # name. Remove only a leading grammatical word, preserving a verbatim
    # contiguous substring and every explicit comma qualifier.
    leading = re.compile(
        r"^(?:At|In|Near|Around|Within|From|For|Study|Compare|Analyze|Analyse|Investigate|Examine|Assess|Map|Measure|Evaluate|Survey|Use)\s+"
    )
    return list(
        dict.fromkeys(
            leading.sub("", m.group(0).strip())
            for m in _QUALIFIED.finditer(question)
        )
    )


async def locate(body, provider):
    if body.context:
        return receipt(
            {
                "schema": VERSION,
                "stage": "area_review",
                "context": body.context.model_dump(mode="json"),
                "candidates": [],
                "blocked": [],
                "execution_authorized": False,
                "location_resolution": "operator_reviewed_geometry",
            }
        )
    qualified = qualified_place_mentions(body.question)
    data = {
        "question": body.question,
        "schema": PlaceIntent.model_json_schema(),
        "task": "extract_place_name_only",
        "explicit_place_name_candidates": qualified,
        "response_fields_example": {
            "status": "located",
            "place_quote": "exact place name from question",
            "clarification": None,
        },
    }
    system = (
        "Extract ONE explicitly named geographic place as an exact verbatim substring of the question. "
        "Return its full name including any contiguous region and country qualifiers, without surrounding prose. "
        "This task extracts a search string only; the geocoder resolves coordinates and boundaries later. "
        "A named city is sufficient, even when no radius, dates, coordinates or input data are provided. "
        "If genuinely no single place is identifiable, return clarification with a specific question. "
        "Use status located with place_quote and null clarification, or status clarification with null place_quote. Output only JSON."
    )
    deadline = time.monotonic() + 90
    diagnostics = []
    intent = None
    quote = None
    for attempt in range(2):
        prompt = (
            data
            if not attempt
            else {
                "original_request": data,
                "previous_location_attempt": diagnostics[-1],
                "instruction": "Re-read the original wording. Extract the geographic name only, including the stated region and country. Missing scientific inputs do not prevent geographic name extraction.",
            }
        )
        raw = await complete(
            provider,
            system,
            json.dumps(prompt, ensure_ascii=False),
            deadline,
            stage="intent",
            output_limit=1024,
        )
        try:
            intent = PlaceIntent.model_validate(raw)
            if intent.status == "located":
                q = intent.place_quote.strip()
                if not q or q not in body.question:
                    raise ValueError(
                        "Model place quotation is not grounded in the original question."
                    )
                quote = q
                # Extend a verbatim city-only quotation to its explicit
                # contiguous geographic qualifiers; never guess a country.
                if len(qualified) == 1 and q in qualified[0]:
                    quote = qualified[0]
                diagnostics.append(
                    {
                        "status": "located",
                        "model_quote": q,
                        "search_quote": quote,
                    }
                )
                break
            diagnostics.append(
                {
                    "status": "clarification",
                    "clarification": intent.clarification,
                }
            )
        except (ValidationError, ValueError) as error:
            diagnostics.append(
                {"status": "invalid_model_location", "reason": str(error)[:300]}
            )
    resolution = "model_extracted_place"
    if quote is None and len(qualified) == 1:
        # This is textual recovery, not a model inference or a geocoder
        # fallback. Report it separately so tests do not inflate model success.
        quote = qualified[0]
        resolution = "explicit_qualified_text_recovery"
    if quote is None:
        return receipt(
            {
                "schema": VERSION,
                "stage": "clarification",
                "clarification": intent.clarification
                if intent and intent.status == "clarification"
                else "Which geographic place should be studied?",
                "candidates": [],
                "blocked": [],
                "location_attempts": diagnostics,
                "execution_authorized": False,
            }
        )
    candidates, blocked = await locate_candidates(
        quote, body.question, body.radius_m
    )
    diagnostics.append(
        {
            "status": "geocoder_results",
            "search_quote": quote,
            "candidate_count": len(candidates),
            "rejected_count": len(blocked),
        }
    )
    return receipt(
        {
            "schema": VERSION,
            "stage": "area_review" if candidates else "area_unavailable",
            "location_quote": quote,
            "candidates": candidates,
            "blocked": blocked,
            "location_resolution": resolution,
            "location_attempts": diagnostics,
            "execution_authorized": False,
        }
    )


async def select_area(project, body):
    request = body.request
    if request.context:
        if body.place_id or body.place_sha256 or body.location_quote:
            raise ValueError("Do not replace an explicitly supplied AOI.")
        context = request.context
    else:
        if not all((body.place_id, body.place_sha256, body.location_quote)):
            raise ValueError(
                "Review a resolved geographic candidate before planning."
            )
        candidates, _ = await locate_candidates(
            body.location_quote, request.question, request.radius_m
        )
        matches = [
            c
            for c in candidates
            if c["place_id"] == body.place_id
            and c["place_sha256"] == body.place_sha256
        ]
        if len(matches) != 1:
            raise ValueError(
                "Geographic source or boundary changed; resolve again."
            )
        context = ResearchContext(area=matches[0]["area"])
    frozen = await run_in_threadpool(
        freeze_context,
        project,
        context,
        Plan.model_validate(
            {
                "title": "Validate study area",
                "steps": [{"id": "area", "tool": "measure"}],
            }
        ),
    )
    return context, frozen


def coverage_matrix(plan, document):
    """Separate execution verification from semantic and independent accuracy."""
    sections = {s["step"]: s for s in document["sections"]}
    rows = []
    for step in plan.steps:
        s = sections.get(step.id, {})
        verified = (
            s.get("status") == "completed"
            and s.get("verification") == "contract_and_input_identity_checked"
            and bool(s.get("output_sha256"))
        )
        rows.append(
            {
                "step": step.id,
                "tool": step.tool,
                "verified": verified,
                "status": s.get("status", "missing"),
                "source_output_sha256": s.get("output_sha256"),
                "accuracy_validation": s.get(
                    "accuracy_validation", "not established"
                ),
            }
        )
    return rows


async def audit(project, run, request, token):
    from . import research_routes as routes
    from .research_executor import report
    from .research_assessment import assess
    from .research_requirements import require_coverage, verify_quotes, verify_declared_tools

    document = await run_in_threadpool(report, project, run)
    plan = Plan.model_validate(document["plan"])
    if plan.intent_requirements:
        question = document["context"]["question"]
        verify_quotes(plan.intent_requirements, question)
        verify_declared_tools(plan.intent_requirements, question)
        require_coverage(plan, plan.intent_requirements)
    rows = coverage_matrix(plan, document)
    for row in rows:
        if row["verified"]:
            evidence = await run_in_threadpool(
                routes.step_evidence, project, run, row["step"], request, token
            )
            if evidence["output_sha256"] != row["source_output_sha256"]:
                raise ValueError("Scientific output identity changed.")
    sources = await run_in_threadpool(source_inventory, document["context"])
    findings = await run_in_threadpool(assess, project, run)
    current = await run_in_threadpool(report, project, run)
    if current["report_sha256"] != document["report_sha256"]:
        raise ValueError("Research report changed during audit.")
    return receipt(
        {
            "schema": VERSION,
            "stage": "audited",
            "run_id": run,
            "report_sha256": document["report_sha256"],
            "area_sha256": document["context"]["area_sha256"],
            "requirements_bound": plan.intent_requirements is not None,
            "steps": rows,
            "sources": sources,
            "complete": bool(
                document["complete"] and all(r["verified"] for r in rows)
            ),
            "assessment": findings,
            "independent_accuracy": "not_established",
            "qualification": "Contract, immutable evidence and scientific diagnostics verified; independent external accuracy and semantic completeness are not implied.",
        }
    )


async def review_mission(project, run, body, request, token):
    from . import research_routes as routes
    from .research_revision import Envelope
    from .research_executor import report

    audited = await audit(project, run, request, token)
    if not audited["complete"]:
        return receipt(
            {
                "schema": VERSION,
                "stage": "incomplete_evidence",
                "audit": audited,
            }
        )
    document = await run_in_threadpool(report, project, run)
    # Never reinterpret a different research question as the original.
    if document["context"]["question"] != body.question:
        raise ValueError(
            "Mission review must use the original research question."
        )
    review_request = routes.ReviewRequest(
        question=body.question, model_id=body.model_id
    )
    interpretation = await routes.review(
        project, run, review_request, request, token
    )
    figures = await routes.recommend_result_figures(
        project, run, review_request, request, token
    )
    revision = None
    revision_status = "not_requested"
    if body.request_revision:
        if not body.allowed_tools:
            raise ValueError(
                "A revision requires an explicitly reviewed tool allowlist."
            )
        envelope = Envelope(
            allowed_tools=body.allowed_tools,
            max_new_jobs=body.max_new_jobs,
            max_model_passes=body.max_model_passes,
        )
        from fastapi import HTTPException

        try:
            revision = await routes.replan(
                project,
                run,
                routes.RevisionRequest(
                    envelope=envelope, model_id=body.model_id, execute=False
                ),
                request,
                token,
            )
            revision_status = "requires_approval"
        except HTTPException as error:
            if error.status_code != 422 or "abstained" not in str(error.detail):
                raise
            revision_status = "no_supported_revision"
    current = await run_in_threadpool(report, project, run)
    if current["report_sha256"] != audited["report_sha256"]:
        raise ValueError("Research evidence changed during mission review.")
    return receipt(
        {
            "schema": VERSION,
            "stage": "reviewed",
            "audit": audited,
            "interpretation": interpretation,
            "figures": figures,
            "revision": revision,
            "synthesis_markdown": synthesis(
                document, audited, interpretation, figures
            ),
            "revision_status": revision_status,
            "execution_authorized": False,
        }
    )


def source_inventory(context):
    """Check present raster bytes against the immutable approved input identity."""
    from imagery.store import image_file
    from .research_plan import verified_digest

    rows = []
    for role, asset in sorted(context.get("assets", {}).items()):
        if verified_digest(image_file(asset["id"])) != asset["sha256"]:
            raise ValueError("Approved raster bytes changed: " + role)
        rows.append(
            {
                "role": role,
                "id": asset["id"],
                "sha256": asset["sha256"],
                "crs": asset.get("crs"),
                "verification": "current_bytes_match_approved_digest",
                **(
                    {"temporal_semantics": asset["temporal_semantics"]}
                    if asset.get("temporal_semantics")
                    else {}
                ),
            }
        )
    for role, asset in sorted(context.get("cloud_assets", {}).items()):
        rows.append(
            {
                "role": role,
                "id": asset["id"],
                "sha256": asset["sha256"],
                "verification": "frozen_identity_and_step_evidence",
            }
        )
    return rows


def synthesis(document, audited, interpretation, figures):
    """Assemble a scientific narrative from validated observations, never invented numbers."""
    lines = [
        "# Scientific research synthesis",
        "",
        "## Research question",
        document["context"]["question"],
        "",
        "## Evidence identity",
        "Report SHA-256: " + document["report_sha256"],
        "AOI SHA-256: " + document["context"]["area_sha256"],
        "",
        "## Input sources",
    ]
    for row in audited["sources"]:
        lines.append(
            "- "
            + row["role"]
            + ": "
            + row["sha256"]
            + " ("
            + row["verification"]
            + ")"
        )
        semantics = row.get("temporal_semantics")
        if semantics:
            lines.append(
                "  - Temporal support: "
                + semantics["kind"]
                + "; "
                + semantics["start"]
                + " to "
                + semantics["end"]
                + "."
            )
            if semantics["kind"] == "period_composite":
                lines.append(
                    "  - Period composite, not a single-day observation. The source-scene index records per-pixel acquisition provenance."
                )
    lines.extend(["", "## Methods and dependencies"])
    for s in document["plan"]["steps"]:
        lines.append(
            "- "
            + s["id"]
            + " — "
            + s["tool"]
            + "; parameters: "
            + json.dumps(s["params"], sort_keys=True, ensure_ascii=False)
            + "; dependencies: "
            + (", ".join(s.get("depends_on", [])) or "none")
        )
    lines.extend(
        [
            "",
            "## Coverage",
            f'{sum(r["verified"] for r in audited["steps"])}/{len(audited["steps"])} verified operations.',
            "",
            "## Evidence-based interpretation",
            interpretation["markdown"],
            "",
            "## Supplemental visual evidence",
        ]
    )
    for row in figures["recommended"]:
        lines.append(
            "- "
            + row["kind"]
            + " from "
            + row["source_step"]
            + " (output SHA-256: "
            + row["source_output_sha256"]
            + ")"
        )
    for row in figures["blocked"]:
        lines.append(
            "- Not produced: "
            + row["kind"]
            + " from "
            + row["source_step"]
            + "."
        )
    lines.extend(
        [
            "",
            "## Scientific qualification",
            audited["qualification"],
            "External independent accuracy remains unestablished unless separately measured.",
        ]
    )
    return "\n".join(lines) + "\n"


async def followup(project, run, body, request, token):
    """One append-only round inside a bounded, explicitly approved lineage envelope."""
    from fastapi import HTTPException
    from . import research_routes as routes
    from .research_revision import Envelope
    from .research_executor import report

    document = await run_in_threadpool(report, project, run)
    prior = document["context"].get("revision_receipt", {})
    rounds = prior.get("round", 0)
    remaining = body.total_new_jobs - prior.get("cumulative_new_jobs", 0)
    passes = body.total_model_passes - prior.get("cumulative_model_passes", 0)
    if rounds >= body.round_limit or remaining <= 0 or passes < 0:
        return receipt(
            {
                "stage": "stopped",
                "reason": "approved_lineage_budget",
                "run": None,
            }
        )
    audited = await audit(project, run, request, token)
    if not audited["complete"]:
        return receipt(
            {
                "stage": "stopped",
                "reason": "incomplete_verified_evidence",
                "run": None,
            }
        )
    envelope = Envelope(
        allowed_tools=body.allowed_tools,
        max_new_jobs=min(6, remaining),
        max_model_passes=passes,
    )
    try:
        result = await routes.replan(
            project,
            run,
            routes.RevisionRequest(
                envelope=envelope, model_id=body.model_id, execute=True
            ),
            request,
            token,
        )
    except HTTPException as error:
        if error.status_code == 422 and "abstained" in str(error.detail):
            return receipt(
                {
                    "stage": "stopped",
                    "reason": "no_supported_revision",
                    "run": None,
                }
            )
        raise
    return receipt(
        {
            "stage": "revision_submitted",
            "parent_run_id": run,
            "run": result["run"],
            "proposal": result["proposal"],
        }
    )
