"""Staged autonomous research admission and evidence audit.

Every irreversible action remains explicitly approved. A model can extract
a place mention and propose a typed design; it cannot supply a remote URL,
silently move a study area, manufacture source metadata or approve execution.
"""
import asyncio
import json
import math
import time
from typing import Literal
from uuid import uuid4

from pydantic import Field, model_validator
from pyproj import Geod
from shapely.geometry import Polygon, shape, mapping
from starlette.concurrency import run_in_threadpool

from jobs.reproducibility import canonical_hash
from .research_plan import Strict, ResearchContext, Plan, freeze_context
from .research_requirements import complete

GEOD=Geod(ellps="WGS84")
VERSION="geofathom-autonomous-mission-1"


class MissionRequest(Strict):
    question:str=Field(min_length=2,max_length=2000)
    model_id:str|None=Field(default=None,max_length=63)
    context:ResearchContext|None=None
    radius_m:float|None=Field(default=None,ge=50,le=1000000)


class PlaceIntent(Strict):
    place_quote:str|None=Field(default=None,max_length=240)
    status:Literal["located","clarification"]
    clarification:str|None=Field(default=None,max_length=300)

    @model_validator(mode="after")
    def coherent(self):
        if self.status=="located" and (not self.place_quote or self.clarification):
            raise ValueError("A located question needs one explicit place mention.")
        if self.status=="clarification" and (self.place_quote is not None or not self.clarification):
            raise ValueError("An unresolved place requires clarification.")
        return self


class MissionSelection(Strict):
    request:MissionRequest
    place_id:str|None=Field(default=None,max_length=100)
    place_sha256:str|None=Field(default=None,pattern=r"^[0-9a-f]{64}$")
    location_quote:str|None=Field(default=None,max_length=240)
    confirm_area:Literal[True]


class MissionPreparation(Strict):
    question:str=Field(min_length=2,max_length=2000)
    model_id:str|None=Field(default=None,max_length=63)
    plan:Plan
    context:ResearchContext
    dem_resolution_m:Literal[1,3,10,30,90]|None=None
    optical_start:str|None=Field(default=None,pattern=r"^\d{4}-\d{2}-\d{2}$")
    optical_end:str|None=Field(default=None,pattern=r"^\d{4}-\d{2}-\d{2}$")
    optical_after_start:str|None=Field(default=None,pattern=r"^\d{4}-\d{2}-\d{2}$")
    optical_after_end:str|None=Field(default=None,pattern=r"^\d{4}-\d{2}-\d{2}$")
    minimum_valid_fraction:float=Field(default=.95,ge=.5,le=1)


class MissionReview(Strict):
    question:str=Field(min_length=2,max_length=2000)
    model_id:str|None=Field(default=None,max_length=63)
    allowed_tools:list[str]=Field(default_factory=list,max_length=56)
    max_new_jobs:int=Field(default=3,ge=1,le=6)
    max_model_passes:int=Field(default=0,ge=0,le=12)
    request_revision:bool=False


def receipt(data):
    return {**data,"mission_sha256":canonical_hash(data)}


def area_candidate(place,radius_m=None):
    """Never treat a point's geocoder bounding box as an administrative boundary."""
    if radius_m is not None:
        lon,lat=place["longitude"],place["latitude"]
        if not (-180<=lon<=180 and -79<=lat<=83):
            raise ValueError("Study center lies outside supported nonpolar bounds.")
        ring=[GEOD.fwd(lon,lat,az,radius_m)[:2] for az in range(0,360,5)]
        polygon=Polygon(ring)
        semantics="explicit_geodesic_radius"
    else:
        raw=place.get("geometry")
        if not raw or raw.get("type") not in ("Polygon","MultiPolygon"):
            raise ValueError("No mapped polygon; specify an explicit study radius.")
        polygon=shape(raw);semantics="mapped_place_boundary"
    if polygon.is_empty or not polygon.is_valid or polygon.area<=0:
        raise ValueError("Geocoder returned invalid study geometry.")
    w,s,e,n=polygon.bounds
    if not (-180<=w<e<=180 and -79<=s<n<=83) or e-w>170:
        raise ValueError("Study area crosses the unsupported polar or antimeridian region.")
    area=json.loads(json.dumps(mapping(polygon),allow_nan=False))
    if len(json.dumps(area).encode())>48000:
        raise ValueError("Mapped boundary exceeds geometry budget; explicitly select a smaller AOI.")
    value={"place_id":place["id"],"name":place["display_name"],"source":place["source"],
           "area":area,"bbox":list(polygon.bounds),"scope":semantics,"radius_m":radius_m}
    return {**value,"place_sha256":canonical_hash(value)}


async def locate_candidates(quote,question,radius_m):
    from places.geocoding import search_places
    from core.config import get_settings
    if not quote.strip() or quote not in question:
        raise ValueError("Geographic search must be grounded in the original question.")
    places=await asyncio.wait_for(search_places(quote,get_settings(),limit=5),timeout=30)
    candidates=[];blocked=[]
    for place in places:
        try:candidates.append(area_candidate(place,radius_m))
        except (ValueError,TypeError,KeyError) as error:
            blocked.append({"place_id":place["id"],"name":place["display_name"],"reason":str(error)[:240]})
    return candidates,blocked


async def locate(body,provider):
    if body.context:
        return receipt({"schema":VERSION,"stage":"area_review","context":body.context.model_dump(mode="json"),
                        "candidates":[],"blocked":[],"execution_authorized":False})
    data={"question":body.question,"schema":PlaceIntent.model_json_schema()}
    system=("Extract ONE explicitly named geographic place as an exact verbatim substring of the question. "
            "Do not infer coordinates, boundaries, country, radius, missing dates or substitute a city. "
            "If no unambiguous single place is named, return clarification. Output only JSON.")
    intent=PlaceIntent.model_validate(await complete(provider,system,json.dumps(data,ensure_ascii=False),
                               time.monotonic()+90,stage="intent",output_limit=1024))
    if intent.status=="clarification":
        return receipt({"schema":VERSION,"stage":"clarification","clarification":intent.clarification,
                        "candidates":[],"blocked":[],"execution_authorized":False})
    candidates,blocked=await locate_candidates(intent.place_quote,body.question,body.radius_m)
    return receipt({"schema":VERSION,"stage":"area_review" if candidates else "area_unavailable",
                    "location_quote":intent.place_quote,"candidates":candidates,"blocked":blocked,
                    "execution_authorized":False})


async def select_area(project,body):
    request=body.request
    if request.context:
        if body.place_id or body.place_sha256 or body.location_quote:
            raise ValueError("Do not replace an explicitly supplied AOI.")
        context=request.context
    else:
        if not all((body.place_id,body.place_sha256,body.location_quote)):
            raise ValueError("Review a resolved geographic candidate before planning.")
        candidates,_=await locate_candidates(body.location_quote,request.question,request.radius_m)
        matches=[c for c in candidates if c["place_id"]==body.place_id and c["place_sha256"]==body.place_sha256]
        if len(matches)!=1:raise ValueError("Geographic source or boundary changed; resolve again.")
        context=ResearchContext(area=matches[0]["area"])
    frozen=await run_in_threadpool(freeze_context,project,context,Plan.model_validate(
                     {"title":"Validate study area","steps":[{"id":"area","tool":"measure"}]}))
    return context,frozen


def coverage_matrix(plan,document):
    """Separate execution verification from semantic and independent accuracy."""
    sections={s["step"]:s for s in document["sections"]}
    rows=[]
    for step in plan.steps:
        s=sections.get(step.id,{})
        verified=(s.get("status")=="completed" and
                  s.get("verification")=="contract_and_input_identity_checked" and
                  bool(s.get("output_sha256")))
        rows.append({"step":step.id,"tool":step.tool,"verified":verified,
                     "status":s.get("status","missing"),"source_output_sha256":s.get("output_sha256"),
                     "accuracy_validation":s.get("accuracy_validation","not established")})
    return rows


async def audit(project,run,request,token):
    from . import research_routes as routes
    from .research_executor import report
    from .research_assessment import assess
    from .research_requirements import require_coverage,verify_quotes,verify_declared_tools
    document=await run_in_threadpool(report,project,run)
    plan=Plan.model_validate(document["plan"])
    if plan.intent_requirements:
        question=document["context"]["question"]
        verify_quotes(plan.intent_requirements,question)
        verify_declared_tools(plan.intent_requirements,question)
        require_coverage(plan,plan.intent_requirements)
    rows=coverage_matrix(plan,document)
    for row in rows:
        if row["verified"]:
            evidence=await run_in_threadpool(routes.step_evidence,project,run,row["step"],request,token)
            if evidence["output_sha256"]!=row["source_output_sha256"]:
                raise ValueError("Scientific output identity changed.")
    findings=await run_in_threadpool(assess,project,run)
    current=await run_in_threadpool(report,project,run)
    if current["report_sha256"]!=document["report_sha256"]:
        raise ValueError("Research report changed during audit.")
    return receipt({"schema":VERSION,"stage":"audited","run_id":run,
         "report_sha256":document["report_sha256"],"area_sha256":document["context"]["area_sha256"],
         "requirements_bound":plan.intent_requirements is not None,"steps":rows,
         "complete":bool(document["complete"] and all(r["verified"] for r in rows)),
         "assessment":findings,"independent_accuracy":"not_established",
         "qualification":"Contract, immutable evidence and scientific diagnostics verified; independent external accuracy and semantic completeness are not implied."})


async def review_mission(project,run,body,request,token):
    from . import research_routes as routes
    from .research_revision import Envelope
    from .research_executor import report
    audited=await audit(project,run,request,token)
    if not audited["complete"]:
        return receipt({"schema":VERSION,"stage":"incomplete_evidence","audit":audited})
    document=await run_in_threadpool(report,project,run)
    # Never reinterpret a different research question as the original.
    if document["context"]["question"]!=body.question:
        raise ValueError("Mission review must use the original research question.")
    review_request=routes.ReviewRequest(question=body.question,model_id=body.model_id)
    interpretation=await routes.review(project,run,review_request,request,token)
    figures=await routes.recommend_result_figures(project,run,review_request,request,token)
    revision=None;revision_status="not_requested"
    if body.request_revision:
        if not body.allowed_tools:raise ValueError("A revision requires an explicitly reviewed tool allowlist.")
        envelope=Envelope(allowed_tools=body.allowed_tools,max_new_jobs=body.max_new_jobs,max_model_passes=body.max_model_passes)
        revision=await routes.replan(project,run,routes.RevisionRequest(envelope=envelope,model_id=body.model_id,execute=False),request,token)
        revision_status="requires_approval"
    current=await run_in_threadpool(report,project,run)
    if current["report_sha256"]!=audited["report_sha256"]:
        raise ValueError("Research evidence changed during mission review.")
    return receipt({"schema":VERSION,"stage":"reviewed","audit":audited,
                    "interpretation":interpretation,"figures":figures,"revision":revision,
                    "revision_status":revision_status,"execution_authorized":False})
