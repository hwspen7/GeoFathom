"""Plan-bound, bounded public-source preparation.

The LLM cannot choose URLs, dates, a replacement AOI or physical units.
Automatic acquisition is explicitly approved; scientific execution remains a
separate sealed approval. Unsupported source families are disclosed.
"""
import asyncio
from datetime import date,datetime,timezone
import json
from typing import Literal

import httpx
from pydantic import Field
from shapely.geometry import shape

from jobs.reproducibility import canonical_hash
from .research_plan import Strict, Plan, ResearchContext, freeze_context
from .research_design import requirements

OPTICAL={"optical_profile","terrain_optical_association"}
IMAGE_ONLY={"optical_profile","terrain_optical_association"}
SUPPORTED_OPTICAL=("sentinel-2-c1-l2a","sentinel-2-l2a")


class SourceRequest(Strict):
    question: str=Field(min_length=2,max_length=2000)
    plan: Plan
    context: ResearchContext
    dem_resolution_m: Literal[1,3,10,30,90] | None=None
    optical_start: str | None=Field(default=None,pattern=r"^\d{4}-\d{2}-\d{2}$")
    optical_end: str | None=Field(default=None,pattern=r"^\d{4}-\d{2}-\d{2}$")
    minimum_valid_fraction: float=Field(default=.95,ge=.5,le=1)


class SourceApproval(SourceRequest):
    preview_sha256: str=Field(pattern=r"^[0-9a-f]{64}$")
    selection: dict=Field(max_length=20)
    optical_item: str | None=Field(default=None,max_length=64)
    confirm_download: Literal[True]
    confirm_physical_semantics: Literal[True]


def schedule(plan,context):
    """Group missing roles without treating a catalog hint as approved data."""
    from .research_intelligence import input_requirements
    from .research_optical import ROLES
    missing=requirements(plan,context)
    rows=missing["requirements"]
    tools={s.tool for s in plan.steps}
    required_inputs=input_requirements({})
    image_tools={s.tool for s in plan.steps if "image" in required_inputs[s.tool]}
    pending={r["key"] for r in rows if r["status"]=="missing"}
    actions=[]
    if "dem" in pending:
        if context.dem_id:
            actions.append({"role":"dem","mode":"operator_attestation","keys":["dem"],
                            "reason":"An elevation asset already exists; verify its vertical units rather than replace it."})
        else:
            actions.append({"role":"dem","mode":"public_dem","keys":["dem"],
                            "physical_choices":["USGS 3DEP bare-earth DEM, requested 1/3/10 m grid",
                                                "Copernicus DSM, requested 30/90 m grid"]})
    optical=bool(tools&OPTICAL)
    keys=sorted(k for k in pending if k in ("image","optical_config") or k.startswith("optical_role:"))
    if optical and keys and not context.image_id and image_tools<=IMAGE_ONLY and not missing["conflicts"]:
        roles=sorted({role for s in plan.steps if s.tool in OPTICAL for role in ROLES[s.params["index"]]})
        actions.append({"role":"image","mode":"single_optical_scene","keys":keys,"band_roles":roles,
                        "qa_role":"scl","catalogs":list(SUPPORTED_OPTICAL),
                        "physical_choices":["Calibrated Sentinel-2 reflectance and same-acquisition QA"]})
    assigned={key for action in actions for key in action["keys"]}
    for row in rows:
        if row["status"]=="missing" and row["key"] not in assigned:
            actions.append({"role":row["key"],"mode":"requires_approved_input","keys":[row["key"]],
                            "reason":"No automatic source adapter for this physical role and workflow; retain the requested method.",
                            "steps":row["steps"],"catalog_hints":row["catalog_hints"]})
    return {"actions":actions,"conflicts":missing["conflicts"],"execution_authorized":False,
            "qualification":"Role coverage is derived from the typed plan. Metadata and acquisition are not independent accuracy or execution approval."}


def identity(project,body):
    # Resolve the AOI by the same project-scoped validation as execution, but
    # without requiring the missing scientific inputs.
    minimal=ResearchContext(area=body.context.area,feature_id=body.context.feature_id)
    frozen=freeze_context(project,minimal,Plan.model_validate({"title":"AOI validation",
        "steps":[{"id":"area","tool":"measure"}]}))
    contract=body.plan.intent_requirements
    if contract:
        from .research_requirements import verify_quotes,verify_declared_tools
        verify_quotes(contract,body.question);verify_declared_tools(contract,body.question)
    base={"project_id":project,"question":body.question,"plan":body.plan.model_dump(mode="json"),
          "context":body.context.model_dump(mode="json"),"area_sha256":frozen["area_sha256"],
          "software":frozen["software"],"dem_resolution_m":body.dem_resolution_m,
          "optical_start":body.optical_start,"optical_end":body.optical_end,
          "minimum_valid_fraction":body.minimum_valid_fraction}
    return base,frozen["area"],list(shape(frozen["area"]).bounds)


def optical_dates(body):
    if not body.optical_start or not body.optical_end:
        raise ValueError("Explicit optical acquisition date interval required.")
    start,end=date.fromisoformat(body.optical_start),date.fromisoformat(body.optical_end)
    if start>end or (end-start).days>366:
        raise ValueError("Optical interval must be ordered and at most 366 days.")
    return start,end


async def _manifests(session,item,roles):
    from imagery.research_acquisition import item_url,manifest,MAX_METADATA
    raw=bytearray()
    async with session.stream("GET",item_url(item),headers={"Accept-Encoding":"identity"}) as response:
        response.raise_for_status()
        async for chunk in response.aiter_bytes():
            raw.extend(chunk)
            if len(raw)>MAX_METADATA:raise ValueError("Optical item metadata exceeds budget.")
    doc=json.loads(raw)
    rows={role:manifest(item,role,doc) for role in [*roles,"scl"]}
    if any(rows[r]["catalog_calibration"] is None for r in roles):
        raise ValueError("Required reflectance calibration is absent.")
    if len({r["acquired_at"] for r in rows.values()})!=1:
        raise ValueError("Inconsistent acquisition identity.")
    return rows


async def discover_optical(bbox,start,end,roles):
    from imagery.stac import search_stac
    from .research_discovery import screen
    attempts=[];candidates=[]
    # Same product family, unchanged time interval and coverage criteria.
    # Never substitute GRD, a different acquisition date or lower QA.
    async with httpx.AsyncClient(timeout=httpx.Timeout(15,connect=8),follow_redirects=False) as session:
        for collection in SUPPORTED_OPTICAL:
            try:
                found=await search_stac(tuple(bbox),collection,12,start,end)
                screened=screen(found["items"],bbox,collection,start,end,.99,20.)
                for row in screened["candidates"][:3]:
                    try:
                        manifests=await _manifests(session,row["id"],roles)
                        candidates.append({**row,"manifest_sha256":canonical_hash(manifests),"manifests":manifests})
                    except (ValueError,TypeError,KeyError,httpx.HTTPError) as error:
                        attempts.append({"collection":collection,"item":row["id"],"status":"rejected","reason":type(error).__name__})
                attempts.append({"collection":collection,"status":"searched","scenes_examined":screened["scenes_examined"]})
            except (ValueError,TypeError,KeyError,httpx.HTTPError) as error:
                attempts.append({"collection":collection,"status":"unavailable","reason":type(error).__name__})
            if candidates:break
    return {"candidates":candidates,"attempts":attempts,"status":"candidates_found" if candidates else "no_verified_candidate"}


async def preview(project,body):
    from starlette.concurrency import run_in_threadpool
    base,area,bbox=await run_in_threadpool(identity,project,body)
    tasks=schedule(body.plan,body.context)
    for action in tasks["actions"]:
        if action["mode"]=="public_dem":
            if body.dem_resolution_m is None:action["status"]="resolution_required"
            else:
                from imagery.public_dem import _grid
                _grid(bbox,body.dem_resolution_m)
                action["status"]="ready_for_download_approval"
                action["resolution_m"]=body.dem_resolution_m
        elif action["mode"]=="single_optical_scene":
            if body.optical_start is None or body.optical_end is None:action["status"]="dates_required"
            else:
                start,end=optical_dates(body)
                try:
                    action.update(await asyncio.wait_for(discover_optical(bbox,start,end,action["band_roles"]),timeout=120))
                except asyncio.TimeoutError:
                    action.update(status="catalog_timeout",candidates=[],attempts=[])
        else:action["status"]="operator_input_required"
    core={"schema":"geofathom-source-preparation-1","identity":base,"bbox":bbox,**tasks}
    return {**core,"preview_sha256":canonical_hash(core)}


def approved_selection(project,body):
    base,area,bbox=identity(project,body)
    receipt=body.selection
    if len(json.dumps(receipt,allow_nan=False).encode())>512_000:raise ValueError("Source preview exceeds bounded receipt size.")
    if canonical_hash(receipt)!=body.preview_sha256:
        raise ValueError("Source preview digest differs.")
    if receipt.get("schema")!="geofathom-source-preparation-1" or receipt.get("identity")!=base or receipt.get("bbox")!=bbox:
        raise ValueError("Source preview inputs or software changed.")
    current=schedule(body.plan,body.context)
    if current["conflicts"]:raise ValueError("Resolve incompatible scientific input roles before acquisition.")
    actions=receipt.get("actions")
    if not isinstance(actions,list) or len(actions)!=len(current["actions"]):
        raise ValueError("Source preparation role set differs.")
    # Download only source families supported by the independently derived
    # schedule, never a role invented by the client or LLM.
    for declared,original in zip(actions,current["actions"]):
        if any(declared.get(key)!=value for key,value in original.items()):
            raise ValueError("Source preparation action differs from the scientific plan.")
    return area,bbox,actions


async def acquire(project,body,request,token):
    from starlette.concurrency import run_in_threadpool
    from . import research_routes as routes
    from imagery.routes import DEMFetchRequest,fetch_dem
    area,bbox,actions=await run_in_threadpool(approved_selection,project,body)
    updated=body.context.model_dump(mode="json");receipts=[]
    # Validate selections before the first download, not after acquiring DEM.
    for action in actions:
        if action["mode"]=="single_optical_scene" and action.get("status")=="candidates_found":
            if sum(r["id"]==body.optical_item for r in action["candidates"])!=1:
                raise ValueError("Select one reviewed optical scene.")
    for action in actions:
        if action["mode"]=="public_dem" and action.get("status")=="ready_for_download_approval":
            if body.dem_resolution_m is None or action["resolution_m"]!=body.dem_resolution_m:
                raise ValueError("DEM resolution differs from the reviewed request.")
            result=await fetch_dem(DEMFetchRequest(bbox=tuple(bbox),resolution_m=body.dem_resolution_m),request,token)
            if result["valid_coverage_pct"]/100<body.minimum_valid_fraction:
                raise ValueError("Elevation source coverage is below approved minimum.")
            updated.update(dem_id=result["asset"]["id"],dem_meters_confirmed=True)
            receipts.append({"role":"dem","acquisition":result})
        elif action["mode"]=="single_optical_scene" and action.get("status")=="candidates_found":
            matches=[r for r in action["candidates"] if r["id"]==body.optical_item]
            if len(matches)!=1:raise ValueError("Select one reviewed optical scene.")
            start,end=optical_dates(body)
            roles=action["band_roles"];selected=matches[0]
            async with httpx.AsyncClient(timeout=httpx.Timeout(20,connect=8),follow_redirects=False) as session:
                manifests=await asyncio.wait_for(_manifests(session,body.optical_item,roles),timeout=45)
            if manifests!=selected["manifests"] or canonical_hash(manifests)!=selected["manifest_sha256"]:
                raise ValueError("Optical catalog identity changed; preview again.")
            acquired=datetime.fromisoformat(manifests["scl"]["acquired_at"]).astimezone(timezone.utc).date()
            if not start<=acquired<=end:raise ValueError("Optical observation lies outside approved interval.")
            downloads={};bindings={}
            for role,manifest in manifests.items():
                data=await run_in_threadpool(routes.download_acquisition,project,
                    routes.AcquisitionApproval(item=body.optical_item,role=role,
                        manifest_sha256=manifest["manifest_sha256"],confirm_download=True),request,token)
                downloads[role]=data;asset=data["asset"]
                bindings[role]={"image_id":asset["id"],"sha256":asset["sha256"],"band":1}
                if role!="scl":bindings[role].update(encoding="explicit",**manifest["catalog_calibration"])
            qa=bindings.pop("scl");qa["scheme"]="sentinel_clear"
            # Use the coarsest requested spectral band as the analysis grid;
            # QA resampling never increases reflectance source resolution.
            template=bindings[next((r for r in roles if r in ("rededge","swir1","swir2")),roles[0])]
            result=await run_in_threadpool(routes.assemble_data,project,routes.AssemblyRequest(
                template_id=template["image_id"],template_sha256=template["sha256"],bbox=bbox,area=area,
                bindings=bindings,qa=qa,minimum_valid_fraction=body.minimum_valid_fraction,
                acquisition_date=acquired.isoformat(),confirm_same_acquisition_and_calibration=True),request,token)
            config={**result["suggested_optical_config"],"reflectance_confirmed":True}
            updated.update(image_id=result["asset"]["id"],optical_config=config)
            receipts.append({"role":"image","downloads":downloads,"assembly":result})
    context=ResearchContext.model_validate(updated)
    # Never execute work here. Recheck the unchanged plan with the acquired
    # assets; a remaining manual or incompatible role stays visible.
    from .research_design import Design,preview as assess
    assessment=await run_in_threadpool(assess,Design(status="designed",plan=body.plan),
                                      context,project,body.question)
    result={"schema":"geofathom-source-preparation-result-1","context":context.model_dump(mode="json"),
            "source_preview_sha256":body.preview_sha256,"receipts":receipts,
            "assessment":assessment["assessment"],"execution_authorized":False}
    return {**result,"receipt_sha256":canonical_hash(result)}
