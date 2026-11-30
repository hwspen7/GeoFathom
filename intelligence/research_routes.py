"""Operator-only research planning, approval and durable execution API."""
from typing import Literal
import json
import httpx
from fastapi import APIRouter, HTTPException, Request, Header
from fastapi.responses import Response
from pydantic import Field, ValidationError
from core.config import get_settings
from storage.database import StorageError
from .catalog import model_spec, provider_for_spec, require_admin
from .llm import get_provider
from .research_plan import Strict, ResearchContext, Plan, catalog, preset, freeze_context, seal
from . import research_executor as executor

router=APIRouter(prefix="/projects/{project_id}/research",tags=["research-agent"])

class PlanRequest(Strict):
    question: str = Field(min_length=2,max_length=2000)
    context: ResearchContext
    model_id: str | None = Field(default=None,max_length=63)
    preset: Literal["site_assessment","building_inventory","change_detection","vector_review","terrain_research","network_review"] | None = None

class ApproveRequest(Strict):
    question: str = Field(min_length=2,max_length=2000)
    plan: Plan
    context: ResearchContext
    plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    autonomous: bool = False

def _operator(request,token):
    # Existing global imagery/model catalog is operator-only, not project tenant data.
    if getattr(request.state,"principal",None):
        raise HTTPException(status_code=403,detail="Research agent is operator-only.")
    try:
        require_admin(token)
    except PermissionError as error:
        raise HTTPException(status_code=403,detail=str(error)) from error

def _fail(error):
    return HTTPException(status_code=404 if "not found" in str(error).lower() else 422,
                         detail=str(error)[:500])

@router.get("/tools")
def tools(project_id:str,request:Request,token:str|None=Header(default=None,alias="X-GeoFathom-Admin-Token")):
    _operator(request,token)
    from storage.database import get_project
    try:
        get_project(project_id)
        return {"tools":catalog(),"max_steps":24,"max_parallel_jobs":executor.MAX_PARALLEL,
                "planning_requires_approval":True}
    except (StorageError,ValueError) as error:
        raise _fail(error) from error

@router.post("/plan")
async def plan(project_id:str,body:PlanRequest,request:Request,token:str|None=Header(default=None,alias="X-GeoFathom-Admin-Token")):
    _operator(request,token)
    from starlette.concurrency import run_in_threadpool
    from storage.database import get_project
    try:
        await run_in_threadpool(get_project,project_id)
        if body.preset:
            candidate=preset(body.preset)
            planner={"mode":"explicit_preset","preset":body.preset}
        else:
            settings=get_settings()
            provider=provider_for_spec(model_spec(body.model_id),settings) if body.model_id else get_provider(settings,"analysis")
            if provider is None:
                raise HTTPException(status_code=409,detail="Configure a research language model or choose an explicit preset.")
            # Do not send actual coordinates, identifiers, imagery or credentials
            # to a model. Its role is planning over capabilities and user question.
            available={"aoi":True,"image":bool(body.context.image_id),"dem":bool(body.context.dem_id and body.context.dem_meters_confirmed),
                       "after_image":bool(body.context.after_image_id),"building_models":len(body.context.model_ids),
                       "reference_layer":bool(body.context.reference_layer_id and body.context.reference_complete_confirmed),
                       "network_layer":bool(body.context.network_layer_id and body.context.network_topology_confirmed),
                       "spectral_full_image_confirmed":bool(body.context.spectral_bands and body.context.full_image_spectral_confirmed)}
            system=("You are a geospatial research planner. Return ONLY JSON with title and steps, "
                    "using the supplied plan schema and registered tools. Do not invent IDs, geometry, "
                    "data availability, band semantics, model accuracy, results, or tools. "
                    "Declare explicit dependencies for downstream statistics. Use optional when gates only with registered upstream metrics, not guessed outcomes. Keep tasks within "
                    "available inputs. The plan is only a proposal requiring user approval. "
                    "If the requested research cannot be supported, return an empty steps array, "
                    "which the server will reject rather than execute unrelated research.")
            prompt=json.dumps({"question":body.question,"available":available,"tools":catalog(),
                               "plan_schema":Plan.model_json_schema()},ensure_ascii=False)
            raw=await provider.complete_json(system,prompt)
            repaired=False
            try:
                candidate=Plan.model_validate(raw)
            except ValidationError as first_error:
                issues=[{"path":list(e["loc"]),"type":e["type"]} for e in first_error.errors(include_input=False,include_context=False,include_url=False)][:20]
                repaired=True
                candidate=Plan.model_validate(await provider.complete_json(system,json.dumps({
                    "original_request":json.loads(prompt),"validation_issues":issues,
                    "instruction":"Correct the plan schema and dependencies; return a complete new plan."},ensure_ascii=False)))
            planner={"mode":"language_model","model_id":body.model_id,"provider":provider.settings.llm_provider,
                     "model":provider.settings.llm_model,"schema_repaired":repaired}
        frozen=await run_in_threadpool(freeze_context,project_id,body.context,candidate)
        frozen["question"]=body.question
        return {"plan":candidate.model_dump(mode="json"),"context":frozen,
                "plan_sha256":seal(project_id,candidate,frozen),"planner":planner,
                "status":"requires_approval"}
    except httpx.HTTPError as error:
        raise HTTPException(status_code=502,detail="Research model provider unavailable.") from error
    except (StorageError,ValueError,TypeError,KeyError,OSError) as error:
        raise _fail(error) from error

@router.post("/runs",status_code=201)
def start(project_id:str,body:ApproveRequest,request:Request,token:str|None=Header(default=None,alias="X-GeoFathom-Admin-Token")):
    _operator(request,token)
    try:
        return executor.create(project_id,body.plan,body.context,body.plan_sha256,body.question,body.autonomous)
    except (StorageError,ValueError,TypeError,OSError) as error:
        raise _fail(error) from error

@router.get("/runs")
def runs(project_id:str,request:Request,token:str|None=Header(default=None,alias="X-GeoFathom-Admin-Token")):
    _operator(request,token)
    try:
        return {"runs":executor.list_runs(project_id)}
    except (StorageError,ValueError) as error:
        raise _fail(error) from error

@router.get("/runs/{run_id}")
def status(project_id:str,run_id:str,request:Request,token:str|None=Header(default=None,alias="X-GeoFathom-Admin-Token")):
    _operator(request,token)
    try:
        return executor.get(project_id,run_id)
    except (StorageError,ValueError) as error:
        raise _fail(error) from error

@router.post("/runs/{run_id}/{action}")
def action(project_id:str,run_id:str,action:Literal["advance","cancel","retry"],request:Request,
           token:str|None=Header(default=None,alias="X-GeoFathom-Admin-Token")):
    _operator(request,token)
    try:
        return {"advance":executor.advance,"cancel":executor.cancel,"retry":executor.retry}[action](project_id,run_id)
    except (StorageError,ValueError) as error:
        raise _fail(error) from error

@router.get("/runs/{run_id}/report")
def report(project_id:str,run_id:str,request:Request,format:Literal["json","markdown","csv","zip"]="json",
           token:str|None=Header(default=None,alias="X-GeoFathom-Admin-Token")):
    _operator(request,token)
    try:
        document=executor.report(project_id,run_id)
        if format=="json":return document
        from .research_reporting import markdown_report, csv_report, evidence_bundle
        if format=="zip":
            evidence=executor.bundle_evidence(project_id,document)
            return Response(evidence_bundle(document,evidence),media_type="application/zip",headers={"Content-Disposition":f'attachment; filename="research-{run_id}.zip"',"Cache-Control":"no-store"})
        content=markdown_report(document) if format=="markdown" else csv_report(document)
        suffix="md" if format=="markdown" else "csv"
        media="text/markdown" if format=="markdown" else "text/csv"
        return Response(content,media_type=media,headers={"Content-Disposition":f'attachment; filename="research-{run_id}.{suffix}"',"Cache-Control":"no-store"})
    except (StorageError,ValueError) as error:
        raise _fail(error) from error
