"""Evidence-grounded language-model research review and follow-up context.

Models select existing facts and suggest questions; the server materializes
numeric claims from verified job outputs. Proposed questions are not findings.
"""
from pydantic import Field,model_validator
from .research_plan import Strict
from jobs.reproducibility import canonical_hash

class FactRef(Strict):
    step: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")
    metric: str = Field(min_length=1,max_length=80)

class ReviewSelection(Strict):
    focus: list[FactRef] = Field(min_length=1,max_length=12)
    next_questions: list[str] = Field(default_factory=list,max_length=5)
    @model_validator(mode="after")
    def unique(self):
        keys=[(f.step,f.metric) for f in self.focus]
        if len(keys)!=len(set(keys)):
            raise ValueError("Duplicate evidence reference.")
        if any(not 2<=len(q.strip())<=300 or not q.strip().endswith(("?","？")) for q in self.next_questions):
            raise ValueError("Follow-up suggestions must be research questions up to 300 characters.")
        return self

def prior_evidence(project,run):
    from .research_executor import report,TERMINAL
    document=report(project,run)
    if document["status"] not in TERMINAL:
        raise ValueError("Finish or cancel the parent research run before reviewing its evidence.")
    return document

def safe_evidence(document):
    """Only tool names, step labels, status and bounded verified metrics leave the server.
    No geometry, file paths, IDs, credentials, raw errors or previous questions.
    """
    return [{"step":s["step"],"tool":s["tool"],"status":s["status"],
             "metrics":s.get("metrics",{}),
             "accuracy_validation":s.get("accuracy_validation","not established")}
            for s in document["sections"]]

def parent_receipt(document):
    return {"run_id":document["run_id"],"report_sha256":document["report_sha256"],
            "area_sha256":document["context"]["area_sha256"]}

def materialize_review(document,selection):
    by_step={s["step"]:s for s in document["sections"]}
    facts=[]
    for ref in selection.focus:
        s=by_step.get(ref.step)
        if s is None or s["status"]!="completed" or ref.metric not in s["metrics"]:
            raise ValueError("Review references an unavailable or unverified metric.")
        facts.append({"step":ref.step,"tool":s["tool"],"metric":ref.metric,
                      "value":s["metrics"][ref.metric],"output_sha256":s["output_sha256"],
                      "job_id":s["evidence"]["job_id"],"limitations":s["limitations"],
                      "accuracy_validation":s["accuracy_validation"]})
    limitations=[{"step":s["step"],"status":s["status"],"limitations":s.get("limitations",[])}
                 for s in document["sections"] if s.get("limitations") or s["status"]!="completed"]
    result={"schema":"geofathom-research-review-1","parent":parent_receipt(document),
            "facts":facts,"limitations":limitations,"suggested_questions":selection.next_questions,
            "qualification":"Selected facts are verified calculations, not causal or independently certified conclusions. Suggested questions are untested hypotheses."}
    result["review_sha256"]=canonical_hash(result)
    return result

def input_requirements(available):
    """Expose capability constraints explicitly, including gate metric names."""
    from .research_plan import catalog
    required={
      "terrain_summary":["dem"],"terrain_sensitivity":["dem"],"terrain_autocorrelation":["dem"],
      "terrain_morphology":["dem"],"hydrology_conditioning":["dem"],"hydrology_flow":["dem"],"hydrology_network":["dem"],
      "hydrology_diffusive_wave":["dem"],"distributed_runoff":["image","raster_multiband"],
      "hydrology_runoff_scenario":["dem"],"hydrology_hand":["dem"],
      "terrain_multiscale":["dem"],"terrain_uncertainty":["dem"],"hydrology_sensitivity":["dem"],
      "building_extraction":["image","building_models"],"building_terrain":["dem","image","building_models"],
      "building_statistics":["image","building_models"],"building_sensitivity":["image","building_models"],
      "building_reference_validation":["image","building_models","reference_layer"],
      "lidar_registration":["cloud","reference_cloud"],"lidar_covariance_change":["cloud","reference_cloud"],"lidar_stream_radius":["cloud"],
      "lidar_quality":["cloud"],"lidar_geometry":["cloud"],"lidar_canopy":["cloud","reference_cloud"],"lidar_surface_change":["cloud","reference_cloud"],
      "sar_coherence":["image","raster_multiband"],"hyperspectral_absorption":["image","raster_multiband"],"sensor_fusion":["image","raster_multiband"],"raster_kriging":["image","raster_multiband"],"spatial_error_model":["image","raster_multiband"],"raster_local_hotspots":["image","raster_continuous"],"raster_forecast":["image","raster_timeseries"],"raster_temporal_inference":["image","raster_timeseries"],
      "landscape_metrics":["image","raster_categorical"],"landcover_transition":["image","after_image","raster_categorical"],
      "landcover_agreement":["image","after_image","raster_categorical"],"raster_spatial_stat":["image","raster_continuous"],
      "raster_association":["image","raster_continuous"],"raster_trend":["image","raster_timeseries"],"raster_seasonal_break":["image","raster_timeseries"],
      "raster_variogram":["image","raster_continuous"],"raster_temporal_persistence":["image","raster_timeseries"],
      "terrain_optical_association":["image","dem","optical_config"],"landcover_classification":["image","after_image","optical_config","raster_categorical"],
      "optical_profile":["image","optical_config"],"optical_change":["image","after_image","optical_config"],
      "spectral_index":["image","spectral_full_image_confirmed"],
      "spectral_change":["image","after_image","spectral_full_image_confirmed","ndvi"],
      "network_topology":["network_layer"]}
    return {t["name"]:[x for x in required.get(t["name"],[]) if not available.get(x)] for t in catalog()}

def capabilities(context):
    return {"aoi":True,"image":bool(context.image_id),"dem":bool(context.dem_id and context.dem_meters_confirmed),
            "cloud":bool(context.cloud_id),"reference_cloud":bool(context.reference_cloud_id),
            "after_image":bool(context.after_image_id),"building_models":len(context.model_ids),
            "reference_layer":bool(context.reference_layer_id and context.reference_complete_confirmed),
            "network_layer":bool(context.network_layer_id and context.network_topology_confirmed),
            "spectral_full_image_confirmed":bool(context.spectral_bands and context.full_image_spectral_confirmed),
            "ndvi":bool(context.spectral_bands and context.spectral_bands.index=="ndvi"),
            **{"raster_"+mode:bool(context.raster_config and context.raster_config.mode==mode) for mode in ("categorical","continuous","timeseries","multiband")},
            "raster_band_count":len(context.raster_config.bands) if context.raster_config else 0,
            "optical_config":bool(context.optical_config),"optical_roles":sorted(context.optical_config.bands) if context.optical_config else [],
            "memory_mb":context.memory_mb}

def validate_capability(plan,available):
    missing=input_requirements(available)
    for step in plan.steps:
        if missing[step.tool]:
            raise ValueError("Unavailable tool inputs: "+step.tool+": "+", ".join(missing[step.tool]))
        if step.tool in ("optical_profile","optical_change","terrain_optical_association"):
            from .research_optical import ROLES
            if set(ROLES[step.params["index"]])-set(available["optical_roles"]):raise ValueError("Missing approved optical band roles.")
        if step.tool=="building_extraction":
            if step.params["strategy"]=="ensemble" and available["building_models"]<2:
                raise ValueError("Ensemble requires at least two approved models.")
            if step.params.get("model_index") is not None and step.params["model_index"]>=available["building_models"]:
                raise ValueError("Model index exceeds approved model choices.")



def safe_decisions(document):
    """Expose evaluated criteria only, without raw statements or file identities."""
    decisions=document.get("decisions")
    if not decisions:return None
    return {"hypotheses":[{"id":h["id"],"status":h["status"],
                           "criteria":[{k:v for k,v in c.items() if k!="output_sha256"} for c in h["criteria"]]}
                          for h in decisions["hypotheses"]],
            "model_selection":({"status":decisions["model_selection"]["status"],
                                "preferred_steps":decisions["model_selection"]["preferred_steps"],
                                "candidates":[{k:v for k,v in c.items() if k not in ("output_sha256","reason")} for c in decisions["model_selection"]["candidates"]],
                                "paired_recall":decisions["model_selection"].get("paired_recall",[]),
                                "spatial_block_recall":decisions["model_selection"].get("spatial_block_recall"),
                                "scope":decisions["model_selection"]["scope"]}
                               if decisions.get("model_selection") else None),
            "qualification":decisions["qualification"]}


def safe_optimization(document):
    """Expose only bounded derived observations and stop reasons to the LLM."""
    opt=document.get("optimization")
    if not opt:return None
    comparison=opt.get("comparison") or {}
    return {"stop_reason":opt["stop_reason"],"incumbent":opt["incumbent"],
            "reserved_trials":opt["reserved_trials"],"trial_budget":opt["trial_budget"],
            "reserved_model_passes":opt["reserved_model_passes"],"model_pass_budget":opt["model_pass_budget"],
            "pareto_steps":opt["pareto_steps"],"objective_history":opt["objective_history"],
            "spatial_block_recall":comparison.get("spatial_block_recall"),
            "candidates":[{k:v for k,v in c.items() if k not in ("output_sha256","reason")}
                          for c in comparison.get("candidates",[])],
            "qualification":opt["qualification"]}
