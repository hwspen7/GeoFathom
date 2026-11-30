"""Operator-configured unified building jobs; no user-provided execution paths.

The ordinary ONNX route remains unchanged. This explicitly enabled route
uses the same local multi-expert CLI and the existing job/accelerator leases.
"""
import json,os,subprocess,time
from pathlib import Path
from tempfile import TemporaryDirectory
from pydantic import BaseModel,ConfigDict,Field
from imagery.store import file_sha256
from vision.building_study_cache import read_sealed
from vision.building_experts import EXPERTS

ROOT=Path(__file__).resolve().parents[1]
ALLOWED={"unibuild","pix2poly","sampolybuild","native-dino",*EXPERTS}


class UnifiedRequest(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)
    image_id:str=Field(min_length=1,max_length=100)


def profile():
    p=os.getenv("GEOFATHOM_BUILDING_UNIFIED_PROFILE")
    if not p:raise ValueError("Unified inference is not enabled by the local operator")
    path=Path(p).resolve()
    if not path.is_file() or path.stat().st_size>65536:raise ValueError("Invalid local unified profile")
    sha=file_sha256(path)
    cfg=json.loads(path.read_text(encoding="utf-8-sig"))
    if (cfg.get("schema")!="building-unified-operator-profile" or cfg.get("authorized") is not True
            or set(cfg)-{"schema","authorized","models","runtime","study","data","native_checkpoint","native_backbone","proposal_checkpoint","environment","timeout_seconds","runtime_sha256"}):
        raise ValueError("Unified profile requires explicit local review")
    models=cfg.get("models")
    if not isinstance(models,list) or not models or any(not isinstance(x,str) or x not in ALLOWED for x in models) or len(models)!=len(set(models)) or "unibuild" not in models:
        raise ValueError("Invalid reviewed model set")
    if "roipoly" in models and "polyrcnn" not in models:raise ValueError("RoIPoly requires PolyR-CNN")
    env=cfg.get("environment","geofathom-dino")
    if not isinstance(env,str) or not env or any(not(c.isalnum() or c in "_-.") for c in env):raise ValueError("Invalid reviewed environment")
    seconds=cfg.get("timeout_seconds",7200)
    if type(seconds)!=int or not 60<=seconds<=86400:raise ValueError("Invalid unified wall-time budget")
    paths={}
    for key in ("runtime","study","data","native_checkpoint","native_backbone","proposal_checkpoint"):
        if key in cfg:
            val=cfg[key]
            if not isinstance(val,str) or not val:raise ValueError("Invalid reviewed path")
            f=Path(val)
            paths[key]=(f if f.is_absolute() else ROOT/f).resolve()
    if "runtime" not in paths or not paths["runtime"].is_file() or file_sha256(paths["runtime"])!=cfg.get("runtime_sha256"):
        raise ValueError("Reviewed runtime manifest checksum differs")
    if file_sha256(path)!=sha:raise ValueError("Profile changed during read")
    return cfg,paths,sha


def validate(payload):
    request=UnifiedRequest.model_validate(payload)
    _,_,sha=profile()
    return {"image_id":request.image_id,"profile_sha256":sha,"full_resolution":True}


def stop_tree(proc,known):
    """Reap observed descendants on cancellation/failure, including conda."""
    import psutil
    try:
        parent=psutil.Process(proc.pid)
        known.update({p.pid:p for p in parent.children(recursive=True)})
    except psutil.NoSuchProcess:pass
    if proc.poll() is None:
        try:proc.terminate()
        except OSError:pass
    for p in known.values():
        try:p.terminate()
        except psutil.Error:pass
    _,alive=psutil.wait_procs(list(known.values()),timeout=3)
    for p in alive:
        try:p.kill()
        except psutil.Error:pass
    if proc.poll() is None:
        try:proc.kill()
        except OSError:pass
    proc.wait(timeout=10)


def execute(source,payload,output,progress,cancelled):
    import psutil
    from storage.snapshots import copy_verified
    cfg,paths,sha=profile()
    if payload["profile_sha256"]!=sha:raise ValueError("Reviewed profile changed since submission")
    source=Path(source);output=Path(output)
    source_sha=file_sha256(source)
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise ValueError("Unified job output already exists")
    with TemporaryDirectory(prefix="."+output.name+"-",dir=output.parent) as temporary:
        temp=Path(temporary);runtime=temp/"runtime.json"
        if copy_verified(paths["runtime"],runtime)!=cfg["runtime_sha256"]:raise ValueError("Runtime changed during snapshot")
        from scripts.building_multiregion import conda_command
        arguments=["-u",
                 str(ROOT/"scripts/building_unified_aoi.py"),"--source",str(source),"--work",str(temp/"cache"),
                 "--output",str(temp/"result"),"--runtime",str(runtime),"--models",*cfg["models"],"--authorized"]
        for key in ("study","data","native_checkpoint","native_backbone","proposal_checkpoint"):
            if key in paths:arguments.extend(["--"+key.replace("_","-"),str(paths[key])])
        command=conda_command(cfg.get("environment","geofathom-dino"),arguments)
        cancelled()
        known={};start=time.monotonic()
        with (temp/"execution.log").open("wb") as log:
            process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,shell=False)
            try:
                while process.poll() is None:
                    cancelled()
                    progress(.05) # actual state; no fabricated per-model percentage
                    if time.monotonic()-start>cfg.get("timeout_seconds",7200):raise RuntimeError("Unified inference wall-time exceeded")
                    if (temp/"execution.log").stat().st_size>64*1024**2:raise RuntimeError("Unified inference log budget exceeded")
                    try:known.update({p.pid:p for p in psutil.Process(process.pid).children(recursive=True)})
                    except psutil.NoSuchProcess:pass
                    time.sleep(.25)
                if process.returncode:
                    raise RuntimeError("Unified inference failed; check the reviewed local model environments and weights")
            finally:
                if process.poll() is None or process.returncode:stop_tree(process,known)
        cancelled()
        result=temp/"result";m=read_sealed(result/"manifest.json")
        if (m["source_sha256"]!=source_sha or m["requested"]!=cfg["models"] or set(m["completed"])!=set(cfg["models"])
                or m.get("blocked") or m.get("blocked_windows") or m.get("qualified") is not False):
            raise ValueError("Unified result provenance or model coverage differs")
        artifacts={}
        permitted={"manifest.json","instances.tif","mask.tif","probability.tif","footprints.geojson","footprints-native.json","building_geometry.csv"}
        for name,digest in m["artifacts"].items():
            path=result/name
            if name not in permitted or path.is_symlink() or not path.is_file() or file_sha256(path)!=digest:
                raise ValueError("Unified artifact integrity differs")
            artifacts[name]={"sha256":digest,"size_bytes":path.stat().st_size}
        artifacts["manifest.json"]={"sha256":file_sha256(result/"manifest.json"),"size_bytes":(result/"manifest.json").stat().st_size}
        if not {"footprints.geojson","instances.tif","mask.tif"}.issubset(artifacts):
            raise ValueError("Missing unified output artifacts")
        cancelled();result.replace(output);progress(.99)
    return {"kind":"building_unified","features":m["geometry"]["features"],"completed_models":m["completed"],
            "source_sha256":source_sha,"receipt_sha256":m["sha256"],"profile_sha256":sha,"qualified":False,
            "artifacts":artifacts}
