"""Operator-local multi-model AOI runner with real, resumable expert receipts.

Uses the already installed model environments. No hidden training, download,
reference access, production promotion or silent model fallback.
"""
import argparse,json,sys,subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import rasterio
from PIL import Image
from imagery.store import file_sha256
from scripts.building_urban_audit import ground_sampling
from scripts.building_urban_upgrade import atomic_json,hashes
from scripts.building_multiregion import MODELS,conda_command,reference_identity,find_weights
from scripts.building_expert_study import manifest
from vision.building_study_cache import sealed,read_sealed
from vision.building_experts import EXPERTS,layout,tile_rgb,place,deduplicate
from vision.building_candidate_pool import from_ids,validate_pool
from vision.building_unified_recovery import recover,attach_learner,fixed_select
from vision.building_geo_export import export_footprints
from vision.building_aoi_research import load_aoi

LEGACY={"unibuild":"fast","pix2poly":"precision","sampolybuild":"sam"}
NATIVE="native-dino"


def read_source(source):
    with rasterio.open(source) as src:
        if not src.crs or src.transform.is_identity or src.count<3 or any(d!="uint8" for d in src.dtypes[:3]):
            raise ValueError("Require aligned georeferenced uint8 RGB")
        if src.width*src.height>1_048_576:raise ValueError("Unified in-memory AOI exceeds 1M pixels; use existing streaming workflow for large scenes")
        data=src.read([1,2,3],masked=True);valid=~np.ma.getmaskarray(data).any(0)
        if not valid.any():raise ValueError("No observed source pixels")
        gsd=ground_sampling(src)
    return np.moveaxis(np.where(valid[None],data.data,0),0,-1),valid,gsd


def prepare(directory,model,rgb,valid,source_sha,gsd,*,size=None,stride=None):
    spec=EXPERTS[model];size=size or spec["tile"];stride=stride or spec["stride"]
    if not 64<=size<=1024 or not 0<stride<=size:raise ValueError("Invalid expert grid")
    if "gsd_range" in spec:
        lo,hi=spec["gsd_range"]
        if None in gsd or min(gsd)<lo or max(gsd)>hi:raise ValueError("Actual native sensor GSD outside expert domain")
    tiles=layout(valid.shape,size,stride)
    if len(tiles)>512:raise ValueError("AOI tile budget exceeded")
    extent=[0,0,*valid.shape]
    if directory.exists():
        m=manifest(directory,model)
        if (m.get("source_sha256")!=source_sha or m["tile_size"]!=size or m["stride"]!=stride
                or [tuple(t["tile"]) for t in m["tiles"]]!=tiles
                or any(t["source"]!=source_sha or t["extent"]!=extent or t["core"]!=extent for t in m["tiles"])):
            raise ValueError("Existing AOI expert input differs")
        return m
    directory.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".aoi-tiles-",dir=directory.parent) as temp:
        stage=Path(temp)/"input";stage.mkdir();(stage/"images").mkdir()
        records=[]
        for i,t in enumerate(tiles,1):
            name="tile-%06d.png"%i
            path=stage/"images"/name
            Image.fromarray(tile_rgb(rgb,valid,t,size)).save(path)
            records.append({"tile_id":i,"file":name,"sample":"aoi","source":source_sha,
                "extent":extent,"core":extent,"tile":list(t),"image_sha256":file_sha256(path)})
        m=sealed({"schema":"building-expert-input","model":model,"dataset":"operator-local-no-labels",
            "plan":source_sha,"source_sha256":source_sha,"halo":0,"suite":False,
            "tile_size":size,"stride":stride,"tiles":records})
        atomic_json(stage/"inputs.json",m);stage.replace(directory)
    return m


def cached_pool(directory,m,valid):
    c=read_sealed(directory/"completed.json");ident=c["identity"]
    if c["input"]!=m["sha256"] or c["tiles"]!=len(m["tiles"]) or ident["model"]!=m["model"] or ident["input"]!=m["sha256"]:
        raise ValueError("AOI expert completion differs")
    pool=[]
    for t in m["tiles"]:
        r=read_sealed(directory/"predictions"/("%06d.json"%t["tile_id"]))
        if r["identity"]!=ident or r["tile"]!=t:raise ValueError("AOI expert tile receipt differs")
        validate_pool(r["candidates"],(m["tile_size"],m["tile_size"]))
        pool.extend(place(r["candidates"],t["tile"],valid,m["model"]))
    return deduplicate(pool,valid.shape),ident


def run_expert(a,name,cfg,rgb,valid,gsd,source_sha):
    directory=a.work/"experts"/name
    m=prepare(directory,name,rgb,valid,source_sha,gsd,size=cfg.get("tile_size"),stride=cfg.get("stride"))
    # Complete verified outputs can be fused without reloading weights.
    if (directory/"completed.json").is_file():
        pool,ident=cached_pool(directory,m,valid)
        if cfg.get("checkpoint_sha256") and ident["checkpoint_sha256"]!=cfg["checkpoint_sha256"]:
            raise ValueError("Existing expert weight differs")
        if cfg.get("scales") and ident.get("scales")!=cfg["scales"]:raise ValueError("Existing expert scale differs")
        if cfg.get("revision") and ident.get("upstream_revision")!=cfg["revision"]:raise ValueError("Existing expert revision differs")
        if cfg.get("auxiliary"):
            expected={k:file_sha256(Path(v).resolve()) for k,v in cfg["auxiliary"].items()}
            if ident.get("auxiliary")!=expected:raise ValueError("Existing auxiliary checkpoint differs")
        return pool,ident
    if not a.authorized:raise ValueError("Missing completed inference; explicit --authorized required")
    for key in ("environment","checkpoint","checkpoint_sha256","upstream","revision"):
        if not cfg.get(key):raise ValueError("Missing reviewed runtime field: "+key)
    weight=Path(cfg["checkpoint"]).resolve()
    if not weight.is_file() or file_sha256(weight)!=cfg["checkpoint_sha256"]:
        raise ValueError("Missing or changed checkpoint")
    cmd=[str(ROOT/"scripts/building_expert_study.py"),"capture","--workspace",str(directory.parent),
         "--model",name,"--checkpoint",str(weight),"--checkpoint-sha256",cfg["checkpoint_sha256"],
         "--upstream",str(Path(cfg["upstream"]).resolve()),"--upstream-revision",cfg["revision"],
         "--device","cuda","--authorized"]
    for k,flag in (("predictions","--predictions"),("proposals_workspace","--proposals-workspace")):
        if cfg.get(k):cmd.extend([flag,str(Path(cfg[k]).resolve())])
    if cfg.get("auxiliary"):cmd.extend(["--auxiliary",*[k+"="+str(Path(v).resolve()) for k,v in cfg["auxiliary"].items()]])
    if cfg.get("scales"):cmd.extend(["--scales",*map(str,cfg["scales"])])
    subprocess.run(conda_command(cfg["environment"],cmd),check=True,cwd=ROOT)
    return cached_pool(directory,m,valid)


def legacy(a,name,valid):
    mode=LEGACY[name];dest=a.work/"legacy"/name
    if not (dest/"manifest.json").is_file():
        if not a.authorized:raise ValueError("Missing legacy inference receipt")
        identity,_=reference_identity(a.study,name)
        _,upstream,env=MODELS[name]
        checkpoint=find_weights(a.data,identity["checkpoint_sha256"])
        cmd=[str(ROOT/"scripts/building_aoi.py"),"--mode",mode,"--source",str(a.source),
            "--upstream",str(a.data/"upstream"/upstream),"--checkpoint",str(checkpoint),
            "--output",str(dest),"--device","cuda","--authorized"]
        if mode=="sam":cmd.extend(["--verified-checkpoint-sha256",identity["checkpoint_sha256"]])
        subprocess.run(conda_command(env,cmd),cwd=ROOT,check=True)
    receipt,ids,observed,q=load_aoi(dest,a.source,mode)
    expected,_=reference_identity(a.study,name)
    if receipt["model"]!=expected or not np.array_equal(observed,valid):
        raise ValueError("Legacy AOI checkpoint or observation differs")
    family={"fast":"semantic","precision":"pix","sam":"sam"}[mode]
    return from_ids(ids,family,"aoi-"+name),q,receipt


def native_dino(a,rgb,valid,source_sha):
    from scripts.building_four_model_study import load_native_experiment
    from vision.building_dense_recovery import dense_pool
    from vision.building_native_experiment import full_fields
    from vision.building_upgrade_cache import PredictionCache
    from scipy.special import expit
    # Load only reviewed local weights; no claims of independent geography for arbitrary AOI.
    a.native_device="cuda"
    if not a.native_checkpoint or not a.native_backbone:raise ValueError("Native DINO checkpoint and backbone required")
    net=load_native_experiment(a,[])
    key={"schema":"unified-aoi-native-fields","source":source_sha,"model":a.native_identity}
    cache=PredictionCache(a.work/"native-dino")
    saved=cache.get(key)
    if saved is None:
        if not a.authorized:raise ValueError("Missing native DINO inference cache")
        raw=full_fields(net,np.moveaxis(rgb,-1,0),a.native_identity["tile_size"],a.native_identity["halo"],"cuda")
        values=np.concatenate([raw,valid[None].astype(np.float32)])
        cache.put(key,values,{"native_grid":True})
    else:values=saved[0]
    if values.shape!=(11,*valid.shape) or not np.array_equal(values[10],valid):raise ValueError("Native DINO AOI cache support differs")
    return dense_pool(values[:10],valid,a.native_identity["tile_size"]),expit(values[0]),expit(values[1]),a.native_identity


def run(a):
    if a.output.exists():raise ValueError("Choose a fresh AOI output")
    source_sha=file_sha256(a.source)
    rgb,valid,gsd=read_source(a.source)
    if file_sha256(a.source)!=source_sha:raise ValueError("Source changed while reading")
    runtime_sha=file_sha256(a.runtime) if a.runtime else None
    runtime=json.loads(a.runtime.read_text(encoding="utf-8-sig")) if a.runtime else {}
    requested=a.models
    if len(set(requested))!=len(requested):raise ValueError("Duplicate model")
    if a.geometry in ("oblique-ground","relief-ground") and "loft" not in requested:raise ValueError("Ground footprint mode requires LOFT")
    if a.geometry=="observed" and "unibuild" not in requested:raise ValueError("Observed fusion requires real semantic evidence")
    # Dependent detector chain is always executed in dependency order.
    if "roipoly" in requested and "polyrcnn" not in requested:raise ValueError("RoIPoly requires PolyR-CNN")
    ordered=[k for k in (*LEGACY,NATIVE,*EXPERTS) if k in requested and k!="roipoly"]
    if "roipoly" in requested:ordered.insert(ordered.index("polyrcnn")+1,"roipoly")
    pools=[];receipts={};blocked={};q=None;secondary=None;boundary=None
    for name in ordered:
        try:
            if name in LEGACY:
                p,prob,receipt=legacy(a,name,valid)
                if prob is not None:q=np.where(valid,prob,0)
            elif name==NATIVE:
                p,secondary,boundary,receipt=native_dino(a,rgb,valid,source_sha)
            else:
                p,receipt=run_expert(a,name,runtime.get(name,{}),rgb,valid,gsd,source_sha)
            pools.extend(p);receipts[name]=receipt
        except (ValueError,RuntimeError,OSError,KeyError,subprocess.CalledProcessError) as exc:
            blocked[name]=str(exc)
        print(json.dumps({"model":name,"available":name in receipts,"blocked":blocked.get(name)}),flush=True)
    if blocked:
        # Persist truthful blockers without claiming an all-model run.
        a.work.mkdir(parents=True,exist_ok=True)
        report=sealed({"schema":"unified-aoi-blockers","source":source_sha,"requested":requested,"blocked":blocked,
            "completed":list(receipts),"qualified":False})
        atomic_json(a.work/("blocked-"+report["sha256"]+".json"),report)
        if not a.allow_partial:raise ValueError("Requested expert set incomplete; completed caches retained: "+str(blocked))
    if not receipts:raise ValueError("No real inference outputs available")
    if q is None:
        if a.geometry=="observed":raise ValueError("Missing native semantic probability")
        q=np.zeros(valid.shape,np.float32)
    if file_sha256(a.source)!=source_sha:raise ValueError("Source changed during inference")
    if a.runtime and file_sha256(a.runtime)!=runtime_sha:raise ValueError("Reviewed runtime changed during inference")
    learner_trace=None
    if a.proposal_checkpoint:
        if a.geometry!="observed":raise ValueError("Roof quality learner cannot score ground-footprint mode")
        from vision.building_proposal_correction import load_reviewed
        net,trained,admitted=load_reviewed(a.proposal_checkpoint,receipts,[],"cuda")
        pools,learner_trace=attach_learner(pools,net,admitted,rgb,valid,"cuda")
    if a.geometry=="relief-ground":
        from vision.building_relief_recovery import relief_ground
        if a.height_raster is None or a.view_azimuth is None or a.view_zenith is None:
            raise ValueError("Measured aligned height and local sensor view geometry required")
        height_sha=file_sha256(a.height_raster)
        with rasterio.open(a.source) as src,rasterio.open(a.height_raster) as hs:
            if not src.crs.is_projected or hs.count!=1 or (hs.shape,hs.transform,hs.crs)!=(src.shape,src.transform,src.crs):
                raise ValueError("Height raster must match projected ground image grid")
            heights=hs.read(1,masked=True)
            ids,stages,trace=relief_ground(pools,rgb,valid,heights.data,~np.ma.getmaskarray(heights),
                src.transform,src.crs.linear_units_factor[1],a.view_azimuth,a.view_zenith)
        if file_sha256(a.height_raster)!=height_sha:raise ValueError("Measured height raster changed")
        trace.update(height_sha256=height_sha,view_azimuth_grid_deg=a.view_azimuth,view_zenith_deg=a.view_zenith)
    else:
        ids,stages,trace=recover(pools,rgb,valid,q,geometry=a.geometry,gsd=gsd,secondary=secondary,boundary=boundary)
    if learner_trace is not None:
        ids,selection=fixed_select(stages[next(reversed(stages))],rgb,q,valid,learned=True)
        trace.update(selection=selection,learner=learner_trace,learner_sha256=trained["checkpoint_sha256"])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix=".unified-aoi-",dir=a.output.parent) as temp:
        stage=Path(temp)/"result";stage.mkdir()
        geo=export_footprints(stage,ids,valid,a.source,probability=q if a.geometry=="observed" else None)
        artifacts={p.name:file_sha256(p) for p in stage.iterdir()}
        report=sealed({"schema":"building-unified-aoi","source_sha256":source_sha,"shape":list(valid.shape),
            "requested":requested,"completed":list(receipts),"blocked":blocked,"model_receipts":receipts,
            "stage_candidates":{k:len(v) for k,v in stages.items()},"geometry_definition":trace["geometry"],
            "geometry":geo,"recovery":trace,"artifacts":artifacts,"qualified":False,"runtime_sha256":runtime_sha,
            "mode":"unified","model":{"name":" + ".join(receipts)},"valid_pixels":int(valid.sum()),
            "unknown_pixels":int((~valid).sum()),"qualification":"operator_local_candidate_not_independent_accuracy",
            "model_promoted":False,"reference_labels_used":False,
            "implementation":hashes(("vision/building_unified_recovery.py","vision/building_dense_recovery.py","vision/building_native_recovery.py"))})
        atomic_json(stage/"manifest.json",report)
        stage.replace(a.output)
    print(json.dumps({"output":str(a.output),"features":geo["features"],"completed":list(receipts),"blocked":blocked},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--runtime",type=Path)
    p.add_argument("--study",type=Path,default=ROOT/"data/building-qualification-20261128-144423")
    p.add_argument("--data",type=Path,default=ROOT/"data")
    p.add_argument("--models",nargs="+",choices=(*LEGACY,NATIVE,*EXPERTS),default=["unibuild","pix2poly","sampolybuild","sam3","hisup","polyworld"])
    p.add_argument("--geometry",choices=("observed","oblique-ground","relief-ground"),default="observed")
    p.add_argument("--height-raster",type=Path,help="Measured height above ground in metres on apparent roof grid")
    p.add_argument("--view-azimuth",type=float,help="Grid north clockwise toward sensor")
    p.add_argument("--view-zenith",type=float,help="Measured view angle from vertical")
    p.add_argument("--proposal-checkpoint",type=Path)
    p.add_argument("--native-checkpoint",type=Path,default=ROOT/"data/native-instance-training")
    p.add_argument("--native-backbone",type=Path,default=ROOT/"data/backbones/dinov3-vits16")
    p.add_argument("--authorized",action="store_true")
    p.add_argument("--allow-partial",action="store_true")
    a=p.parse_args()
    for k in ("source","work","output","runtime","study","data","native_checkpoint","native_backbone","proposal_checkpoint","height_raster"):
        if getattr(a,k) is not None:setattr(a,k,getattr(a,k).resolve())
    with rasterio.open(a.source) as src: large=src.width*src.height>1_048_576
    if large:
        from scripts.building_unified_stream import run_stream
        run_stream(a)
    else:run(a)
