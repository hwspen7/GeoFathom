"""Focused cache-only quality selection study; no giant network training.

Fit on geographically disjoint training chips, choose one fixed operating
policy on Chicago, and evaluate it unchanged on the frozen development suite.
The previous successful report remains the comparator. No model promotion.
"""
import argparse,json,sys
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import rasterio
from imagery.store import file_sha256
from vision.building_dataset import load_dataset
from vision.building_native_experiment import read_row
from vision.building_study_cache import sealed,read_sealed,open_workspace
from vision.building_candidate_pool import oracle,validate_pool
from vision.building_quality_selection import (FAMILIES,FEATURES,SCHEMA,prepare,consensus,
    features,labels,fit,quality_scores,select,feasible_diagnostic)
from vision.building_native_recovery import summarize
from vision.building_experts import independent_prediction,layout,place,deduplicate
from scripts.building_urban_upgrade import atomic_json,roi_slice,raster_window
from scripts.building_expert_study import frozen,manifest
from scripts.building_four_model_study import original_pool,clipped_pool
from vision.building_urban_metrics import urban_score

CONTRACT=("checkpoint_sha256","upstream_revision","implementation","auxiliary","scales","tile_size","stride")
MODULE=ROOT/"vision/building_quality_selection.py"


def aggregate(records):
    out={}
    if not records:raise ValueError("No evaluated samples")
    keys=set(records[0]["actual"])
    if any(set(r["actual"])!=keys for r in records):raise ValueError("Inconsistent recipes")
    for k in sorted(keys):
        out[k]={}
        for t in ("0.5","0.75","0.9"):
            tp,fp,fn=(sum(r["actual"][k][t][n] for r in records) for n in ("tp","fp","fn"))
            out[k][t]={"tp":tp,"fp":fp,"fn":fn,"precision":tp/(tp+fp) if tp+fp else None,
                "recall":tp/(tp+fn) if tp+fn else None,"f1":2*tp/(2*tp+fp+fn) if tp+fp+fn else None}
    return out


def training_indices(rows,count):
    """Cycle geographic regions and distinct acquisition groups first."""
    rng=np.random.default_rng(731)
    groups=defaultdict(lambda:defaultdict(list))
    for i,r in enumerate(rows):
        if r["split"]=="train":groups[r["region"]][r["group"]].append(i)
    if len(groups)<2:raise ValueError("Require two training regions")
    queues={}
    for region,by_group in sorted(groups.items()):
        items=list(by_group.values())
        for ix in items:rng.shuffle(ix)
        order=[]
        while any(items):
            for i in rng.permutation(len(items)):
                if items[i]:order.append(items[i].pop())
        queues[region]=iter(order)
    out=[]
    while len(out)<count and queues:
        for r in list(sorted(queues)):
            try:out.append(next(queues[r]))
            except StopIteration:del queues[r]
            if len(out)==count:break
    return out


def load_captures(a,ds,rows):
    out={}
    for name in FAMILIES:
        p=a.work/("training-"+name)
        m=read_sealed(p/"identity.json");c=read_sealed(p/"completed.json")
        ident=m["identity"]
        if (c["workspace"]!=m["sha256"] or c["identity"]!=ident or c["samples"]!=len(rows)
                or ident["input"]!=ds["fingerprint"] or ident["model"]!=name):
            raise ValueError("Training cache scope differs: "+name)
        out[name]=(p,m["sha256"],ident)
    return out


def read_chip(rows,i,captures):
    r=rows[i];rgb,truth=read_row(r)
    rgb=np.moveaxis(rgb,0,-1).astype(np.uint8);valid=np.ones(truth.shape,bool);pool=[]
    for name,(p,sha,ident) in captures.items():
        c=read_sealed(p/("%06d.json"%i))
        if c["workspace"]!=sha or c["id"]!=r["id"] or c["image"]!=r["image_sha256"] or any(v["family"]!=name for v in c["candidates"]):
            raise ValueError("Candidate receipt differs: "+r["id"])
        pool.extend(c["candidates"])
    raw=prepare(pool,valid);added=consensus(raw,valid)
    return raw+added,len(raw),rgb,truth,valid


def train(a):
    ds=load_dataset(a.training_dataset)
    rows=[r for r in ds["samples"] if r["split"] in ("train","validation")]
    ix=training_indices(rows,a.training_chips)
    val=[i for i,r in enumerate(rows) if r["split"]=="validation"]
    if not val or not ix:raise ValueError("Missing training or validation")
    for field in ("region","group","image_sha256"):
        if {rows[i][field] for i in ix}&{rows[i][field] for i in val}:raise ValueError("Training/validation overlap: "+field)
    captures=load_captures(a,ds,rows)
    identity={"schema":SCHEMA,"dataset":ds["fingerprint"],"captures":{k:v[1] for k,v in captures.items()},
        "training_indices":ix,"features":list(FEATURES),"feature_sha256":file_sha256(MODULE),
        "driver_sha256":file_sha256(Path(__file__)),"seed":731}
    cache,digest=open_workspace(a.destination/"feature-cache",identity,True)
    xs=[];ys=[];groups=[]
    for n,i in enumerate(ix,1):
        row=rows[i];path=cache/("%06d.json"%i)
        if path.exists():record=read_sealed(path)
        else:
            p,_,rgb,truth,valid=read_chip(rows,i,captures)
            x=features(p,rgb,valid);target=np.asarray([q for q,j in labels(p,truth,valid)])
            # Sample uniformly across the real eligible population, not based
            # on target quality; preserve prevalence and cap per-chip memory.
            eligible=np.flatnonzero(target>=0)
            if len(eligible)>1024:
                eligible=np.sort(np.random.default_rng(731+i).choice(eligible,1024,replace=False))
            record=sealed({"workspace":digest,"id":row["id"],"source":row["image_sha256"],
                "x":x[eligible].tolist(),"y":target[eligible].tolist()})
            atomic_json(path,record)
        if record["workspace"]!=digest or record["id"]!=row["id"] or record["source"]!=row["image_sha256"]:raise ValueError("Feature cache identity differs")
        x=np.asarray(record["x"],np.float32).reshape(-1,len(FEATURES));y=np.asarray(record["y"],float)
        if len(x)!=len(y):raise ValueError("Feature/target rows differ")
        if len(x):xs.append(x);ys.append(y);groups.extend([row["region"]+"/"+row["group"]]*len(y))
        print(json.dumps({"feature_chips":n,"total":len(ix),"rows":len(y)}),flush=True)
    heads=fit(np.concatenate(xs),np.concatenate(ys),groups)
    policies=[{"mode":mode,"threshold":t,"touching":touch}
              for mode in ("sam3_raw","all_raw","all_consensus")
              for t in (.20,.30,.40,.50)
              for touch in (False,True)]
    def name(p):return p["mode"]+"@"+str(p["threshold"])+("@touch" if p["touching"] else "@strict")
    records=[]
    for i in val:
        row=rows[i];p,n,rgb,truth,valid=read_chip(rows,i,captures)
        x=features(p,rgb,valid);scores=quality_scores(heads,x)
        actual={"sam3_original":summarize(independent_prediction([c for c in p[:n] if c["family"]=="sam3"],valid)[0],truth,valid)}
        for policy in policies:
            if not policy["touching"]:continue
            ids,_,strict=predict(p,n,scores,valid,policy,return_strict=True)
            actual[name(policy)]=summarize(ids,truth,valid)
            actual[name({**policy,"touching":False})]=summarize(strict,truth,valid)
        ceilings={k:oracle(v,truth,valid,(1.,1.),core_area_m2=0)[0]["thresholds"] for k,v in (("raw",p[:n]),("consensus",p))}
        records.append({"id":row["id"],"actual":actual,"oracle":ceilings,"raw_count":n,"consensus_count":len(p),"label_assisted_feasible75":feasible_diagnostic(p,truth,valid)})
        print(json.dumps({"validation_chip":row["id"],"raw":n,"consensus":len(p)-n}),flush=True)
    total=aggregate(records)
    comparator=total["sam3_original"]
    prior=read_sealed(a.diagnostic)
    if (prior["schema"]!="native-recovery-diagnostic" or prior["dataset"]!=ds["fingerprint"]
            or {v["model"]:v for v in prior["captures"]}!={k:v[2] for k,v in captures.items()}):
        raise ValueError("Prior Chicago diagnostic does not match original captures")
    for t in ("0.5","0.75","0.9"):
        if any(comparator[t][k]!=prior["aggregate"]["sam3"][t][k] for k in ("tp","fp","fn")):
            raise ValueError("Replayed SAM3 baseline differs from diagnostic")
    def rank(policy):
        m=total[name(policy)]
        return (m["0.75"]["f1"],m["0.5"]["f1"],m["0.9"]["f1"],not policy["touching"])
    eligible=[p for p in policies if total[name(p)]["0.5"]["f1"]>=comparator["0.5"]["f1"]]
    chosen=max(eligible or policies,key=rank)
    chosen_name=name(chosen)
    improved=bool(eligible and total[chosen_name]["0.75"]["f1"]>comparator["0.75"]["f1"])
    report=sealed({"schema":SCHEMA+"-validation","dataset":ds["fingerprint"],"identity":identity,
        "training_chips":len(ix),"training_examples":len(groups),"aggregate":total,"selected":chosen_name,
        "validation_improved":improved,"prior_diagnostic":prior["sha256"],"samples":records,"test_evaluated":False,"qualified":False})
    atomic_json(a.destination/"validation.json",report)
    model=sealed({"schema":SCHEMA,"features":list(FEATURES),"feature_sha256":file_sha256(MODULE),"heads":heads,
        "policy":chosen,"validation_report":report["sha256"],"validation_improved":improved,
        "captures":{k:v[2] for k,v in captures.items()},"seen_regions":sorted({rows[i]["region"] for i in ix+val}),
        "seen_groups":sorted({rows[i]["group"] for i in ix+val}),"seen_images":sorted({rows[i]["image_sha256"] for i in ix+val}),
        "qualified":False,"model_promoted":False})
    atomic_json(a.destination/"selector.json",model)
    print(json.dumps({"selected":chosen_name,"validation_improved":improved,"sam3":comparator,
        "selected_metrics":total[chosen_name]},indent=2),flush=True)


def predict(p,n,scores,valid,policy,*,return_strict=False):
    mode=policy["mode"]
    if mode not in ("sam3_raw","all_raw","all_consensus"):raise ValueError("Invalid locked recipe")
    indices=[i for i,c in enumerate(p) if (mode=="all_consensus" or i<n) and (mode!="sam3_raw" or c["family"]=="sam3")]
    return select([p[i] for i in indices],scores[indices],valid,policy["threshold"],touching=policy["touching"],return_strict=return_strict)


def load_model(a,identities,rows):
    m=read_sealed(a.destination/"selector.json");v=read_sealed(a.destination/"validation.json")
    if m["schema"]!=SCHEMA or m["features"]!=list(FEATURES) or m["feature_sha256"]!=file_sha256(MODULE) or m["validation_report"]!=v["sha256"]:
        raise ValueError("Selection model or validation receipt differs")
    if set(m["captures"])!=set(identities):raise ValueError("Model family coverage differs")
    for k in identities:
        if any(m["captures"][k].get(f)!=identities[k].get(f) for f in CONTRACT):raise ValueError("Expert identity differs: "+k)
    for r in rows:
        if r["region"] in m["seen_regions"] or r["group"] in m["seen_groups"] or r["image_sha256"] in m["seen_images"]:
            raise ValueError("Frozen geography overlaps model development")
    return m


def score(a):
    ds,rows,plan=frozen(a)
    baseline=read_sealed(a.baseline_report);previous=read_sealed(a.previous)
    if (previous["schema"]!="frozen-native-recovery-comparison" or previous["dataset"]!=ds["fingerprint"]
        or previous["plan"]!=plan["sha256"] or previous["historical"]!=baseline["sha256"] or previous["test_evaluated"] is not False):
        raise ValueError("Previous evaluation contract differs")
    prior={r["sample"]:r for r in previous["samples"]}
    if set(prior)!={r["id"] for r in rows}:raise ValueError("Prior scene coverage differs")
    experts={}
    for k in FAMILIES:
        directory=a.workspace/k;m=manifest(directory,k);c=read_sealed(directory/"completed.json")
        if (m["dataset"]!=ds["fingerprint"] or m["plan"]!=plan["sha256"] or m["halo"]!=a.halo or not m["suite"]
            or c["tiles"]!=len(m["tiles"]) or c["input"]!=m["sha256"] or c["identity"]!=previous["experts"][k]):
            raise ValueError("Prior frozen expert receipt differs")
        experts[k]=(directory,m,c["identity"])
    model=load_model(a,{k:v[2] for k,v in experts.items()},rows)
    native=None
    if a.native_checkpoint:
        from scripts.building_four_model_study import load_native_experiment
        native=load_native_experiment(a,rows)
    records=[];area=ds["definition"]["provenance"]["core_area_m2"]
    for row,rgb,valid,gsd,extent,core,q,old,receipts in original_pool(a,ds,rows,plan,baseline=baseline):
        pool=[]
        for k,(d,m,identity) in experts.items():
            tiles=[t for t in m["tiles"] if t["sample"]==row["id"]]
            if [tuple(t["tile"]) for t in tiles]!=layout(valid.shape,m["tile_size"],m["stride"]):raise ValueError("Frozen tile coverage differs")
            p=[]
            for t in tiles:
                if t["source"]!=row["image_sha256"] or t["extent"]!=extent or t["core"]!=core:raise ValueError("Tile scope differs")
                rec=read_sealed(d/"predictions"/("%06d.json"%t["tile_id"]))
                if rec["tile"]!=t or rec["identity"]!=identity:raise ValueError("Prediction identity differs")
                validate_pool(rec["candidates"],(m["tile_size"],m["tile_size"]))
                p.extend(place(rec["candidates"],t["tile"],valid,k))
            pool.extend(deduplicate(p,valid.shape))
        raw=prepare(pool,valid);added=consensus(raw,valid);p=raw+added
        scores=quality_scores(model["heads"],features(p,rgb,valid))
        ids,trace=predict(p,len(raw),scores,valid,model["policy"])
        pred={"locked_selector":ids}
        # A new upstream source must first demonstrate independent candidate
        # gain. Do not inject its uncalibrated confidence into the selector.
        native_pool=[]
        if native is not None:
            from vision.building_upgrade_cache import PredictionCache
            from vision.building_native_experiment import full_fields
            from vision.building_dense_recovery import dense_pool
            cache=PredictionCache(a.output/"cache"/"native-instance")
            key={"schema":"native-instance-roi-1","source":row["image_sha256"],"extent":extent,"model":a.native_identity}
            saved=cache.get(key)
            if saved is None:
                if not a.capture_native:raise ValueError("Missing native cache; explicit --capture-native required")
                raw_fields=full_fields(native,np.where(valid[None],np.moveaxis(rgb,-1,0),0),a.native_identity["tile_size"],a.native_identity["halo"],a.native_device)
                values=np.concatenate([raw_fields,valid[None].astype(np.float32)])
                cache.put(key,values,{"native_grid":True,"roi_context_only":True})
            else:values=saved[0]
            if values.shape!=(11,*valid.shape) or not np.array_equal(values[10],valid):raise ValueError("Native field cache differs")
            native_pool=dense_pool(values[:10],valid,a.native_identity["tile_size"])
            pred["dense_dino"]=independent_prediction(native_pool,valid)[0]
        cut=roi_slice(core)
        with rasterio.open(row["paths"]["labels"]) as src:eligible=valid[cut]&(src.read_masks(1,window=raster_window(row))>0)
        with rasterio.open(row["paths"]["instances"]) as src:truth=src.read(1,window=raster_window(row))
        actual={}
        for k,v in pred.items():
            actual[k]={}
            for t in (.5,.75,.9):
                metrics=urban_score(v[cut],truth,eligible,gsd,threshold=t,core_area_m2=area)
                actual[k][str(t)]={n:metrics["core_"+n] for n in ("tp","fp","fn")}
                actual[k][str(t)]["sizes"]=metrics["sizes"]
        pools={"all_original":old+pool,"all_consensus":old+pool+added,"selectable_raw":raw,"selectable_consensus":p}
        if native is not None:pools["all_consensus_plus_dino"]=old+pool+added+native_pool
        ceilings={k:oracle(clipped_pool(v,core,valid[cut]),truth,eligible,gsd,core_area_m2=area)[0]["thresholds"] for k,v in pools.items()}
        for t,v in ceilings["all_original"].items():
            old_v=prior[row["id"]]["oracle"]["all"][t] if t in prior[row["id"]]["oracle"]["all"] else prior[row["id"]]["oracle"]["all"]["thresholds"][t]
            if any(v[n]!=old_v[n] for n in ("matched","reference")):raise ValueError("Original expert ceiling does not reproduce")
        records.append({"sample":row["id"],"actual":actual,"oracle":ceilings,"consensus_added":len(added),"selection":trace})
        print(json.dumps({"sample":row["id"],"new":actual["locked_selector"]["0.75"],"oracle75":{k:v["0.75"] for k,v in ceilings.items()}}),flush=True)
    total=aggregate(records)
    comparator=previous["best_comparator"]
    measured=(previous["historical_actual"][comparator.split(":",1)[1]] if comparator.startswith("historical:") else previous["aggregate"][comparator])
    new=total["locked_selector"]
    improved=new["0.75"]["f1"]>measured["0.75"]["f1"] and new["0.5"]["f1"]>=measured["0.5"]["f1"]
    report=sealed({"schema":SCHEMA+"-frozen","dataset":ds["fingerprint"],"plan":plan["sha256"],"prior":previous["sha256"],
        "model":model["sha256"],"policy":model["policy"],"aggregate":total,"comparator":previous["best_comparator"],
        "comparator_metrics":{t:{k:measured[t][k] for k in ("tp","fp","fn","f1","precision","recall")} for t in ("0.5","0.75","0.9") if t in measured},
        "development_improved":improved,"validation_improved":model["validation_improved"],"samples":records,
        "native_identity":getattr(a,"native_identity",None),"test_evaluated":False,"qualified":False,"model_promoted":False})
    atomic_json(a.destination/"frozen-selection.json",report)
    print(json.dumps({"aggregate":total,"development_improved":improved,"validation_improved":model["validation_improved"]},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("train","score","all"))
    p.add_argument("--training-dataset",type=Path,default=ROOT/"data/building-training-expanded/dataset.json")
    p.add_argument("--training-chips",type=int,default=96)
    p.add_argument("--work",type=Path,default=ROOT/"data/building-proposal-learning")
    p.add_argument("--destination",type=Path,required=True)
    p.add_argument("--dataset",type=Path,default=ROOT/"data/building-urban48-development/dataset.json")
    p.add_argument("--results",type=Path,default=ROOT/"data/building-urban48-results")
    p.add_argument("--output",type=Path,default=ROOT/"data/building-urban48-upgrade")
    p.add_argument("--workspace",type=Path,default=ROOT/"data/building-proposal-learning/evaluation")
    p.add_argument("--baseline-report",type=Path,required=True)
    p.add_argument("--previous",type=Path,required=True)
    p.add_argument("--diagnostic",type=Path)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--native-checkpoint",type=Path)
    p.add_argument("--native-backbone",type=Path,default=ROOT/"data/backbones/dinov3-vits16")
    p.add_argument("--native-device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--capture-native",action="store_true")
    p.add_argument("--halo",type=int,default=96)
    p.set_defaults(suite=True,small_pass=False)
    a=p.parse_args()
    if a.diagnostic is None:a.diagnostic=a.previous.parent/"audit"/"diagnostic.json"
    if a.action in ("train","all") and not a.diagnostic.is_file():p.error("Prior audit/diagnostic.json is required; pass --diagnostic")
    if not 24<=a.training_chips<=576:p.error("Require bounded training chip budget")
    if a.capture_native and not a.native_checkpoint:p.error("Native capture requires reviewed checkpoint")
    if a.action in ("train","all"):
        if (a.destination/"selector.json").exists():raise ValueError("Selector already exists; use score or choose fresh destination")
        train(a)
    if a.action in ("score","all"):
        if (a.destination/"frozen-selection.json").exists():raise ValueError("Frozen report exists; preserve previous experiment")
        score(a)
