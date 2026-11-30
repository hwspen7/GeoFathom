"""Frozen Massachusetts comparison: historical consensus, new experts and recovery.

Read the exact sealed existing model outputs and old raw receipts; no neural
inference or model fitting is performed. Fixed policies, not ROI-tuned recipes.
"""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import rasterio
from scripts import building_urban_upgrade as u
from scripts.building_expert_study import frozen,manifest
from scripts.building_four_model_study import original_pool,clipped_pool
from vision.building_experts import EXPERTS,layout,place,deduplicate,independent_prediction
from vision.building_candidate_pool import validate_pool,oracle,MAX_MASK_PIXELS,MAX_CANDIDATES,mask,features,select_candidates
from vision.building_complete_metrics import object_score
from vision.building_external import vector_consensus,corroborated_additions
from vision.building_instances import separate_components
from vision.building_native_recovery import evidence,semantic_partitions,select
from vision.building_dense_recovery import boundary_alternatives,split_alternatives
from vision.building_unified_recovery import recover,fixed_select,attach_learner
from vision.building_study_cache import sealed,read_sealed
from vision.building_urban_metrics import urban_score
from vision.building_proposal_correction import unique_pool


def bounded_add(base,added):
    budget=MAX_MASK_PIXELS-sum(c["box"][2]*c["box"][3] for c in base)
    result=list(base);dropped=0
    for c in added:
        n=c["box"][2]*c["box"][3]
        if len(result)>=MAX_CANDIDATES or n>budget:dropped+=1;continue
        result.append(c);budget-=n
    return unique_pool(result),dropped


def fixed_semantic_select(pool,rgb,q,valid):
    p,x,_=evidence(pool,rgb,valid)
    score=[]
    for c,f in zip(p,x):
        from vision.building_candidate_pool import window
        support=float(q[window(c)][mask(c)].mean())
        # Semantic evidence is one source, not a veto: an independent
        # polygon agreement can admit a candidate missed by the semantic head.
        peer=f[15]
        native=f[11]
        s=.45*support+.35*peer+.10*native+.10*min(1.,f[9]*4)
        if c["metadata"].get("tile_edge",False):s-=.05
        score.append(np.clip(s,0.,1.))
    return select(p,score,valid,.35)[0]


def metric_counts(tp,fp,fn):
    return {"tp":int(tp),"fp":int(fp),"fn":int(fn),
            "precision":tp/(tp+fp) if tp+fp else None,
            "recall":tp/(tp+fn) if tp+fn else None,
            "f1":2*tp/(2*tp+fp+fn) if tp+fp+fn else None}


def aggregate_actual(records,field="actual",prefix="core_"):
    if not records:raise ValueError("No completed evaluation scenes")
    names=set(records[0][field])
    if any(set(r[field])!=names for r in records):raise ValueError("Inconsistent evaluated recipes")
    result={}
    for k in sorted(names):
        result[k]={}
        for t in ("0.5","0.75","0.9"):
            metrics=[r[field][k][t] for r in records]
            result[k][t]=metric_counts(*(sum(m[prefix+n] for m in metrics) for n in ("tp","fp","fn")))
            if prefix=="core_":
                sizes=sorted({s for m in metrics for s in m["sizes"]})
                result[k][t]["sizes"]={}
                for s in sizes:
                    ref,hit=(sum(m["sizes"].get(s,{}).get(n,0) for m in metrics) for n in ("reference","matched"))
                    result[k][t]["sizes"][s]={"reference":ref,"matched":hit,"recall":hit/ref if ref else None}
                for n in ("courtyard_reference","courtyard_preserved","topology_reference","topology_matched_preserved","one_to_many","many_to_one","many_to_many"):
                    result[k][t][n]=sum(m[n] for m in metrics)
    return result


def historical_metrics(records,baseline):
    """Retain original measured scores, never substitute oracle ceilings."""
    by_id={r["sample"]:r for r in baseline["samples"]}
    if len(by_id)!=len(records) or set(by_id)!={r["sample"] for r in records}:
        raise ValueError("Historical comparison scene coverage differs")
    names=set(next(iter(by_id.values()))["scores"])
    if "old_selector" not in names:raise ValueError("Historical baseline lacks original selector")
    result={}
    for name in sorted(names):
        result[name]={}
        for t,key in (("0.5","core50"),("0.75","core75")):
            prior=[by_id[r["sample"]]["scores"][name][key] for r in records]
            current=[r["actual"]["old_selector"][t] for r in records]
            if name=="old_selector" and any(any(p[n]!=c[n] for n in ("core_tp","core_fp","core_fn","core_reference")) for p,c in zip(prior,current)):
                raise ValueError("Replayed original selector does not reproduce historical counts")
            result[name][t]=metric_counts(*(sum(p["core_"+n] for p in prior) for n in ("tp","fp","fn")))
    return result


def run(a):
    if a.report.exists():raise ValueError("Choose a fresh frozen comparison report")
    ds,rows,plan=frozen(a)
    baseline=read_sealed(a.baseline_report)
    if baseline.get("schema")!="four-model-development-1" or baseline.get("dataset")!=ds["fingerprint"] or baseline.get("parent_plan")!=plan["sha256"] or baseline.get("test_evaluated") is not False:
        raise ValueError("Frozen historical baseline scope differs")
    readers={}
    for name in ("pix2poly","sampolybuild"):
        _,r,reader=u.read_bundle(a.results/name,ds,lazy=True)
        if r["model"]!=plan["models"][name]:raise ValueError("Historical model differs")
        readers[name]=reader
    experts={}
    for name in a.models:
        directory=a.expert_workspaces.get(name,a.workspace)/name
        m=manifest(directory,name);c=read_sealed(directory/"completed.json")
        if (m["dataset"]!=ds["fingerprint"] or m["plan"]!=plan["sha256"] or m["halo"]!=a.halo
                or not m["suite"] or c["input"]!=m["sha256"] or c["tiles"]!=len(m["tiles"])):
            raise ValueError("New expert receipt scope differs")
        ident=c["identity"]
        if ident.get("model")!=name or ident.get("input")!=m["sha256"]:raise ValueError("Frozen model identity differs")
        if "training" in ident and any(r["region"] in ident["training"]["train_regions"] or
                r["group"] in ident["training"]["train_groups"] or r["image_sha256"] in ident["training"]["train_image_sha256"] for r in rows):
            raise ValueError("Expert training overlaps frozen evaluation")
        experts[name]=(directory,m,ident)
    ranker=None
    if a.quality_ranker:
        from vision.building_domain_recovery import reviewed_ranker
        ranker=reviewed_ranker(a.quality_ranker,{k:v[2] for k,v in experts.items()},rows)
    learner=None
    if a.proposal_checkpoint:
        from vision.building_proposal_correction import load_reviewed
        learner=load_reviewed(a.proposal_checkpoint,{k:v[2] for k,v in experts.items()},rows,a.native_device)
    native=None
    if a.native_checkpoint:
        from scripts.building_four_model_study import load_native_experiment
        native=load_native_experiment(a,rows)
    records=[]
    area=ds["definition"]["provenance"]["core_area_m2"]
    for row,rgb,valid,gsd,extent,core,q,base,receipts in original_pool(a,ds,rows,plan,baseline=baseline):
        q=np.where(valid,q,0)
        if getattr(a,"preflight_only",False):
            for name,(directory,m,ident) in experts.items():
                tiles=[t for t in m["tiles"] if t["sample"]==row["id"]]
                if [tuple(t["tile"]) for t in tiles]!=layout(valid.shape,m["tile_size"],m["stride"]):raise ValueError("Frozen expert tile coverage differs")
                for t in tiles:
                    if t["extent"]!=extent or t["core"]!=core or t["source"]!=row["image_sha256"]:raise ValueError("Expert tile source differs")
                    saved=read_sealed(directory/"predictions"/("%06d.json"%t["tile_id"]))
                    if saved["identity"]!=ident or saved["tile"]!=t:raise ValueError("Expert tile receipt differs")
                    validate_pool(saved["candidates"],(m["tile_size"],m["tile_size"]))
                    if any(c["family"]!=name for c in saved["candidates"]):raise ValueError("Expert tile family differs")
            if native is not None:
                from vision.building_upgrade_cache import PredictionCache
                cache=PredictionCache(a.output/"cache"/"native-instance")
                key={"schema":"native-instance-roi-1","source":row["image_sha256"],"extent":extent,"model":a.native_identity}
                saved=cache.get(key)
                if saved is None or saved[0].shape!=(11,*valid.shape) or not np.array_equal(saved[0][10],valid):raise ValueError("Missing or mismatched native field cache")
            records.append({"sample":row["id"],"old_raw_receipts":receipts})
            continue
        old={k:u.selected_instances({**row,"roi":extent},r[row["id"]][1]) for k,r in readers.items()}
        fields={"valid":valid,"probability":q}
        semantic=separate_components(valid&(q>=.5),q,seed_distance=6,graph=True)
        pred={"pix_native":old["pix2poly"],"sam_native":old["sampolybuild"],"unibuild":semantic,
              "sam_consensus":vector_consensus(old["sampolybuild"],old["pix2poly"],fields)[0],
              "pix_consensus":vector_consensus(old["pix2poly"],old["sampolybuild"],fields)[0],
              "corroborated":corroborated_additions(old["pix2poly"],semantic,old["sampolybuild"],fields)[0],
              "old_fixed_fusion":fixed_semantic_select(base,rgb,q,valid),
              "old_selector":select_candidates(base,features(base,q,valid,rgb,gsd),valid,trace=False)[0]}
        allpool=list(base)
        for name,(directory,m,ident) in experts.items():
            ts=[t for t in m["tiles"] if t["sample"]==row["id"]]
            if [tuple(t["tile"]) for t in ts]!=layout(valid.shape,m["tile_size"],m["stride"]):
                raise ValueError("Frozen expert tile coverage differs")
            candidates=[]
            for t in ts:
                if t["extent"]!=extent or t["core"]!=core or t["source"]!=row["image_sha256"]:
                    raise ValueError("Expert tile source differs")
                saved=read_sealed(directory/"predictions"/("%06d.json"%t["tile_id"]))
                if saved["identity"]!=ident or saved["tile"]!=t:raise ValueError("Expert prediction receipt differs")
                validate_pool(saved["candidates"],(m["tile_size"],m["tile_size"]))
                candidates.extend(place(saved["candidates"],t["tile"],valid,name))
            pool=deduplicate(candidates,valid.shape)
            if name=="loft":pool=[c for c in pool if c["source"].split("@")[0]=="footprint"]
            pred[name]=independent_prediction(pool,valid)[0]
            allpool+=pool
        secondary=None;native_boundary=None
        if native is not None:
            from vision.building_upgrade_cache import PredictionCache
            from vision.building_dense_recovery import dense_pool
            from vision.building_native_experiment import full_fields
            cache=PredictionCache(a.output/"cache"/"native-instance")
            key={"schema":"native-instance-roi-1","source":row["image_sha256"],"extent":extent,"model":a.native_identity}
            saved=cache.get(key)
            if saved is None:
                if not a.capture_native:raise ValueError("Native cached fields missing; only --capture-native performs new inference")
                image=np.where(valid[None],np.moveaxis(rgb,-1,0),0)
                raw=full_fields(native,image,a.native_identity["tile_size"],a.native_identity["halo"],a.native_device)
                values=np.concatenate([raw,valid[None].astype(np.float32)])
                cache.put(key,values,{"native_grid":True,"roi_context_only":True})
            else:values=saved[0]
            if values.shape!=(11,*valid.shape) or not np.array_equal(values[10],valid):raise ValueError("Native field receipt differs")
            from scipy.special import expit
            secondary=expit(values[0]);native_boundary=expit(values[1])
            npool=dense_pool(values[:10],valid,a.native_identity["tile_size"])
            pred["dense_dino"]=independent_prediction(npool,valid)[0]
            allpool+=npool
        validate_pool(allpool,valid.shape)
        pred["all_fixed_fusion"]=fixed_semantic_select(allpool,rgb,q,valid)
        result,recovery,trace=recover(allpool,rgb,valid,q,gsd=gsd,secondary=secondary,boundary=native_boundary)
        for key,p in recovery.items():
            pred["unified_"+key]=fixed_select(p,rgb,q,valid)[0] if key!=next(reversed(recovery)) else result
        if ranker is not None:
            # Evaluate the exact training-family distribution as a distinct
            # ablation; do not feed extra legacy families into a three-family model.
            from vision.building_domain_recovery import apply_ranker
            from vision.building_dense_recovery import split_alternatives
            from vision.building_unified_recovery import append_bounded
            admitted=set(experts);subset=[c for c in allpool if c['family'] in admitted]
            _,_,extra=evidence(subset,rgb,valid,recover=True)
            subset,_=append_bounded(subset,extra)
            subset,_=append_bounded(subset,split_alternatives(subset,rgb,valid))
            pred['portable_ranker']=apply_ranker(ranker,subset,rgb,valid)[0]
        learner_trace=None;learned_pool=None
        if learner is not None:
            from vision.building_proposal_correction import score_proposals,select_scored
            net,receipt,admitted=learner
            admitted_pool=[c for c in allpool if c["family"] in admitted and not c["metadata"].get("native_recovery",False)]
            proposals,scores,_,_=score_proposals(net,admitted_pool,rgb,valid,a.native_device)
            pred["learned_raw"]=select_scored(proposals,scores,valid,receipt["threshold"],allow_refined=False)[0]
            pred["learned_experts"]=select_scored(proposals,scores,valid,receipt["threshold"])[0]
            # Score original expert masks only. Run joint recovery on a copy,
            # so the original three-model network remains a separate ablation.
            tagged,learner_trace=attach_learner(allpool,net,admitted,rgb,valid,a.native_device,scored=(proposals,scores))
            _,learned_stages,_=recover(tagged,rgb,valid,q,gsd=gsd,secondary=secondary,boundary=native_boundary)
            learned_pool=learned_stages[next(reversed(learned_stages))]
            pred["unified_learned"]=fixed_select(learned_pool,rgb,q,valid,learned=True)[0]
        cut=u.roi_slice(core)
        with rasterio.open(row["paths"]["labels"]) as src:
            eligible=valid[cut]&(src.read_masks(1,window=u.raster_window(row))>0)
        with rasterio.open(row["paths"]["instances"]) as src:
            truth=src.read(1,window=u.raster_window(row))
        actual={k:{str(t):urban_score(v[cut],truth,eligible,gsd,threshold=t,core_area_m2=area)
                   for t in (.5,.75,.9)} for k,v in pred.items()}
        complete={k:{str(t):object_score(v[cut],truth,eligible,gsd,threshold=t,complete_only=True,minimum_pixels=9)
                     for t in (.5,.75,.9)} for k,v in pred.items()}
        pools={"old":base,"all":allpool,**{"unified_"+k:v for k,v in recovery.items()}}
        if learned_pool is not None:pools["unified_learned"]=learned_pool
        ors={k:oracle(clipped_pool(v,core,valid[cut]),truth,eligible,gsd,core_area_m2=area)[0] for k,v in pools.items()}
        historical=next(r for r in baseline["samples"] if r["sample"]==row["id"])["oracles"]["old"]
        for t,v in historical["thresholds"].items():
            if any(ors["old"]["thresholds"][t][k]!=v[k] for k in ("matched","reference")):
                raise ValueError("Historical baseline oracle changed")
        records.append({"sample":row["id"],"region":row["region"],"group":row["group"],"actual":actual,"complete":complete,"oracle":ors,"recovery_trace":trace,"learner_trace":learner_trace})
        print(json.dumps({"sample":row["id"],"oracle75":{k:v["thresholds"]["0.75"] for k,v in ors.items()}}),flush=True)
    if getattr(a,"preflight_only",False):
        u.atomic_json(a.report,sealed({"schema":"frozen-recovery-preflight","dataset":ds["fingerprint"],"plan":plan["sha256"],"models":list(experts),"samples":records,"capture_performed":False,"training_performed":False,"test_evaluated":False}))
        print(json.dumps({"preflight":"passed","scenes":len(records),"models":list(experts)}),flush=True)
        return
    total=aggregate_actual(records)
    historical=historical_metrics(records,baseline)
    all_complete=aggregate_actual(records,field="complete",prefix="")
    regions={region:aggregate_actual([r for r in records if r["region"]==region]) for region in sorted({r["region"] for r in records})}
    def f1(m):return m["0.75"]["f1"] if m["0.75"]["f1"] is not None else -1
    # Compare against all previously measured recipes, not the weakest one.
    comparators={**{"historical:"+k:v for k,v in historical.items()},**{k:v for k,v in total.items() if not k.startswith("unified_")}}
    best=max(comparators,key=lambda k:f1(comparators[k]))
    candidates=[k for k in total if k.startswith("unified_")]
    best_new=max(candidates,key=lambda k:f1(total[k]))
    baseline50=comparators[best]["0.5"]["f1"]
    improved=(f1(total[best_new])>f1(comparators[best]) and baseline50 is not None
              and total[best_new]["0.5"]["f1"] is not None and total[best_new]["0.5"]["f1"]>=baseline50)
    result=sealed({"schema":"frozen-native-recovery-comparison","dataset":ds["fingerprint"],"plan":plan["sha256"],
        "historical":baseline["sha256"],"experts":{k:v[2] for k,v in experts.items()},"native_identity":getattr(a,"native_identity",None),"proposal_checkpoint":learner[1]["sha256"] if learner else None,"quality_ranker":ranker["sha256"] if ranker else None,"aggregate":total,
        "samples":records,"complete_aggregate":all_complete,"region_aggregate":regions,"historical_actual":historical,
        "best_comparator":best,"best_new":best_new,"development_improved":improved,"fixed_policy":True,"test_evaluated":False,"model_promoted":False,"qualified":False})
    u.atomic_json(a.report,result)
    print(json.dumps({"aggregate":total,"best_comparator":best,"best_new":best_new,"development_improved":improved},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=ROOT/"data/building-urban48-development/dataset.json")
    p.add_argument("--results",type=Path,default=ROOT/"data/building-urban48-results")
    p.add_argument("--output",type=Path,default=ROOT/"data/building-urban48-upgrade")
    p.add_argument("--workspace",type=Path,default=ROOT/"data/building-proposal-learning/evaluation")
    p.add_argument("--baseline-report",type=Path,required=True)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--models",nargs="+",choices=tuple(EXPERTS),default=["sam3","hisup","polyworld"])
    p.add_argument("--quality-ranker",type=Path)
    p.add_argument("--proposal-checkpoint",type=Path)
    p.add_argument("--native-checkpoint",type=Path)
    p.add_argument("--native-backbone",type=Path,default=ROOT/"data/backbones/dinov3-vits16")
    p.add_argument("--native-device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--capture-native",action="store_true")
    p.add_argument("--preflight-only",action="store_true")
    p.add_argument("--halo",type=int,default=96)
    p.add_argument("--expert-workspace",action="append",default=[],metavar="MODEL=PATH")
    p.set_defaults(suite=True,small_pass=False)
    a=p.parse_args()
    if len(set(a.models))!=len(a.models):p.error("Duplicate models")
    if a.preflight_only and a.capture_native:p.error("Preflight cannot capture new predictions")
    a.expert_workspaces={}
    for item in a.expert_workspace:
        k,sep,v=item.partition("=")
        if not sep or not v or k not in a.models or k in a.expert_workspaces:p.error("Invalid expert workspace")
        a.expert_workspaces[k]=Path(v).resolve()
    run(a)
