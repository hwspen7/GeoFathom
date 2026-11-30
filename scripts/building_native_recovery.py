"""Cache-only diagnosis and bounded native quality recovery.

Run AFTER the original training. No recapture, checkpoint overwrite or test
split access. Historical learned weights remain byte-compatible.
"""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from imagery.store import file_sha256
from vision.building_dataset import load_dataset
from vision.building_native_experiment import read_row
from vision.building_study_cache import read_sealed,sealed
from vision.building_candidate_pool import oracle,validate_pool
from vision.building_experts import independent_prediction
from vision.building_native_recovery import evidence,labels,balanced_samples,fit,select,summarize,size_oracle,export_ranker,ranker_scores
from vision.building_dense_recovery import split_alternatives
from scripts.building_urban_upgrade import atomic_json
from vision.building_proposal_correction import build_model,score_proposals,select_scored


def aggregate(records):
    result={}
    for key in records[0]["actual"]:
        result[key]={}
        for t in (".5",".75",".9"):
            t=str(float(t))
            tp,fp,fn=(sum(r["actual"][key][t][n] for r in records) for n in ("tp","fp","fn"))
            result[key][t]={"tp":tp,"fp":fp,"fn":fn,"precision":tp/max(1,tp+fp),
                "recall":tp/max(1,tp+fn),"f1":2*tp/max(1,2*tp+fp+fn)}
    return result


def run(a):
    if a.output.exists():raise ValueError("Choose a fresh report directory")
    ds=load_dataset(a.dataset)
    rows=[r for r in ds["samples"] if r["split"] in ("train","validation")]
    captures=[]
    pending=[]
    for p in sorted(a.work.glob("training-*")):
        if not (p/"completed.json").is_file():
            pending.append(p.name);continue
        m=read_sealed(p/"identity.json");c=read_sealed(p/"completed.json")
        if (c["workspace"]!=m["sha256"] or c["identity"]!=m["identity"] or c["samples"]!=len(rows)
                or c["identity"]["input"]!=ds["fingerprint"]):
            raise ValueError("Existing training capture differs: "+str(p))
        captures.append((p,m["sha256"],m["identity"]))
    names=[c[2]["model"] for c in captures]
    if not captures or len(names)!=len(set(names)):raise ValueError("Require complete unique cached experts")
    def load(i):
        r=rows[i];rgb,truth=read_row(r);rgb=np.moveaxis(rgb,0,-1).astype(np.uint8);valid=np.ones(truth.shape,bool)
        pool=[]
        for p,d,ident in captures:
            rec=read_sealed(p/("%06d.json"%i))
            if rec["workspace"]!=d or rec["id"]!=r["id"] or rec["image"]!=r["image_sha256"]:
                raise ValueError("Cached sample differs")
            if any(c["family"]!=ident["model"] for c in rec["candidates"]):
                raise ValueError("Cached family differs")
            pool+=rec["candidates"]
        validate_pool(pool,truth.shape)
        return rgb,truth,valid,pool
    # Optional old network, never refit or rewrite it.
    net=None;receipt=None
    if a.trained:
        import torch
        from safetensors.torch import load_file
        receipt=read_sealed(a.trained/"report.json")
        if (receipt["dataset"]!=ds["fingerprint"] or receipt["checkpoint_sha256"]!=file_sha256(a.trained/"model.safetensors")
                or receipt["learner_sha256"]!=file_sha256(ROOT/"vision/building_proposal_correction.py")
                or not set(receipt["capture_receipts"]).issubset({x[1] for x in captures})):
            raise ValueError("Original learned checkpoint/capture contract differs")
        if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
        net=build_model();net.load_state_dict(load_file(str(a.trained/"model.safetensors")),strict=True);net.to(a.device).eval()
    # First, evaluate candidate ceilings and original outputs before any new fit.
    cache=[];records=[]
    for i,r in enumerate(rows):
        if r["split"]!="validation":continue
        rgb,truth,valid,raw=load(i)
        p,x,new=evidence(raw,rgb,valid,recover=True)
        split=split_alternatives(p+new,rgb,valid)
        full,fx,_=evidence(p+new+split,rgb,valid)
        raw_oracle,_=oracle(p,truth,valid,(1.,1.),core_area_m2=0)
        recovered_oracle,_=oracle(full,truth,valid,(1.,1.),core_area_m2=0)
        actual={k:summarize(independent_prediction([c for c in p if c["family"]==k],valid)[0],truth,valid) for k in names}
        actual["raw_union"]=summarize(independent_prediction(p,valid)[0],truth,valid)
        if net is not None:
            old_families={x["model"] for x in receipt["captures"]}
            original=[c for c in raw if c["family"] in old_families]
            proposed,scores,extra,_=score_proposals(net,original,rgb,valid,a.device)
            for key,refine in (("learned_raw",False),("learned_corrected",True)):
                actual[key]=summarize(select_scored(proposed,scores,valid,receipt["threshold"],allow_refined=refine)[0],truth,valid)
            lo,_=oracle(proposed,truth,valid,(1.,1.),core_area_m2=0)
        else:lo=None
        rec={"id":r["id"],"region":r["region"],"actual":actual,"raw_oracle":raw_oracle["thresholds"],
             "recovery_oracle":recovered_oracle["thresholds"],"learned_oracle":lo["thresholds"] if lo else None,
             "raw_sizes":size_oracle(raw_oracle),"recovery_sizes":size_oracle(recovered_oracle),
             "raw_count":len(p),"recovery_count":len(full)}
        records.append(rec)
        if not a.audit_only:cache.append((full,fx,truth,valid))
        print(json.dumps({"sample":r["id"],"raw75":rec["raw_oracle"]["0.75"],"recovered75":rec["recovery_oracle"]["0.75"]}),flush=True)
    if not records:raise ValueError("No validation rows")
    base=aggregate(records)
    ceilings={}
    for key in ("raw_oracle","recovery_oracle","learned_oracle"):
        if any(r[key] is None for r in records):continue
        ceilings[key]={}
        for t in ("0.25","0.5","0.75","0.9"):
            hit,n=(sum(r[key][t][k] for r in records) for k in ("matched","reference"))
            ceilings[key][t]={"matched":hit,"reference":n,"recall_ceiling":hit/n if n else None,
                "optimistic_f1_ceiling":2*hit/(hit+n) if n else None}
    best=max(base,key=lambda k:base[k]["0.75"]["f1"])
    diagnostic=sealed({"schema":"native-recovery-diagnostic","dataset":ds["fingerprint"],"captures":[x[2] for x in captures],
        "aggregate":base,"oracle_aggregate":ceilings,"best_baseline":best,"samples":records,"incomplete_captures":pending,"pixel_area_units":"pixels, not square meters",
        "test_evaluated":False,"qualified":False})
    a.output.mkdir(parents=True)
    atomic_json(a.output/"diagnostic.json",diagnostic)
    print(json.dumps({"baseline":base,"best_baseline":best},indent=2),flush=True)
    if a.audit_only:return
    if pending:raise ValueError("Complete or explicitly move incomplete capture directories before fitting")
    if any(x[2].get("training_predictions_in_sample") for x in captures):
        raise ValueError("In-sample DINO predictions are audit-only; quality fitting requires independently generated out-of-fold predictions")
    # Bounded inexpensive fit on training only; use validation only for
    # model/threshold choice. This is not an independent test result.
    examples=[];rng=np.random.default_rng(731)
    for i,r in enumerate(rows):
        if r["split"]!="train":continue
        rgb,truth,valid,raw=load(i)
        p,x,new=evidence(raw,rgb,valid,recover=True)
        split=split_alternatives(p+new,rgb,valid)
        full,fx,_=evidence(p+new+split,rgb,valid)
        examples+=balanced_samples(full,fx,labels(full,truth,valid),r["group"],rng)
        if (i+1)%48==0:print(json.dumps({"training_chips":i+1,"examples":len(examples)}),flush=True)
    ranker=fit(examples)
    portable=export_ranker(ranker)
    thresholds=(.05,.10,.15,.20,.25,.30,.40,.50,.60,.70)
    for rec,(p,x,truth,valid) in zip(records,cache):
        scores=ranker_scores(portable,x)
        if len(x) and not np.allclose(scores,ranker.predict_proba(x)[:,1],atol=1e-7,rtol=1e-7):
            raise ValueError("Portable ranker disagrees with trained model")
        for t in thresholds:
            for key,raw_only in (("native_rank",True),("native_recovery",False)):
                idx=[j for j,c in enumerate(p) if not raw_only or not c["metadata"].get("native_recovery",False)]
                pred,_=select([p[j] for j in idx],scores[idx],valid,t)
                rec["actual"][key+"@"+str(t)]=summarize(pred,truth,valid)
    total=aggregate(records)
    ranked=max((k for k in total if k.startswith("native_")),key=lambda k:total[k]["0.75"]["f1"])
    improved=total[ranked]["0.75"]["f1"]>base[best]["0.75"]["f1"] and total[ranked]["0.5"]["f1"]>=base[best]["0.5"]["f1"]
    report=sealed({"schema":"native-recovery-development","dataset":ds["fingerprint"],"diagnostic":diagnostic["sha256"],
        "aggregate":total,"best_baseline":best,"best_candidate":ranked,"validation_improved":improved,
        "recommended":ranked if improved else best,"samples":records,"fit_examples":len(examples),
        "test_evaluated":False,"qualified":False,"model_promoted":False})
    if improved:
        model=sealed({"schema":"reviewed-native-quality","dataset":ds["fingerprint"],"model":portable,
            "mode":ranked.split("@")[0],"threshold":float(ranked.split("@")[1]),
            "captures":[x[2] for x in captures],"feature_sha256":file_sha256(ROOT/"vision/building_native_recovery.py"),"seen_regions":sorted({r["region"] for r in rows}),
            "seen_groups":sorted({r["group"] for r in rows}),"seen_images":sorted({r["image_sha256"] for r in rows}),
            "report_sha256":report["sha256"],"qualified":False,"model_promoted":False})
        atomic_json(a.output/"quality-model.json",model)
    atomic_json(a.output/"report.json",report)
    print(json.dumps({k:report[k] for k in ("best_baseline","best_candidate","recommended","validation_improved","aggregate")},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=ROOT/"data/building-training-expanded/dataset.json")
    p.add_argument("--work",type=Path,default=ROOT/"data/building-proposal-learning")
    p.add_argument("--trained",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--audit-only",action="store_true")
    run(p.parse_args())
