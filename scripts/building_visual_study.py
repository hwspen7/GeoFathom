"""Bounded visual-quality and independent discovery development study.

No legacy model recapture, no mutation of prior checkpoints, no MA-based
threshold selection. Frozen pretrained features are content-addressed.
"""
import argparse,json,sys,inspect,hashlib
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import rasterio
import torch
from safetensors.torch import save_file,load_file
from imagery.store import file_sha256
from vision.building_dataset import load_dataset
from vision.building_study_cache import sealed,read_sealed
from vision.building_upgrade_cache import PredictionCache
from vision.building_native_experiment import read_row,normalize
from vision.building_dino import load_backbone
from vision.building_visual_discovery import (NativeDiscovery,VisualQuality,frozen_grid,targets,dense_loss,
    decode,full_fields,proposal_inputs,quality_loss,scores,protected_additions,CHANNELS,SIZE)
from vision.building_quality_selection import prepare,labels,select
from vision.building_candidate_pool import from_ids,oracle,validate_pool
from vision.building_experts import independent_prediction,layout,place,deduplicate
from vision.building_native_recovery import summarize
from vision.building_proposal_correction import build_model,score_proposals,select_scored
from scripts.building_selection_study import (training_indices,load_captures,aggregate,CONTRACT,FAMILIES)
from scripts.building_urban_upgrade import atomic_json,roi_slice,raster_window
from scripts.building_expert_study import frozen,manifest
from scripts.building_four_model_study import original_pool,clipped_pool
from vision.building_urban_metrics import urban_score

SCHEMA="visual-native-discovery"
MODULE=ROOT/"vision/building_visual_discovery.py"


def disjoint(a,b):
    for k in ("region","group","image_sha256"):
        if {r[k] for r in a}&{r[k] for r in b}:raise ValueError("Geographic leakage: "+k)


def load_raw(rows,i,captures):
    row=rows[i];rgb,truth=read_row(row)
    rgb=np.moveaxis(rgb,0,-1).astype(np.uint8);valid=np.ones(truth.shape,bool);pool=[]
    for name,(p,d,ident) in captures.items():
        c=read_sealed(p/("%06d.json"%i))
        if c["workspace"]!=d or c["id"]!=row["id"] or c["image"]!=row["image_sha256"] or any(v["family"]!=name for v in c["candidates"]):
            raise ValueError("Cached proposal differs: "+row["id"])
        pool.extend(c["candidates"])
    validate_pool(pool,valid.shape)
    return pool,rgb,truth,valid


class VisualCache:
    def __init__(self,a):
        self.encoder,self.identity=load_backbone(a.backbone)
        self.encoder.requires_grad_(False).to(a.device).eval()
        self.device=a.device;self.cache=PredictionCache(a.feature_cache)
        # Bind the actual frozen feature producer, not unrelated downstream heads.
        self.code=hashlib.sha256((inspect.getsource(frozen_grid)+inspect.getsource(normalize)).encode()).hexdigest()

    def get(self,row,rgb,extent=None):
        key={"schema":"frozen-visual-token-grid","image":row["image_sha256"],"extent":extent,
            "shape":list(rgb.shape),"backbone":self.identity,"feature_sha256":self.code,
            "device":self.device,"torch":str(torch.__version__)}
        saved=self.cache.get(key)
        if saved is None:
            value=frozen_grid(self.encoder,np.moveaxis(rgb,-1,0),self.device)
            self.cache.put(key,value,{"reference_labels_used":False})
        else:value=saved[0]
        if value.shape!=(CHANNELS,(rgb.shape[0]+15)//16,(rgb.shape[1]+15)//16) or value.dtype!=np.float16:
            raise ValueError("Frozen feature grid differs")
        return value


def training_crop(rgb,truth,grid,rng):
    """Aligned native crop. Sample a real small building half of the time."""
    h,w=truth.shape
    H=max(h,SIZE);W=max(w,SIZE)
    image=np.pad(rgb,((0,H-h),(0,W-w),(0,0)),mode="edge")
    ids=np.pad(truth,((0,H-h),(0,W-w)),constant_values=0)
    g=np.pad(grid,((0,0),(0,(H+15)//16-grid.shape[1]),(0,(W+15)//16-grid.shape[2])),mode="edge")
    y=int(rng.integers((H-SIZE)//16+1))*16;x=int(rng.integers((W-SIZE)//16+1))*16
    if rng.random()<.5:
        values,counts=np.unique(truth[truth>0],return_counts=True)
        if len(values):
            small=values[counts<=np.median(counts)]
            obj=int(rng.choice(small));yy,xx=np.where(truth==obj)
            cy,cx=int(np.median(yy)),int(np.median(xx))
            y=int(np.clip((cy-SIZE//2)//16,0,(H-SIZE)//16))*16
            x=int(np.clip((cx-SIZE//2)//16,0,(W-SIZE)//16))*16
    # Padding is not training background: smaller-than-tile source grids
    # are rejected rather than teaching synthetic pixels as observations.
    if h<SIZE or w<SIZE:raise ValueError("Independent native training chip smaller than 256 pixels")
    image=image[y:y+SIZE,x:x+SIZE];ids=ids[y:y+SIZE,x:x+SIZE]
    tok=g[:,y//16:y//16+16,x//16:x//16+16].astype(np.float32)
    # Consistent D4 transforms of pixels, labels, and spatial token grid.
    turns=int(rng.integers(4));flip=rng.random()<.5
    image=np.rot90(image,turns,axes=(0,1));ids=np.rot90(ids,turns);tok=np.rot90(tok,turns,axes=(1,2))
    if flip:image=image[:,::-1];ids=ids[:,::-1];tok=tok[:,:,::-1]
    from vision.building_domain_recovery import radiometric_view
    # Appearance augmentation preserves exact native labels and uses the
    # original pretrained context as a fixed, complementary observation.
    image=radiometric_view(np.moveaxis(image,-1,0),rng)
    return (np.ascontiguousarray(normalize(image)),
        np.ascontiguousarray(tok),targets(np.ascontiguousarray(ids)))


def quality_batches(pool,truth,valid,rng,limit):
    """Uniform natural prevalence; group same-object examples within batches."""
    target=labels(pool,truth,valid)
    eligible=np.asarray([i for i,(q,j) in enumerate(target) if q>=0],int)
    if len(eligible)>limit:eligible=rng.choice(eligible,limit,replace=False)
    groups=defaultdict(list)
    for i in eligible:
        j=target[i][1]
        groups[j if j else -int(i)-1].append(int(i))
    order=list(groups);rng.shuffle(order)
    chunks=[]
    for j in order:
        v=groups[j];rng.shuffle(v)
        chunks.extend(v[k:k+4] for k in range(0,len(v),4))
    rng.shuffle(chunks)
    indices=[i for c in chunks for i in c]
    for k in range(0,len(indices),24):
        ix=indices[k:k+24]
        yield [pool[i] for i in ix],np.asarray([target[i][0] for i in ix],np.float32),np.asarray([target[i][1] for i in ix],np.int64)


def old_learner(a,ds,captures):
    """Keep existing best measured proposal network as an actual comparator."""
    p=a.trained
    receipt=read_sealed(p/"report.json")
    if (receipt["dataset"]!=ds["fingerprint"] or receipt["checkpoint_sha256"]!=file_sha256(p/"model.safetensors")
        or receipt["learner_sha256"]!=file_sha256(ROOT/"vision/building_proposal_correction.py")
        or set(receipt["capture_receipts"])!={v[1] for v in captures.values()}):
        raise ValueError("Historical proposal checkpoint contract differs")
    net=build_model()
    net.load_state_dict(load_file(str(p/"model.safetensors")),strict=True)
    return net.to(a.device).eval(),receipt


def inference(dense,quality,old,old_receipt,raw,rgb,valid,grid,device):
    pool=prepare(raw,valid)
    q=scores(quality,pool,rgb,valid,grid,device)
    native=full_fields(dense,np.moveaxis(rgb,-1,0),grid,device)
    base=independent_prediction([c for c in pool if c["family"]=="sam3"],valid)[0]
    proposals,old_scores,_,_=score_proposals(old,raw,rgb,valid,device)
    learned=select_scored(proposals,old_scores,valid,old_receipt["threshold"],allow_refined=False)[0]
    return pool,q,native,base,learned


def policies():
    # Predeclared and bounded; no Massachusetts-guided hyperparameter search.
    out=[]
    for source in ("sam3","all"):
        for t in (.20,.35,.50):
            out.append({"name":f"visual-{source}-{t}","mode":"visual","family":source,"threshold":t})
    for t in (.40,.55,.70):
        out.append({"name":f"discovery-{t}","mode":"discovery","threshold":t})
    for source in ("sam3","learned"):
        for t in (.55,.70):
            out.append({"name":f"add-{source}-{t}","mode":"add","family":source,"threshold":t})
    return out


def output(policy,pool,q,native,base,learned,valid):
    mode=policy["mode"];threshold=policy["threshold"]
    if mode=="visual":
        idx=[i for i,c in enumerate(pool) if policy["family"]=="all" or c["family"]=="sam3"]
        utility=.35*q[:,0]+.65*q[:,1]
        return select([pool[i] for i in idx],utility[idx],valid,threshold)[0]
    if mode=="discovery":return decode(native,valid,threshold=threshold)
    if mode=="add":
        anchor=base if policy["family"]=="sam3" else learned
        return protected_additions(anchor,decode(native,valid,threshold=threshold),native,valid,threshold)
    raise ValueError("Unknown locked policy")


def evaluate_validation(a,rows,indices,captures,cache,dense,quality,old,old_receipt):
    records=[]
    for i in indices:
        row=rows[i];raw,rgb,truth,valid=load_raw(rows,i,captures);grid=cache.get(row,rgb)
        p,q,native,base,learned=inference(dense,quality,old,old_receipt,raw,rgb,valid,grid,a.device)
        actual={"sam3_original":summarize(base,truth,valid),"learned_raw":summarize(learned,truth,valid)}
        for recipe in policies():actual[recipe["name"]]=summarize(output(recipe,p,q,native,base,learned,valid),truth,valid)
        # One fixed independent dense partition, not unlimited candidates.
        fresh=from_ids(decode(native,valid,.55),"lora","visual-native")
        ceilings={k:oracle(v,truth,valid,(1.,1.),core_area_m2=0)[0]["thresholds"] for k,v in (("original",raw),("plus_discovery",raw+fresh))}
        from vision.building_native_recovery import size_oracle
        from vision.building_complete_metrics import object_score
        size_detail={}
        for name,ids in (("sam3_original",base),("learned_raw",learned),("independent_discovery",decode(native,valid,.55))):
            size_detail[name]=object_score(ids,truth,valid,(1.,1.),threshold=.75,complete_only=True,minimum_pixels=4)["physical_area"]
        records.append({"id":row["id"],"region":row["region"],"group":row["group"],"actual":actual,"oracle":ceilings,
            "size_units":"native square pixels, not square metres","size_at75":size_detail,
            "oracle_sizes":{k:size_oracle(oracle(v,truth,valid,(1.,1.),core_area_m2=0)[0]) for k,v in (("original",raw),("plus_discovery",raw+fresh))}})
        print(json.dumps({"validation":row["id"],"original75":ceilings["original"]["0.75"]["matched"],"new75":ceilings["plus_discovery"]["0.75"]["matched"]}),flush=True)
    return records,aggregate(records)


def train(a):
    ds=load_dataset(a.training_dataset)
    rows=[r for r in ds["samples"] if r["split"] in ("train","validation")]
    ix=training_indices(rows,a.training_chips);val=[i for i,r in enumerate(rows) if r["split"]=="validation"]
    if not ix or not val:raise ValueError("Missing training/validation rows")
    disjoint([rows[i] for i in ix],[rows[i] for i in val])
    captures=load_captures(a,ds,rows)
    old,old_receipt=old_learner(a,ds,captures)
    prior=read_sealed(a.prior_validation);diagnostic=read_sealed(a.diagnostic)
    if prior["schema"]!="native-instance-quality-selection-validation" or prior["dataset"]!=ds["fingerprint"] or prior["identity"]["captures"]!={k:v[1] for k,v in captures.items()} or prior["prior_diagnostic"]!=diagnostic["sha256"]:
        raise ValueError("Earlier validation contract differs")
    if a.destination.exists():raise ValueError("Choose new destination; visual token caches are reusable")
    a.destination.mkdir(parents=True)
    rng=np.random.default_rng(731);torch.manual_seed(731)
    cache=VisualCache(a);dense=NativeDiscovery().to(a.device);quality=VisualQuality().to(a.device)
    dopt=torch.optim.AdamW(dense.parameters(),lr=3e-4,weight_decay=1e-4)
    qopt=torch.optim.AdamW(quality.parameters(),lr=3e-4,weight_decay=1e-4)
    history=[]
    for epoch in range(a.epochs):
        dense.train();quality.train()
        for n,i in enumerate(rng.permutation(ix),1):
            row=rows[i];raw,rgb,truth,valid=load_raw(rows,int(i),captures)
            grid=cache.get(row,rgb);pool=prepare(raw,valid)
            losses=[]
            for _ in range(a.crops):
                x,g,t=training_crop(rgb,truth,grid,rng)
                dopt.zero_grad(set_to_none=True)
                loss=dense_loss(dense(torch.from_numpy(x[None]).to(a.device),torch.from_numpy(g[None]).to(a.device)),torch.from_numpy(t[None]).to(a.device))
                if not torch.isfinite(loss):raise ValueError("Nonfinite dense loss")
                loss.backward();torch.nn.utils.clip_grad_norm_(dense.parameters(),1.,error_if_nonfinite=True);dopt.step()
                losses.append(float(loss.detach().cpu()))
            qs=[]
            for chosen,y,j in quality_batches(pool,truth,valid,rng,a.proposals_per_chip):
                values=list(proposal_inputs(chosen,rgb,valid,grid));x,z=zip(*values)
                qopt.zero_grad(set_to_none=True)
                logits=quality(torch.from_numpy(np.stack(x)).to(a.device),torch.from_numpy(np.stack(z)).to(a.device))
                loss=quality_loss(logits,torch.from_numpy(y).to(a.device),torch.from_numpy(j).to(a.device))
                if not torch.isfinite(loss):raise ValueError("Nonfinite quality loss")
                loss.backward();torch.nn.utils.clip_grad_norm_(quality.parameters(),1.,error_if_nonfinite=True);qopt.step()
                qs.append(float(loss.detach().cpu()))
            event={"epoch":epoch+1,"chip":n,"total":len(ix),"id":row["id"],"dense_loss":float(np.mean(losses)),"quality_loss":float(np.mean(qs)) if qs else None}
            history.append(event);print(json.dumps(event),flush=True)
    records,total=evaluate_validation(a,rows,val,captures,cache,dense,quality,old,old_receipt)
    for name,previous in (("sam3_original",diagnostic["aggregate"]["sam3"]),("learned_raw",diagnostic["aggregate"]["learned_raw"])):
        for t in ("0.5","0.75","0.9"):
            if any(total[name][t][k]!=previous[t][k] for k in ("tp","fp","fn")):raise ValueError("Original measured comparator differs: "+name)
    # Compare to strongest previous quality result, not merely raw SAM3.
    previous=prior["aggregate"][prior["selected"]]
    strongest=max((previous,total["sam3_original"],total["learned_raw"]),key=lambda m:m["0.75"]["f1"])
    gain=sum(r["oracle"]["plus_discovery"]["0.75"]["matched"]-r["oracle"]["original"]["0.75"]["matched"] for r in records)
    def passes(p):
        m=total[p["name"]]
        if p["mode"] in ("discovery","add") and gain<=0:return False
        return (m["0.75"]["f1"]>strongest["0.75"]["f1"] and m["0.5"]["f1"]>=strongest["0.5"]["f1"]
                and m["0.75"]["recall"]>=strongest["0.75"]["recall"])
    accepted=[p for p in policies() if passes(p)]
    selected=max(accepted,key=lambda p:total[p["name"]]["0.75"]["f1"]) if accepted else None
    # Retain every model for analysis without silently promoting it.
    for name,net in (("discovery",dense),("quality",quality)):
        save_file({k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()},str(a.destination/(name+".safetensors")))
    from vision.building_domain_recovery import domain_coverage
    report=sealed({"schema":SCHEMA,"dataset":ds["fingerprint"],"captures":{k:v[2] for k,v in captures.items()},
        "capture_receipts":{k:v[1] for k,v in captures.items()},"feature_sha256":file_sha256(MODULE),"backbone":cache.identity,
        "driver_sha256":file_sha256(Path(__file__)),"old_checkpoint":old_receipt["checkpoint_sha256"],
        "prior_validation":prior["sha256"],"diagnostic":diagnostic["sha256"],"training_chips":len(ix),
        "training_history":history,"domain_coverage":domain_coverage(ds),"seen_regions":sorted({rows[i]["region"] for i in ix+val}),
        "seen_groups":sorted({rows[i]["group"] for i in ix+val}),"seen_images":sorted({rows[i]["image_sha256"] for i in ix+val}),
        "aggregate":total,"samples":records,"selected":selected,"validation_improved":selected is not None,
        "discovery_oracle_gain75":gain,"strongest_comparator":strongest,"candidate_admission":"positive native oracle gain for discovery/add; preserve F1@50 and recall@75",
        "weights":{k:file_sha256(a.destination/(k+".safetensors")) for k in ("discovery","quality")},
        "test_evaluated":False,"qualified":False,"model_promoted":False})
    atomic_json(a.destination/"validation.json",report)
    print(json.dumps({"selected":selected,"validation_improved":selected is not None,"discovery_oracle_gain75":gain,
        "strongest_comparator":strongest,"aggregate":total},indent=2),flush=True)
    return report


def frozen_score(a):
    model=read_sealed(a.destination/"validation.json")
    if model["schema"]!=SCHEMA or model["feature_sha256"]!=file_sha256(MODULE) or model["driver_sha256"]!=file_sha256(Path(__file__)):
        raise ValueError("Visual model contract differs")
    if not model["selected"] and not a.diagnose_frozen:
        print("No policy passed Chicago admission; frozen scoring skipped. No model promoted.",flush=True)
        return
    ds,rows,plan=frozen(a)
    for row in rows:
        if row["region"] in model["seen_regions"] or row["group"] in model["seen_groups"] or row["image_sha256"] in model["seen_images"]:
            raise ValueError("Frozen geography overlaps training or selection")
    previous=read_sealed(a.previous);baseline=read_sealed(a.baseline_report)
    if previous["schema"]!="frozen-native-recovery-comparison" or previous["dataset"]!=ds["fingerprint"] or previous["plan"]!=plan["sha256"] or previous["historical"]!=baseline["sha256"]:
        raise ValueError("Historical frozen comparison differs")
    experts={}
    for name in FAMILIES:
        directory=a.workspace/name;m=manifest(directory,name);c=read_sealed(directory/"completed.json")
        ident=c["identity"]
        if (m["dataset"]!=ds["fingerprint"] or m["plan"]!=plan["sha256"] or m["halo"]!=a.halo or not m["suite"]
            or c["tiles"]!=len(m["tiles"]) or c["input"]!=m["sha256"] or ident!=previous["experts"][name]
            or any(ident.get(k)!=model["captures"][name].get(k) for k in CONTRACT)):
            raise ValueError("Frozen model identity differs")
        experts[name]=(directory,m,ident)
    cache=VisualCache(a)
    if cache.identity!=model["backbone"]:raise ValueError("Frozen pretrained backbone differs")
    dense=NativeDiscovery().to(a.device);quality=VisualQuality().to(a.device)
    for name,net in (("discovery",dense),("quality",quality)):
        p=a.destination/(name+".safetensors")
        if file_sha256(p)!=model["weights"][name]:raise ValueError("Trained weight differs")
        net.load_state_dict(load_file(str(p)),strict=True);net.eval()
    from vision.building_proposal_correction import load_reviewed
    old,old_receipt,_=load_reviewed(a.trained,{k:v[2] for k,v in experts.items()},rows,a.device)
    if old_receipt["checkpoint_sha256"]!=model["old_checkpoint"]:raise ValueError("Prior quality weights differ")
    records=[];area=ds["definition"]["provenance"]["core_area_m2"]
    prior={v["sample"]:v for v in previous["samples"]}
    for row,rgb,valid,gsd,extent,core,q,old_pool,receipts in original_pool(a,ds,rows,plan,baseline=baseline):
        raw=[]
        for name,(directory,m,ident) in experts.items():
            tiles=[t for t in m["tiles"] if t["sample"]==row["id"]]
            if [tuple(t["tile"]) for t in tiles]!=layout(valid.shape,m["tile_size"],m["stride"]):raise ValueError("Frozen tile coverage differs")
            local=[]
            for t in tiles:
                if t["source"]!=row["image_sha256"] or t["extent"]!=extent or t["core"]!=core:raise ValueError("Frozen source differs")
                rec=read_sealed(directory/"predictions"/("%06d.json"%t["tile_id"]))
                if rec["identity"]!=ident or rec["tile"]!=t:raise ValueError("Frozen candidate receipt differs")
                validate_pool(rec["candidates"],(m["tile_size"],m["tile_size"]))
                local.extend(place(rec["candidates"],t["tile"],valid,name))
            raw.extend(deduplicate(local,valid.shape))
        grid=cache.get(row,rgb,extent)
        p,q,native,base,learned=inference(dense,quality,old,old_receipt,raw,rgb,valid,grid,a.device)
        direct=decode(native,valid,.55)
        pred={"sam3_original":base,"learned_raw":learned,"independent_discovery":direct}
        if model["selected"]:pred["locked_policy"]=output(model["selected"],p,q,native,base,learned,valid)
        cut=roi_slice(core)
        with rasterio.open(row["paths"]["labels"]) as src:eligible=valid[cut]&(src.read_masks(1,window=raster_window(row))>0)
        with rasterio.open(row["paths"]["instances"]) as src:truth=src.read(1,window=raster_window(row))
        actual={}
        for name,v in pred.items():
            actual[name]={}
            for t in (.5,.75,.9):
                m=urban_score(v[cut],truth,eligible,gsd,threshold=t,core_area_m2=area)
                actual[name][str(t)]={**{k:m["core_"+k] for k in ("tp","fp","fn")},"sizes":m["sizes"]}
        fresh=from_ids(direct,"lora","visual-native")
        pools={"original":old_pool+raw,"plus_discovery":old_pool+raw+fresh}
        ceiling={k:oracle(clipped_pool(v,core,valid[cut]),truth,eligible,gsd,core_area_m2=area)[0]["thresholds"] for k,v in pools.items()}
        for t,m in ceiling["original"].items():
            v=prior[row["id"]]["oracle"]["all"]["thresholds"][t]
            if any(v[k]!=m[k] for k in ("matched","reference")):raise ValueError("Original frozen oracle differs")
        records.append({"sample":row["id"],"actual":actual,"oracle":ceiling})
        print(json.dumps({"sample":row["id"],"actual":{k:v["0.75"] for k,v in actual.items()},"oracle75":{k:v["0.75"] for k,v in ceiling.items()}}),flush=True)
    if {r["sample"] for r in records}!=set(prior) or len(records)!=len(prior):raise ValueError("Frozen scene coverage differs")
    total=aggregate(records);baseline_metrics=previous["aggregate"]["learned_raw"]
    for t in ("0.5","0.75","0.9"):
        if any(total["learned_raw"][t][k]!=baseline_metrics[t][k] for k in ("tp","fp","fn")):raise ValueError("Frozen learned baseline differs")
    chosen=total.get("locked_policy")
    improved=bool(chosen and chosen["0.75"]["f1"]>baseline_metrics["0.75"]["f1"] and chosen["0.5"]["f1"]>=baseline_metrics["0.5"]["f1"]
        and chosen["0.75"]["recall"]>=baseline_metrics["0.75"]["recall"])
    gain=sum(r["oracle"]["plus_discovery"]["0.75"]["matched"]-r["oracle"]["original"]["0.75"]["matched"] for r in records)
    if model["selected"] and model["selected"]["mode"] in ("discovery","add") and gain<=0:improved=False
    report=sealed({"schema":SCHEMA+"-frozen","dataset":ds["fingerprint"],"plan":plan["sha256"],"model":model["sha256"],
        "prior":previous["sha256"],"aggregate":total,"samples":records,"development_improved":improved,
        "validation_improved":model["validation_improved"],"policy":model["selected"],"discovery_oracle_gain75":gain,"test_evaluated":False,
        "qualified":False,"model_promoted":False})
    atomic_json(a.destination/"frozen.json",report)
    print(json.dumps({"aggregate":total,"development_improved":improved},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("train","score","all"))
    p.add_argument("--destination",type=Path,required=True)
    p.add_argument("--training-dataset",type=Path,default=ROOT/"data/building-training-expanded/dataset.json")
    p.add_argument("--work",type=Path,default=ROOT/"data/building-proposal-learning")
    p.add_argument("--trained",type=Path,default=ROOT/"data/building-proposal-learning/trained")
    p.add_argument("--feature-cache",type=Path,default=ROOT/"data/building-visual-features")
    p.add_argument("--backbone",type=Path,default=ROOT/"data/backbones/dinov3-vits16")
    p.add_argument("--prior-validation",type=Path,required=True)
    p.add_argument("--diagnostic",type=Path,required=True)
    p.add_argument("--previous",type=Path,required=True)
    p.add_argument("--baseline-report",type=Path,required=True)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--dataset",type=Path,default=ROOT/"data/building-urban48-development/dataset.json")
    p.add_argument("--results",type=Path,default=ROOT/"data/building-urban48-results")
    p.add_argument("--output",type=Path,default=ROOT/"data/building-urban48-upgrade")
    p.add_argument("--workspace",type=Path,default=ROOT/"data/building-proposal-learning/evaluation")
    p.add_argument("--halo",type=int,default=96)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--training-chips",type=int,default=48)
    p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--crops",type=int,default=2)
    p.add_argument("--proposals-per-chip",type=int,default=96)
    p.add_argument("--diagnose-frozen",action="store_true")
    p.add_argument("--authorized",action="store_true")
    p.set_defaults(suite=True,small_pass=False)
    a=p.parse_args()
    if not a.authorized or not 24<=a.training_chips<=576 or not 1<=a.epochs<=4 or not 1<=a.crops<=4 or not 24<=a.proposals_per_chip<=192:p.error("Explicit bounded study authorization required")
    if a.device=="cuda" and not torch.cuda.is_available():p.error("CUDA unavailable; no silent CPU fallback")
    torch.set_num_threads(min(4,torch.get_num_threads()))
    if a.action in ("train","all"):train(a)
    if a.action in ("score","all"):
        if (a.destination/"frozen.json").exists():raise ValueError("Preserve existing frozen report")
        frozen_score(a)
