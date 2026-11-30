"""Reuse the existing native DINO checkpoint for independent dense discovery.

Optional bounded warm-start training uses the new pixel-space objective.
The default capture does NOT train; no existing checkpoint is overwritten.
"""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from imagery.store import file_sha256
from vision.building_dataset import load_dataset
from vision.building_native_experiment import read_row,full_fields,normalize
from vision.building_native_instance import HEADS,NativeDino,native_targets
from vision.building_dense_recovery import dense_pool,dense_instances,native_loss
from vision.building_complete_metrics import object_score
from vision.building_study_cache import open_workspace,read_sealed,sealed
from scripts.building_urban_upgrade import atomic_json,hashes


def load_model(a,ds):
    import torch
    from safetensors.torch import load_file
    from vision.building_dino import load_backbone
    old=json.loads((a.checkpoint/"report.json").read_text(encoding="utf-8"))
    weights=a.checkpoint/"model.safetensors"
    if (old.get("schema")!="native-instance-experiment-1" or old.get("dataset")!=ds["fingerprint"]
        or old.get("heads")!=list(HEADS) or old.get("checkpoint_sha256")!=file_sha256(weights)
        or old.get("test_evaluated") is not False):
        raise ValueError("Native checkpoint and dataset contract differs")
    train=[r for r in ds["samples"] if r["split"]=="train"]
    val=[r for r in ds["samples"] if r["split"]=="validation"]
    for r in val:
        if (r["region"] in old["train_regions"] or r["group"] in old["train_groups"]
                or r["image_sha256"] in old["train_image_sha256"]):
            raise ValueError("Native checkpoint trained on validation geography")
    if not 64<=old["tile_size"]<=512 or old["tile_size"]%32 or not 0<=old["halo"]<old["tile_size"]//2:
        raise ValueError("Invalid native checkpoint grid")
    if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    enc,ident=load_backbone(a.backbone)
    if ident!=old["backbone"]:raise ValueError("Native backbone differs")
    net=NativeDino(enc)
    net.load_state_dict(load_file(str(weights)),strict=True)
    net.to(a.device).eval()
    return net,old,train,val


def image_only(row):
    import rasterio
    with rasterio.open(row["paths"]["image"]) as src:
        x=src.read([1,2,3],masked=True)
        if np.ma.getmaskarray(x).any() or not np.isfinite(x.data).all() or np.any((x.data<0)|(x.data>255)):
            raise ValueError("Incomplete native image observation")
    return np.asarray(x.data,np.float32)


def capture(a,ds,net,old):
    rows=[r for r in ds["samples"] if r["split"] in ("train","validation")]
    ident={"model":"lora","input":ds["fingerprint"],"checkpoint_sha256":old["checkpoint_sha256"],
        "backbone":old["backbone"],"tile_size":old["tile_size"],"halo":old["halo"],
        "implementation":hashes(("vision/building_dense_recovery.py","vision/building_native_experiment.py",
                                 "vision/building_native_instance.py","vision/building_native_graph.py")),
        "device":a.device,"training_predictions_in_sample":True,
        "validation_used_for_checkpoint_selection":True}
    work,digest=open_workspace(a.output,{"schema":"proposal-training-capture","identity":ident},True)
    for i,r in enumerate(rows):
        path=work/("%06d.json"%i)
        if path.exists():
            rec=read_sealed(path)
            if rec["workspace"]!=digest or rec["id"]!=r["id"] or rec["image"]!=r["image_sha256"]:
                raise ValueError("Dense native cache differs")
            continue
        rgb=image_only(r);valid=np.ones(rgb.shape[1:],bool)
        raw=full_fields(net,rgb,old["tile_size"],old["halo"],a.device)
        pool=dense_pool(raw,valid,old["tile_size"])
        atomic_json(path,sealed({"workspace":digest,"id":r["id"],"image":r["image_sha256"],"candidates":pool}))
        print(json.dumps({"model":"lora","sample":i+1,"total":len(rows),"candidates":len(pool)}),flush=True)
    atomic_json(work/"completed.json",sealed({"workspace":digest,"samples":len(rows),"identity":ident,"qualified":False}))


def evaluate(net,old,val,device):
    from vision.building_native_instance import decode_native
    total={k:{str(t):dict(tp=0,fp=0,fn=0) for t in (.5,.75,.9)} for k in ("original","dense")}
    for r in val:
        rgb,ids=read_row(r);valid=np.ones(ids.shape,bool)
        raw=full_fields(net,rgb,old["tile_size"],old["halo"],device)
        for k,decoder in (("original",decode_native),("dense",dense_instances)):
            pred,_=decoder(raw,valid,offset_scale=old["tile_size"])
            for t in (.5,.75,.9):
                m=object_score(pred,ids,valid,threshold=t,complete_only=True,minimum_pixels=4)
                for n in ("tp","fp","fn"):total[k][str(t)][n]+=m[n]
    for a in total.values():
        for m in a.values():m["f1"]=2*m["tp"]/max(1,2*m["tp"]+m["fp"]+m["fn"])
    return total


def improve(a,ds,net,old,train,val):
    import torch
    from safetensors.torch import save_file
    from vision.building_domain_recovery import region_order,radiometric_view,domain_coverage
    from vision.building_dino import inject_lora,merge_lora
    import copy
    if a.output.exists():raise ValueError("Choose a fresh warm-start output")
    # The previously trained encoder stays frozen. Only the native detail
    # decoder and the existing identity head are adapted; no new backbone.
    net.encoder.requires_grad_(False)
    adapted=inject_lora(net.encoder,a.adapt_rank) if a.adapt_rank else []
    enc=[p for p in net.encoder.parameters() if p.requires_grad]
    other=[p for k,p in net.named_parameters() if not k.startswith('encoder.') and p.requires_grad]
    params=[{'params':other,'lr':5e-5}]
    if enc:params.append({'params':enc,'lr':1e-5})
    opt=torch.optim.AdamW(params,weight_decay=1e-4)
    rng=np.random.default_rng(731);torch.manual_seed(731)
    baseline=evaluate(net,old,val,a.device)
    print(json.dumps({"before":baseline}),flush=True)
    best=max(baseline[k]["0.75"]["f1"] for k in baseline)
    baseline50=max(baseline[k]["0.5"]["f1"] for k in baseline)
    a.output.mkdir(parents=True)
    accepted=False;history=[]
    size=old["tile_size"]
    for epoch in range(a.epochs):
        net.train();net.encoder.eval()
        order=region_order(train,np.ones(len(train)),rng,a.steps)
        losses=[]
        for i in order:
            rgb,ids=read_row(train[i]);h,w=ids.shape
            if min(h,w)<size:raise ValueError("Native chip smaller than training grid")
            # Select complete small objects and challenging densely populated
            # windows half of the time; preserve unbiased/background sampling.
            candidates=[(int(rng.integers(h-size+1)),int(rng.integers(w-size+1))) for _ in range(4)]
            if rng.random()<.5:
                def hardness(origin):
                    y,x=origin;z=ids[y:y+size,x:x+size]
                    j,n=np.unique(z[z>0],return_counts=True)
                    return len(j)+2*int((n<128).sum())
                y,x=max(candidates,key=hardness)
            else:y,x=candidates[0]
            turns=int(rng.integers(4))
            img=np.ascontiguousarray(np.rot90(rgb[:,y:y+size,x:x+size],turns,axes=(-2,-1)))
            truth=np.ascontiguousarray(np.rot90(ids[y:y+size,x:x+size],turns))
            img=radiometric_view(img,rng)
            inp=torch.from_numpy(normalize(img)[None]).to(a.device)
            tar=torch.from_numpy(native_targets(truth)[None]).to(a.device)
            tid=torch.from_numpy(truth[None]).to(a.device)
            opt.zero_grad(set_to_none=True);loss=native_loss(net(inp),tar,tid)
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite native warm-start loss")
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step();losses.append(float(loss.detach().cpu()))
        val_result=evaluate(net,old,val,a.device)
        score=val_result["dense"]["0.75"]["f1"]
        event={"epoch":epoch+1,"loss":float(np.mean(losses)),"validation":val_result}
        history.append(event);print(json.dumps(event),flush=True)
        if score>best and val_result["dense"]["0.5"]["f1"]>=baseline50:
            best=score;accepted=True
            # Merge into a CPU copy, not the live trainable network. The saved
            # artifact retains the original ten-head checkpoint format.
            merged=copy.deepcopy(net).cpu().eval();merge_lora(merged)
            save_file({k:v.detach().contiguous() for k,v in merged.state_dict().items()},str(a.output/"model.safetensors"))
            del merged
    report={**old,"parent_checkpoint_sha256":old["checkpoint_sha256"],"warm_start":True,
            "objective":"native-pixel-offset-object-iou","adapted_attention":adapted,
            "domain_coverage":domain_coverage(ds),"region_balanced":True,"radiometric_augmentation":True,"validation_before":baseline,"warm_start_history":history,
            "validation_improved":accepted,"qualified":False,"model_promoted":False}
    if accepted:report["checkpoint_sha256"]=file_sha256(a.output/"model.safetensors")
    else:report.pop("checkpoint_sha256",None)
    atomic_json(a.output/"report.json",sealed(report))
    print(json.dumps({"validation_improved":accepted,"best_f1_75":best},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("capture","validate","improve"))
    p.add_argument("--dataset",type=Path,default=ROOT/"data/building-training-expanded/dataset.json")
    p.add_argument("--checkpoint",type=Path,default=ROOT/"data/native-instance-training")
    p.add_argument("--backbone",type=Path,default=ROOT/"data/backbones/dinov3-vits16")
    p.add_argument("--output",type=Path)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--adapt-rank",type=int,default=0,choices=(0,4,8,16))
    p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--steps",type=int,default=96)
    p.add_argument("--authorized",action="store_true")
    a=p.parse_args()
    if not a.authorized or not 1<=a.epochs<=6 or not 16<=a.steps<=576:p.error("Explicit authorization and bounded experiment required")
    if a.output is None:
        if a.action=="capture":a.output=ROOT/"data/building-proposal-learning/training-lora"
        else:p.error("Fresh --output required")
    ds=load_dataset(a.dataset);net,old,train,val=load_model(a,ds)
    if a.action=="capture":capture(a,ds,net,old)
    elif a.action=="improve":improve(a,ds,net,old,train,val)
    else:
        if a.output.exists():raise ValueError("Choose a fresh output")
        atomic_json(a.output/"report.json",sealed({"dataset":ds["fingerprint"],"checkpoint":old["checkpoint_sha256"],
            "validation":evaluate(net,old,val,a.device),"test_evaluated":False,"qualified":False}))
