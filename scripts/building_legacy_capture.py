"""Incrementally capture legacy experts with existing weights and environments.

No previous capture is overwritten. Use the exact validated checkpoint SHA
from the original study; only training and validation chips enter this work.
"""
import argparse,json,os,subprocess,sys
from pathlib import Path
from tempfile import TemporaryDirectory
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import rasterio
from imagery.store import file_sha256
from vision.building_dataset import load_dataset
from vision.building_external import upstream_identity,source_rgb
from vision.building_candidate_pool import records_to_candidates,clip_candidate,validate_pool
from vision.building_proposal_correction import unique_pool
from vision.building_native_recovery import semantic_partitions
from vision.building_study_cache import open_workspace,read_sealed,sealed
from scripts.building_urban_upgrade import atomic_json,hashes
from scripts.building_multiregion import MODELS,reference_identity,find_weights,conda_command
from scripts.building_external_predict import safe_load,unibuild_loader,pix2poly_loader,isolated_sam_predict

FAMILY={"pix2poly":"pix","sampolybuild":"sam","unibuild":"semantic"}


def capture(a):
    import torch
    if not a.authorized or not torch.cuda.is_available():raise ValueError("Authorized CUDA execution required")
    ds=load_dataset(a.dataset)
    rows=[{**r,"index":i} for i,r in enumerate(r for r in ds["samples"] if r["split"] in ("train","validation"))]
    old,settings=reference_identity(a.study,a.model)
    root=a.upstream.resolve();checkpoint=a.checkpoint.resolve()
    if upstream_identity(a.model,root,checkpoint,authorized=True)!=old:raise ValueError("Legacy checkpoint or upstream differs")
    family=FAMILY[a.model]
    ident={"model":family,"input":ds["fingerprint"],"external_identity":old,
        "checkpoint_sha256":old["checkpoint_sha256"],"device":"cuda",
        "implementation":hashes(("scripts/building_legacy_capture.py","scripts/building_external_predict.py",
                                 "vision/building_native_recovery.py")),
        "pix_variant":settings.get("pix_variant"),"encoder_cache":settings.get("encoder_cache"),"torch":str(torch.__version__)}
    work,digest=open_workspace(a.work/("training-"+family),{"schema":"proposal-training-capture","identity":ident},True)
    if (work/"completed.json").exists():
        c=read_sealed(work/"completed.json")
        if c["workspace"]!=digest or c["samples"]!=len(rows) or c["identity"]!=ident:raise ValueError("Legacy completion differs")
    pending=[]
    for r in rows:
        p=work/("%06d.json"%r["index"])
        if p.exists():
            c=read_sealed(p)
            if c["workspace"]!=digest or c["id"]!=r["id"] or c["image"]!=r["image_sha256"]:raise ValueError("Legacy cached sample differs")
        else:pending.append(r)
    if pending:
        safe_load(torch);sys.dont_write_bytecode=True
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        cwd=Path.cwd();sys.path.insert(0,str(root));os.chdir(root)
        try:
            predict=None
            if a.model=="unibuild":predict=unibuild_loader(checkpoint,"cuda")
            if a.model=="pix2poly":predict=pix2poly_loader(checkpoint,"cuda",settings.get("pix_variant") or "inria",bool(settings.get("encoder_cache")))
            step=16 if a.model=="sampolybuild" else 1
            for offset in range(0,len(pending),step):
                batch=pending[offset:offset+step]
                seed=731+batch[0]["index"];torch.manual_seed(seed);np.random.seed(seed)
                if predict is None:
                    with TemporaryDirectory(prefix=".legacy-sam-",dir=work) as temp:
                        payload,_=isolated_sam_predict(checkpoint,root,batch,Path(temp),.3,seed,old)
                else:payload={batch[0]["index"]:predict(source_rgb(batch[0]["paths"]["image"]))}
                for r in batch:
                    with rasterio.open(r["paths"]["image"]) as src:
                        valid=(src.read_masks([1,2,3])>0).all(0)
                    value=payload[r["index"]]
                    if family=="semantic":pool=semantic_partitions(value,valid)
                    else:
                        raw,_=records_to_candidates(value,valid.shape,family=family,source=a.model)
                        pool=[c for x in raw if (c:=clip_candidate(x,(0,0,*valid.shape),valid)) is not None]
                    pool=unique_pool(pool);validate_pool(pool,valid.shape)
                    atomic_json(work/("%06d.json"%r["index"]),sealed({"workspace":digest,"id":r["id"],
                        "image":r["image_sha256"],"candidates":pool}))
                    print(json.dumps({"model":a.model,"sample":r["index"]+1,"total":len(rows),"candidates":len(pool)}),flush=True)
        finally:
            os.chdir(cwd);sys.path.remove(str(root))
    if upstream_identity(a.model,root,checkpoint,authorized=True)!=old:raise ValueError("Legacy source changed")
    atomic_json(work/"completed.json",sealed({"workspace":digest,"samples":len(rows),"identity":ident,"qualified":False}))


def launch(a):
    if not a.authorized:raise ValueError("Explicit authorization required")
    for name in a.models:
        existing=a.work/("training-"+FAMILY[name])
        if (existing/"completed.json").exists():
            # Full per-sample verification occurs in the recovery reader.
            c=read_sealed(existing/"completed.json")
            m=read_sealed(existing/"identity.json")
            if c["workspace"]!=m["sha256"] or c["identity"]!=m["identity"]:raise ValueError("Legacy completion differs")
            print(f"{name}: existing complete cache preserved",flush=True);continue
        identity,_=reference_identity(a.study,name)
        _,upstream,env=MODELS[name]
        checkpoint=find_weights(a.data,identity["checkpoint_sha256"])
        cmd=[str(Path(__file__).resolve()),"capture","--model",name,"--dataset",str(a.dataset),
             "--study",str(a.study),"--work",str(a.work),"--upstream",str(a.data/"upstream"/upstream),
             "--checkpoint",str(checkpoint),"--authorized"]
        subprocess.run(conda_command(env,cmd),check=True,cwd=ROOT)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("capture","all"))
    p.add_argument("--models",nargs="+",choices=tuple(FAMILY),default=list(FAMILY))
    p.add_argument("--model",choices=tuple(FAMILY))
    p.add_argument("--dataset",type=Path,default=ROOT/"data/building-training-expanded/dataset.json")
    p.add_argument("--study",type=Path,default=ROOT/"data/building-qualification-20261128-144423")
    p.add_argument("--work",type=Path,default=ROOT/"data/building-proposal-learning")
    p.add_argument("--data",type=Path,default=ROOT/"data")
    p.add_argument("--upstream",type=Path)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--authorized",action="store_true")
    a=p.parse_args()
    for k in ("work","data","study","dataset","upstream","checkpoint"):
        if getattr(a,k) is not None:setattr(a,k,getattr(a,k).resolve())
    if a.action=="capture" and not all((a.model,a.upstream,a.checkpoint)):p.error("Capture requires model, upstream and checkpoint")
    if len(a.models)!=len(set(a.models)):p.error("Duplicate models")
    {"capture":capture,"all":launch}[a.action](a)
