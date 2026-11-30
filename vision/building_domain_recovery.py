"""Geographically balanced training and explicit portable ranker admission.

Domain robustness is an empirical objective, not a promise of invariance.
Do not use evaluation labels, pseudo labels or out-of-fold predictions of
unverified provenance to fit an operational score.
"""
from collections import defaultdict
from pathlib import Path
import numpy as np
from imagery.store import file_sha256
from .building_study_cache import read_sealed
from .building_native_recovery import evidence,ranker_scores,select,FAMILIES


def radiometric_view(rgb,rng):
    """Change acquisition appearance without changing any instance geometry."""
    from scipy import ndimage as ndi
    rgb=np.asarray(rgb,np.float32)
    if rgb.ndim!=3 or rgb.shape[0]!=3 or not np.isfinite(rgb).all() or np.any((rgb<0)|(rgb>255)):
        raise ValueError("Expected CHW native RGB")
    x=rgb/255.
    if rng.random()<.5:
        gamma=float(rng.uniform(.8,1.25))
        gain=rng.uniform(.85,1.15,(3,1,1))
        shift=rng.uniform(-.04,.04,(3,1,1))
        x=np.clip(np.power(x,gamma)*gain+shift,0,1)
    if rng.random()<.25:
        x=ndi.gaussian_filter(x,sigma=(0,float(rng.uniform(.2,.65)),float(rng.uniform(.2,.65))))
    if rng.random()<.25:
        x=np.clip(x+rng.normal(0,.012,x.shape),0,1)
    return np.ascontiguousarray(x*255,dtype=np.float32)


def region_order(rows,hardness,rng,count):
    """Balance region, then acquisition group, then chip."""
    from .building_learning import group_balanced_order
    if not rows or len(rows)!=len(hardness) or count<1:raise ValueError("Invalid domain sampling")
    regions=defaultdict(list)
    for i,r in enumerate(rows):regions[r["region"]].append(i)
    queues={}
    names=sorted(regions)
    for region,ix in regions.items():
        n=(count+len(names)-1)//len(names)
        local=group_balanced_order([rows[i]["group"] for i in ix],np.asarray(hardness)[ix],rng,n)
        queues[region]=iter([ix[i] for i in local])
    out=[]
    while len(out)<count:
        for region in rng.permutation(names):
            out.append(next(queues[region]))
            if len(out)==count:break
    return out


def domain_coverage(ds):
    """Read frozen provenance and count real geographically independent chips.

    No fabricated coverage and no test-label inspection for model selection.
    """
    groups=defaultdict(set);sources=defaultdict(set);scenes=defaultdict(set)
    labeled=defaultdict(int);definitions=defaultdict(set)
    for r in ds["samples"]:
        split=r["split"]
        groups[(split,r["region"])].add(r["group"])
        sources[split].add(r.get("source","unspecified"))
        scenes[split].add(r.get("scene","unknown"))
        definitions[split].add(r.get("label_definition","unspecified"))
        labeled[split]+=int("instances" in r["paths"])
    return {"groups_by_region":{s:{r:len(g) for (t,r),g in groups.items() if t==s}
            for s in ("train","validation","test")},
        "source_types":{k:sorted(v) for k,v in sources.items()},
        "scene_types":{k:sorted(v) for k,v in scenes.items()},
        "label_definitions":{k:sorted(v) for k,v in definitions.items()},
        "instance_chips":dict(labeled),"test_labels_used_for_selection":False}


def reviewed_ranker(directory,identities,rows,*,source_sha=None):
    """Accept only a numeric ranker whose model and feature contract matches.

    Never silently omit a missing family: feature support changes when
    available experts change. New families require a separate experiment.
    """
    path=Path(directory)
    m=read_sealed(path/"quality-model.json");report=read_sealed(path/"report.json")
    if (m.get("schema")!="reviewed-native-quality" or report.get("schema")!="native-recovery-development"
        or report.get("validation_improved") is not True or m["report_sha256"]!=report["sha256"]
        or m["dataset"]!=report["dataset"] or m.get("mode") not in ("native_rank","native_recovery")
        or not 0<m["threshold"]<1):
        raise ValueError("Quality ranker has no matching improved validation receipt")
    if m.get("feature_sha256")!=file_sha256(Path(__file__).with_name("building_native_recovery.py")):
        raise ValueError("Quality feature implementation differs")
    seen=set(m["seen_images"])
    if source_sha in seen or any(r["image_sha256"] in seen or r["region"] in m["seen_regions"]
            or r["group"] in m["seen_groups"] for r in rows):
        raise ValueError("Quality evaluation overlaps training or selection data")
    train={c["model"]:c for c in m["captures"]}
    if set(train)!=set(identities):raise ValueError("Quality ranker requires exact fitted source families")
    keys=("checkpoint_sha256","upstream_revision","implementation","auxiliary","scales","tile_size","stride")
    for f,t in train.items():
        i=identities[f]
        if not t.get("checkpoint_sha256") or any(t.get(k)!=i.get(k) for k in keys):
            raise ValueError("Quality ranker source identity differs: "+f)
    return m


def apply_ranker(model,pool,rgb,valid):
    p,x,_=evidence(pool,rgb,valid)
    if model["mode"]=="native_rank":
        idx=[i for i,c in enumerate(p) if not c["metadata"].get("native_recovery",False)]
        p=[p[i] for i in idx];x=x[idx]
    scores=ranker_scores(model["model"],x)
    return select(p,scores,valid,model["threshold"])
