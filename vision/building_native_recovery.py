"""Native-grid evidence recovery: bounded proposals, calibrated quality and honest ablation.

No changes to historical producer or learner hashes. All geometric operations
use only observable image data and actual model predictions. Labels are used
solely by the offline supervision/evaluation functions.
"""
from collections import defaultdict
import numpy as np
from scipy import ndimage as ndi
from .building_candidate_pool import (candidate, mask, window, validate_pool,
    optimize_conflicts, MAX_CANDIDATES, MAX_MASK_PIXELS)
from .building_proposal_correction import unique_pool
from .building_complete_metrics import object_score

FAMILIES=("pix","sam","semantic","baseline","lora","hisup","sam3","acpv","loft",
          "hot-dino-large","rsprompter","polyworld","polyrcnn","roipoly",
          "polyfootnet","mrpolybuild","satlas-building")


def evidence(pool,rgb,valid,*,recover=False):
    """Compare native masks using distinct model families, not prompt counts."""
    validate_pool(pool,valid.shape)
    pool=unique_pool(pool)
    # Remove unscorable tiny masks and invalid ownership before fitting or selection.
    pool=[c for c in pool if mask(c).sum()>=4 and not (mask(c)&~valid[window(c)]).any()
          and (c["family"]!="loft" or c["source"].split("@")[0]=="footprint")]
    masks=[mask(c) for c in pool];areas=np.array([m.sum() for m in masks])
    bins=defaultdict(list)
    def keys(c):
        y,x,h,w=c["box"]
        return [(a,b) for a in range(y//64,(y+h-1)//64+1) for b in range(x//64,(x+w-1)//64+1)]
    for i,c in enumerate(pool):
        for k in keys(c):bins[k].append(i)
    gray=rgb.astype(np.float32).mean(2)/255.
    grad=np.hypot(ndi.sobel(gray,axis=0),ndi.sobel(gray,axis=1))/8.
    # Independent family occupancy maps. Duplicate prompts never add votes.
    votes={}
    for c,m in zip(pool,masks):
        if c["metadata"].get("native_recovery",False):continue
        if c["family"] not in votes:votes[c["family"]]=np.zeros(valid.shape,bool)
        votes[c["family"]][window(c)] |= m
    def overlap(i,j):
        y,x,h,w=pool[i]["box"];a,b,d,e=pool[j]["box"]
        yy,xx=max(y,a),max(x,b);Y,X=min(y+h,a+d),min(x+w,b+e)
        if Y<=yy or X<=xx:return 0.
        n=(masks[i][yy-y:Y-y,xx-x:X-x]&masks[j][yy-a:Y-a,xx-b:X-b]).sum()
        return float(n/(areas[i]+areas[j]-n))
    features=[];new=[];seen=set()
    budget=MAX_MASK_PIXELS-sum(c["box"][2]*c["box"][3] for c in pool)
    for i,(c,m,n) in enumerate(zip(pool,masks,areas)):
        y,x,h,w=c["box"];sl=window(c);f=c["family"]
        peers={}
        near={j for k in keys(c) for j in bins[k] if j!=i}
        # Prefer actual spatial overlap; cap per family rather than let one
        # chatty model monopolize the neighbor budget.
        groups=defaultdict(list)
        for j in near:
            if pool[j]["metadata"].get("native_recovery",False):continue
            a,b,d,e=pool[j]["box"]
            inter=max(0,min(y+h,a+d)-max(y,a))*max(0,min(x+w,b+e)-max(x,b))
            if inter:groups[pool[j]["family"]].append((inter/(h*w+d*e-inter),j))
        for family,group in groups.items():
            peers[family]=max(((overlap(i,j),j) for _,j in sorted(group,reverse=True)[:24]),default=(0.,i))
        other=[v[0] for k,v in peers.items() if k!=f]
        support=[float(v[sl][m].mean()) for k,v in votes.items() if k!=f]
        local=gray[sl];boundary=m&~ndi.binary_erosion(m)
        # Compare inside vs local exterior, including tight rectangular masks.
        sy=slice(max(0,y-3),min(valid.shape[0],y+h+3))
        sx=slice(max(0,x-3),min(valid.shape[1],x+w+3))
        patch=np.zeros(valid[sy,sx].shape,bool)
        patch[y-sy.start:y-sy.start+h,x-sx.start:x-sx.start+w]=m
        ring=ndi.binary_dilation(patch,iterations=2)&~patch&valid[sy,sx]
        outer=gray[sy,sx][ring]
        score=c["native_score"]
        scale=c["metadata"].get("inference_scale",1.)
        features.append([np.log1p(n),np.log1p(h),np.log1p(w),n/(h*w),
            min(h,w)/max(h,w),float(boundary.sum()/n),float((ndi.binary_fill_holes(m)&~m).sum()/n),
            float(local[m].mean()),float(local[m].std()),float(grad[sl][boundary].mean()),
            float(abs(local[m].mean()-outer.mean())) if len(outer) else 0.,
            .5 if score is None else score,float(score is not None),
            float(c["metadata"].get("tile_edge",False)),float(scale),
            max(other,default=0.),float(sum(q>=.5 for q in other)),max(support,default=0.),
            float(np.mean(support)) if support else 0.,float(peers.get(f,(0.,i))[0]),
            float(c["metadata"].get("native_recovery",False)),
            *[float(f==k) for k in FAMILIES]])
        if not recover:continue
        # Only create geometry from independently corroborating masks.
        # Preserve originals and measure additive oracle separately.
        q,j=max((v for k,v in peers.items() if k!=f),default=(0.,i))
        if not .45<=q<.98 or tuple(sorted((i,j))) in seen:continue
        seen.add(tuple(sorted((i,j))))
        a,b,d,e=pool[j]["box"];yy,xx=min(y,a),min(x,b);Y,X=max(y+h,a+d),max(x+w,b+e)
        left=np.zeros((Y-yy,X-xx),bool);right=left.copy()
        left[y-yy:y-yy+h,x-xx:x-xx+w]=m
        right[a-yy:a-yy+d,b-xx:b-xx+e]=masks[j]
        for op,geometry in (("intersection",left&right),("union",left|right)):
            if geometry.sum()<4 or ndi.label(geometry)[1]!=1:continue
            # Do not fill a hole present in both observations.
            if op=="union" and ((ndi.binary_fill_holes(left)&~left)&(ndi.binary_fill_holes(right)&~right)&geometry).any():continue
            if np.array_equal(geometry,left) or np.array_equal(geometry,right):continue
            out=candidate(geometry,offset=(yy,xx),family=f,source="native-peer-"+op,
                representation="derived_mask",metadata={"native_recovery":True,"peer_family":pool[j]["family"]})
            size=out["box"][2]*out["box"][3]
            if len(new)<min(384,MAX_CANDIDATES-len(pool)) and size<=budget:
                new.append(out);budget-=size
    return pool,np.asarray(features,float).reshape(-1,21+len(FAMILIES)),new


def labels(pool,truth,valid):
    """Exact native-grid targets using the same complete-reference protocol.

    Excluded references and invalid support cannot become hard negatives.
    """
    values,n=np.unique(truth[valid],return_counts=True)
    areas=dict(zip(values.tolist(),n.tolist()))
    ignored=set(np.unique(truth[valid&~ndi.binary_erosion(valid)]))-{0}
    result=[]
    for c in pool:
        m=mask(c);sl=window(c);ids,counts=np.unique(truth[sl][m],return_counts=True)
        if sum(int(k) for j,k in zip(ids,counts) if j in ignored)>=m.sum()*.5:
            result.append((-1.,0));continue
        matches=[(float(k/(m.sum()+areas[int(j)]-k)),int(j))
                 for j,k in zip(ids,counts) if j>0 and j not in ignored]
        result.append(max(matches,default=(0.,0)))
    return result


def balanced_samples(pool,x,targets,group,rng,limit=192):
    """Select diverse real objects, hard negatives and quality strata."""
    strata=defaultdict(list)
    for i,(q,j) in enumerate(targets):
        if q<0:continue
        level=0 if q<.25 else 1 if q<.5 else 2 if q<.75 else 3
        # A particular reference/family/quality bin can contribute only one
        # row per round, regardless of its number of duplicate proposals.
        obj=j if j else ("background",pool[i]["box"][0]//32,pool[i]["box"][1]//32)
        key=(level,obj,pool[i]["family"],int(x[i,0]>=np.log1p(128)))
        strata[key].append(i)
    for v in strata.values():rng.shuffle(v)
    keys=list(strata);rng.shuffle(keys)
    selected=[]
    by_level=defaultdict(list)
    for k in keys:by_level[k[0]].append(k)
    while len(selected)<limit and any(by_level.values()):
        for level in range(4):
            queue=by_level[level]
            if not queue or len(selected)>=limit:continue
            k=queue.pop(0);selected.append(strata[k].pop())
            if strata[k]:queue.append(k)
    if not selected:return []
    counts=defaultdict(int)
    for i in selected:
        q,j=targets[i];obj=j if j else ("background",pool[i]["box"][0]//32,pool[i]["box"][1]//32)
        counts[(obj,pool[i]["family"])]+=1
    return [(x[i],float(targets[i][0]>=.75),group,1./counts[(targets[i][1] or ("background",pool[i]["box"][0]//32,pool[i]["box"][1]//32),pool[i]["family"])]) for i in selected]


def fit(rows):
    from sklearn.ensemble import HistGradientBoostingClassifier
    if len(rows)<200 or len({r[2] for r in rows})<4 or len({r[1] for r in rows})!=2:
        raise ValueError("Insufficient independent positive/negative quality supervision")
    x=np.stack([r[0] for r in rows]);y=np.array([r[1] for r in rows])
    weights=np.array([r[3] for r in rows]);groups=defaultdict(list)
    for i,r in enumerate(rows):groups[r[2]].append(i)
    for ix in groups.values():weights[ix]/=weights[ix].sum()
    weights*=len(weights)/weights.sum()
    net=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,min_samples_leaf=20,
        learning_rate=.08,l2_regularization=2.,random_state=731,early_stopping=False)
    net.fit(x,y,sample_weight=weights)
    return net


def select(pool,p,valid,threshold):
    """Threshold-relative utility; validation chooses the operating point.

    Fit scores are not assumed calibrated and the graph is not exact F1.
    """
    p=np.asarray(p,float)
    if p.shape!=(len(pool),) or not np.isfinite(p).all() or np.any((p<0)|(p>1)) or not 0<threshold<1:
        raise ValueError("Invalid native quality scores")
    best={}
    for i,c in enumerate(pool):
        if p[i]<=threshold or ndi.label(mask(c))[1]!=1:continue
        key=(tuple(c["box"]),tuple(c["runs"]))
        if key not in best or p[i]>p[best[key]]:best[key]=i
    # Existing graph optimizer subtracts .25 internally. Shift it so the
    # weight represents the chosen marginal utility, not an unrelated floor.
    utility=.25+100*np.maximum(0,p-threshold)
    chosen,trace=optimize_conflicts(pool,list(best.values()),utility)
    ids=np.zeros(valid.shape,np.int32)
    for j,i in enumerate(chosen,1):
        c=pool[i];w=window(c);m=mask(c)
        if (ids[w][m]>0).any() or (m&~valid[w]).any():raise ValueError("Invalid instance ownership")
        ids[w][m]=j
    return ids,trace


def summarize(pred,truth,valid):
    result={}
    for t in (.5,.75,.9):
        m=object_score(pred,truth,valid,threshold=t,complete_only=True,minimum_pixels=4)
        result[str(t)]={k:m[k] for k in ("tp","fp","fn","f1")}
    return result


def size_oracle(report):
    bins={"under_64px":[0,0],"64_to_255px":[0,0],"256px_plus":[0,0]}
    for r in report["references"]:
        a=r["area_m2"];k="under_64px" if a<64 else "64_to_255px" if a<256 else "256px_plus"
        bins[k][0]+=1;bins[k][1]+=int(r["best_iou"]>=.75)
    return {k:{"reference":n,"matched75":m} for k,(n,m) in bins.items()}


def semantic_partitions(probability,valid):
    """Independent semantic discovery at multiple native sizes, not a mask gate."""
    from .building_candidate_pool import from_ids
    from .building_instances import separate_components
    q=np.asarray(probability,np.float32)
    if q.shape!=valid.shape or not np.isfinite(q[valid]).all() or np.any((q[valid]<0)|(q[valid]>1)):
        raise ValueError("Invalid native semantic evidence")
    q=np.where(valid,q,0)
    out=[]
    for t,seed in ((.35,3),(.50,3),(.50,6),(.65,6),(.50,12)):
        ids=separate_components(valid&(q>=t),q,seed_distance=seed,adaptive=True)
        for c in from_ids(ids,"semantic",f"semantic-native-{t}-{seed}"):
            if mask(c).sum()<4:continue
            c["native_score"]=float(q[window(c)][mask(c)].mean())
            out.append(c)
    out=unique_pool(out)
    validate_pool(out,valid.shape)
    return out


def export_ranker(net):
    """Explicit numeric tree contract; no pickle or executable model objects."""
    trees=[]
    for iteration in net._predictors:
        if len(iteration)!=1:raise ValueError("Expected binary quality ranker")
        nodes=iteration[0].nodes
        if nodes["is_categorical"].any():raise ValueError("Categorical split is unsupported")
        trees.append([[float(n["value"]),int(n["feature_idx"]),float(n["num_threshold"]),
            int(n["left"]),int(n["right"]),bool(n["is_leaf"])] for n in nodes])
    return {"schema":"native-quality-trees","feature_count":21+len(FAMILIES),
            "family_order":list(FAMILIES),"bias":float(net._baseline_prediction.ravel()[0]),"trees":trees}


def ranker_scores(model,x):
    from scipy.special import expit
    x=np.asarray(x,float)
    nfeatures=21+len(FAMILIES)
    if (model.get("schema")!="native-quality-trees" or model.get("family_order")!=list(FAMILIES)
        or model.get("feature_count")!=nfeatures or x.ndim!=2 or x.shape[1]!=nfeatures
        or not np.isfinite(x).all() or not np.isfinite(model["bias"]) or not 1<=len(model["trees"])<=256):
        raise ValueError("Invalid portable quality model")
    result=np.full(len(x),model["bias"],float)
    for tree in model["trees"]:
        if not 1<=len(tree)<=255:raise ValueError("Invalid quality tree size")
        for i,node in enumerate(tree):
            if len(node)!=6:raise ValueError("Invalid quality node")
            val,f,t,l,r,leaf=node
            if not np.isfinite([val,t]).all() or not 0<=f<nfeatures:raise ValueError("Invalid quality split")
            if not leaf and not (i<l<len(tree) and i<r<len(tree)):raise ValueError("Cyclic quality tree")
        current=np.zeros(len(x),int)
        a=np.asarray(tree,float)
        for _ in range(len(tree)):
            leaf=a[current,5].astype(bool)
            if leaf.all():break
            rows=np.flatnonzero(~leaf);node=a[current[rows]]
            current[rows]=np.where(x[rows,node[:,1].astype(int)]<=node[:,2],node[:,3],node[:,4]).astype(int)
        else:raise ValueError("Quality traversal did not terminate")
        result+=a[current,0]
    return expit(result)
