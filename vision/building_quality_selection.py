"""Native candidate quality and selective multi-view reconstruction.

Train on actual cached proposals with native-grid IoU targets. No reference
data enters features, consensus, packing, or operational inference. Legacy
producer and proposal-network files remain unchanged for cache compatibility.
"""
from collections import defaultdict
import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit
from .building_candidate_pool import (candidate, mask, window, validate_pool,
    optimize_conflicts, MAX_CANDIDATES, MAX_MASK_PIXELS)
from .building_urban_fusion import topology

# Do not compare uncalibrated model confidence between families.
FAMILIES=("sam3","hisup","polyworld")
SCHEMA="native-instance-quality-selection"
FEATURES=("log_area","log_h","log_w","fill","elongation","boundary_fraction",
          "hole_fraction","gray_mean","gray_std","edge_strength","edge_contrast",
          "context_contrast","native_score","score_present","tile_edge","scale",
          "same_iou","same_mean","same_views","peer_iou","peer_mean","peer_count",
          "is_consensus","consensus_views","source_polygon","source_mask",
          *FAMILIES)


def key(c):
    return c["family"],tuple(c["box"]),tuple(c["runs"])


def view(c):
    # Multiple text prompts on one SAM3 image are not independent views.
    return tuple(c["metadata"].get("tile",[])),float(c["metadata"].get("inference_scale",1.))


def prepare(pool,valid):
    validate_pool(pool,valid.shape)
    best={}
    for c in pool:
        if c["family"] not in FAMILIES:raise ValueError("Unfitted candidate family")
        if c["metadata"].get("learned_correction") or c["metadata"].get("native_recovery"):continue
        m=mask(c)
        if m.sum()<4 or (m&~valid[window(c)]).any() or ndi.label(m)[1]!=1:continue
        k=key(c)
        rank=(not c["metadata"].get("tile_edge",False),c["native_score"] if c["native_score"] is not None else .5)
        if k not in best or rank>best[k][0]:best[k]=(rank,c)
    return [c for _,c in best.values()]


class Neighborhood:
    """Local bounding-box index and exact native overlap, not prompt voting."""
    def __init__(self,pool):
        self.pool=pool
        self.masks=[mask(c) for c in pool]
        self.area=np.asarray([int(m.sum()) for m in self.masks])
        self.box=np.asarray([c["box"] for c in pool],int).reshape(-1,4)
        self.bins=defaultdict(list)
        for i,b in enumerate(self.box):
            for k in self.cells(b):self.bins[k].append(i)

    @staticmethod
    def cells(b):
        y,x,h,w=b
        return [(a,b) for a in range(y//64,(y+h-1)//64+1)
                for b in range(x//64,(x+w-1)//64+1)]

    def nearby(self,i):
        y,x,h,w=self.box[i]
        idx=sorted({j for k in self.cells(self.box[i]) for j in self.bins[k]}-{i})
        if not idx:return []
        b=self.box[idx]
        inter=np.maximum(0,np.minimum(y+h,b[:,0]+b[:,2])-np.maximum(y,b[:,0]))*np.maximum(0,np.minimum(x+w,b[:,1]+b[:,3])-np.maximum(x,b[:,1]))
        overlap=inter/np.maximum(1,h*w+b[:,2]*b[:,3]-inter)
        # Retain top distinct-view candidates rather than spend the full
        # neighbor budget on duplicate prompts of the same scale.
        families=defaultdict(list)
        for z,j in zip(overlap,idx):
            if self.pool[j]["metadata"].get("quality_consensus"):continue
            if z>0:families[self.pool[j]["family"]].append((float(z),j))
        result=[]
        for options in families.values():
            counts=defaultdict(int)
            for _,j in sorted(options,key=lambda a:(-a[0],a[1])):
                v=view(self.pool[j])
                if counts[v]>=6 or sum(counts.values())>=48:continue
                counts[v]+=1;result.append(j)
        return result

    def iou(self,i,j):
        y,x,h,w=self.box[i];a,b,d,e=self.box[j]
        yy,xx,Y,X=max(y,a),max(x,b),min(y+h,a+d),min(x+w,b+e)
        if Y<=yy or X<=xx:return 0.
        n=int((self.masks[i][yy-y:Y-y,xx-x:X-x]&self.masks[j][yy-a:Y-a,xx-b:X-b]).sum())
        return n/max(1,int(self.area[i]+self.area[j])-n)

    def evidence(self,i):
        c=self.pool[i];same={};peer={}
        for j in self.nearby(i):
            p=self.pool[j]
            if p["metadata"].get("quality_consensus"):continue
            q=self.iou(i,j)
            if q<=0:continue
            if p["family"]==c["family"]:
                v=view(p)
                if v==view(c):continue
                if v not in same or q>same[v][0]:same[v]=(q,j)
            elif p["family"] not in peer or q>peer[p["family"]][0]:
                peer[p["family"]]=(q,j)
        return same,peer


def consensus(pool,valid,*,limit=128):
    """At most one distinct median mask per stable local identity.

    Three genuinely distinct same-family image views, not a union of arbitrary
    models, must agree. Retain all originals. No extrapolation beyond measured
    masks, no topology change, no guessed geometry if observations disagree.
    """
    idx=Neighborhood(pool);known={key(c) for c in pool}
    entries=[]
    for i,c in enumerate(pool):
        if c["metadata"].get("tile_edge",False):continue
        same,_=idx.evidence(i)
        others=[(q,j) for q,j in same.values() if q>=.55 and not pool[j]["metadata"].get("tile_edge",False)]
        if len(others)>=2:entries.append((len(others),float(np.mean([q for q,j in others])),i,others))
    visited=set();out=[];budget=MAX_MASK_PIXELS-sum(c["box"][2]*c["box"][3] for c in pool)
    for _,_,i,others in sorted(entries,key=lambda v:(-v[0],-v[1],v[2])):
        if i in visited or len(out)>=min(limit,MAX_CANDIDATES-len(pool)):continue
        js=[i]+[j for q,j in sorted(others,reverse=True)[:8]]
        boxes=idx.box[js];y,x=boxes[:,:2].min(0);Y,X=(boxes[:,:2]+boxes[:,2:]).max(0)
        if (Y-y)*(X-x)>65536:continue
        counts=np.zeros((Y-y,X-x),np.uint8)
        for j in js:
            a,b,h,w=idx.box[j];counts[a-y:a-y+h,b-x:b-x+w]+=idx.masks[j]
        m=(counts>len(js)/2)&valid[y:Y,x:X]
        anchor=idx.masks[i]
        if m.sum()<4 or topology(m)!=topology(anchor) or topology(m)[0]!=1:continue
        a,b,h,w=idx.box[i];base=np.zeros(m.shape,bool);base[a-y:a-y+h,b-x:b-x+w]=anchor
        if (m&base).sum()/max(1,(m|base).sum())<.7:continue
        c=pool[i]
        new=candidate(m,offset=(y,x),family=c["family"],source="multiview-median",
            representation="derived_mask",metadata={"quality_consensus":True,"consensus_views":len(js),
                "tile_edge":False,"inference_scale":1.})
        if key(new) in known:continue
        size=new["box"][2]*new["box"][3]
        if size>budget:continue
        known.add(key(new));out.append(new);budget-=size
        visited.update(j for j in idx.nearby(i) if pool[j]["family"]==c["family"] and idx.iou(i,j)>=.75)
        visited.add(i)
    return out


def features(pool,rgb,valid):
    if rgb.shape!=(*valid.shape,3) or not np.isfinite(rgb[valid]).all():raise ValueError("Invalid native RGB")
    idx=Neighborhood(pool);gray=rgb.astype(np.float32).mean(2)/255.
    grad=np.hypot(ndi.sobel(gray,axis=0),ndi.sobel(gray,axis=1))/8.
    rows=[]
    for i,c in enumerate(pool):
        m=idx.masks[i];n=idx.area[i];y,x,h,w=c["box"];sl=window(c)
        boundary=m&~ndi.binary_erosion(m);interior=m&~boundary
        local=gray[sl];g=grad[sl]
        sy=slice(max(0,y-3),min(valid.shape[0],y+h+3));sx=slice(max(0,x-3),min(valid.shape[1],x+w+3))
        patch=np.zeros(valid[sy,sx].shape,bool);patch[y-sy.start:y-sy.start+h,x-sx.start:x-sx.start+w]=m
        ring=ndi.binary_dilation(patch,iterations=2)&~patch&valid[sy,sx]
        mean=float(local[m].mean());outer=gray[sy,sx][ring]
        edge=float(g[boundary].mean())
        same,peer=idx.evidence(i)
        s=[q for q,j in same.values()];p=[q for q,j in peer.values()]
        score=c["native_score"];meta=c["metadata"]
        rows.append([np.log1p(n),np.log1p(h),np.log1p(w),n/(h*w),min(h,w)/max(h,w),
            boundary.sum()/n,(ndi.binary_fill_holes(m)&~m).sum()/n,mean,float(local[m].std()),edge,
            edge-float(g[interior].mean()) if interior.any() else 0.,
            abs(mean-float(outer.mean())) if len(outer) else 0.,score if score is not None else .5,
            float(score is not None),float(meta.get("tile_edge",False)),float(meta.get("inference_scale",1.)),
            max(s,default=0.),float(np.mean(s)) if s else 0.,sum(q>=.5 for q in s),
            max(p,default=0.),float(np.mean(p)) if p else 0.,sum(q>=.5 for q in p),
            float(meta.get("quality_consensus",False)),float(meta.get("consensus_views",0)),
            float(c["representation"]=="polygon"),float(c["representation"]=="mask"),
            *[float(c["family"]==f) for f in FAMILIES]])
    result=np.asarray(rows,np.float32).reshape(-1,len(FEATURES))
    if not np.isfinite(result).all():raise ValueError("Nonfinite candidate feature")
    return result


def labels(pool,truth,valid):
    """Original native area IoU, excluding truncated references consistently."""
    values,counts=np.unique(truth[valid],return_counts=True);area=dict(zip(values.tolist(),counts.tolist()))
    excluded=set(np.unique(truth[valid&~ndi.binary_erosion(valid)]))-{0}
    targets=[]
    for c in pool:
        m=mask(c);ids,n=np.unique(truth[window(c)][m],return_counts=True)
        options=[(float(k/(m.sum()+area[int(j)]-k)),int(j)) for j,k in zip(ids,n) if j>0 and j not in excluded]
        q,j=max(options,default=(0.,0))
        ignore=sum(int(k) for k,i in zip(n,ids) if i in excluded)>=m.sum()*.5 and q<.5
        targets.append((-1.,0) if ignore else (q,j))
    return targets


def fit(x,y,groups):
    """Fit separate P(IoU>=.50) and P(IoU>=.75) on real proposal prevalence.

    Weight geography/group, not artificial positive oversampling. Output
    probabilities are empirical scores, requiring held-out operating-point tests.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits
    x=np.asarray(x,np.float32);y=np.asarray(y,float)
    if x.shape!=(len(y),len(FEATURES)) or len(y)<200 or len(set(groups))<4 or np.any((y<0)|(y>1)):
        raise ValueError("Insufficient native quality supervision")
    counts=defaultdict(int)
    for g in groups:counts[g]+=1
    weights=np.asarray([1/counts[g] for g in groups],float);weights*=len(weights)/weights.sum()
    heads={}
    with threadpool_limits(limits=4):
        for t in (.5,.75):
            target=y>=t
            if len(np.unique(target))!=2:raise ValueError("Missing positive/negative examples")
            model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=24,
                learning_rate=.08,l2_regularization=2.,random_state=731,early_stopping=False)
            model.fit(x,target,sample_weight=weights)
            trees=[]
            for it in model._predictors:
                nodes=it[0].nodes
                if nodes["is_categorical"].any():raise ValueError("Unsupported categorical tree")
                trees.append([[float(n["value"]),int(n["feature_idx"]),float(n["num_threshold"]),int(n["left"]),int(n["right"]),bool(n["is_leaf"])] for n in nodes])
            heads[str(t)]={"bias":float(model._baseline_prediction.ravel()[0]),"trees":trees}
            sample=x[:min(1024,len(x))]
            if not np.allclose(tree_scores(heads[str(t)],sample),model.predict_proba(sample)[:,1],atol=1e-7):raise ValueError("Portable score mismatch")
    return heads


def tree_scores(head,x):
    x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]!=len(FEATURES) or not np.isfinite(x).all() or not np.isfinite(head["bias"]) or not 1<=len(head["trees"])<=128:
        raise ValueError("Invalid quality head")
    out=np.full(len(x),head["bias"],float)
    for tree in head["trees"]:
        a=np.asarray(tree,float)
        if a.shape!=(len(tree),6) or not 1<=len(tree)<=31 or not np.isfinite(a).all():raise ValueError("Invalid numeric tree")
        for i,(v,f,t,l,r,leaf) in enumerate(tree):
            if not 0<=f<len(FEATURES) or not leaf and not (i<l<len(tree) and i<r<len(tree)):raise ValueError("Invalid tree split")
        k=np.zeros(len(x),int)
        for _ in range(len(tree)):
            rows=np.flatnonzero(a[k,5]==0)
            if not len(rows):break
            n=a[k[rows]]
            k[rows]=np.where(x[rows,n[:,1].astype(int)]<=n[:,2],n[:,3],n[:,4]).astype(int)
        else:raise ValueError("Nonterminating tree")
        out+=a[k,0]
    return expit(out)


def quality_scores(heads,x,weight75=.65):
    if not 0<=weight75<=1:raise ValueError("Invalid quality utility")
    p50=tree_scores(heads["0.5"],x)
    p75=np.minimum(p50,tree_scores(heads["0.75"],x))
    return (1-weight75)*p50+weight75*p75


def select(pool,scores,valid,threshold,*,touching=False,return_strict=False):
    """Whole-object competition plus bounded minor-overlap recovery.

    Strict incumbent is preserved. Additional instances may lose at most 3%
    of their pixels (not any pixel from the incumbent), and must preserve
    topology. No arbitrary fragment creation or overwriting.
    """
    validate_pool(pool,valid.shape)
    scores=np.asarray(scores,float)
    if scores.shape!=(len(pool),) or not np.isfinite(scores).all() or np.any((scores<0)|(scores>1)) or not 0<threshold<1:
        raise ValueError("Invalid selection scores")
    best={}
    for i,c in enumerate(pool):
        m=mask(c)
        if scores[i]<=threshold or m.sum()<4 or topology(m)[0]!=1 or (m&~valid[window(c)]).any():continue
        k=(tuple(c["box"]),tuple(c["runs"]))
        if k not in best or scores[i]>scores[best[k]]:best[k]=i
    # Legacy optimizer subtracts .25 and floors the utility; scale the actual
    # positive margin so this constant cannot reward a pile of weak fragments.
    weight=.25+1000*np.maximum(0,scores-threshold)
    chosen,detail=optimize_conflicts(pool,list(best.values()),weight)
    ids=np.zeros(valid.shape,np.int32)
    for j,i in enumerate(chosen,1):
        c=pool[i];ids[window(c)][mask(c)]=j
    strict=ids.copy() if return_strict else None
    extra=0;trimmed=0
    if touching:
        n=len(chosen);chosen=set(chosen)
        for i in sorted(best.values(),key=lambda j:(-scores[j],j)):
            if i in chosen:continue
            c=pool[i];m=mask(c);w=window(c);lost=int((m&(ids[w]>0)).sum())
            if not lost or lost>.03*m.sum():continue
            clean=m&(ids[w]==0)
            if clean.sum()<4 or topology(clean)!=topology(m):continue
            n+=1;ids[w][clean]=n;extra+=1;trimmed+=lost
    trace={"optimization":detail,"strict_count":len(chosen),"minor_overlap_additions":extra,"trimmed_pixels":trimmed}
    return (ids,trace,strict) if return_strict else (ids,trace)


def feasible_diagnostic(pool,truth,valid):
    """Label-assisted diagnostic ONLY; NOT an operational selector.

    Restrict selection to candidates with true IoU >= .75. The resulting
    match count is a feasible lower bound on oracle selection, not an
    upper bound, because the conflict solver is approximate on large groups.
    """
    from .building_complete_metrics import object_score
    q=np.asarray([max(0.,v) for v,_ in labels(pool,truth,valid)])
    # Admit only true qualifying candidates; make the threshold margin
    # positive at exactly .75 as well. No use of these scores for inference.
    score=np.where(q>=.75,.8+.2*q,0.)
    ids,_,strict=select(pool,score,valid,.8,touching=True,return_strict=True)
    result={}
    for name,p in (("strict",strict),("touching",ids)):
        v=object_score(p,truth,valid,threshold=.75,complete_only=True,minimum_pixels=4)
        result[name]={k:v[k] for k in ("tp","fp","fn","f1")}
    return result
