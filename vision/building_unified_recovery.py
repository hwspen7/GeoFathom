"""Shared label-free native-grid recovery for studies and georeferenced AOIs.

Preserve original hypotheses; recover seams using overlap observed by both
tiles, not centroid distance. All generated alternatives have explicit origin.
"""
from collections import defaultdict
import numpy as np
from scipy import ndimage as ndi
from .building_candidate_pool import (candidate,mask,window,validate_pool,MAX_CANDIDATES,MAX_MASK_PIXELS)
from .building_proposal_correction import unique_pool
from .building_native_recovery import evidence,semantic_partitions,select
from .building_dense_recovery import split_alternatives,boundary_alternatives


def append_bounded(base,added):
    base=unique_pool(base)
    used=sum(c["box"][2]*c["box"][3] for c in base)
    seen={(c["family"],tuple(c["box"]),tuple(c["runs"])) for c in base}
    rejected=0
    for c in added:
        key=(c["family"],tuple(c["box"]),tuple(c["runs"]))
        if key in seen:continue
        n=c["box"][2]*c["box"][3]
        if len(base)>=MAX_CANDIDATES or used+n>MAX_MASK_PIXELS:
            rejected+=1;continue
        base.append(c);seen.add(key);used+=n
    return base,rejected


def _tile(c,shape):
    t=c["metadata"].get("tile")
    if not isinstance(t,(list,tuple)) or len(t)!=4 or any(type(x)!=int for x in t):return None
    y,x,h,w=t;a,b,d,e=c["box"]
    if min(y,x)<0 or min(h,w)<=0 or y+h>shape[0] or x+w>shape[1]:return None
    if not (y<=a and x<=b and a+d<=y+h and b+e<=x+w):return None
    return tuple(t)


def _part(c,roi):
    y,x,h,w=roi;a,b,d,e=c["box"]
    out=np.zeros((h,w),bool)
    yy,xx,Y,X=max(y,a),max(x,b),min(y+h,a+d),min(x+w,b+e)
    if Y>yy and X>xx:out[yy-y:Y-y,xx-x:X-x]=mask(c)[yy-a:Y-a,xx-b:X-b]
    return out


def seam_alternatives(pool,valid,semantic,*,limit=192):
    """Stitch tile-truncated hypotheses with shared overlap and exterior support.

    One-to-one matching within each tile pair prevents one large fragment from
    joining multiple neighboring roofs. Same-family views are not extra votes.
    """
    validate_pool(pool,valid.shape)
    if semantic.shape!=valid.shape or not np.isfinite(semantic[valid]).all():raise ValueError("Invalid seam evidence")
    groups=defaultdict(list)
    for i,c in enumerate(pool):
        t=_tile(c,valid.shape)
        if t is not None and not c["metadata"].get("native_recovery",False):
            if c["family"]=="loft" and c["source"].split("@")[0]!="footprint":continue
            groups[(c["family"],t)].append(i)
    edges=[]
    from scipy.optimize import linear_sum_assignment
    by_family=defaultdict(list)
    for f,t in groups:by_family[f].append(t)
    for f,tiles in by_family.items():
        for k,t in enumerate(tiles):
            y,x,h,w=t
            for u in tiles[k+1:]:
                a,b,d,e=u;yy,xx=max(y,a),max(x,b);Y,X=min(y+h,a+d),min(x+w,b+e)
                if Y<=yy or X<=xx:continue
                roi=(yy,xx,Y-yy,X-xx)
                aa=[];bb=[]
                for side,indices in ((aa,groups[(f,t)]),(bb,groups[(f,u)])):
                    for i in indices:
                        c=pool[i];local=_part(c,roi)
                        if local.sum()>=4:side.append((i,local))
                if not aa or not bb:continue
                if len(aa)*len(bb)>262144:continue
                scores=np.zeros((len(aa),len(bb)),float)
                for ai,(i,m) in enumerate(aa):
                    for bi,(j,n) in enumerate(bb):
                        if not (pool[i]["metadata"].get("tile_edge") or pool[j]["metadata"].get("tile_edge")):continue
                        inter=int((m&n).sum());union=int((m|n).sum())
                        if inter>=4 and inter/max(1,union)>=.65:
                            scores[ai,bi]=inter/union
                for ai,bi in zip(*linear_sum_assignment(-scores)):
                    if scores[ai,bi]>=.65:edges.append((float(scores[ai,bi]),aa[ai][0],bb[bi][0]))
    # Conservative complete-link restriction: two candidates from the same
    # tile cannot belong to the same stitched identity.
    parent={};members={};tile_sets={}
    def root(i):
        if i not in parent:
            parent[i]=i;members[i]={i};tile_sets[i]={_tile(pool[i],valid.shape)}
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for q,i,j in sorted(edges,reverse=True):
        a,b=root(i),root(j)
        if a==b or tile_sets[a]&tile_sets[b]:continue
        if len(members[a])+len(members[b])>8:continue
        parent[b]=a;members[a]|=members.pop(b);tile_sets[a]|=tile_sets.pop(b)
    out=[]
    for idx in members.values():
        if len(idx)<2 or len(out)>=limit:continue
        cs=[pool[i] for i in sorted(idx)]
        y=min(c["box"][0] for c in cs);x=min(c["box"][1] for c in cs)
        Y=max(c["box"][0]+c["box"][2] for c in cs);X=max(c["box"][1]+c["box"][3] for c in cs)
        if (Y-y)*(X-x)>262144:continue
        roi=(y,x,Y-y,X-x);local=[_part(c,roi) for c in cs]
        m=np.logical_or.reduce(local);sl=np.s_[y:Y,x:X]
        if ndi.label(m)[1]!=1 or (m&~valid[sl]).any():continue
        if m.sum()<=max(z.sum() for z in local):continue
        # Every gained region must come from a genuine prediction, and
        # the union must not bridge a low-support image gap.
        if float(semantic[sl][m].mean())<.30:continue
        holes=np.logical_and.reduce([ndi.binary_fill_holes(z)&~z for z in local])
        if (holes&m).any():continue
        c=candidate(m,offset=(y,x),family=cs[0]["family"],source=cs[0]["source"].split("@")[0]+"@seam",
            representation="derived_mask",score=max((z["native_score"] for z in cs if z["native_score"] is not None),default=None),
            metadata={"native_recovery":True,"seam_recovery":True,"tile_edge":False,"tiles":[list(_tile(z,valid.shape)) for z in cs]})
        if c:out.append(c)
    return out


def ground_candidates(pool,valid):
    """Ground-footprint mode admits only actual LOFT offset outputs.

    Generic roofs and roof/footprint-ambiguous models cannot establish
    ground position under oblique viewing. No global guessed shift.
    """
    accepted=[]
    for c in pool:
        if c["family"]!="loft" or c["source"].split("@")[0]!="footprint":continue
        offset=c["metadata"].get("roof_offset_xy")
        if not isinstance(offset,(tuple,list)) or len(offset)!=2 or not np.isfinite(offset).all():
            continue
        if c["metadata"].get("tile_edge",False):continue
        if (mask(c)&~valid[window(c)]).any():continue
        accepted.append(c)
    return accepted


def fixed_select(pool,rgb,q,valid,*,ground=False):
    p,x,_=evidence(pool,rgb,valid)
    scores=[]
    for c,f in zip(p,x):
        support=float(q[window(c)][mask(c)].mean())
        if ground:
            # Roof semantic evidence is not a ground-location gate.
            s=.85*f[11]+.15*f[19]
        else:
            s=.45*support+.35*f[15]+.10*f[11]+.10*min(1.,f[9]*4)
        if c["metadata"].get("tile_edge",False):s-=.05
        scores.append(float(np.clip(s,0,1)))
    return select(p,scores,valid,.35)


def recover(pool,rgb,valid,q,*,geometry="observed",stages=True):
    """One common operational chain, used by both evaluation and GIS output."""
    if rgb.shape!=(*valid.shape,3) or valid.dtype!=np.bool_ or q.shape!=valid.shape:
        raise ValueError("Native source grid differs")
    if not np.isfinite(q[valid]).all() or np.any((q[valid]<0)|(q[valid]>1)):
        raise ValueError("Invalid native semantic field")
    if geometry not in ("observed","oblique-ground"):raise ValueError("Unknown geometry definition")
    validate_pool(pool,valid.shape)
    pool=unique_pool(pool)
    if geometry=="oblique-ground":
        ground=ground_candidates(pool,valid)
        if not ground:raise ValueError("Ground footprints need actual untruncated LOFT offset outputs")
        ids,trace=fixed_select(ground,rgb,q,valid,ground=True)
        return ids,{"ground":ground},{"selection":trace,"geometry":"LOFT predicted ground footprint; positional accuracy not established"}
    # Roof and shifted footprints are different geometries. Never mix them.
    pool=[c for c in pool if c["family"]!="loft" or c["source"].split("@")[0]=="roof"]
    # The native evidence ranker excludes LOFT roofs by design; they must
    # stay out of observed-space fusion until a roof-specific policy is fitted.
    pool=[c for c in pool if c["family"]!="loft"]
    pools={"raw":pool};drops={}
    pool,drops["seam"]=append_bounded(pool,seam_alternatives(pool,valid,q));pools["seam"]=pool
    pool,drops["semantic"]=append_bounded(pool,semantic_partitions(q,valid));pools["semantic"]=pool
    _,_,extra=evidence(pool,rgb,valid,recover=True)
    pool,drops["peer"]=append_bounded(pool,extra);pools["peer"]=pool
    pool,drops["split"]=append_bounded(pool,split_alternatives(pool,rgb,valid));pools["split"]=pool
    pool,drops["boundary"]=append_bounded(pool,boundary_alternatives(pool,rgb,valid,q));pools["boundary"]=pool
    ids,trace=fixed_select(pool,rgb,q,valid)
    return ids,pools if stages else {"final":pool},{"selection":trace,"budget_drops":drops,"geometry":"image-space building outline"}
