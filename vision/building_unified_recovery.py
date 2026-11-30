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


def seam_alternatives(pool,valid,semantic,*,limit=192,loft_roof=False):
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
            if c["family"]=="loft" and c["source"].split("@")[0]!=("roof" if loft_roof else "footprint"):continue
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
                # Bound local overlap masks before allocating all candidates.
                if (len(groups[(f,t)])+len(groups[(f,u)]))*(Y-yy)*(X-xx)>64_000_000:continue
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
        meta={"native_recovery":True,"seam_recovery":True,"tile_edge":False,"tiles":[list(_tile(z,valid.shape)) for z in cs]}
        if loft_roof:
            offsets=np.asarray([z["metadata"].get("roof_offset_xy",[np.nan,np.nan]) for z in cs],float)
            if offsets.shape!=(len(cs),2) or not np.isfinite(offsets).all():continue
            med=np.median(offsets,axis=0)
            if np.max(np.linalg.norm(offsets-med,axis=1))>2:continue
            # Require a complete stitched roof, not a mosaic-edge fragment.
            py,px=max(0,y-1),max(0,x-1);PY,PX=min(valid.shape[0],Y+1),min(valid.shape[1],X+1)
            cover=np.zeros((PY-py,PX-px),bool)
            local_roof=np.zeros_like(cover);local_roof[y-py:Y-py,x-px:X-px]=m
            for ty,tx,th,tw in meta["tiles"]:
                ay,ax=max(ty,py),max(tx,px);by,bx=min(ty+th,PY),min(tx+tw,PX)
                if by>ay and bx>ax:cover[ay-py:by-py,ax-px:bx-px]=True
            if y==0 or x==0 or Y==valid.shape[0] or X==valid.shape[1] or (ndi.binary_dilation(local_roof)&~cover).any():continue
            meta["roof_offset_xy"]=med.tolist()
        c=candidate(m,offset=(y,x),family=cs[0]["family"],source=cs[0]["source"].split("@")[0]+"@seam",
            representation="derived_mask",score=max((z["native_score"] for z in cs if z["native_score"] is not None),default=None),
            metadata=meta)
        if c:out.append(c)
    return out


def ground_candidates(pool,valid):
    """Ground-footprint mode admits only actual LOFT offset outputs.

    Generic roofs and roof/footprint-ambiguous models cannot establish
    ground position under oblique viewing. No global guessed shift.
    """
    loft=[c for c in pool if c["family"]=="loft"]
    roofs=[c for c in loft if c["source"].split("@")[0]=="roof"]
    # A known roof can be translated in the scene rather than clipped at
    # its inference tile. Where two views extend the roof, stitch first.
    observed=np.zeros(valid.shape,np.float32)
    for c in roofs:observed[window(c)][mask(c)]=1.
    stitched=seam_alternatives(roofs,valid,observed,loft_roof=True)
    recovered=[]
    for c in roofs+stitched:
        off=c["metadata"].get("roof_offset_xy")
        if not isinstance(off,(tuple,list)) or len(off)!=2 or not np.isfinite(off).all():continue
        if c["metadata"].get("tile_edge",False):continue
        y,x,h,w=c["box"];dx,dy=map(float,off)
        # Offset convention from the verified BONAI adapter: ground-to-roof.
        # Native integer translation is nearest-cell; do not extrapolate.
        yy=y-int(np.rint(dy));xx=x-int(np.rint(dx))
        if min(yy,xx)<0 or yy+h>valid.shape[0] or xx+w>valid.shape[1]:continue
        b=mask(c)
        if (b&~valid[yy:yy+h,xx:xx+w]).any():continue
        rec=candidate(b,offset=(yy,xx),family="loft",source="footprint@scene-offset",
            representation="derived_mask",score=c["native_score"],
            metadata={**c["metadata"],"roof_offset_xy":[dx,dy],"tile_edge":False,
                "native_recovery":True,"scene_offset":True})
        if rec:recovered.append(rec)
    # Raw shifted masks are only trusted without roof evidence (legacy
    # imported footprint-only records). Paired roofs are translated on the
    # complete scene so tile clipping cannot masquerade as a valid footprint.
    if roofs:return unique_pool(recovered)
    accepted=[]
    for c in loft:
        if c["source"].split("@")[0]!="footprint":continue
        offset=c["metadata"].get("roof_offset_xy")
        if not isinstance(offset,(tuple,list)) or len(offset)!=2 or not np.isfinite(offset).all():continue
        if c["metadata"].get("tile_edge",False) or (mask(c)&~valid[window(c)]).any():continue
        accepted.append(c)
    return accepted


def fixed_select(pool,rgb,q,valid,*,ground=False,learned=False):
    p,x,_=evidence(pool,rgb,valid)
    scores=[]
    for c,f in zip(p,x):
        support=float(q[window(c)][mask(c)].mean())
        if ground:
            # Roof semantic evidence is not a ground-location gate.
            s=.85*f[11]+.15*f[19]
        else:
            s=.45*support+.35*f[15]+.10*f[11]+.10*min(1.,f[9]*4)
        # The old proposal head is an auxiliary rank signal, not an
        # independently calibrated probability or a new model vote.
        quality=c["metadata"].get("reviewed_proposal_quality")
        if learned and quality is not None and not ground:
            if not np.isfinite(quality) or not 0<=quality<=1:raise ValueError("Invalid proposal quality")
            s=.75*s+.25*quality
        if c["metadata"].get("tile_edge",False):s-=.05
        scores.append(float(np.clip(s,0,1)))
    return select(p,scores,valid,.35)


def recover(pool,rgb,valid,q,*,geometry="observed",stages=True,gsd=None,secondary=None,boundary=None):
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
    # Continuous rings and courtyard candidates use the existing independently
    # reviewed reconstruction functions. Distinct semantic fields are required
    # for two-model hole evidence; never invent a second probability source.
    if gsd is not None and secondary is not None:
        from .building_vector_reconstruction import reconstruction
        from .building_identity_reconstruction import shared_wall_alternatives
        if secondary.shape!=valid.shape or not np.isfinite(secondary[valid]).all() or np.any((secondary[valid]<0)|(secondary[valid]>1)):
            raise ValueError("Invalid secondary semantic evidence")
        raw=[c for c in pool if not c["metadata"].get("native_recovery",False)]
        extra,detail=reconstruction(raw,q,secondary,valid,rgb,gsd)
        for c in extra:c["metadata"]["native_recovery"]=True
        pool,drops["vector"]=append_bounded(pool,extra);pools["vector"]=pool
        if boundary is not None:
            walls,detail=shared_wall_alternatives(raw,q,secondary,boundary,valid,rgb)
            for c in walls:c["metadata"]["native_recovery"]=True
            pool,drops["wall"]=append_bounded(pool,walls);pools["wall"]=pool
    ids,trace=fixed_select(pool,rgb,q,valid)
    return ids,pools if stages else {"final":pool},{"selection":trace,"budget_drops":drops,"geometry":"image-space building outline"}


def attach_learner(pool,net,admitted,rgb,valid,device,*,scored=None):
    """Retain all original model evidence and attach scores to matching families.

    Caller must independently verify checkpoint provenance and capture identity.
    Return a separate ablation pool; do not mutate cached candidates.
    """
    from .building_proposal_correction import score_proposals
    allowed=[c for c in pool if c["family"] in admitted and not c["metadata"].get("native_recovery",False)
             and (c["family"]!="loft" or c["source"].split("@")[0]=="footprint")]
    if not allowed:return list(pool),{"scored":0,"extra":0,"budget_drops":0}
    if scored is None:
        proposals,scores,extra,n=score_proposals(net,allowed,rgb,valid,device)
    else:
        proposals,scores=scored
        extra=[c for c in proposals if c["metadata"].get("learned_correction",False)]
        n=len(unique_pool(allowed))
    def key(c):return c["family"],tuple(c["box"]),tuple(c["runs"])
    score_map={}
    for c,s in zip(proposals,scores):
        k=key(c);score_map[k]=max(float(s),score_map.get(k,0.))
    tagged=[]
    for c in pool:
        k=key(c)
        if k in score_map and c["family"] in admitted:
            tagged.append({**c,"metadata":{**c["metadata"],"reviewed_proposal_quality":score_map[k]}})
        else:tagged.append(c)
    added=[]
    for c in extra:
        added.append({**c,"metadata":{**c["metadata"],"native_recovery":True,
            "reviewed_proposal_quality":score_map[key(c)]}})
    result,drops=append_bounded(tagged,added)
    return result,{"scored":n,"extra":len(result)-len(unique_pool(tagged)),"budget_drops":drops}
