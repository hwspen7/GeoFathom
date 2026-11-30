"""Native-resolution instance discovery and boundary evidence recovery.

The ten-head checkpoint is unchanged. Decode center/offset, affinity, distance
and boundary fields jointly instead of independently assigning every noisy pixel
to the closest peak. All inference inputs are observable; no reference access.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit
from skimage.segmentation import watershed
from .building_candidate_pool import candidate,from_ids,mask,window,validate_pool,MAX_MASK_PIXELS,MAX_CANDIDATES

from .building_proposal_correction import unique_pool
from .building_urban_fusion import topology


def dense_instances(raw,valid,offset_scale,*,threshold=.5,seed_threshold=.35,min_pixels=4):
    raw=np.asarray(raw,np.float32)
    if (raw.shape!=(10,*valid.shape) or valid.dtype!=np.bool_ or valid.ndim!=2
        or not np.isfinite(raw[:,valid]).all() or not 0<threshold<1 or not 0<seed_threshold<1
        or offset_scale<=0 or min_pixels<1):
        raise ValueError("Invalid dense native fields")
    p=expit(raw)
    fg=valid&(p[0]>=threshold)&~((p[6]>.75)&(p[0]<.8))
    components,n=ndi.label(fg)
    result=np.zeros(valid.shape,np.int32)
    count=0;centers=0;fallback=0
    for j,sl in enumerate(ndi.find_objects(components),1):
        local=components[sl]==j
        if local.sum()<min_pixels:continue
        heat=p[3][sl];dist=ndi.distance_transform_edt(np.pad(local,1))[1:-1,1:-1]
        yy,xx=np.nonzero(local)
        # Aggregate votes at predicted centers. A genuine seed requires a
        # concentration of evidence; isolated heatmap maxima do not suffice.
        vy=yy+np.tanh(raw[4][sl][local])*offset_scale
        vx=xx+np.tanh(raw[5][sl][local])*offset_scale
        a=np.rint(vy).astype(int);b=np.rint(vx).astype(int)
        inside=(a>=0)&(a<local.shape[0])&(b>=0)&(b<local.shape[1])
        a,b=a[inside],b[inside]
        votes=np.zeros(local.shape,np.float32)
        np.add.at(votes,(a,b),p[0][sl][local][inside])
        votes=ndi.gaussian_filter(votes,1.)
        votes*=local
        vmax=float(votes.max())
        v=votes/max(vmax,1e-6)
        d=dist/max(float(dist.max()),1.)
        score=(.5*heat+.35*v+.15*d)*local
        # Native spacing scales with building width, not the scene extent.
        radius=max(1,min(5,int(np.sqrt(local.sum())/12)))
        # Uniform, uninformative offsets must not generate distance-only
        # extra centers in an otherwise confidently detected building.
        concentrated=(votes>=2.5*float(votes[local].mean()))&(v>=.35)&(d>=.25)
        strong=(heat>=seed_threshold)&(v>=.12)
        peaks=local&(score==ndi.maximum_filter(score,size=2*radius+1))&(strong|concentrated)
        marks=np.zeros(local.shape,np.int32);k=0
        pl,_=ndi.label(peaks)
        for t,box in enumerate(ndi.find_objects(pl),1):
            reg=pl[box]==t;y,x=np.nonzero(reg)
            z=np.argmax(score[box][reg])
            k+=1;marks[y[z]+box[0].start,x[z]+box[1].start]=k
        if not k:
            y,x=np.unravel_index(np.argmax(score),local.shape)
            marks[y,x]=1;k=1;fallback+=1
        centers+=k
        # Directional affinities lower traversal cost inside a building.
        right=p[8][sl];down=p[9][sl]
        affinity=np.minimum(right,down)
        cost=(.65*p[1][sl]+.35*(1-affinity)+.15*p[7][sl]
              -.4*p[2][sl]-.25*d)
        ids=watershed(cost,marks,mask=local,connectivity=1)
        # Absorb tiny basins into the neighboring basin with strongest
        # affinity; never turn an entire small isolated building into debris.
        sizes=np.bincount(ids.ravel(),minlength=k+1)
        for t in np.flatnonzero((sizes<min_pixels)&(sizes>0)):
            if t==0:continue
            piece=ids==t
            if not piece.any():continue
            border=ndi.binary_dilation(piece)&local&~piece
            neighbors=ids[border];neighbors=neighbors[neighbors>0]
            if len(neighbors):
                nbors,cnts=np.unique(neighbors,return_counts=True)
                dest=int(nbors[np.argmax(cnts)])
                ids[piece]=dest
        for t in np.unique(ids[ids>0]):
            # Watershed guarantees connectivity initially; enforce it after
            # any basin merge. Never allocate disconnected single IDs.
            parts,_=ndi.label(ids==t)
            for z,box in enumerate(ndi.find_objects(parts),1):
                m=parts[box]==z
                if m.sum()>=min_pixels:
                    count+=1;result[sl][box][m]=count
    return result,{"instances":count,"center_seeds":centers,"fallback":fallback,
                   "foreground_pixels":int(fg.sum()),"assigned_pixels":int((result>0).sum())}


def dense_pool(raw,valid,offset_scale,*,family="lora"):
    """Independent full-image discovery; retain alternative instance partitions."""
    from .building_native_instance import decode_native
    from .building_native_graph import affinity_decode
    out=[]
    for t in (.35,.5,.65):
        ids,_=dense_instances(raw,valid,offset_scale,threshold=t)
        out.extend(from_ids(ids,family,f"dense-vote-{t}"))
    for name,decoder in (("native-original",decode_native),("native-affinity",affinity_decode)):
        ids,_=decoder(raw,valid,offset_scale=offset_scale)
        out.extend(from_ids(ids,family,name))
    p=expit(raw[0])
    for c in out:
        c["native_score"]=float(p[window(c)][mask(c)].mean())
    out=unique_pool(out)
    validate_pool(out,valid.shape)
    return out


def native_loss(raw,targets,ids):
    """Warm-start objective: supervise local native-pixel center error directly.

    Existing ten-head targets are kept. Instance-balanced IoU and pixel offset
    error prevent the normalized offset regression from becoming negligible
    on small objects. No change to checkpoint tensor layout.
    """
    import torch
    import torch.nn.functional as F
    from .building_native_instance import native_loss as base_loss
    loss=base_loss(raw,targets)
    raw=raw.float();targets=targets.float()
    if ids.ndim!=3 or ids.shape!=raw.shape[:1]+raw.shape[2:]:
        raise ValueError("Instance target grid differs")
    shape=max(ids.shape[-2:])
    foreground=targets[:,0]>0
    complete=targets[:,12]>0
    delta=torch.tanh(raw[:,4:6])-targets[:,6:8]
    e=F.smooth_l1_loss(delta*shape,torch.zeros_like(delta),reduction="none",beta=2.).sum(1)
    # Native object balancing and local soft IoU over bounding windows.
    p=raw[:,0].sigmoid()
    losses=[];offsets=[]
    for b in range(len(ids)):
        for ident in torch.unique(ids[b]):
            if int(ident)==0:continue
            m=ids[b]==ident
            if not bool((m&complete[b]).any()):continue
            if not bool(complete[b][m].all()):continue
            y,x=torch.where(m)
            ys=slice(max(0,int(y.min())-3),min(ids.shape[-2],int(y.max())+4))
            xs=slice(max(0,int(x.min())-3),min(ids.shape[-1],int(x.max())+4))
            target=m[ys,xs].float()
            # Do not punish a correctly predicted neighboring building.
            observed=((ids[b,ys,xs]==0)|m[ys,xs]).float()
            prob=p[b,ys,xs]*observed
            intersection=(prob*target).sum()
            losses.append(1-(intersection+1)/(prob.sum()+target.sum()-intersection+1))
            offsets.append(e[b][m&foreground[b]].mean()/max(2.,float(m.sum())**.5))
    if losses:
        loss=loss+.75*torch.stack(losses).mean()+.5*torch.stack(offsets).mean()
    # Center focal supervision: prioritize distinct peaks, not background.
    heat=targets[:,5];pred=raw[:,3].sigmoid()
    weight=(1+8*heat)*targets[:,12]
    focal=F.binary_cross_entropy_with_logits(raw[:,3],heat,reduction="none")*(pred-heat).abs().square()
    return loss+.5*(focal*weight).sum()/weight.sum().clamp_min(1)


def snap_boundary(c,rgb,valid,semantic,peer_masks=(),*,max_pixels=65536):
    """Bounded native graph-cut alternative using imagery and semantic evidence.

    Retain original geometry. Never apply a global guessed roof translation.
    The cut can change only a narrow contour band, must preserve connected
    components and existing holes, and cannot grow outside observation.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import maximum_flow,breadth_first_order
    y,x,h,w=c["box"]
    pad=max(2,min(5,int(np.sqrt(mask(c).sum())/8)))
    yy,xx=max(0,y-pad),max(0,x-pad)
    Y,X=min(valid.shape[0],y+h+pad),min(valid.shape[1],x+w+pad)
    sl=np.s_[yy:Y,xx:X];v=valid[sl]
    if v.size>max_pixels or c["metadata"].get("tile_edge",False):return None
    m=np.zeros(v.shape,bool);m[y-yy:y-yy+h,x-xx:x-xx+w]=mask(c)
    if (m&~v).any():return None
    q=np.asarray(semantic[sl],np.float32)
    if not np.isfinite(q[v]).all() or np.any((q[v]<0)|(q[v]>1)):raise ValueError("Invalid semantic support")
    q=np.where(v,q,0.)
    outside=ndi.distance_transform_edt(~m)
    inside=ndi.distance_transform_edt(np.pad(m,1))[1:-1,1:-1]
    band=v&(outside<=pad)&(inside<=pad)
    prior=np.clip(.5+(inside-outside)/(2*pad+2),.02,.98)
    support=[]
    for pm in peer_masks:
        if pm.shape!=v.shape:raise ValueError("Peer mask grid differs")
        support.append(pm.astype(float))
    peer=np.mean(support,axis=0) if support else prior
    prob=np.clip(.50*q+.30*prior+.20*peer,.01,.99)
    # Fix deep interior, far exterior and unobserved pixels. Small buildings
    # may have no interior seed; retain their original highest-distance pixel.
    locked_in=m&~band;locked_out=~m&~band
    if not locked_in.any():locked_in[np.unravel_index(np.argmax(inside),m.shape)]=True
    locked_out|=~v
    locked_out|=(ndi.binary_fill_holes(m)&~m)&(q<.5)
    n=v.size;source=n;sink=n+1
    i=np.arange(n).reshape(v.shape)
    a=[np.full(n,source),i.ravel()];b=[i.ravel(),np.full(n,sink)]
    bg=np.rint(-np.log1p(-prob)*100).astype(np.int64)
    fg=np.rint(-np.log(prob)*100).astype(np.int64)
    bg[locked_in]=100000;fg[locked_out]=100000
    cap=[bg.ravel(),fg.ravel()]
    img=rgb[sl].astype(np.float32)/255.
    for left,right,u,wgt in ((i[:,:-1],i[:,1:],img[:,:-1],img[:,1:]),
                              (i[:-1,:],i[1:,:],img[:-1,:],img[1:,:])):
        strength=np.maximum(1,np.rint(45*np.exp(-12*np.square(u-wgt).mean(2)))).astype(np.int64)
        a.extend((left.ravel(),right.ravel()));b.extend((right.ravel(),left.ravel()))
        cap.extend((strength.ravel(),strength.ravel()))
    graph=coo_matrix((np.concatenate(cap),(np.concatenate(a),np.concatenate(b))),shape=(n+2,n+2)).tocsr()
    flow=maximum_flow(graph,source,sink)
    residual=(graph-flow.flow).tocsr();residual.data[residual.data<=0]=0;residual.eliminate_zeros()
    reach=breadth_first_order(residual,source,directed=True,return_predecessors=False)
    result=np.zeros(n+2,bool);result[reach]=True
    new=result[:n].reshape(v.shape)&v
    if new.sum()<4 or topology(new)!=topology(m):return None
    if np.array_equal(new,m) or (new&m).sum()/max(1,(new|m).sum())<.45:return None
    return candidate(new,offset=(yy,xx),family=c["family"],source=c["source"]+"@native-cut",
        representation="derived_mask",score=c["native_score"],
        metadata={**c["metadata"],"native_recovery":True,"graph_cut":True})


def boundary_alternatives(pool,rgb,valid,semantic,*,limit=192):
    """One bounded alternative per distinct geometric hypothesis."""
    validate_pool(pool,valid.shape)
    pool=unique_pool(pool)
    # Rank by actual support uncertainty; give small footprints priority.
    ordered=sorted(pool,key=lambda c:(not (mask(c).sum()<128),abs(float(semantic[window(c)][mask(c)].mean())-.5)))
    budget=MAX_MASK_PIXELS-sum(c["box"][2]*c["box"][3] for c in pool)
    out=[];seen=set()
    for c in ordered:
        if len(out)>=min(limit,MAX_CANDIDATES-len(pool)) or len(seen)>=limit*3:break
        key=(tuple(c["box"]),tuple(c["runs"]))
        if key in seen:continue
        seen.add(key)
        new=snap_boundary(c,rgb,valid,semantic)
        if new:
            size=new["box"][2]*new["box"][3]
            if size<=budget:out.append(new);budget-=size
    return out


def split_alternatives(pool,rgb,valid,*,limit=128):
    """Recover merged adjacent buildings using a corroborating partition.

    A separate expert must support two mostly disjoint objects contained in
    the merged proposal. Watershed may assign ambiguous boundary pixels,
    but cannot invent foreground beyond the original merged mask.
    """
    from collections import defaultdict
    validate_pool(pool,valid.shape)
    pool=unique_pool(pool)
    observed=[c for c in pool if not c["metadata"].get("native_recovery",False)]
    index=defaultdict(list)
    def cells(c):
        y,x,h,w=c["box"]
        return [(a,b) for a in range(y//64,(y+h-1)//64+1) for b in range(x//64,(x+w-1)//64+1)]
    for i,c in enumerate(observed):
        for k in cells(c):index[k].append(i)
    gray=rgb.astype(np.float32).mean(2)/255.
    grad=np.hypot(ndi.sobel(gray,axis=0),ndi.sobel(gray,axis=1))/8.
    budget=MAX_MASK_PIXELS-sum(c["box"][2]*c["box"][3] for c in pool)
    out=[];seen=set()
    for c in observed:
        if len(out)>=min(limit,MAX_CANDIDATES-len(pool)):break
        y,x,h,w=c["box"];m=mask(c);n=int(m.sum())
        if n<16 or n>65536 or ndi.label(m)[1]!=1:continue
        groups=defaultdict(list)
        near={j for k in cells(c) for j in index[k]}
        for j in near:
            p=observed[j]
            if p["family"]==c["family"]:continue
            a,b,d,e=p["box"];Y,X=max(y,a),max(x,b);z,k=min(y+h,a+d),min(x+w,b+e)
            if z<=Y or k<=X:continue
            pm=mask(p);region=pm[Y-a:z-a,X-b:k-b]&m[Y-y:z-y,X-x:k-x]
            hits=int(region.sum())
            if hits<4 or hits<.8*pm.sum() or hits>.8*n:continue
            local=np.zeros(m.shape,bool);local[Y-y:z-y,X-x:k-x]=region
            groups[p["family"]].append((hits,local))
        for family,options in groups.items():
            # Only select disjoint seed masks from the same peer partition.
            markers=np.zeros(m.shape,np.int32);k=0
            for _,p in sorted(options,key=lambda item:-item[0])[:16]:
                if np.any(markers[p]>0):continue
                k+=1;markers[p]=k
            if k<2 or (markers>0).sum()<.65*n:continue
            distance=ndi.distance_transform_edt(np.pad(m,1))[1:-1,1:-1]
            cost=grad[window(c)]-.15*distance/max(1.,float(distance.max()))
            parts=watershed(cost,markers,mask=m,connectivity=1)
            proposal=[]
            for j in range(1,k+1):
                piece=parts==j
                if piece.sum()<4 or ndi.label(piece)[1]!=1:
                    proposal=[];break
                r=candidate(piece,offset=(y,x),family=c["family"],source=c["source"]+"@peer-split",
                    representation="derived_mask",metadata={"native_recovery":True,"peer_family":family,
                     "partition_recovery":True})
                key=(tuple(r["box"]),tuple(r["runs"]))
                if key not in seen:proposal.append((key,r))
            size=sum(r["box"][2]*r["box"][3] for _,r in proposal)
            if proposal and len(out)+len(proposal)<=min(limit,MAX_CANDIDATES-len(pool)) and size<=budget:
                for key,r in proposal:seen.add(key);out.append(r)
                budget-=size
            break
    return out
