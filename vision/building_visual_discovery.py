"""Image-conditioned native instance discovery and ordinal proposal quality.

Frozen pretrained transformer features are shared and cached by image bytes.
Dense supervision never depends on a proposal being available. The ordinal
quality head learns native IoU, not agreement between potentially wrong models.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit
from skimage.segmentation import watershed
import torch
from torch import nn
import torch.nn.functional as F
from .building_native_experiment import normalize
from .building_candidate_pool import mask,window,from_ids,validate_pool
from .building_proposal_correction import crop
from .building_quality_selection import select

PATCH=16
CHANNELS=768
SIZE=256
HALO=32
HEADS=("foreground","interior_seed","boundary","relative_distance")


def frozen_grid(encoder,rgb,device):
    """Context-tiled, aligned token grid from original pretrained weights."""
    if rgb.ndim!=3 or rgb.shape[0]!=3 or not np.isfinite(rgb).all() or np.any((rgb<0)|(rgb>255)):
        raise ValueError("Invalid source RGB")
    h,w=rgb.shape[1:];H=(h+15)//16;W=(w+15)//16
    x=normalize(rgb)
    padded=np.pad(x,((0,0),(HALO,HALO+SIZE),(HALO,HALO+SIZE)),mode="edge")
    output=np.empty((CHANNELS,H,W),np.float32)
    encoder.eval()
    step=SIZE-2*HALO
    prefix=1+int(encoder.config.num_register_tokens)
    with torch.inference_mode():
        for y in range(0,h,step):
            for z in range(0,w,step):
                tile=torch.from_numpy(np.ascontiguousarray(padded[:,y:y+SIZE,z:z+SIZE][None])).to(device)
                states=encoder(pixel_values=tile,output_hidden_states=True,return_dict=True).hidden_states
                tokens=[]
                for depth in (6,12):
                    a=states[depth][:,prefix:]
                    a=F.layer_norm(a.float(),(384,))
                    tokens.append(a.transpose(1,2).reshape(1,384,16,16))
                v=torch.cat(tokens,1)[0].cpu().numpy()
                yy,xx=y//16,z//16;hh,ww=min(step//16,H-yy),min(step//16,W-xx)
                output[:,yy:yy+hh,xx:xx+ww]=v[:,2:2+hh,2:2+ww]
    if not np.isfinite(output).all():raise ValueError("Nonfinite pretrained features")
    return output.astype(np.float16)


def conv(a,b,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,3,stride=stride,padding=1,bias=False),
        nn.GroupNorm(8,b),nn.GELU(),nn.Conv2d(b,b,3,padding=1,bias=False),nn.GroupNorm(8,b),nn.GELU())


def up(x,ref):
    return F.interpolate(x,size=ref.shape[-2:],mode="bilinear",align_corners=False)


class NativeDiscovery(nn.Module):
    """Independent RGB detail pyramid and contextual pretrained token branch."""
    def __init__(self):
        super().__init__()
        self.rgb1=conv(3,24);self.rgb2=conv(24,32,2);self.rgb4=conv(32,48,2);self.rgb8=conv(48,64,2)
        self.context=nn.Sequential(nn.Conv2d(CHANNELS,64,1,bias=False),nn.GroupNorm(8,64),nn.GELU())
        self.d8=conv(128,64);self.d4=conv(112,48);self.d2=conv(80,32);self.d1=conv(56,24)
        self.output=nn.Conv2d(24,len(HEADS),1)

    def forward(self,rgb,grid):
        if rgb.ndim!=4 or rgb.shape[1]!=3 or rgb.shape[-2]%16 or rgb.shape[-1]%16 or grid.shape!=(len(rgb),CHANNELS,rgb.shape[-2]//16,rgb.shape[-1]//16):
            raise ValueError("Native visual feature grid differs")
        a=self.rgb1(rgb);b=self.rgb2(a);c=self.rgb4(b);d=self.rgb8(c)
        f=self.d8(torch.cat([d,up(self.context(grid),d)],1))
        f=self.d4(torch.cat([c,up(f,c)],1));f=self.d2(torch.cat([b,up(f,b)],1))
        return self.output(self.d1(torch.cat([a,up(f,a)],1)))


def targets(ids):
    """One connected interior seed per complete reference; retain tiny roofs.

    No normalized center offsets and no pseudo-labels. Boundary includes
    shared walls. Truncated objects supervise visible foreground but not seeds.
    """
    ids=np.asarray(ids)
    if ids.ndim!=2 or ids.dtype.kind not in "iu" or np.any(ids<0):raise ValueError("Invalid instances")
    vals,inv=np.unique(ids,return_inverse=True)
    z=inv.reshape(ids.shape)+(0 if vals[0]==0 else 1)
    fg=z>0;seed=np.zeros(ids.shape,np.float32);boundary=seed.copy();dist=seed.copy()
    weights=np.ones(ids.shape,np.float32);known=np.ones(ids.shape,np.float32)
    edge=set(np.r_[z[0],z[-1],z[:,0],z[:,-1]])
    for j,sl in enumerate(ndi.find_objects(z),1):
        if sl is None:continue
        m=z[sl]==j;n=int(m.sum())
        d=ndi.distance_transform_edt(np.pad(m,1))[1:-1,1:-1]
        boundary[sl][m&~ndi.binary_erosion(m)]=1
        weights[sl][m]=np.clip(np.sqrt(256/n),.5,6.)
        if j in edge:
            known[sl][m]=0
            continue
        dist[sl][m]=d[m]/d.max()
        core=m&(d>=max(1.,.65*d.max()))
        parts,_=ndi.label(core)
        peak=np.unravel_index(np.argmax(d),m.shape)
        seed[sl][parts==parts[peak]]=1
    return np.stack([fg,seed,boundary,dist,weights,known]).astype(np.float32)


def dense_loss(raw,t):
    raw=raw.float();t=t.float()
    if raw.shape[1]!=4 or t.shape[1]!=6 or raw.shape[0:1]+raw.shape[2:]!=t.shape[0:1]+t.shape[2:]:
        raise ValueError("Dense supervision grid differs")
    fg,seed,boundary,dist,w,known=t.unbind(1)
    def average(v,s):return (v*s).sum()/s.sum().clamp_min(1)
    def binary(i,y,s,boost):
        p=raw[:,i].sigmoid()
        loss=F.binary_cross_entropy_with_logits(raw[:,i],y,reduction="none")
        return average(loss*(.5+(p-y).square()),s*(1+boost*y))
    p=raw[:,0].sigmoid()
    dice=1-(2*(p*fg*w).sum()+1)/((p+fg).mul(w).sum()+1)
    return binary(0,fg,w,2)+dice+binary(1,seed,known*w,8)+.6*binary(2,boundary,w,3)+.7*average(F.smooth_l1_loss(raw[:,3].sigmoid(),dist,reduction="none"),fg*known*w)


def decode(raw,valid,threshold=.5,seed_threshold=.5):
    """Watershed from learned interior support, never offset-vector fragments."""
    if raw.shape!=(4,*valid.shape) or valid.dtype!=np.bool_ or not np.isfinite(raw[:,valid]).all() or not 0<threshold<1 or not 0<seed_threshold<1:
        raise ValueError("Invalid native discovery fields")
    p=expit(raw);fg=valid&(p[0]>=threshold)
    components,_=ndi.label(fg);sizes=np.bincount(components.ravel())
    fg&=sizes[components]>=4
    markers,k=ndi.label(fg&(p[1]>=seed_threshold)&(p[2]<.75))
    for j,sl in enumerate(ndi.find_objects(components),1):
        local=(components[sl]==j)&fg[sl]
        if not local.any() or markers[sl][local].any():continue
        score=np.where(local,.5*p[1][sl]+.5*p[3][sl],-1.)
        y,x=np.unravel_index(np.argmax(score),score.shape)
        k+=1;markers[sl][y,x]=k
    ids=watershed(p[2]-p[3],markers,mask=fg,connectivity=1).astype(np.int32)
    out=np.zeros_like(ids);n=0
    for j,sl in enumerate(ndi.find_objects(ids),1):
        if sl is None:continue
        m=ids[sl]==j
        if m.sum()<4:continue
        n+=1;out[sl][m]=n
    return out


def full_fields(net,rgb,grid,device):
    """Overlap native logits with taper weights, never rescale output masks."""
    h,w=rgb.shape[1:]
    if grid.shape!=(CHANNELS,(h+15)//16,(w+15)//16):raise ValueError("Token grid differs")
    # Tile RGB and patch embeddings share exact native origin.
    x=np.pad(normalize(rgb),((0,0),(32,288),(32,288)),mode="edge")
    g=np.pad(grid,((0,0),(2,18),(2,18)),mode="edge")
    value=np.zeros((4,h,w),np.float32);weight=np.zeros((h,w),np.float32)
    ramp=np.minimum(1.,np.minimum((np.arange(256)+1)/32,(256-np.arange(256))/32))
    taper=(ramp[:,None]*ramp[None,:]).astype(np.float32)
    net.eval()
    with torch.inference_mode():
        for y in range(0,h+32,192):
            for z in range(0,w+32,192):
                y0,x0=y-32,z-32;Y,X=min(h,y0+256),min(w,x0+256)
                a,b=max(0,y0),max(0,x0)
                if Y<=a or X<=b:continue
                r=torch.from_numpy(np.ascontiguousarray(x[:,y:y+256,z:z+256][None])).to(device)
                t=torch.from_numpy(np.ascontiguousarray(g[:,y//16:y//16+16,z//16:z//16+16][None],dtype=np.float32)).to(device)
                p=net(r,t)[0].float().cpu().numpy()
                sl=np.s_[a-y0:Y-y0,b-x0:X-x0]
                value[:,a:Y,b:X]+=p[:,sl[0],sl[1]]*taper[sl]
                weight[a:Y,b:X]+=taper[sl]
    if np.any(weight<=0):raise ValueError("Native output coverage gap")
    return value/weight


def proposal_inputs(pool,rgb,valid,grid):
    """Fractional native-mask pooling of deep inside and context features.

    Token pooling is based on observed pixels, not a box-wide mean. The
    trainable RGB crop retains subpatch detail lost by the ViT patch grid.
    """
    validate_pool(pool,valid.shape)
    if grid.shape!=(CHANNELS,(valid.shape[0]+15)//16,(valid.shape[1]+15)//16):
        raise ValueError("Proposal token grid differs")
    for c in pool:
        x,sl,m,_=crop(c,rgb,valid,size=64)
        y,z,h,w=c["box"]
        a,b=max(0,y-16)//16,max(0,z-16)//16
        Y,X=min(grid.shape[1],(y+h+31)//16),min(grid.shape[2],(z+w+31)//16)
        local=np.zeros(((Y-a)*16,(X-b)*16),bool)
        local[y-a*16:y-a*16+h,z-b*16:z-b*16+w]=mask(c)
        observed=np.zeros_like(local)
        v=valid[a*16:Y*16,b*16:X*16];observed[:v.shape[0],:v.shape[1]]=v
        ring=ndi.binary_dilation(local,iterations=8)&~local&observed
        def pool_region(m):
            weight=m.reshape(Y-a,16,X-b,16).sum((1,3)).astype(np.float32)
            return (grid[:,a:Y,b:X].astype(np.float32)*weight).sum((1,2))/max(1.,float(weight.sum()))
        inside=pool_region(local);outside=pool_region(ring)
        yield x,np.concatenate([inside,outside,inside-outside]).astype(np.float32)


class VisualQuality(nn.Module):
    """Mask-conditioned native RGB branch + frozen pretrained visual context."""
    def __init__(self):
        super().__init__()
        self.local=nn.Sequential(conv(5,24,2),conv(24,32,2),conv(32,64,2))
        self.context=nn.Sequential(nn.LayerNorm(3*CHANNELS),nn.Linear(3*CHANNELS,128),nn.GELU(),nn.Dropout(.15))
        self.head=nn.Sequential(nn.Linear(256,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,5))

    def forward(self,crop,context):
        f=self.local(crop)
        m=F.interpolate(crop[:,3:4],size=f.shape[-2:],mode="area")
        v=F.interpolate(crop[:,4:5],size=f.shape[-2:],mode="area")
        def pool(w):return (f*w).sum((2,3))/w.sum((2,3)).clamp_min(1e-6)
        return self.head(torch.cat([pool(m),pool((1-m)*v),self.context(context)],1))


def quality_loss(logits,iou,identity):
    """Ordinal native IoU + within-reference ranking (same chip only)."""
    q=iou.float()
    bins=(q>=.5).long()+(q>=.75).long()+(q>=.9).long()
    p=logits[:,:4].softmax(1)
    score=p[:,2:].sum(1)
    diff=q[:,None]-q[None,:]
    same=(identity[:,None]==identity[None,:])&(identity[:,None]>0)
    pair=same&(diff>.1)
    rank=(F.softplus(-6*(score[:,None]-score[None,:]))*pair).sum()/pair.sum().clamp_min(1)
    # Cumulative ordinal supervision emphasizes admission thresholds directly
    # while retaining a coherent four-bin distribution.
    cumulative=torch.stack([p[:,1:].sum(1),p[:,2:].sum(1),p[:,3]],1)
    target=torch.stack([(q>=.5),(q>=.75),(q>=.9)],1).float()
    ordinal=F.binary_cross_entropy(cumulative.clamp(1e-6,1-1e-6),target)
    return F.cross_entropy(logits[:,:4],bins)+.5*ordinal+F.smooth_l1_loss(logits[:,4].sigmoid(),q)+.4*rank


def scores(net,pool,rgb,valid,grid,device):
    net.eval();out=[]
    from itertools import islice
    iterator=iter(proposal_inputs(pool,rgb,valid,grid))
    with torch.inference_mode():
        while batch:=list(islice(iterator,32)):
            x,z=zip(*batch)
            p=net(torch.from_numpy(np.stack(x)).to(device),torch.from_numpy(np.stack(z)).to(device))[:,:4].softmax(1).cpu().numpy()
            out.extend(np.column_stack([p[:,1:].sum(1),p[:,2:].sum(1),p[:,3]]))
    return np.asarray(out,np.float32).reshape(-1,3)


def protected_additions(base,discovery,raw,valid,threshold):
    """Add independent high-confidence complete instances, never replace base.

    This is one separately validated recipe, not a guarantee of no new FP.
    """
    if base.shape!=valid.shape or discovery.shape!=valid.shape or not 0<threshold<1:raise ValueError("Invalid fusion")
    out=base.copy();n=int(out.max());p=expit(raw[0])
    for c in from_ids(discovery,"lora","visual-independent"):
        m=mask(c);sl=window(c)
        if m.sum()<4 or (m&~valid[sl]).any() or (m&(out[sl]>0)).any() or float(p[sl][m].mean())<threshold:continue
        n+=1;out[sl][m]=n
    return out
