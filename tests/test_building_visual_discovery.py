import numpy as np
import torch
from vision.building_visual_discovery import (NativeDiscovery,VisualQuality,targets,dense_loss,decode,quality_loss,proposal_inputs,protected_additions,CHANNELS)
from vision.building_candidate_pool import candidate


def test_dense_identity_targets_and_gradients():
    torch.set_num_threads(2)
    ids=np.zeros((64,64),np.int32);ids[12:25,12:25]=1;ids[12:25,25:38]=2;ids[44:47,44:47]=3
    t=targets(ids)
    assert t[1][ids==3].any() and t[2,18,24] and t[2,18,25]
    net=NativeDiscovery()
    raw=net(torch.randn(1,3,64,64),torch.randn(1,CHANNELS,4,4))
    loss=dense_loss(raw,torch.from_numpy(t[None]));loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in net.parameters())
    ideal=np.where(t[:4]>.5,8.,-8.).astype(np.float32)
    out=decode(ideal,np.ones(ids.shape,bool))
    assert out.max()==3 and np.array_equal(out>0,ids>0)


def test_visual_quality_native_mask_context_and_rank():
    v=np.ones((48,48),bool);m=np.zeros_like(v);m[12:20,12:20]=1
    c=candidate(m,family="sam3",source="roof",representation="mask")
    rgb=np.zeros((*v.shape,3),np.uint8);grid=np.ones((CHANNELS,3,3),np.float16)
    x,z=next(proposal_inputs([c],rgb,v,grid))
    assert x.shape==(5,64,64) and z.shape==(3*CHANNELS,)
    net=VisualQuality()
    logits=net(torch.from_numpy(np.stack([x,x])),torch.from_numpy(np.stack([z,z])))
    loss=quality_loss(logits,torch.tensor([.8,.4]),torch.tensor([1,1]))
    loss.backward()
    assert torch.isfinite(loss)


def test_fusion_preserves_incumbent_and_adds_only_nonconflicting():
    v=np.ones((32,32),bool);base=np.zeros(v.shape,np.int32);base[4:12,4:12]=1
    pred=np.zeros_like(base);pred[5:11,5:11]=1;pred[20:25,20:25]=2
    raw=np.full((4,*v.shape),8.,np.float32)
    out=protected_additions(base,pred,raw,v,.9)
    assert (out[base>0]==1).all() and out.max()==2


def test_training_crop_preserves_native_alignment_and_small_reference():
    from scripts.building_visual_study import training_crop,quality_batches,policies
    ids=np.zeros((256,256),np.int32);ids[120:124,120:124]=1
    rgb=np.zeros((256,256,3),np.uint8);rgb[ids>0]=255
    grid=np.zeros((CHANNELS,16,16),np.float16)
    x,g,t=training_crop(rgb,ids,grid,np.random.default_rng(731))
    assert x.shape==(3,256,256) and g.shape==(CHANNELS,16,16)
    assert x[0][t[0]>0].mean()>x[0][t[0]==0].mean() and t[1].sum()>=1 and t[0].sum()==16
    assert len(policies())==13
    c=candidate(ids>0,family="sam3",source="roof",representation="mask")
    rows=list(quality_batches([c],ids,np.ones(ids.shape,bool),np.random.default_rng(731),24))
    assert len(rows)==1 and rows[0][1][0]==1.


def test_pretrained_grid_and_overlap_native_output_on_rectangular_edges():
    from types import SimpleNamespace
    from vision.building_visual_discovery import frozen_grid,full_fields
    class Encoder(torch.nn.Module):
        config=SimpleNamespace(num_register_tokens=0)
        def forward(self,pixel_values,**kwargs):
            n=len(pixel_values)
            t=torch.arange(384,dtype=torch.float32,device=pixel_values.device).reshape(1,1,384).expand(n,257,384)
            return SimpleNamespace(hidden_states=[t]*13)
    rgb=np.full((3,79,131),100,np.uint8)
    g=frozen_grid(Encoder(),rgb,"cpu")
    assert g.shape==(CHANNELS,5,9) and g.dtype==np.float16
    class Dense(torch.nn.Module):
        def forward(self,x,g):
            return torch.ones((len(x),4,*x.shape[-2:]),device=x.device)*2
    raw=full_fields(Dense(),rgb,g,"cpu")
    assert raw.shape==(4,79,131) and np.allclose(raw,2.)
