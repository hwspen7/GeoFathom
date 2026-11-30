import numpy as np
import pytest
from vision.building_dense_recovery import dense_instances,snap_boundary
from vision.building_candidate_pool import candidate,mask,window

def test_dense_decoder_does_not_drop_small_objects_or_create_fragments():
    v=np.ones((40,40),bool);raw=np.full((10,*v.shape),-8.,np.float32)
    raw[0,6:10,6:10]=8;raw[0,16:28,15:25]=8
    raw[1]=-8;raw[2]=0;raw[4:6]=0;raw[8:10]=8
    raw[3,7,7]=8;raw[3,20,20]=8
    out,trace=dense_instances(raw,v,40)
    assert out.max()==2
    assert (out>0).sum()==136 and trace["assigned_pixels"]==136

def test_cut_preserves_hole_and_observation():
    v=np.ones((32,32),bool);rgb=np.zeros((32,32,3),np.uint8)
    q=np.zeros(v.shape,np.float32);q[8:24,8:24]=.98;q[12:20,12:20]=0
    m=q>.5;m[8,8]=False
    c=candidate(m,family="sam3",source="roof",representation="mask")
    out=snap_boundary(c,rgb,v,q)
    if out is not None:
        result=np.zeros_like(v);result[window(out)]=mask(out)
        assert not result[12:20,12:20].any() and not (result&~v).any()

def test_dense_loss_native_pixel_supervision():
    torch=pytest.importorskip("torch")
    from vision.building_native_instance import native_targets
    from vision.building_dense_recovery import native_loss
    ids=np.zeros((32,32),np.int32);ids[8:16,10:18]=1
    target=torch.from_numpy(native_targets(ids)[None]);raw=torch.zeros(1,10,32,32,requires_grad=True)
    loss=native_loss(raw,target,torch.from_numpy(ids[None]))
    assert torch.isfinite(loss);loss.backward();assert torch.isfinite(raw.grad).all()
