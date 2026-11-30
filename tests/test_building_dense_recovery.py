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


def test_peer_split_reconstructs_two_touching_buildings():
    from vision.building_dense_recovery import split_alternatives
    v=np.ones((32,32),bool);rgb=np.zeros((*v.shape,3),np.uint8)
    a=np.zeros_like(v);a[8:20,6:14]=True
    b=np.zeros_like(v);b[8:20,14:22]=True
    p=[candidate(a|b,family="sam3",source="merged",representation="mask"),
       candidate(a,family="hisup",source="left",representation="mask"),
       candidate(b,family="hisup",source="right",representation="mask")]
    out=split_alternatives(p,rgb,v)
    assert len(out)==2 and sum(mask(c).sum() for c in out)==(a|b).sum()
    assert all(c["metadata"]["partition_recovery"] for c in out)

def test_portable_quality_ranker_matches_sklearn():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from vision.building_native_recovery import FAMILIES,export_ranker,ranker_scores
    rng=np.random.default_rng(731);x=rng.normal(size=(250,21+len(FAMILIES)))
    y=(x[:,0]+x[:,1]>.2).astype(int)
    model=HistGradientBoostingClassifier(max_iter=4,min_samples_leaf=10,early_stopping=False).fit(x,y)
    assert np.allclose(ranker_scores(export_ranker(model),x),model.predict_proba(x)[:,1])
