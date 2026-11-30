import numpy as np
from vision.building_candidate_pool import candidate,oracle
from vision.building_native_recovery import evidence,labels,balanced_samples,select,summarize,size_oracle


def test_native_evidence_recovery_is_additive_and_family_aware():
    valid=np.ones((40,40),bool);rgb=np.zeros((40,40,3),np.uint8)
    truth=np.zeros((40,40),np.int32);truth[10:20,10:20]=1
    a=truth>0;a=a.copy();a[10:20,20:23]=True
    b=truth>0;b=b.copy();b[10:20,7:10]=True
    cs=[candidate(a,family="sam3",source="building",representation="mask",score=.9),
        candidate(b,family="hisup",source="polygon",representation="mask",score=.8)]
    p,x,new=evidence(cs+cs,rgb,valid,recover=True)
    assert len(p)==2 and x.shape[0]==2 and new
    assert np.isfinite(x).all()
    before,_=oracle(p,truth,valid,(1.,1.),core_area_m2=0)
    after,_=oracle(p+new,truth,valid,(1.,1.),core_area_m2=0)
    assert after["references"][0]["best_iou"]==1
    assert after["references"][0]["best_iou"]>=before["references"][0]["best_iou"]
    assert size_oracle(after)["64_to_255px"]["matched75"]==1
    _,_,same=evidence([cs[0],{**cs[1],"family":"sam3"}],rgb,valid,recover=True)
    assert not same


def test_native_quality_and_conflict_selection():
    v=np.ones((40,40),bool);truth=np.zeros(v.shape,np.int32);truth[10:20,10:20]=1
    rgb=np.zeros((*v.shape,3),np.uint8)
    a=truth>0;b=np.zeros_like(a);b[25:30,25:30]=1
    pool=[candidate(a,family="sam3",source="a",representation="mask"),
          candidate(a,family="hisup",source="b",representation="mask"),
          candidate(b,family="hisup",source="c",representation="mask")]
    p,x,_=evidence(pool,rgb,v)
    targets=labels(p,truth,v)
    assert sorted(q for q,j in targets)==[0.,1.,1.]
    assert balanced_samples(p,x,targets,"group",np.random.default_rng(1))
    ids,_=select(p,[.9,.8,.1],v,.25)
    assert ids.max()==1 and summarize(ids,truth,v)["0.75"]["f1"]==1


def test_native_semantic_discovery_preserves_separate_small_buildings():
    from vision.building_native_recovery import semantic_partitions
    from vision.building_candidate_pool import mask
    v=np.ones((48,48),bool)
    q=np.zeros(v.shape,np.float32)
    q[10:14,10:14]=.9;q[30:34,30:34]=.9
    p=semantic_partitions(q,v)
    assert len(p)>=2 and all(c["family"]=="semantic" for c in p)
    assert {tuple(c["box"][:2]) for c in p}.issuperset({(10,10),(30,30)})
