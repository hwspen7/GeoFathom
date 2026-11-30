import numpy as np
from vision.building_candidate_pool import candidate,mask,window
from vision.building_quality_selection import prepare,consensus,features,labels,fit,quality_scores,select,FEATURES


def make(m,scale=1.,family="sam3",score=.8):
    return candidate(m,family=family,source="building",representation="mask",score=score,
        metadata={"tile":[0,0,*m.shape],"inference_scale":scale})


def test_consensus_recovers_geometry_without_prompt_vote_or_candidate_explosion():
    v=np.ones((40,40),bool);target=np.zeros(v.shape,bool);target[10:20,10:20]=True
    a=target.copy();a[10:20,20:22]=True
    b=target.copy();b[10:20,8:10]=True
    c=target.copy();c[8:10,10:20]=True
    p=prepare([make(a,.5),make(b,1.),make(c,2.),make(a,.5)],v)
    extra=consensus(p,v)
    assert len(extra)==1 and mask(extra[0]).sum()==100
    assert np.array_equal(mask(extra[0]),target[window(extra[0])])
    assert not consensus(prepare([make(a),make(b),make(c)],v),v)
    x=features(p+extra,np.zeros((*v.shape,3),np.uint8),v)
    assert x.shape==(4,len(FEATURES)) and np.isfinite(x).all()


def test_minor_overlap_keeps_adjacent_buildings_and_protects_incumbent():
    v=np.ones((48,48),bool);a=np.zeros(v.shape,bool);b=a.copy()
    a[8:20,8:20]=1;b[19:31,19:31]=1
    pool=[make(a),make(b)]
    strict,_=select(pool,[.9,.8],v,.3)
    out,trace=select(pool,[.9,.8],v,.3,touching=True)
    assert strict.max()==1 and out.max()==2
    assert (out[a]==1).all() and trace["trimmed_pixels"]==1


def test_quality_training_uses_native_iou_and_numeric_heads():
    v=np.ones((32,32),bool);truth=np.zeros(v.shape,np.int32);truth[8:20,8:20]=1
    a=truth>0;b=np.zeros_like(a);b[22:28,22:28]=1
    p=[make(a),make(b)]
    assert labels(p,truth,v)==[(1.,1),(0.,0)]
    rng=np.random.default_rng(731);x=rng.normal(size=(600,len(FEATURES))).astype(np.float32)
    y=np.clip(.5+.3*x[:,0],0,1)
    h=fit(x,y,[str(i%8) for i in range(len(y))])
    q=quality_scores(h,x)
    assert q.shape==(len(x),) and q[y>=.75].mean()>q[y<.5].mean()

def test_locked_policy_does_not_select_untrained_or_rejected_family():
    from scripts.building_selection_study import training_indices,predict
    rows=[{"region":"a","group":"g1","split":"train"}]*8+[{"region":"b","group":"g2","split":"train"}]*3+[{"region":"c","group":"g3","split":"validation"}]
    ix=training_indices(rows,6)
    assert sum(i>=8 for i in ix)==3 and len(set(ix))==6 and max(ix)<11
    v=np.ones((40,40),bool);a=np.zeros(v.shape,bool);b=a.copy()
    a[4:12,4:12]=1;b[20:28,20:28]=1
    p=[make(a),make(b,family="hisup")]
    out,_=predict(p,2,np.array([.8,.99]),v,{"mode":"sam3_raw","threshold":.3,"touching":False})
    assert out.max()==1 and not out[b].any()

def test_feasible_diagnostic_is_not_operational_oracle():
    from vision.building_quality_selection import feasible_diagnostic
    valid=np.ones((48,48),bool)
    truth=np.zeros(valid.shape,np.int32);truth[8:20,8:20]=1;truth[20:32,20:32]=2
    a=truth==1;b=truth==2;b[19,19:21]=True
    p=[make(a),make(b)]
    d=feasible_diagnostic(p,truth,valid)
    assert d["strict"]["tp"]==1 and d["touching"]["tp"]==2
