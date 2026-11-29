import numpy as np
import pytest
from vision.building_candidate_pool import (candidate,mask,encode_mask,decode_mask,from_ids,
    oracle,features,select_candidates,records_to_candidates,optimize_conflicts,clip_candidate,FEATURES)
from vision.building_candidate_quality import fit_quality,predict_quality


def test_raw_overlap_and_holes_survive_ingestion_and_oracle():
    v=np.ones((64,64),bool)
    roof=np.zeros(v.shape,bool);roof[10:50,10:50]=True;roof[20:40,20:40]=False
    bad=roof.copy();bad[20:40,20:40]=True
    records=[{"rings":[[10,10,50,10,50,50,10,50]],"score":.8,
              "mask_runs":encode_mask(roof),"mask_shape":[64,64],"mask_score":.9}]
    pool,d=records_to_candidates(records,v.shape,family="sam",source="raw")
    assert len(pool)==2 and pool[0]["representation"]=="mask"
    assert d["retained_candidates"]==2
    raw,best=oracle(pool,roof.astype(np.int32),v,(.4,.4))
    assert raw["thresholds"]["0.75"]["matched"]==1
    assert raw["references"][0]["courtyard_oracle75"]
    assert best[0]==1 and best[1]<1
    before,_=oracle(from_ids(bad.astype(np.int32),"sam","resolved"),roof.astype(np.int32),v,(.4,.4))
    assert not before["references"][0]["courtyard_oracle75"]
    assert np.array_equal(decode_mask(encode_mask(roof),v.shape),roof)


def test_oracle_is_one_to_one_not_duplicate_detection_count():
    v=np.ones((40,60),bool);truth=np.zeros(v.shape,np.int32)
    truth[5:25,5:20]=1;truth[5:25,30:45]=2
    a=candidate(truth==1,family="pix",source="a",representation="mask")
    b=candidate(truth==1,family="sam",source="b",representation="mask")
    d,_=oracle([a,b],truth,v,(1.,1.))
    assert d["thresholds"]["0.75"]["matched"]==1
    assert d["thresholds"]["0.75"]["recall_ceiling"]==.5
    assert d["thresholds"]["0.75"]["optimistic_f1_ceiling"]==2/3


def test_exact_component_chooses_two_objects_over_one_conflict():
    v=np.ones((50,60),bool);a=np.zeros(v.shape,bool);b=a.copy()
    a[10:30,10:25]=True;b[10:30,25:40]=True
    pool=[candidate(m,family="pix",source=str(i),representation="mask") for i,m in enumerate((a|b,a,b))]
    chosen,d=optimize_conflicts(pool,[0,1,2],np.array([.9,.7,.7]))
    assert chosen==[1,2] and d["exact_components"]==1
    p=np.where(a|b,.95,.05).astype(np.float32);rgb=np.zeros((*v.shape,3),np.uint8)
    ids,diag=select_candidates(pool,features(pool,p,v,rgb,(.4,.4)),v)
    assert np.all((ids>0)<=(a|b)) and diag["qualified"] is False


def test_clip_preserves_full_pool_and_frozen_roi():
    v=np.ones((32,32),bool);m=np.zeros((64,64),bool);m[12:42,12:42]=True
    c=candidate(m,family="sam",source="halo",representation="mask",score=.8)
    clipped=clip_candidate(c,[20,20,32,32],v)
    assert c["box"]==[12,12,30,30] and clipped["box"]==[0,0,22,22]
    assert mask(clipped).sum()==22*22


def test_quality_fit_geographic_holdout_and_ood_fallback():
    rows=[]
    for g in range(4):
        for i in range(60):
            x=np.zeros(len(FEATURES));x[1]=.9 if i%2 else .2
            x[7]=x[1];x[6]=1
            rows.append({"region":str(g),"split":"validation","features":x.tolist(),"correct75":i%2})
    model=fit_quality(rows)
    assert model["development_supported"] and model["oof_brier"]<model["oof_prior_brier"]
    x=np.asarray([rows[0]["features"],rows[1]["features"],[100]*len(FEATURES)])
    p=predict_quality(model,x,np.array([.5,.5,.43]))
    assert p[1]>p[0] and p[2]==.43
    with pytest.raises(ValueError,match="Test"):
        fit_quality([{**r,"split":"test"} for r in rows])
    with pytest.raises(ValueError):
        fit_quality(rows[:60])



def test_sam_capture_retains_mask_with_no_polygon_and_original_scores():
    import torch
    from scripts.building_raw_candidate_adapter import capture_sam_instances
    m=np.zeros((32,32),bool);m[3:29,3:29]=True;m[10:20,10:20]=False
    class FakePred(dict):
        def __len__(self):
            return len(self["scores"])
    pred=FakePred(scores=torch.tensor([.8,.05]),masks=torch.from_numpy(np.stack([m,m])),
                  polygons=[None,None],mask_scores=torch.tensor([.7,.6]))
    records=capture_sam_instances(pred,.1)
    assert len(records)==1 and records[0]["rings"]==[]
    assert np.array_equal(decode_mask(records[0]["mask_runs"],[32,32]),m)
    assert records[0]["metadata"]["classification_score"]==pytest.approx(.8)
