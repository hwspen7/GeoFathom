import numpy as np
import pytest
from vision.building_candidate_pool import candidate,mask,window
from vision.building_unified_recovery import seam_alternatives,ground_candidates,recover

def test_seam_recovers_complete_building_without_counting_views():
    valid=np.ones((40,60),bool);q=np.zeros(valid.shape,np.float32)
    q[10:20,15:45]=.95
    a=np.ones((10,20),bool);b=np.ones((10,20),bool)
    p=[candidate(a,offset=(10,15),family="sam3",source="roof",representation="mask",
        metadata={"tile":[0,0,40,35],"tile_edge":True}),
       candidate(b,offset=(10,25),family="sam3",source="roof",representation="mask",
        metadata={"tile":[0,25,40,35],"tile_edge":True})]
    out=seam_alternatives(p,valid,q)
    assert len(out)==1 and mask(out[0]).sum()==300
    assert out[0]["metadata"]["seam_recovery"]
    assert out[0]["family"]=="sam3"
    assert not seam_alternatives(p,np.ones_like(valid),np.zeros_like(q))

def test_roof_is_not_ground_footprint():
    v=np.ones((30,30),bool);rgb=np.zeros((*v.shape,3),np.uint8);q=np.zeros(v.shape,np.float32)
    roof=candidate(np.ones((8,8),bool),offset=(8,8),family="loft",source="roof",representation="mask",score=.9,
                   metadata={"roof_offset_xy":[2.,3.]})
    footprint=candidate(np.ones((8,8),bool),offset=(5,6),family="loft",source="footprint",representation="mask",score=.9,
                   metadata={"roof_offset_xy":[2.,3.]})
    assert ground_candidates([roof,footprint],v)==[footprint]
    with pytest.raises(ValueError,match="LOFT"):recover([roof],rgb,v,q,geometry="oblique-ground")
    ids,_,_=recover([roof,footprint],rgb,v,q,geometry="oblique-ground")
    assert ids.max()==1 and (ids[window(footprint)]>0).all()

def test_common_chain_retains_raw_geometry_and_semantic_discovery():
    v=np.ones((40,40),bool);rgb=np.zeros((*v.shape,3),np.uint8);q=np.zeros(v.shape,np.float32)
    q[5:12,5:12]=.99;q[25:29,25:29]=.99
    c=candidate(np.ones((7,7),bool),offset=(5,5),family="pix",source="pix",representation="mask",score=.95)
    ids,pools,_=recover([c],rgb,v,q)
    assert all(c in pool for pool in pools.values())
    assert any(p["box"][:2]==[25,25] for p in pools["semantic"])
    assert ids.shape==v.shape and not (ids[~v]>0).any()
