import numpy as np
from vision.building_global_dataset import instance_masks
from vision.building_native_graph import affinity_decode
from vision.building_native_instance import native_targets

def test_overlap_and_crowd_are_unknown_not_instances():
    a=np.zeros((32,32),bool);a[3:12,3:12]=True
    b=np.zeros_like(a);b[9:16,9:16]=True
    ids,v=instance_masks([(a,False),(b,False)],np.ones_like(a))
    assert not v[10,10] and ids[10,10]==0
    assert ids[5,5]==1 and ids[14,14]==2

def test_affinity_separates_touching_instances():
    ids=np.zeros((32,32),np.int32);ids[6:24,4:14]=1;ids[6:24,14:24]=2
    t=native_targets(ids);raw=np.full((10,32,32),-8.,np.float32)
    for i,j in ((0,0),(1,1),(2,2),(3,5),(6,8),(7,9),(8,10),(9,11)):
        raw[i]=np.where(t[j]>.5,8.,-8.)
    raw[4:6]=np.arctanh(np.clip(t[6:8],-.999,.999))
    out,_=affinity_decode(raw,np.ones_like(ids,bool),offset_scale=32)
    assert out[12,8]>0 and out[12,18]>0 and out[12,8]!=out[12,18]
