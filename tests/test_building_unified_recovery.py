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
    assert ground_candidates([footprint],v)==[footprint]
    assert ground_candidates([roof,footprint],v)[0]["box"]==footprint["box"]
    with pytest.raises(ValueError,match="LOFT"):recover([{**roof,"metadata":{}}],rgb,v,q,geometry="oblique-ground")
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


def test_scene_offset_can_cross_tile_border_without_clipping():
    v=np.ones((40,40),bool)
    c=candidate(np.ones((8,8),bool),offset=(10,14),family="loft",source="roof",representation="mask",score=.9,
        metadata={"roof_offset_xy":[8.,0.],"tile":[0,12,32,28],"tile_edge":False})
    p=ground_candidates([c],v)
    assert len(p)==1 and p[0]["box"]==[10,6,8,8] and mask(p[0]).sum()==64

def test_unified_aoi_receipts_reuse_actual_tiles_and_reject_changed_identity(tmp_path):
    from scripts.building_unified_aoi import prepare,cached_pool
    from scripts.building_urban_upgrade import atomic_json
    from vision.building_study_cache import sealed
    v=np.ones((40,40),bool);rgb=np.zeros((*v.shape,3),np.uint8)
    d=tmp_path/"sam3";m=prepare(d,"sam3",rgb,v,"source",(.2,.2),size=64,stride=48)
    ident={"model":"sam3","input":m["sha256"],"checkpoint_sha256":"reviewed"}
    c=candidate(np.ones((8,8),bool),offset=(10,10),family="sam3",source="roof",representation="mask",score=.9)
    atomic_json(d/"predictions"/"000001.json",sealed({"identity":ident,"tile":m["tiles"][0],"candidates":[c]}))
    atomic_json(d/"completed.json",sealed({"identity":ident,"input":m["sha256"],"tiles":1}))
    p,i=cached_pool(d,m,v)
    assert len(p)==1 and p[0]["box"]==[10,10,8,8] and i==ident
    assert prepare(d,"sam3",rgb,v,"source",(.2,.2),size=64,stride=48)==m
    with pytest.raises(ValueError,match="differs"):prepare(d,"sam3",rgb,v,"changed",(.2,.2),size=64,stride=48)

def test_unified_stream_runs_shared_windows_and_reuses_receipts(tmp_path):
    from types import SimpleNamespace
    import rasterio
    from rasterio.transform import from_origin
    from scripts.building_unified_stream import run_stream
    from scripts.building_urban_upgrade import atomic_json
    from vision.building_study_cache import sealed
    from imagery.store import file_sha256
    source=tmp_path/"image.tif"
    with rasterio.open(source,"w",driver="GTiff",height=100,width=120,count=3,dtype="uint8",crs="EPSG:32617",transform=from_origin(400000,4400000,.2,.2)) as dst:
        data=np.zeros((3,100,120),np.uint8);data[:,20:48,40:85]=255;dst.write(data)
    calls=[]
    def runner(a):
        calls.append(a.source)
        a.output.mkdir()
        with rasterio.open(a.source) as src:
            p=src.profile;ids=(src.read(1)>0).astype(np.int32)
            p.update(count=1,dtype="int32",nodata=-1)
            path=a.output/"instances.tif"
            with rasterio.open(path,"w",**p) as dst:dst.write(ids,1)
        atomic_json(a.output/"manifest.json",sealed({"schema":"building-unified-aoi","source_sha256":file_sha256(a.source),
            "requested":a.models,"completed":a.models,"blocked":{},"shape":list(ids.shape),"geometry_definition":"image",
            "artifacts":{"instances.tif":file_sha256(path)}}))
    a=SimpleNamespace(source=source,output=tmp_path/"out",work=tmp_path/"work",models=["sam3"],
        geometry="observed",allow_partial=False,runtime=None,proposal_checkpoint=None,native_checkpoint=None)
    m=run_stream(a,runner=runner,size=64,stride=40)
    assert m["geometry"]["features"]==1 and len(calls)>1
    n=len(calls);a.output=tmp_path/"repeat"
    repeat=run_stream(a,runner=runner,size=64,stride=40)
    assert len(calls)==n and m["artifacts"]==repeat["artifacts"]

def test_domain_augmentation_and_region_balance():
    from vision.building_domain_recovery import radiometric_view,region_order
    rng=np.random.default_rng(731)
    rgb=np.full((3,32,32),127.,np.float32)
    out=radiometric_view(rgb,rng)
    assert out.shape==rgb.shape and np.isfinite(out).all() and out.min()>=0 and out.max()<=255
    rows=[{"region":"a","group":"a1"}]*100+[{"region":"b","group":"b1"}]*2
    ix=region_order(rows,np.ones(len(rows)),rng,40)
    assert sum(i>=100 for i in ix)==20

def test_measured_relief_uses_affine_and_correct_view_direction():
    from affine import Affine
    from vision.building_relief_recovery import relief_ground
    v=np.ones((40,40),bool);rgb=np.zeros((*v.shape,3),np.uint8)
    h=np.full(v.shape,4.,np.float32)
    roof=candidate(np.ones((8,8),bool),offset=(10,10),family="loft",source="roof",representation="mask",score=.95)
    ids,pool,trace=relief_ground([roof],rgb,v,h,v,Affine(1,0,0,0,-1,0),1.,90.,45.)
    assert pool["ground"][0]["box"]==[10,14,8,8] and ids.max()==1
    assert "positional accuracy not established" in trace["geometry"]
    with pytest.raises(ValueError,match="sufficient"):
        relief_ground([roof],rgb,v,h,np.zeros_like(v),Affine(1,0,0,0,-1,0),1.,90.,45.)

def test_managed_unified_requires_operator_profile_and_no_client_paths(tmp_path,monkeypatch):
    import json
    from imagery.store import file_sha256
    from vision.building_unified_managed import validate
    from jobs.leases import _resources
    monkeypatch.delenv("GEOFATHOM_BUILDING_UNIFIED_PROFILE",raising=False)
    with pytest.raises(ValueError,match="not enabled"):validate({"image_id":"img"})
    runtime=tmp_path/"runtime.json";runtime.write_text("{}")
    profile=tmp_path/"profile.json"
    profile.write_text(json.dumps({"schema":"building-unified-operator-profile","authorized":True,
        "models":["unibuild"],"runtime":str(runtime),"runtime_sha256":file_sha256(runtime)}))
    monkeypatch.setenv("GEOFATHOM_BUILDING_UNIFIED_PROFILE",str(profile))
    p=validate({"image_id":"img"})
    assert p["profile_sha256"]==file_sha256(profile)
    assert set(_resources("building_unified",p))=={"raster","inference","accelerator"}
    with pytest.raises(ValueError):validate({"image_id":"img","runtime":"untrusted"})
    runtime.write_text('{"changed":true}')
    with pytest.raises(ValueError,match="checksum"):validate({"image_id":"img"})


def test_acceptance_uses_measured_historical_counts_not_oracle():
    from scripts.building_frozen_recovery import historical_metrics,aggregate_actual
    metric={"core_tp":2,"core_fp":1,"core_fn":3,"core_reference":5,"sizes":{"small":{"reference":5,"matched":2}},
            **{k:0 for k in ("courtyard_reference","courtyard_preserved","topology_reference","topology_matched_preserved","one_to_many","many_to_one","many_to_many")}}
    record={"sample":"a","actual":{"old_selector":{t:dict(metric) for t in ("0.5","0.75","0.9")}}}
    prior={"samples":[{"sample":"a","scores":{"old_selector":{"core50":dict(metric),"core75":dict(metric)}}}]}
    assert historical_metrics([record],prior)["old_selector"]["0.75"]["f1"]==.5
    assert aggregate_actual([record])["old_selector"]["0.75"]["sizes"]["small"]["recall"]==.4
    prior["samples"][0]["scores"]["old_selector"]["core75"]["core_tp"]=1
    with pytest.raises(ValueError,match="reproduce"):historical_metrics([record],prior)


def test_frozen_entrypoint_runs_complete_comparison_on_synthetic_cached_roi(tmp_path,monkeypatch):
    """Use real recovery, matching and export contracts on synthetic data only."""
    from types import SimpleNamespace
    import rasterio
    from rasterio.transform import from_origin
    from scripts import building_frozen_recovery as f
    from scripts.building_urban_upgrade import atomic_json
    from vision.building_study_cache import sealed,read_sealed
    from vision.building_candidate_pool import oracle,features,select_candidates
    from vision.building_urban_metrics import urban_score
    from PIL import Image
    from imagery.store import file_sha256
    v=np.ones((64,64),bool);truth=np.zeros(v.shape,np.int32);truth[10:26,10:26]=1
    q=np.where(truth>0,.95,.05).astype(np.float32);rgb=np.repeat((q*255).astype(np.uint8)[...,None],3,axis=2)
    shape=[0,0,64,64];gsd=(.5,.5)
    paths={}
    for name,data in (("labels",(truth>0).astype(np.uint8)),("instances",truth)):
        path=tmp_path/(name+".tif")
        with rasterio.open(path,"w",driver="GTiff",height=64,width=64,count=1,dtype=str(data.dtype),crs="EPSG:32617",transform=from_origin(400000,4400000,.5,.5)) as dst:dst.write(data,1)
        paths[name]=path
    row={"id":"synthetic","region":"r","group":"g","image_sha256":"synthetic-image","roi":shape,"paths":paths}
    base=[candidate(truth>0,family="pix",source="old",representation="mask",score=.9)]
    ds={"fingerprint":"synthetic-dataset","definition":{"provenance":{"core_area_m2":15}}}
    plan={"sha256":"synthetic-plan","models":{"pix2poly":{"name":"pix2poly"},"sampolybuild":{"name":"sampolybuild"}}}
    monkeypatch.setattr(f,"frozen",lambda a:(ds,[row],plan))
    monkeypatch.setattr(f.u,"read_bundle",lambda path,ds,lazy:("",{"model":plan["models"][path.name]},{row["id"]:(None,truth)}))
    monkeypatch.setattr(f,"original_pool",lambda *args,**kwargs:iter([(row,rgb,v,gsd,shape,shape,q,base,[])]))
    d=tmp_path/"experts"/"sam3";(d/"images").mkdir(parents=True)
    image=d/"images"/"tile.png";Image.fromarray(rgb).save(image)
    tile={"tile_id":1,"file":"tile.png","sample":row["id"],"source":row["image_sha256"],"extent":shape,"core":shape,"tile":shape,"image_sha256":file_sha256(image)}
    m=sealed({"schema":"building-expert-input","model":"sam3","dataset":ds["fingerprint"],"plan":plan["sha256"],"halo":96,"suite":True,"tile_size":64,"stride":64,"tiles":[tile]})
    atomic_json(d/"inputs.json",m);ident={"model":"sam3","input":m["sha256"]}
    atomic_json(d/"completed.json",sealed({"input":m["sha256"],"tiles":1,"identity":ident}))
    raw=candidate(truth>0,family="sam3",source="roof",representation="mask",score=.9)
    atomic_json(d/"predictions"/"000001.json",sealed({"identity":ident,"tile":tile,"candidates":[raw]}))
    original=select_candidates(base,features(base,q,v,rgb,gsd),v,trace=False)[0]
    old_oracle,_=oracle(base,truth,v,gsd,core_area_m2=15)
    baseline=tmp_path/"baseline.json"
    atomic_json(baseline,sealed({"schema":"four-model-development-1","dataset":ds["fingerprint"],"parent_plan":plan["sha256"],"test_evaluated":False,
        "samples":[{"sample":row["id"],"oracles":{"old":old_oracle},"scores":{"old_selector":{
            "core50":urban_score(original,truth,v,gsd,threshold=.5,core_area_m2=15),
            "core75":urban_score(original,truth,v,gsd,threshold=.75,core_area_m2=15)}}}]}))
    a=SimpleNamespace(report=tmp_path/"report.json",baseline_report=baseline,results=tmp_path,workspace=d.parent,expert_workspaces={},
        models=["sam3"],halo=96,native_checkpoint=None,proposal_checkpoint=None,quality_ranker=None,preflight_only=True)
    f.run(a);assert read_sealed(a.report)["capture_performed"] is False
    a.preflight_only=False;a.report=tmp_path/"actual.json";f.run(a)
    report=read_sealed(a.report)
    assert report["aggregate"]["old_selector"]["0.75"]["tp"]==1
    assert report["aggregate"]["sam3"]["0.75"]["f1"]==1
    assert report["test_evaluated"] is False and report["model_promoted"] is False
