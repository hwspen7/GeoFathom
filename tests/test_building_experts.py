"""Synthetic expert coordinate, candidate provenance and oracle contracts."""
import numpy as np

from vision.building_experts import (layout, tile_rgb, place, deduplicate,
    from_polygon, shift_roof, coco_candidates, probability_candidates,
    independent_prediction)
from vision.building_candidate_pool import candidate, oracle, mask, window


def test_native_tiles_cover_every_pixel():
    valid = np.ones((421, 719), bool)
    rgb = np.zeros((*valid.shape, 3), np.uint8)
    coverage = np.zeros(valid.shape, np.int32)
    for y, x, h, w in layout(valid.shape, 300, 200):
        coverage[y:y+h, x:x+w] += 1
        assert tile_rgb(rgb, valid, (y,x,h,w), 300).shape == (300,300,3)
    assert coverage.min() >= 1


def test_tile_placement_preserves_original_support_and_oracle():
    local = np.zeros((32,32), bool)
    local[5:15, 5:15] = True
    c = candidate(local, family="sam3", source="building", representation="mask")
    valid = np.ones((64,64), bool)
    valid[15,25] = False
    pool = place([c], (10,20,32,32), valid, "sam3")
    assert len(pool) == 1
    assert mask(pool[0]).sum() == 99
    assert pool[0]["box"] == [15,25,10,10]
    assert len(deduplicate(pool+pool, valid.shape)) == 1
    truth = np.zeros(valid.shape, np.int32)
    truth[window(pool[0])][mask(pool[0])] = 1
    # The reference touches an invalid pixel and is excluded from complete core.
    report, _ = oracle(pool, truth, np.ones(valid.shape, bool), (1.,1.))
    assert report["thresholds"]["0.75"]["matched"] == 1


def test_polygon_and_offset_keep_native_xy():
    c = from_polygon([[5,5],[15,5],[15,15],[5,15]], (32,32), "hisup", "polygon")
    assert c["box"] == [5,5,10,10]
    roof = np.zeros((32,32), bool)
    roof[8:18,9:19] = True
    moved = shift_roof(roof, 4, 3)
    assert moved[5:15,5:15].all() and moved.sum() == 100


def test_coco_polygon_and_hot_probability_contract():
    pool = coco_candidates([{"segmentation": [[5,5,15,5,15,15,5,15]], "score": .8}], (32,32))
    assert len(pool) == 1 and pool[0]["family"] == "acpv"
    ids, _ = independent_prediction(pool, np.ones((32,32), bool))
    assert (ids>0).sum() == 100
    p = np.zeros((32,32), np.float32)
    p[5:15,5:15] = .9
    assert probability_candidates(p, p.shape)


def test_acpv_explicit_ring_topology():
    records = [{"segmentation": [[3,3,22,3,22,22,3,22], [8,8,17,8,17,17,8,17]],
                "ring_semantics": "exterior_then_holes"}]
    pool = coco_candidates(records, (32,32))
    assert len(pool) == 1
    ids, _ = independent_prediction(pool, np.ones((32,32), bool))
    assert ids[5,5] > 0
    assert ids[12,12] == 0


def test_hisup_legacy_numpy_aliases_are_scoped(monkeypatch):
    from vision.building_expert_adapters import hisup_numpy_compatibility
    monkeypatch.delattr(np, "int", raising=False) if "int" in vars(np) else None
    monkeypatch.delattr(np, "int0", raising=False) if "int0" in vars(np) else None
    import pytest
    with pytest.raises(RuntimeError, match="synthetic"):
        with hisup_numpy_compatibility():
            assert np.int is int
            assert np.int0 is np.intp
            assert np.int(np.sum([1, 2])) == 3
            raise RuntimeError("synthetic")
    assert "int" not in vars(np)
    assert "int0" not in vars(np)


def test_frozen_expert_baseline_uses_historical_receipt(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts import building_four_model_study as study
    from vision.building_study_cache import sealed
    from vision.building_dataset import canonical_sha
    import json
    import pytest
    row = {"id":"scene"}
    extent = [0,0,32,32]
    core = [4,4,24,24]
    ds = {"fingerprint":"dataset"}
    plan = {"sha256":"plan"}
    keys = [(n,tag,{"adapter":"current","tag":tag,"model":n,"extent":extent})
            for n,tag in (("pix2poly","detail"),("pix2poly","context"),("sampolybuild","detail"),("pix2poly","small"))]
    monkeypatch.setattr(study.raw,"jobs",lambda a,rows,p: [(row,n,tag,k,None,None,core) for n,tag,k in keys])
    monkeypatch.setattr(study.raw,"context",lambda row,halo: (None,None,None,extent,core))
    digests = []
    for n,tag,k in keys[:3]:
        actual = {**k,"adapter":"historical"}
        receipt = sealed({"identity":actual,"core":core,"candidates":[]})
        path = tmp_path/"candidate-pools"/canonical_sha(actual)/"pool.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(receipt),encoding="utf-8")
        digests.append(receipt["sha256"])
    baseline = {"schema":"four-model-development-1","dataset":"dataset","parent_plan":"plan",
                "test_evaluated":False,"samples":[{"sample":"scene","extent":extent,"core":core,
                "pool_kind":"raw_and_resolved","old_raw_receipts":digests}]}
    args = SimpleNamespace(output=tmp_path,halo=96)
    jobs = study.frozen_raw_jobs(args,ds,[row],plan,baseline)
    assert [v["sha256"] for _,v in jobs["scene"]] == digests
    baseline["samples"][0]["old_raw_receipts"] = digests[:2]
    with pytest.raises(ValueError,match="passes incomplete"):
        study.frozen_raw_jobs(args,ds,[row],plan,baseline)


def test_historical_identity_ignores_only_producer_fingerprints_and_roundoff():
    from copy import deepcopy
    from scripts.building_four_model_study import historical_identity_differences
    expected = {"schema":"raw-candidate-pool-1","source":"image","extent":[0,0,32,32],
                "tag":"detail","adapter":"current",
                "model":{"name":"pix2poly","model":{"checkpoint_sha256":"weights","source_sha256":"source"},
                         "adapter_sha256":{"file":"new"},"driver_sha256":"new","seed":731},
                "layout":{"shape":[32,32],"native_shape":[32,32],"tile_size":224,"stride":168,
                          "target_gsd_m":.3,"effective_gsd_m":[.3,.3]}}
    historical = deepcopy(expected)
    historical["adapter"]="old"
    historical["model"]["adapter_sha256"]={"file":"old"}
    historical["model"]["driver_sha256"]="old"
    historical["layout"]["effective_gsd_m"][0]+=.0000000001
    assert historical_identity_differences(expected,historical)==[]
    historical["model"]["model"]["checkpoint_sha256"]="different"
    historical["layout"]["shape"]=[31,32]
    assert set(historical_identity_differences(expected,historical))=={
        "model.model.checkpoint_sha256","layout.shape.0"}
    historical["model"].pop("driver_sha256")
    assert "model.driver_sha256" in historical_identity_differences(expected,historical)
