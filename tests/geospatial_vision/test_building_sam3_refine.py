"""Synthetic native-grid SAM3 refinement contracts (no model download)."""

import numpy as np
from geospatial_vision.building_candidate_pool import candidate, mask, window
from geospatial_vision.building_sam3_refine import alternatives, select
from geospatial_vision.building_urban_fusion import hole_mask


def make(m, family="sam3", score=0.8):
    return candidate(
        m, family=family, source="building", representation="mask", score=score
    )


def test_refinement_preserves_original_and_courtyard():
    valid = np.ones((64, 64), bool)
    rgb = np.zeros((64, 64, 3), np.uint8)
    m = np.zeros_like(valid)
    m[10:40, 10:40] = 1
    m[20:28, 20:28] = 0
    raw = make(m)
    extra, stats = alternatives([raw], [], rgb, valid)
    assert stats["derived"] == len(extra)
    for c in extra:
        full = np.zeros_like(valid)
        full[window(c)] = mask(c)
        assert not (full & hole_mask(m)).any()
        assert c["family"] == "sam3" and c["metadata"]["derived"]
    assert raw == make(m)
    assert alternatives([raw], [], rgb, valid, max_new=0)[0] == []


def test_neck_split_and_duplicate_selection():
    valid = np.ones((64, 64), bool)
    rgb = np.zeros((64, 64, 3), np.uint8)
    m = np.zeros_like(valid)
    m[12:30, 8:24] = 1
    m[12:30, 32:48] = 1
    m[20, 24:32] = 1
    raw = make(m)
    extra, stats = alternatives([raw, raw], [], rgb, valid)
    assert stats["methods"]["split"] == 2
    assert len({(tuple(c["box"]), tuple(c["runs"])) for c in extra}) == len(
        extra
    )
    ids, trace = select([raw, raw], rgb, valid)
    assert trace["selected"] == 1 and ids.max() == 1
    ids, trace = select([raw] + extra, rgb, valid)
    assert np.all(ids[~valid] == 0)


def test_invalid_support_and_peer_provenance():
    valid = np.ones((64, 64), bool)
    rgb = np.zeros((64, 64, 3), np.uint8)
    m = np.zeros_like(valid)
    m[10:30, 10:30] = 1
    p = m.copy()
    p[10:30, 30] = 1
    extra, _ = alternatives([make(m)], [make(p, "hisup")], rgb, valid)
    assert all(c["family"] == "sam3" for c in extra)
    valid[10, 10] = 0
    assert alternatives([make(m)], [], rgb, valid)[0] == []
