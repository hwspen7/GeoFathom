"""Native instance learning software contracts; no pretrained accuracy claims."""

import numpy as np
import torch
from geospatial_vision.building_native_instance import native_targets, native_loss, decode_native


def test_identity_target_and_gradient():
    ids = np.zeros((32, 32), np.int32)
    ids[5:17, 4:12] = 100
    ids[5:17, 12:21] = 900
    ids[8:11, 6:9] = 0
    target = native_targets(ids)
    assert target.shape == (16, 32, 32)
    assert target[5].max() == 1
    assert target[8, 9, 7] == 1
    assert target[10, 7, 11] == 0
    assert target[10, 7, 10] == 1
    raw = torch.zeros((1, 10, 32, 32), requires_grad=True)
    loss = native_loss(raw, torch.from_numpy(target[None]))
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(raw.grad).all()
    assert raw.grad[:, 3:].abs().sum() > 0


def test_direct_center_votes_separate_touching_buildings_and_keep_hole():
    ids = np.zeros((32, 32), np.int32)
    ids[5:17, 4:12] = 1
    ids[5:17, 12:21] = 2
    ids[8:11, 6:9] = 0
    target = native_targets(ids)
    raw = np.full((10, 32, 32), -8, np.float32)
    raw[0] = np.where(ids > 0, 8, -8)
    raw[3] = np.where(target[5] == 1, 8, -8)
    raw[4:6] = np.arctanh(target[6:8])
    raw[6] = np.where(target[8] > 0, 8, -8)
    pred, trace = decode_native(raw, np.ones(ids.shape, bool), offset_scale=32)
    assert trace["learned_centers"] == 2
    assert trace["fallback_components"] == 0
    assert np.unique(pred[ids == 1]).size == 1
    assert np.unique(pred[ids == 2]).size == 1
    assert pred[6, 5] != pred[6, 15]
    assert not pred[ids == 0].any()


def test_clipped_instance_has_no_center_supervision():
    ids = np.zeros((32, 32), np.int32)
    ids[:10, :10] = 7
    target = native_targets(ids)
    assert not target[5].any()
    assert not target[12][ids > 0].any()


def test_native_candidates_compatible_with_existing_oracle():
    from geospatial_vision.building_native_instance import native_candidates
    from geospatial_vision.building_candidate_pool import validate_pool, oracle

    ids = np.zeros((32, 32), np.int32)
    ids[5:17, 4:12] = 1
    raw = np.full((10, 32, 32), -8, np.float32)
    raw[0] = np.where(ids > 0, 8, -8)
    raw[3, 10, 8] = 8
    raw[4:6] = 0
    valid = np.ones(ids.shape, bool)
    pool, trace = native_candidates(raw, valid, offset_scale=32)
    assert trace["instances"] == 1
    assert validate_pool(pool, ids.shape) > 0
    report, _ = oracle(pool, ids, valid, (1.0, 1.0))
    assert report["thresholds"]["0.75"]["matched"] == 1
