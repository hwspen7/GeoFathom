"""Synthetic contract tests; never presented as measured geographic accuracy."""

import numpy as np
import pytest
from geospatial_vision.building_candidate_pool import candidate, mask, window
from geospatial_vision.building_four_model import evidence, proposals, conflict_alternatives, select
from geospatial_vision.building_urban_fusion import topology, hole_mask
from tooling.building_four_model_study import compare_oracles
from geospatial_vision.building_holdout import check_prospective_isolation


def sample():
    v = np.ones((64, 64), bool)
    rgb = np.zeros((64, 64, 3), np.uint8)
    q = np.full(v.shape, 0.05, np.float32)
    l = q.copy()
    t = np.zeros(v.shape, np.int32)
    t[8:28, 8:28] = 1
    t[14:21, 14:21] = 0
    t[38:48, 38:48] = 2
    q[t == 1] = 0.9
    q[t == 2] = 0.45
    l[t > 0] = 0.95
    rgb[t > 0] = 180
    base = [
        candidate(t == 1, family="pix", source="pix", representation="mask")
    ]
    fields = {
        "probability": l,
        "boundary": np.zeros_like(l),
        "distance": np.zeros_like(l),
    }
    return v, rgb, q, l, t, base, fields


def test_supplemental_proposals_increase_same_pool_oracle():
    v, rgb, q, l, t, base, fields = sample()
    added, p, disagreement, report = proposals(base, q, fields, v, (0.5, 0.5))
    assert report["accepted"] == len(added) > 0
    assert np.all(p[v] >= np.minimum(q, l)[v]) and np.all(
        p[v] <= np.maximum(q, l)[v] + 1e-6
    )
    oracle, refs = compare_oracles(base, added, [], t, v, (0.5, 0.5), 15)
    assert oracle["old"]["thresholds"]["0.75"]["matched"] == 1
    assert oracle["old_plus_lora"]["thresholds"]["0.75"]["matched"] == 2
    assert any(r["old_best"] == 0 and r["new_best"] == 1 for r in refs)
    assert any(c["source"].startswith("lora-small") for c in added)
    pred, info = select(base + added, q, l, v, rgb, (0.5, 0.5))
    assert pred.shape == v.shape and info["qualified"] is False
    for j, i in enumerate(info["selected_indices"], 1):
        c = (base + added)[i]
        assert np.array_equal(pred[window(c)] == j, mask(c))


def test_small_overlap_repairs_keep_courtyard_and_originals():
    v = np.ones((64, 64), bool)
    a = np.zeros(v.shape, bool)
    a[8:38, 8:38] = True
    a[15:24, 15:24] = False
    b = np.zeros_like(a)
    b[12:28, 37:52] = True
    ca = candidate(a, family="pix", source="a", representation="mask")
    cb = candidate(b, family="sam", source="b", representation="mask")
    p = np.where(a | b, 0.9, 0.1).astype(np.float32)
    p[a & b] = 0.4
    repair, _ = conflict_alternatives([ca, cb], p, p, v)
    alternatives = [c for c in repair if c["source"] == "a-edge-repair"]
    assert alternatives
    alt = alternatives[0]
    out = np.zeros_like(a)
    out[window(alt)] = mask(alt)
    assert not (out & b).any()
    assert topology(out) == topology(a)
    assert np.array_equal(hole_mask(out), hole_mask(a))
    assert np.array_equal(mask(ca), a[window(ca)])


def test_prospective_holdout_rejects_already_opened_test_regions_and_hashes():
    exposed = {
        "fingerprint": "previous",
        "samples": [
            {
                "split": "test",
                "region": "Kitsap",
                "group": "old",
                "image_sha256": "old-image",
            }
        ],
    }
    fresh = {
        "samples": [
            {
                "split": "test",
                "region": "new",
                "group": "new",
                "image_sha256": "new-image",
            }
        ]
    }
    assert check_prospective_isolation(fresh, [exposed])[
        "all_prior_splits_excluded"
    ]
    fresh["samples"][0]["region"] = "kitsap"
    with pytest.raises(ValueError, match="region"):
        check_prospective_isolation(fresh, [exposed])
    fresh["samples"][0]["region"] = "other"
    fresh["samples"][0]["image_sha256"] = "old-image"
    with pytest.raises(ValueError, match="imagery"):
        check_prospective_isolation(fresh, [exposed])


def test_reject_invalid_support():
    with pytest.raises(ValueError):
        evidence(np.ones((2, 2)), np.ones((2, 2)), np.ones((2, 2), np.uint8))
