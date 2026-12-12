import numpy as np
from geospatial_vision.building_object_fusion import object_fusion, conservative_completion, area_floor
from geospatial_vision.building_complete_metrics import object_score


def fields(shape):
    return {
        "valid": np.ones(shape, bool),
        "probability": np.full(shape, 0.92, np.float32),
    }


def test_whole_object_arbitration_is_deterministic():
    sam = np.zeros((32, 32), np.int32)
    sam[3:12, 3:12] = 1
    pix = np.zeros_like(sam)
    pix[4:12, 4:12] = 1
    pix[20:26, 20:26] = 2
    fast = np.zeros_like(sam)
    fast[3:12, 3:12] = 1
    fast[20:26, 20:26] = 2
    fast[3:7, 25:29] = 3
    a, d = object_fusion(sam, pix, fast, fields(sam.shape), geometry_bias=0.08)
    b, _ = object_fusion(sam, pix, fast, fields(sam.shape), geometry_bias=0.08)
    assert np.array_equal(a, b) and len(d["objects"]) == 3
    assert a[5, 5] and a[22, 22] and a[4, 26]
    assert d["conflicts_rejected"] >= 2


def test_completion_preserves_geometry_and_unknown_support():
    a = np.zeros((32, 32), np.int32)
    a[4:14, 4:14] = 1
    a[4:14, 17:27] = 2
    f = fields(a.shape)
    f["probability"][:] = 0
    f["probability"][4:14, 14:17] = 1  # bridge touches both: reject
    f["probability"][4:8, 3] = 1
    f["valid"][20:24, 20:24] = False
    f["probability"][20:24, 20:24] = 1
    out, d = conservative_completion(a, f, relative_limit=0.15)
    assert np.array_equal(out[a > 0], a[a > 0])
    assert not out[4:14, 14:17].any() and not out[~f["valid"]].any()
    assert d["expanded_pixels"] == 4


def test_physical_area_and_ignore_prediction_matching():
    a = np.zeros((40, 40), np.int32)
    b = a.copy()
    v = np.ones(a.shape, bool)
    b[:8, 3:11] = 1
    b[20:30, 20:30] = 2
    a[:9, 3:11] = 1
    a[20:30, 20:30] = 2
    a[12:16, 12:16] = 3
    s = object_score(a, b, v, (0.5, 0.5), complete_only=True, threshold=0.75)
    assert (s["tp"], s["fp"], s["fn"]) == (1, 1, 0)
    assert s["ignored_reference_ids"] == s["ignored_prediction_ids"] == 1
    assert s["physical_area"]["10_to_50m2"] == {
        "reference_count": 1,
        "matched_reference": 1,
    }
    assert area_floor((None, None)) == 9 and area_floor((0.1, 0.1)) == 20


def test_complete_object_match_precedes_ignore():
    a = np.zeros((20, 20), np.int32)
    b = a.copy()
    v = np.ones(a.shape, bool)
    b[:5, 5:10] = 1
    b[5:10, 5:10] = 2
    a[:10, 5:10] = 1
    s = object_score(a, b, v, complete_only=True, threshold=0.5)
    assert s["tp"] == 1 and s["ignored_prediction_ids"] == 0


def test_completion_does_not_fill_existing_hole():
    a = np.zeros((32, 32), np.int32)
    a[5:20, 5:20] = 1
    a[10:12, 10:12] = 0
    f = fields(a.shape)
    f["probability"][:] = 0
    f["probability"][10:12, 10:12] = 1
    out, _ = conservative_completion(a, f)
    assert np.array_equal(out, a)
