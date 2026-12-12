import numpy as np
from geospatial_vision.building_urban_fusion import selective_geometry, recover_coverage, conflict_groups
from geospatial_vision.building_urban_metrics import urban_score


def fields(shape):
    return {
        "valid": np.ones(shape, bool),
        "probability": np.full(shape, 0.9, np.float32),
    }


def test_selective_replacement_preserves_other_buildings_and_courtyards():
    a = np.zeros((64, 64), np.int32)
    a[5:25, 5:25] = 1
    a[10:15, 10:15] = 0
    a[35:50, 35:50] = 2
    b = a.copy()
    b[10:15, 10:15] = 1
    b[35:50, 50] = 2
    out, d = selective_geometry(a, b, b, fields(a.shape))
    assert not out[10:15, 10:15].any()
    assert out[35:50, 50].all() and d["accepted_one_to_one"] == 1


def test_conflict_graph_guards_touching_merge():
    a = np.zeros((64, 64), np.int32)
    a[8:24, 8:16] = 1
    a[8:24, 16:24] = 2
    b = np.where(a > 0, 1, 0).astype(np.int32)
    assert conflict_groups(a, b) == [((1, 2), (1,))]
    out, d = selective_geometry(a, b, b, fields(a.shape), mode="split")
    assert np.array_equal(out, a) and d["rejected"]["touching_merge"] == 1


def test_split_requires_distinct_semantic_seeds():
    a = np.zeros((64, 64), np.int32)
    a[8:24, 8:24] = 1
    b = a.copy()
    b[8:24, 16:24] = 2
    out, d = selective_geometry(a, b, b, fields(a.shape), mode="split")
    assert out.max() == 2 and d["accepted_split"] == 1
    out, d = selective_geometry(a, b, a, fields(a.shape), mode="split")
    assert out.max() == 1


def test_recovery_keeps_courtyard_and_existing_ids():
    a = np.zeros((64, 64), np.int32)
    a[8:24, 8:24] = 1
    a[12:16, 12:16] = 0
    b = a.copy()
    b[12:16, 12:16] = 1
    b[35:45, 35:45] = 2
    out, d = recover_coverage(a, b, fields(a.shape))
    assert np.array_equal(out[a > 0], a[a > 0])
    assert not out[12:16, 12:16].any()
    assert d["isolated_additions"] == 1


def test_area_scope_keeps_small_reference_and_counts_large_fp():
    a = np.zeros((80, 80), np.int32)
    a[4:8, 4:8] = 1
    a[20:30, 20:30] = 2
    b = a.copy()
    b[40:50, 40:50] = 3
    r = urban_score(b, a, np.ones(a.shape, bool), (1.0, 1.0))
    assert r["core_tp"] == 1 and r["core_fp"] == 1 and r["core_fn"] == 0
    assert r["sizes"]["10_30"] == {"reference": 1, "matched": 1}
    assert (
        urban_score(b, a, np.ones(a.shape, bool), (None, None))[
            "core_reference"
        ]
        == 0
    )


def test_isolated_prediction_cannot_fill_courtyard():
    a = np.zeros((64, 64), np.int32)
    a[8:30, 8:30] = 1
    a[12:25, 12:25] = 0
    fast = np.zeros_like(a)
    fast[15:20, 15:20] = 1
    out, _ = recover_coverage(a, fast, fields(a.shape))
    assert np.array_equal(out, a)
