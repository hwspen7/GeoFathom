import numpy as np
from geospatial_vision.building_refinement import merge_fragments, overlap_diagnostics, hybrid_fields


def test_fragment_merge_and_wall():
    ids = np.zeros((20, 30), np.int32)
    ids[2:18, 2:20] = 1
    ids[7:11, 20:23] = 2
    ids[2:7, 25:30] = 3
    p = (ids > 0).astype(np.float32) * 0.9
    merged = merge_fragments(ids, p)
    assert merged[8, 21] == merged[8, 18] and merged[3, 26] != merged[8, 18]
    np.testing.assert_array_equal(merged > 0, ids > 0)
    b = np.zeros_like(p)
    b[:, 19:21] = 0.95
    protected = merge_fragments(ids, p, b)
    assert protected[8, 21] != protected[8, 18]


def test_overlap_and_hybrid():
    ref = np.zeros((10, 12), np.int32)
    ref[1:9, 1:7] = 1
    ref[1:9, 7:11] = 2
    pred = np.zeros_like(ref)
    pred[1:9, 1:11] = 1
    assert overlap_diagnostics(pred, ref)["possible_merges"] == 1
    assert overlap_diagnostics(ref, pred)["possible_splits"] == 1
    valid = ref > 0
    a = {
        "valid": valid,
        "probability": np.where(valid, 0.2, -1),
        "boundary": np.ones_like(ref),
    }
    b = {"valid": valid, "probability": np.where(valid, 0.8, -1)}
    h = hybrid_fields(a, b, scale_weight=0.5)
    np.testing.assert_allclose(h["probability"][valid], 0.5)
    assert (
        np.all(h["probability"][~valid] == -1)
        and h["boundary"] is a["boundary"]
    )


def test_empty():
    a = np.zeros((4, 4), np.int32)
    assert not merge_fragments(a, a).any()
    assert overlap_diagnostics(a, a)["reference"] == 0


def test_joint_ridge_and_mask():
    from geospatial_vision.building_refinement import joint_ridge, refine_mask

    p = np.zeros((9, 9), np.float32)
    p[2:7, 2:7] = 0.9
    p[4, 4] = 0.3
    p[1, 4] = 0.3
    valid = np.ones_like(p, bool)
    valid[0, :] = False
    b = np.zeros_like(p)
    b[2, 3] = 0.95
    ridge = joint_ridge(p, b, None, valid)
    assert (
        ridge[2, 3] == b[2, 3] and 0 < ridge[4, 4] < 0.5 and not ridge[0].any()
    )
    m = refine_mask(p, valid, 0.35, b)
    assert not m[4, 4] and not m[0].any()


def test_group_crossfit():
    from geospatial_vision.building_refinement import grouped_temperature_nll
    from types import SimpleNamespace

    a = SimpleNamespace(losses=np.array([1.0, 2.0, 3.0]), count=10, positive=5)
    b = SimpleNamespace(losses=np.array([3.0, 2.0, 1.0]), count=10, positive=5)
    r = grouped_temperature_nll({"a": a, "b": b}, (0.5, 1.0, 2.0))
    assert r["evaluated"] and r["raw_nll"] == 0.2 and r["crossfit_nll"] == 0.3


def test_spatial_consistency_fusion():
    from geospatial_vision.building_refinement import spatial_view_fusion

    valid = np.ones((12, 12), bool)
    valid[0] = False

    def f(v):
        return {
            "valid": valid,
            "probability": np.where(valid, v, -1).astype(np.float32),
        }

    a = f(0.9)
    z = f(0.1)
    b = f(0.8)
    h = spatial_view_fusion(a, z, b, b)
    equal = (0.65 * 0.9 + 0.35 * 0.1 + 0.8) / 2
    assert np.all(h["probability"][valid] > equal)
    assert np.all(h["probability"][valid] <= 0.8) and np.all(
        h["probability"][~valid] == -1
    )
    np.testing.assert_allclose(
        spatial_view_fusion(a, a, b, b)["probability"][valid], 0.85, atol=1e-7
    )


def test_multiscale_reliability_has_bounded_prior_and_block_parity():
    from geospatial_vision.building_reliability import fuse_reliability, HALO

    rng = np.random.default_rng(23)
    a, b, da, db = [rng.random((40, 50), dtype=np.float32) for _ in range(4)]
    valid = rng.random(a.shape) > 0.1
    full = fuse_reliability(a, b, da, db, valid)
    part = fuse_reliability(
        a[:, 15 - HALO : 35 + HALO],
        b[:, 15 - HALO : 35 + HALO],
        da[:, 15 - HALO : 35 + HALO],
        db[:, 15 - HALO : 35 + HALO],
        valid[:, 15 - HALO : 35 + HALO],
    )
    np.testing.assert_allclose(part[:, HALO:-HALO], full[:, 15:35], atol=1e-6)
    assert np.all(full[~valid] == -1)
    assert np.all(full[valid] >= np.minimum(a, b)[valid] - 1e-7)
    assert np.all(full[valid] <= np.maximum(a, b)[valid] + 1e-7)
