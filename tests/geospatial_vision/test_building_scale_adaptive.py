import numpy as np
from geospatial_vision.building_scale_adaptive import scale_shape, resize_observed, infer_at_scale, guided_partition, fuse_scales
from geospatial_vision.building_identity_metrics import identity_score, reference_integrity


def test_physical_shape_and_masked_resampling():
    assert scale_shape((512, 512), (0.03, 0.06), 0.15) == (205, 102)
    assert scale_shape((512, 512), (None, None), 0.15) == (512, 512)
    image = np.full((64, 64, 3), 123, np.uint8)
    valid = np.ones((64, 64), bool)
    valid[:, :16] = False
    image[~valid] = 255
    rgb, v = resize_observed(image, valid, (32, 32))
    assert np.all(rgb[v] == 123) and np.all(rgb[~v] == 0)


def test_native_grid_inverse_mapping(tmp_path):
    rgb = np.full((64, 64, 3), 100, np.uint8)
    valid = np.ones((64, 64), bool)
    valid[:8] = False

    def predict(patch):
        h, w = patch.shape[:2]
        return [{"rings": [[0, 0, w, 0, w, h, 0, h]], "score": 1.0}]

    ids, d = infer_at_scale(rgb, valid, (0.05, 0.05), 0.1, predict, tmp_path)
    assert ids.shape == valid.shape and not ids[~valid].any()
    assert ids[16:48, 16:48].min() > 0
    assert d["inference_shape"] == [32, 32]


def test_guided_partition_and_disjoint_additions():
    primary = np.zeros((32, 32), np.int32)
    primary[4:16, 4:24] = 1
    secondary = np.zeros_like(primary)
    secondary[4:16, 4:13] = 1
    secondary[4:16, 15:24] = 2
    secondary[22:27, 22:27] = 3
    fields = {
        "valid": np.ones(primary.shape, bool),
        "probability": np.full(primary.shape, 0.9, np.float32),
    }
    out, d = guided_partition(primary, secondary, fields)
    assert (
        np.array_equal(out > 0, primary > 0)
        and d["split_primary_instances"] == 1
    )
    added, diag = fuse_scales(out, secondary, fields)
    assert np.array_equal(added[out > 0], out[out > 0]) and diag["added"] == 1


def test_fragmented_reference_identity_and_truncation():
    truth = np.zeros((32, 32), np.int32)
    truth[4:8, 4:8] = 7
    truth[10:14, 4:8] = 7
    truth[0:4, 20:24] = 12
    pred = truth.copy()
    valid = np.ones_like(truth, bool)
    a = reference_integrity(truth, valid)
    assert a == {
        "reference_ids": 2,
        "connected_pieces": 3,
        "fragmented_ids": 1,
        "edge_or_unknown_touching_ids": 1,
    }
    s = identity_score(pred, truth, valid)
    assert s["tp"] == 2 and s["f1"] == 1
    s = identity_score(pred, truth, valid, complete_only=True)
    assert s["tp"] == 1 and s["fp"] == 0 and s["fn"] == 0


def test_empty_reference_undefined_f1():
    ids = np.zeros((32, 32), np.int32)
    v = np.ones_like(ids, bool)
    assert identity_score(ids, ids, v)["f1"] is None


def test_identity_risk_features_use_source_support_and_fragmented_reference():
    from geospatial_vision.building_identity_risk import identity_examples, FEATURES

    pred = np.zeros((32, 32), np.int32)
    pred[4:16, 4:16] = 1
    truth = pred.copy()
    truth[9:11, 4:16] = 0
    valid = np.ones(pred.shape, bool)
    eligible = valid.copy()
    eligible[9:11, 4:16] = False
    p = np.full(pred.shape, 0.8, np.float32)
    result = identity_examples(
        pred, truth, p, valid, eligible, (0.1, 0.1), (pred,) * 5
    )
    assert len(result) == 1 and len(result[0]["features"]) == len(FEATURES)
    assert result[0]["correct"] == result[0]["correct75"] == 1
    assert np.allclose(result[0]["features"][6:11], 1)
    assert result[0]["features"][12] == 1
    missing = identity_examples(
        pred, truth, p, valid, eligible, (None, None), (pred,) * 5
    )
    assert missing[0]["features"][11:13] == [0.0, 0.0]
