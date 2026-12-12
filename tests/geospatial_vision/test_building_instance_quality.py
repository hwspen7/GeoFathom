import numpy as np
from shapely.geometry import box, Polygon
from rasterio.transform import Affine
from geospatial_vision.building_outline import fitted_outline
from geospatial_vision.building_instance_quality import instance_records, ranked_metrics


def test_perfect_quality_and_empty_predictions():
    ids = np.zeros((16, 20), np.int32)
    ids[2:8, 2:8] = 3
    ids[9:15, 12:19] = 9
    p = (ids > 0).astype(np.float32) * 0.9
    r = instance_records(ids, ids, p)
    m = ranked_metrics([r])
    assert m["ap50"] == m["ap75"] == m["pq"] == m["sq"] == m["rq"] == 1.0
    assert all(
        x["best_match"]["centroid_error_pixels"] == 0 for x in r["predictions"]
    )
    empty = ranked_metrics([instance_records(np.zeros_like(ids), ids, p)])
    assert empty["ap50"] == empty["pq"] == 0


def test_ranking_penalizes_early_false_positive():
    scenes = [
        {
            "references": [{}],
            "predictions": [
                {"id": 0, "score": 0.9, "overlaps": []},
                {"id": 1, "score": 0.8, "overlaps": [(0, 1.0)]},
            ],
        }
    ]
    r = ranked_metrics(scenes)
    assert r["ap50"] == 0.5 and r["pq"] == 2 / 3


def test_guarded_fit_no_outward_area_or_hole_loss():
    g = Polygon(
        [(0, 0), (8, 0), (8, 8), (0, 8)],
        holes=[[(2, 2), (4, 2), (4, 4), (2, 4)]],
    )
    refined, _ = fitted_outline(g, Affine.identity())
    assert refined.is_valid and len(refined.interiors) == 1
    assert refined.difference(g).area <= 1e-8
    assert refined.equals(g)


def test_multiscale_outline_preserves_cells_on_rotated_grid():
    from shapely.affinity import affine_transform
    from shapely.geometry import mapping
    from rasterio.features import rasterize
    from geospatial_vision.building_outline import guarded_outline

    source = Polygon(
        [(1, 1), (8, 1), (8, 2), (9, 2), (9, 9), (1, 9)],
        holes=[[(3, 3), (5, 3), (5, 5), (3, 5)]],
    )
    transform = (
        Affine.translation(500, 900) * Affine.rotation(17) * Affine.scale(2, -2)
    )
    world = affine_transform(
        source,
        [
            transform.a,
            transform.b,
            transform.d,
            transform.e,
            transform.c,
            transform.f,
        ],
    )
    candidate, _ = guarded_outline(world, transform)
    inv = ~transform
    result = affine_transform(
        candidate, [inv.a, inv.b, inv.d, inv.e, inv.c, inv.f]
    )
    assert result.is_valid and len(result.interiors) == 1
    np.testing.assert_array_equal(
        rasterize([(mapping(source), 1)], out_shape=(12, 12)),
        rasterize([(mapping(result), 1)], out_shape=(12, 12)),
    )


def test_object_risk_unique_matching_and_grouped_calibration():
    import pytest
    from geospatial_vision.building_object_risk import object_examples, calibrate

    truth = np.zeros((16, 20), np.int32)
    truth[2:8, 2:8] = 1
    pred = np.zeros_like(truth)
    pred[2:8, 2:5] = 1
    pred[2:8, 5:8] = 2
    probability = np.full(truth.shape, 0.8, np.float32)
    valid = np.ones_like(truth, bool)
    examples = object_examples(pred, truth, probability, valid)
    assert len(examples) == 2 and sum(e["correct"] for e in examples) == 1
    rows = [
        {"score": s, "correct": c, "group": str(g), "split": "validation"}
        for g in range(4)
        for s, c in ((0.9, 1), (0.2, 0))
    ]
    r = calibrate(rows)
    assert (
        r["evaluated"] and not r["qualified"] and len(r["risk_coverage"]) == 4
    )
    with pytest.raises(ValueError, match="validation only"):
        calibrate([{**rows[0], "split": "test"}, *rows[1:]])


def test_structural_risk_reports_two_distinct_iou_targets():
    from geospatial_vision.building_object_risk import structural_examples, structural_calibration

    truth = np.zeros((20, 24), np.int32)
    truth[2:12, 2:12] = 1
    pred = np.zeros_like(truth)
    pred[2:12, 2:9] = 1
    valid = np.ones_like(truth, bool)
    p = np.full(truth.shape, 0.8, np.float32)
    examples = structural_examples(pred, truth, p, valid, truth, truth)
    assert (
        len(examples) == 1
        and examples[0]["correct"] == 1
        and examples[0]["correct75"] == 0
    )
    rows = [
        {
            "features": [0.8, 0.1, 3.0, 0.8, 0.7, 0.2, float(c), float(c)],
            "correct": c,
            "correct75": c,
            "group": str(g),
            "split": "validation",
        }
        for g in range(4)
        for c in (0, 1)
    ]
    result = structural_calibration(rows)
    assert result["evaluated"] and result["structural_pooled_auc"] == 1.0
    assert (
        result["structural_group_macro_brier"]
        < result["baseline_group_macro_brier"]
    )
