import numpy as np
import pytest
from geospatial_vision.building_candidate_pool import (
    candidate,
    mask,
    encode_mask,
    decode_mask,
    from_ids,
    oracle,
    features,
    select_candidates,
    records_to_candidates,
    optimize_conflicts,
    clip_candidate,
    FEATURES,
)
from geospatial_vision.building_candidate_quality import fit_quality, predict_quality


def test_raw_overlap_and_holes_survive_ingestion_and_oracle():
    v = np.ones((64, 64), bool)
    roof = np.zeros(v.shape, bool)
    roof[10:50, 10:50] = True
    roof[20:40, 20:40] = False
    bad = roof.copy()
    bad[20:40, 20:40] = True
    records = [
        {
            "rings": [[10, 10, 50, 10, 50, 50, 10, 50]],
            "score": 0.8,
            "mask_runs": encode_mask(roof),
            "mask_shape": [64, 64],
            "mask_score": 0.9,
        }
    ]
    pool, d = records_to_candidates(
        records, v.shape, family="sam", source="raw"
    )
    assert len(pool) == 2 and pool[0]["representation"] == "mask"
    assert d["retained_candidates"] == 2
    raw, best = oracle(pool, roof.astype(np.int32), v, (0.4, 0.4))
    assert raw["thresholds"]["0.75"]["matched"] == 1
    assert raw["references"][0]["courtyard_oracle75"]
    assert best[0] == 1 and best[1] < 1
    before, _ = oracle(
        from_ids(bad.astype(np.int32), "sam", "resolved"),
        roof.astype(np.int32),
        v,
        (0.4, 0.4),
    )
    assert not before["references"][0]["courtyard_oracle75"]
    assert np.array_equal(decode_mask(encode_mask(roof), v.shape), roof)


def test_oracle_is_one_to_one_not_duplicate_detection_count():
    v = np.ones((40, 60), bool)
    truth = np.zeros(v.shape, np.int32)
    truth[5:25, 5:20] = 1
    truth[5:25, 30:45] = 2
    a = candidate(truth == 1, family="pix", source="a", representation="mask")
    b = candidate(truth == 1, family="sam", source="b", representation="mask")
    d, _ = oracle([a, b], truth, v, (1.0, 1.0))
    assert d["thresholds"]["0.75"]["matched"] == 1
    assert d["thresholds"]["0.75"]["recall_ceiling"] == 0.5
    assert d["thresholds"]["0.75"]["optimistic_f1_ceiling"] == 2 / 3


def test_exact_component_chooses_two_objects_over_one_conflict():
    v = np.ones((50, 60), bool)
    a = np.zeros(v.shape, bool)
    b = a.copy()
    a[10:30, 10:25] = True
    b[10:30, 25:40] = True
    pool = [
        candidate(m, family="pix", source=str(i), representation="mask")
        for i, m in enumerate((a | b, a, b))
    ]
    chosen, d = optimize_conflicts(pool, [0, 1, 2], np.array([0.9, 0.7, 0.7]))
    assert chosen == [1, 2] and d["exact_components"] == 1
    p = np.where(a | b, 0.95, 0.05).astype(np.float32)
    rgb = np.zeros((*v.shape, 3), np.uint8)
    ids, diag = select_candidates(
        pool, features(pool, p, v, rgb, (0.4, 0.4)), v
    )
    assert np.all((ids > 0) <= (a | b)) and diag["qualified"] is False


def test_clip_preserves_full_pool_and_frozen_roi():
    v = np.ones((32, 32), bool)
    m = np.zeros((64, 64), bool)
    m[12:42, 12:42] = True
    c = candidate(
        m, family="sam", source="halo", representation="mask", score=0.8
    )
    clipped = clip_candidate(c, [20, 20, 32, 32], v)
    assert c["box"] == [12, 12, 30, 30] and clipped["box"] == [0, 0, 22, 22]
    assert mask(clipped).sum() == 22 * 22


def test_quality_fit_geographic_holdout_and_ood_fallback():
    rows = []
    for g in range(4):
        for i in range(60):
            x = np.zeros(len(FEATURES))
            x[1] = 0.9 if i % 2 else 0.2
            x[7] = x[1]
            x[6] = 1
            rows.append(
                {
                    "region": str(g),
                    "split": "validation",
                    "features": x.tolist(),
                    "correct75": i % 2,
                }
            )
    model = fit_quality(rows)
    assert (
        model["development_supported"]
        and model["oof_brier"] < model["oof_prior_brier"]
    )
    x = np.asarray(
        [rows[0]["features"], rows[1]["features"], [100] * len(FEATURES)]
    )
    p = predict_quality(model, x, np.array([0.5, 0.5, 0.43]))
    assert p[1] > p[0] and p[2] == 0.43
    with pytest.raises(ValueError, match="Test"):
        fit_quality([{**r, "split": "test"} for r in rows])
    with pytest.raises(ValueError):
        fit_quality(rows[:60])


def test_sam_capture_retains_mask_with_no_polygon_and_original_scores():
    import torch
    from tooling.building_raw_candidate_adapter import capture_sam_instances

    m = np.zeros((32, 32), bool)
    m[3:29, 3:29] = True
    m[10:20, 10:20] = False

    class FakePred(dict):

        def __len__(self):
            return len(self["scores"])

    pred = FakePred(
        scores=torch.tensor([0.8, 0.05]),
        masks=torch.from_numpy(np.stack([m, m])),
        polygons=[None, None],
        mask_scores=torch.tensor([0.7, 0.6]),
    )
    records = capture_sam_instances(pred, 0.1)
    assert len(records) == 1 and records[0]["rings"] == []
    assert np.array_equal(decode_mask(records[0]["mask_runs"], [32, 32]), m)
    assert records[0]["metadata"]["classification_score"] == pytest.approx(0.8)


def test_registration_sign_and_known_shift_and_grid_roundtrip(tmp_path):
    import rasterio
    from rasterio.transform import from_origin
    from scipy import ndimage as ndi
    from geospatial_vision.building_accuracy import shift_surface, grid_contract, offset_metres

    v = np.ones((96, 96), bool)
    truth = np.zeros(v.shape, np.int32)
    truth[30:60, 25:50] = 1
    pred = ndi.shift(truth, (-5, 4), order=0, prefilter=False)
    d = shift_surface(pred, truth, v)
    assert d["integer_shift_yx"] == [5, -4] and d[
        "integer_best"
    ] == pytest.approx(1.0)
    assert d["score_modified"] is False and d["gain"] > 0
    path = tmp_path / "image.tif"
    transform = from_origin(500000, 4500000, 0.4, 0.4)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=96,
        width=96,
        count=1,
        dtype="int32",
        transform=transform,
        crs="EPSG:32617",
    ) as dst:
        dst.write(truth, 1)
    with rasterio.open(path) as src:
        grid = grid_contract(src, src, src, [12, 8, 64, 64])
        assert (
            grid["categorical_raster_roundtrip"]
            and not grid["physical_alignment_verified"]
        )
        east, north = offset_metres(src.transform, src.crs, src.shape, 5, -4)
        assert east < 0 and north < 0


def test_expansion_retains_incumbent_and_finds_hole_and_small_target():
    from geospatial_vision.building_accuracy import expand_candidates

    v = np.ones((100, 100), bool)
    roof = np.zeros(v.shape, bool)
    roof[10:60, 10:60] = True
    p = np.full(v.shape, 0.05, np.float32)
    p[roof] = 0.95
    p[25:35, 25:35] = 0.05
    p[75:85, 75:85] = 0.9
    rgb = np.full((*v.shape, 3), 20, np.uint8)
    rgb[roof] = [210, 180, 160]
    rgb[25:35, 25:35] = [30, 120, 30]
    c = candidate(
        roof, family="sam", source="raw", representation="mask", score=0.9
    )
    extra, diag = expand_candidates([c], p, v, rgb, (0.4, 0.4))
    assert (
        diag["generated"]["small"] >= 1 and diag["generated"]["courtyard"] >= 1
    )
    assert mask(c).all()
    assert any(
        e["source"] == "expanded-courtyard" and not mask(e)[20, 20]
        for e in extra
    )
    assert diag["reference_labels_used"] is False


def test_reference_trace_records_exact_blocker():
    from geospatial_vision.building_accuracy import reference_trace

    v = np.ones((80, 80), bool)
    truth = np.zeros(v.shape, np.int32)
    truth[20:40, 20:40] = 93
    exact = candidate(
        truth > 0, family="pix", source="exact", representation="mask"
    )
    larger = np.zeros(v.shape, bool)
    larger[15:45, 15:45] = True
    other = candidate(
        larger, family="sam", source="other", representation="mask"
    )
    x = np.zeros((2, len(FEATURES)))
    x[:, 1] = 0.95
    x[1, 7] = 1
    ids, d = select_candidates([exact, other], x, v, trace=True)
    trace = reference_trace([exact, other], truth, v, (0.4, 0.4), d)
    assert (
        trace[0]["reference_id"] == 93
        and trace[0]["attribution"] == "selection"
    )
    assert trace[0]["top_candidates"][0]["blocking_candidates"] == [1]


def test_independent_control_points_and_review_gate():
    from geospatial_vision.building_reference_review import control_points, review_template, verify_review

    points = []
    for i, (x, y) in enumerate(
        ((0, 0), (20, 0), (0, 20), (40, 40), (60, 40), (40, 60))
    ):
        points.append(
            {
                "role": "fit" if i < 3 else "check",
                "source": "survey",
                "image_xy": [x, y],
                "reference_xy": [x - 2, y + 3],
            }
        )
    d = control_points(points)
    assert d["passed"] and d["translation_xy_pixels"] == [-2.0, 3.0]
    points[-1]["reference_xy"][0] += 10
    assert not control_points(points)["passed"]
    ds = {
        "fingerprint": "test",
        "samples": [
            {
                "id": "a",
                "split": "train",
                "image_sha256": "i",
                "labels_sha256": "l",
                "instances_sha256": "s",
            }
        ],
    }
    review = review_template(ds)
    with pytest.raises(ValueError):
        verify_review(ds, review)
    review["rows"][0].update(
        reviewer="reviewer",
        review_date="2026-11-29",
        imagery_acquisition="2025",
        reference_acquisition="2025",
        evidence="manual review",
        temporal_consistency=True,
        roofprint_consistency=True,
        georeferencing_reviewed=True,
        complete_labels_reviewed=True,
    )
    assert verify_review(ds, review)["operator_attested"]


def test_topology_loss_binary_euler_and_gradients():
    import torch
    from geospatial_vision.building_topology_loss import local_euler, topology_loss

    t = torch.zeros((1, 32, 32))
    t[:, 4:28, 4:28] = 1
    t[:, 10:22, 10:22] = 0
    assert local_euler(t).sum().item() == 0
    raw = torch.zeros((1, 3, 32, 32), requires_grad=True)
    target = torch.zeros((1, 5, 32, 32))
    target[:, 0] = t
    loss = topology_loss(raw, target)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(raw.grad).all()
    assert raw.grad[0, 0, 15, 15] > 0
