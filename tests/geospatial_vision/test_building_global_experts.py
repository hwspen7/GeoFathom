import numpy as np
from geospatial_vision.building_global_dataset import instance_masks
from geospatial_vision.building_native_graph import affinity_decode
from geospatial_vision.building_native_instance import native_targets


def test_overlap_and_crowd_are_unknown_not_instances():
    a = np.zeros((32, 32), bool)
    a[3:12, 3:12] = True
    b = np.zeros_like(a)
    b[9:16, 9:16] = True
    ids, v = instance_masks([(a, False), (b, False)], np.ones_like(a))
    assert not v[10, 10] and ids[10, 10] == 0
    assert ids[5, 5] == 1 and ids[14, 14] == 2


def test_affinity_separates_touching_instances():
    ids = np.zeros((32, 32), np.int32)
    ids[6:24, 4:14] = 1
    ids[6:24, 14:24] = 2
    t = native_targets(ids)
    raw = np.full((10, 32, 32), -8.0, np.float32)
    for i, j in (
        (0, 0),
        (1, 1),
        (2, 2),
        (3, 5),
        (6, 8),
        (7, 9),
        (8, 10),
        (9, 11),
    ):
        raw[i] = np.where(t[j] > 0.5, 8.0, -8.0)
    raw[4:6] = np.arctanh(np.clip(t[6:8], -0.999, 0.999))
    out, _ = affinity_decode(raw, np.ones_like(ids, bool), offset_scale=32)
    assert out[12, 8] > 0 and out[12, 18] > 0 and out[12, 8] != out[12, 18]


def test_hisup_concatenated_rings_and_multiscale():
    from geospatial_vision.building_experts import hisup_polygons, scaled_candidates
    from geospatial_vision.building_candidate_pool import candidate, mask, window

    rings = [
        [3, 3],
        [28, 3],
        [28, 28],
        [3, 28],
        [3, 3],
        [10, 10],
        [20, 10],
        [20, 20],
        [10, 20],
        [10, 10],
    ]
    pool = hisup_polygons(rings, (32, 32), 0.9)
    assert len(pool) == 1
    out = np.zeros((32, 32), bool)
    out[window(pool[0])] = mask(pool[0])
    assert out[5, 5] and not out[15, 15]

    def predict(rgb):
        m = np.ones(rgb.shape[:2], bool)
        return [
            candidate(
                m, family="hisup", source="synthetic", representation="mask"
            )
        ]

    pool = scaled_candidates(
        predict, np.zeros((32, 32, 3), np.uint8), "hisup", [0.5, 1.0, 2.0]
    )
    assert {c["metadata"]["inference_scale"] for c in pool} == {0.5, 1.0, 2.0}


def test_predicted_boxes_are_not_segmentation():
    from geospatial_vision.building_experts import checked_proposals

    records = checked_proposals(
        [
            {"xyxy": [-2, 1, 10, 12], "score": 0.9},
            {"xyxy": [1, 1, 3, 3], "score": 0.01},
        ],
        (32, 32),
    )
    assert records == [{"xyxy": [0.0, 1.0, 10.0, 12.0], "score": 0.9}]
