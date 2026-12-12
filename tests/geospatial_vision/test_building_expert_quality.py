import numpy as np
import pytest
from geospatial_vision.building_candidate_pool import candidate, oracle
from geospatial_vision.building_expert_quality import diagnostic, fit_calibration, route, fuse
from geospatial_vision.building_experts import EXPERTS


def test_diagnostic_separates_censored_references_and_geometry():
    t = np.zeros((48, 48), np.int32)
    t[8:18, 8:18] = 1
    t[:4, 30:40] = 2
    v = np.ones(t.shape, bool)
    c = candidate(
        t == 1, family="hisup", source="test", representation="mask", score=0.9
    )
    report, _ = oracle([c], t, v, (1.0, 1.0))
    d = diagnostic([c], t, v, (1.0, 1.0), report)
    assert d["all_reference_ids"] == 2 and d["boundary_cut_reference_ids"] == 1
    assert d["high_quality_available"] == 1 and d["no_overlap"] == 0


def test_calibration_region_leakage_and_route():
    rows = [
        {
            "family": "hisup",
            "region": r,
            "group": r,
            "sample": r,
            "score": 0.99,
            "area_m2": 40.0,
            "target": 0.0,
        }
        for r in ("a", "b", "c")
        for _ in range(20)
    ]
    profile = fit_calibration(rows, {"hisup": {"checkpoint": "x"}})
    assert profile["supported"]
    with pytest.raises(ValueError, match="overlapping"):
        fuse(
            [],
            np.ones((32, 32), bool),
            (1.0, 1.0),
            profile,
            profile["identities"],
            "a",
            "unseen",
        )
    assert route(EXPERTS, {"mrpolybuild", "hisup"}, (4.0, 4.0))["experts"] == [
        "mrpolybuild"
    ]
    assert route(EXPERTS, {"mrpolybuild"}, (0.3, 0.3))["abstain"]
