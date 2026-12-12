import numpy as np
from rasterio.transform import from_origin
from tooling.building_urban20_sources import SITES
from tooling.building_urban20_data import window_for, nonoverlap, inventory, screening
from geospatial_vision.building_urban_metrics import urban_score
from geospatial_vision.building_urban20_recovery import corroborated_core_recovery


def test_fixed_windows_do_not_overlap():
    meta = {
        "origin": [-20037508.342787, 20037508.342787],
        "resolutions": {"18": 0.597164283559817, "19": 0.298582141647617},
    }
    windows = [window_for(s, meta) for s in SITES]
    assert len(windows) == 26
    nonoverlap(windows)
    assert {w["size"] for w in windows} == {1024, 2048}


def test_20m2_core_does_not_rewrite_legacy_30m2():
    a = np.zeros((64, 64), np.int32)
    a[5:10, 5:10] = 1
    a[25:35, 25:35] = 2
    valid = np.ones(a.shape, bool)
    old = urban_score(a, a, valid, (1.0, 1.0))
    new = urban_score(a, a, valid, (1.0, 1.0), core_area_m2=20)
    assert old["core_reference"] == 1 and new["core_reference"] == 2
    assert new["sizes"]["20_30"] == {"reference": 1, "matched": 1}
    assert inventory(a, valid, (1.0, 1.0))["core_complete"] == 2


def test_coverage_gate_fails_when_large_buildings_missing():
    a = np.zeros((64, 64), np.int32)
    a[5:10, 5:10] = 1
    stats = inventory(a, np.ones(a.shape, bool), (1.0, 1.0))
    r = screening(
        [
            {
                "window": {"region": "a", "intended_scene": "residential"},
                "stats": stats,
            }
        ]
    )
    assert not r["coverage_screen_passed"]


def test_corroborated_addition_preserves_tiny_incumbent_and_holes():
    base = np.zeros((64, 64), np.int32)
    base[2:4, 2:4] = 1
    base[8:28, 8:28] = 2
    base[12:24, 12:24] = 0
    sam = np.zeros_like(base)
    sam[14:20, 14:20] = 1
    sam[40:47, 40:47] = 2
    pix = sam.copy()
    fast = sam.copy()
    fields = {
        "valid": np.ones(base.shape, bool),
        "probability": np.full(base.shape, 0.95, np.float32),
    }
    out, d = corroborated_core_recovery(
        base, sam, pix, fast, fields, (1.0, 1.0)
    )
    assert np.array_equal(out[base > 0], base[base > 0])
    assert not out[12:24, 12:24].any()
    assert out[40:47, 40:47].min() > 0 and d["added"] == 1
    out, d = corroborated_core_recovery(
        base, sam, np.zeros_like(pix), np.zeros_like(fast), fields, (1.0, 1.0)
    )
    assert np.array_equal(out, base)
