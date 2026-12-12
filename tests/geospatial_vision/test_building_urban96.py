from collections import Counter
from tooling.building_urban96 import COUNTS, screen, large_window, workload
from tooling.building_urban96_sources import SITES, LARGE_SCENES
from tooling.building_urban20_data import window_for, nonoverlap
from geospatial_vision.building_urban_metrics import URBAN20_BINS


def metadata():
    return {
        "origin": [-20037508.342787, 20037508.342787],
        "resolutions": {
            str(z): 156543.033928 / (2**z) for z in (17, 18, 19, 20)
        },
    }


def test_96_fixed_nonoverlapping_sites_and_matched_large_extents():
    assert len(SITES) == 96
    assert Counter(s[2] for s in SITES) == COUNTS
    windows = [window_for(s, metadata()) for s in SITES]
    nonoverlap(windows)
    large = [
        large_window(w, LARGE_SCENES[w["id"]], metadata())
        for w in windows
        if w["id"] in LARGE_SCENES
    ]
    assert len(large) == 6
    assert max(w["size"] for w in large) == 8192
    assert workload(windows)["scenes"] == 96


def test_coverage_is_not_assumed_from_site_count():
    receipts = [
        {
            "window": {"region": s[1], "intended_scene": s[2], "size": s[-1]},
            "stats": {
                "area_bins": {n: {"complete": 0} for n, _, _ in URBAN20_BINS},
                "core_complete": 0,
                "core_complete_courtyard_buildings": 0,
                "reference_ids": 0,
                "known_pixels": s[-1] ** 2,
            },
        }
        for s in SITES
    ]
    result = screen(receipts)
    assert result["checks"]["exact_96_scenes"]
    assert not result["coverage_screen_passed"]


def test_large_sparse_match_keeps_core_and_excludes_clipped():
    from tooling.building_urban96_large_eval import score_counts

    a = {1: 100, 2: 100, 3: 25, 4: 25}
    b = {1: 100, 2: 100, 3: 25}
    overlaps = {(1, 1): 100, (2, 2): 100, (3, 3): 25}
    m = score_counts(a, b, overlaps, {2}, 1.0, complete=True)
    assert m["tp"] == 2 and m["fp"] == 1 and m["fn"] == 0
    assert m["ignored_predictions"] == 1 and m["core"]["reference"] == 2
