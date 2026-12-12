from collections import Counter
import numpy as np
from tooling.building_urban48 import COUNTS, TARGETS, screen
from tooling.building_urban48_sources import SITES, LARGE_SCENES
from tooling.building_urban20_data import inventory, window_for, nonoverlap
from tooling.building_urban96 import large_window, workload
from tooling.building_urban96_large_eval import score_counts
from geospatial_vision.building_urban_metrics import urban_score, URBAN15_BINS
from geospatial_vision.building_urban20_recovery import corroborated_core_recovery


def test_plan_is_48_and_nonoverlapping():
    assert len(SITES) == 48 and Counter(s[2] for s in SITES) == COUNTS
    meta = {
        "origin": [-20037508.342787, 20037508.342787],
        "resolutions": {
            str(z): 156543.033928 / (2**z) for z in (17, 18, 19, 20)
        },
    }
    windows = [window_for(s, meta) for s in SITES]
    nonoverlap(windows)
    large = [
        large_window(w, LARGE_SCENES[w["id"]], meta)
        for w in windows
        if w["id"] in LARGE_SCENES
    ]
    assert len(large) == 4 and max(w["size"] for w in large) == 8192
    assert workload(windows)["pixels"] == 176160768


def test_15m2_consistent_across_inventory_evaluation_and_recovery():
    truth = np.zeros((32, 32), np.int32)
    truth[5:9, 5:9] = 1
    truth[15:20, 15:20] = 2
    v = np.ones(truth.shape, bool)
    gsd = (1.0, 1.0)
    assert inventory(truth, v, gsd, core_area_m2=15)["core_complete"] == 2
    assert inventory(truth, v, gsd)["core_complete"] == 1
    assert (
        urban_score(truth, truth, v, gsd, core_area_m2=15)["core_reference"]
        == 2
    )
    assert (
        urban_score(truth, truth, v, gsd, core_area_m2=20)["core_reference"]
        == 1
    )
    assert urban_score(truth, truth, v, gsd)["core_reference"] == 0
    a = {1: 16, 2: 25}
    matches = {(1, 1): 16, (2, 2): 25}
    assert (
        score_counts(a, a, matches, set(), 1.0, core_area_m2=15)["core"][
            "reference"
        ]
        == 2
    )
    fields = {"valid": v, "probability": np.full(v.shape, 0.95, np.float32)}
    base = np.zeros_like(truth)
    pred, d = corroborated_core_recovery(
        base, truth, truth, truth, fields, gsd, core_area_m2=15
    )
    assert d["added"] == 2
    pred, d = corroborated_core_recovery(base, truth, truth, truth, fields, gsd)
    assert d["added"] == 1


def test_coverage_does_not_pass_from_scene_count_alone():
    rows = [
        {
            "window": {"region": s[1], "intended_scene": s[2], "size": s[-1]},
            "stats": {
                "area_bins": {n: {"complete": 0} for n, _, _ in URBAN15_BINS},
                "core_complete": 0,
                "core_complete_courtyard_buildings": 0,
                "reference_ids": 0,
                "known_pixels": s[-1] ** 2,
            },
        }
        for s in SITES
    ]
    result = screen(rows)
    assert result["checks"]["exact_48_scenes"]
    assert not result["coverage_screen_passed"]
    assert result["cumulative_targets"]["15"] == 6000
    assert TARGETS[10000] == 40


def test_development_admission_retains_original_failed_targets():
    from tooling.building_urban48_admission import development_admission
    from geospatial_vision.building_study_cache import sealed

    counts = {
        "15": 14845,
        "30": 14012,
        "100": 9828,
        "500": 1347,
        "2000": 358,
        "10000": 27,
    }
    checks = {
        "exact_48_scenes": True,
        "all_eleven_scene_intentions": True,
        "at_least_8_regions_with_50_core": True,
        "background_reference_empty": True,
        "at_least_100_core_courtyards": False,
        **{
            f"complete_ge{k}_at_least_{v}": counts[str(k)] >= v
            for k, v in TARGETS.items()
        },
    }
    cov = sealed(
        {
            "core_area_m2": 15,
            "dataset_fingerprint": "test",
            "cumulative_targets": {str(k): v for k, v in TARGETS.items()},
            "cumulative_complete_counts": counts,
            "complete_core_courtyard_buildings": 51,
            "checks": checks,
            "coverage_screen_passed": False,
        }
    )
    result = development_admission(cov)
    assert (
        result["development_admitted"]
        and not result["original_coverage_passed"]
    )
    assert not result["qualified_holdout"] and not result["model_promoted"]
    assert result["specialist_targets"]["complete_ge10000"]["remaining"] == 13
    assert result["specialist_targets"]["core_courtyards"]["remaining"] == 49
    assert not cov["coverage_screen_passed"]
    for key in ("background_reference_empty", "complete_ge15_at_least_6000"):
        bad = sealed(
            {
                **{k: v for k, v in cov.items() if k != "sha256"},
                "checks": {**checks, key: False},
            }
        )
        assert not development_admission(bad)["development_admitted"]
    low = sealed(
        {
            **{k: v for k, v in cov.items() if k != "sha256"},
            "complete_core_courtyard_buildings": 49,
        }
    )
    assert not development_admission(low)["development_admitted"]
