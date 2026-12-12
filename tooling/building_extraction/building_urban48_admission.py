"""Explicit development-only admission; original frozen coverage remains immutable."""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

from collections import Counter
from geospatial_vision.building_urban_metrics import URBAN15_BINS
from geospatial_vision.building_study_cache import sealed

CORE = 15
COUNTS = {
    "residential": 5,
    "dense": 5,
    "commercial": 5,
    "industrial": 6,
    "campus": 4,
    "hospital": 4,
    "traditional": 4,
    "transport": 4,
    "sports": 4,
    "shadow": 4,
    "background": 3,
}
TARGETS = {15: 6000, 30: 5000, 100: 2500, 500: 600, 2000: 200, 10000: 40}


def screen(receipts):
    bins = {
        name: sum(r["stats"]["area_bins"][name]["complete"] for r in receipts)
        for name, _, _ in URBAN15_BINS
    }
    by_region = Counter()
    kinds = Counter()
    for r in receipts:
        by_region[r["window"]["region"]] += r["stats"]["core_complete"]
        kinds[r["window"]["intended_scene"]] += 1
    cumulative = {
        str(k): sum(bins[name] for name, lo, _ in URBAN15_BINS if lo >= k)
        for k in TARGETS
    }
    if cumulative["15"] != sum(by_region.values()):
        raise ValueError("Core reference counts disagree.")
    holes = sum(
        r["stats"]["core_complete_courtyard_buildings"] for r in receipts
    )
    checks = {
        "exact_48_scenes": len(receipts) == 48,
        "all_eleven_scene_intentions": dict(kinds) == COUNTS,
        "at_least_8_regions_with_50_core": sum(
            n >= 50 for n in by_region.values()
        )
        >= 8,
        **{
            f"complete_ge{k}_at_least_{n}": cumulative[str(k)] >= n
            for k, n in TARGETS.items()
        },
        "at_least_100_core_courtyards": holes >= 100,
        "background_reference_empty": any(
            r["window"]["intended_scene"] == "background"
            and r["stats"]["reference_ids"] == 0
            and r["stats"]["known_pixels"] >= 0.95 * r["window"]["size"] ** 2
            for r in receipts
        ),
    }
    return {
        "complete_area_bins": bins,
        "cumulative_complete_counts": cumulative,
        "cumulative_targets": {str(k): v for k, v in TARGETS.items()},
        "complete_core_by_region": dict(by_region),
        "intended_scene_counts": dict(kinds),
        "complete_core_courtyard_buildings": holes,
        "checks": checks,
        "coverage_screen_passed": all(checks.values()),
    }


def development_admission(coverage):
    """Relax exactly two prospective coverage targets, never accuracy gates.

    This policy is post-inventory and must not be interpreted as independent
    qualification. The caller must first verify frozen data and receipts.
    """
    checks = coverage["checks"]
    expected = {
        "exact_48_scenes",
        "all_eleven_scene_intentions",
        "at_least_8_regions_with_50_core",
        "background_reference_empty",
        "at_least_100_core_courtyards",
        *{f"complete_ge{k}_at_least_{n}" for k, n in TARGETS.items()},
    }
    if (
        set(checks) != expected
        or any(type(x) is not bool for x in checks.values())
        or coverage["cumulative_targets"]
        != {str(k): v for k, v in TARGETS.items()}
        or coverage.get("core_area_m2") != CORE
        or coverage["coverage_screen_passed"] != all(checks.values())
    ):
        raise ValueError("Unexpected original urban48 coverage policy.")
    final_only = {
        "complete_ge10000_at_least_40",
        "at_least_100_core_courtyards",
    }
    dev_checks = {k: v for k, v in checks.items() if k not in final_only}
    actual_large = coverage["cumulative_complete_counts"]["10000"]
    actual_holes = coverage["complete_core_courtyard_buildings"]
    dev_checks.update(
        {
            "complete_ge10000_at_least_25": actual_large >= 25,
            "at_least_50_core_courtyards": actual_holes >= 50,
        }
    )
    return sealed(
        {
            "schema": "geofathom-urban48-development-admission-1",
            "coverage_sha256": coverage["sha256"],
            "dataset_fingerprint": coverage["dataset_fingerprint"],
            "original_checks": checks,
            "original_coverage_passed": coverage["coverage_screen_passed"],
            "development_checks": dev_checks,
            "development_admitted": all(dev_checks.values()),
            "post_inventory_policy": True,
            "qualified_holdout": False,
            "model_promoted": False,
            "specialist_targets": {
                "complete_ge10000": {
                    "actual": actual_large,
                    "development_minimum": 25,
                    "final_target": 40,
                    "remaining": max(0, 40 - actual_large),
                },
                "core_courtyards": {
                    "actual": actual_holes,
                    "development_minimum": 50,
                    "final_target": 100,
                    "remaining": max(0, 100 - actual_holes),
                },
            },
        }
    )
