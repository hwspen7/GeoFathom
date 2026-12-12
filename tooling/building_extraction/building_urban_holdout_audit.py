"""Pre-inference audit of a prospective independently reviewed urban holdout.

This does not create reference labels, infer model training provenance, select
test samples, or evaluate predictions. It reports whether a frozen inventory
has adequate known-GSD complete buildings in the intended physical area bands.
"""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import rasterio
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from geospatial_vision.building_dataset import load_dataset
from geospatial_vision.building_holdout import source_audit, check_development_isolation, check_prospective_isolation
from geospatial_vision.building_study_cache import sealed
from tooling.building_urban_audit import ground_sampling
from geospatial_vision.building_urban_metrics import BINS


def run(development, dataset, audit, output, *, exclude=()):
    dev = load_dataset(development)
    ds = load_dataset(dataset)
    check_development_isolation(ds, dev)
    prospective = (
        check_prospective_isolation(
            ds, [dev, *[load_dataset(p) for p in exclude]]
        )
        if exclude
        else None
    )
    provenance = source_audit(
        ds, json.loads(Path(audit).read_text(encoding="utf-8"))
    )
    regions = {}
    for row in ds["samples"]:
        if row["split"] != "test":
            continue
        key = row["region"]
        r = regions.setdefault(
            key,
            {
                "groups": set(),
                "samples": 0,
                "unknown_gsd_samples": 0,
                "all_reference_ids": 0,
                "complete_reference_ids": 0,
                "known_pixels": 0,
                "background_samples": 0,
                "core_complete_reference": 0,
                "complete_area_bins": {n: 0 for n, _, _ in BINS},
            },
        )
        r["groups"].add(row["group"])
        r["samples"] += 1
        if "instances" not in row["paths"]:
            raise ValueError("Urban holdout requires reviewed instance labels.")
        with rasterio.open(row["paths"]["image"]) as src:
            gsd = ground_sampling(src)
            valid = (src.read_masks() > 0).all(0)
        with rasterio.open(row["paths"]["labels"]) as src:
            valid &= src.read_masks(1) > 0
        with rasterio.open(row["paths"]["instances"]) as src:
            truth = np.where(valid, src.read(1), 0)
        ids, n = np.unique(truth[truth > 0], return_counts=True)
        edge = valid & ~ndi.binary_erosion(valid, border_value=0)
        cut = np.unique(truth[edge])
        complete = ~np.isin(ids, cut)
        r["all_reference_ids"] += len(ids)
        r["complete_reference_ids"] += int(complete.sum())
        r["known_pixels"] += int(valid.sum())
        r["background_samples"] += int(not len(ids))
        if None in gsd:
            r["unknown_gsd_samples"] += 1
            continue
        areas = n[complete] * gsd[0] * gsd[1]
        r["core_complete_reference"] += int((areas >= 30).sum())
        for name, lo, hi in BINS:
            r["complete_area_bins"][name] += int(
                ((areas >= lo) & (areas < hi)).sum()
            )
    for r in regions.values():
        r["groups"] = sorted(r["groups"])
    checks = {
        "two_or_more_regions": len(regions) >= 2,
        "ten_reviewed_groups_per_region": all(
            len(r["groups"]) >= 10 for r in regions.values()
        ),
        "known_gsd": all(
            r["unknown_gsd_samples"] == 0 for r in regions.values()
        ),
        "at_least_100_complete_core_objects_per_region": all(
            r["core_complete_reference"] >= 100 for r in regions.values()
        ),
        "operator_reviewed_training_disjoint": provenance["status"]
        == "operator_reviewed_disjoint_not_independently_verified",
    }
    result = sealed(
        {
            "dataset_fingerprint": ds["fingerprint"],
            "development_fingerprint": dev["fingerprint"],
            "provenance": provenance,
            "regions": regions,
            "planning_checks": checks,
            "prospective_isolation": prospective,
            "planning_screen_passed": all(checks.values()),
            "qualified_holdout": False,
            "test_predictions_evaluated": False,
            "limitations": [
                "Counts only; source representativeness, acquisition dates and label completeness require independent review.",
                "Planning thresholds are engineering targets, not statistical confidence guarantees.",
                "Do not alter an evaluated test set or use test predictions to choose samples.",
            ],
        }
    )
    with Path(output).open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("development", "dataset", "audit", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--exclude",
        type=Path,
        action="append",
        default=[],
        help="Previously exposed research manifest; excludes all splits, including prior test.",
    )
    a = p.parse_args()
    run(a.development, a.dataset, a.audit, a.output, exclude=a.exclude)
