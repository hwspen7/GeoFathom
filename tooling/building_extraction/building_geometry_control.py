"""Verify operator-attested independent alignment ties; never shift labels."""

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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from geospatial_vision.building_reference_review import control_points
from geospatial_vision.building_study_cache import sealed
from tooling.building_urban_upgrade import atomic_json
from geospatial_vision.building_dataset import load_dataset


def verify(dataset, review, output):
    ds = load_dataset(dataset)
    item = json.loads(Path(review).read_text(encoding="utf-8"))
    row = next(
        r
        for r in ds["samples"]
        if r["id"] == item["sample"] and r["split"] == "validation"
    )
    if item.get("schema") != "native-reference-control-template-1" or any(
        item.get(k) != row.get(k)
        for k in ("image_sha256", "labels_sha256", "instances_sha256")
    ):
        raise ValueError("Independent control review source differs.")
    for k in (
        "reviewer",
        "imagery_acquisition",
        "reference_acquisition",
        "evidence",
    ):
        if not isinstance(item.get(k), str) or not item[k].strip():
            raise ValueError("Missing independent evidence: " + k)
    outcome = control_points(item["ties"])
    result = sealed(
        {
            "schema": "native-reference-control-receipt-1",
            "dataset": ds["fingerprint"],
            "review": item,
            "control_result": outcome,
            "operator_attested": True,
            "independently_verified_by_software": False,
            "reference_adjusted": False,
            "qualified": False,
        }
    )
    atomic_json(output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "review", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    verify(a.dataset, a.review, a.output)
