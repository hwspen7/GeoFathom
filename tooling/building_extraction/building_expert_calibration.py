"""Fit cross-region calibration from disjoint expert development reports."""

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
from geospatial_vision.building_study_cache import read_sealed
from geospatial_vision.building_expert_quality import fit_calibration
from tooling.building_urban_upgrade import atomic_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", nargs="+", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    reports = [read_sealed(x) for x in a.reports]
    if any(
        r["schema"] != "building-expert-admission" or r["test_evaluated"]
        for r in reports
    ):
        raise ValueError("Use only development expert reports")

    # Model identity includes per-plan input hashes. A transferable identity
    # strips only input data identity, not weights, runtime or implementation.
    def model_ids(r):
        return {
            k: {
                n: v
                for n, v in ident.items()
                if n not in ("input", "import_sha256")
            }
            for k, ident in r["models"].items()
        }

    identities = model_ids(reports[0])
    if any(model_ids(r) != identities for r in reports):
        raise ValueError("Expert producer identity differs")
    samples = set()
    rows = []
    for r in reports:
        for sample in r["samples"]:
            key = (r["dataset"], sample["sample"])
            if key in samples:
                raise ValueError("Duplicate calibration scene")
            samples.add(key)
        rows.extend(r["calibration_rows"])
    profile = fit_calibration(rows, identities)
    atomic_json(a.output, profile)
    print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()
