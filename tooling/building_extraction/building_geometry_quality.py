"""Fit the optional candidate identity/quality ranker on development reports."""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse
from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from geospatial_vision.building_study_cache import read_sealed, sealed
from geospatial_vision.building_candidate_quality import fit_quality
from tooling.building_urban_upgrade import atomic_json


def fit(paths, output):
    rows = []
    seen = set()
    reports = [read_sealed(p) for p in paths]
    if (
        not reports
        or len({r["dataset"] for r in reports}) != 1
        or len({r["implementation"] for r in reports}) != 1
    ):
        raise ValueError(
            "Require matching development corpus and implementation."
        )
    for r in reports:
        if (
            r["schema"] != "four-model-development-1"
            or r["test_evaluated"]
            or not r.get("reconstruction_enabled")
        ):
            raise ValueError("Require reconstruction development report.")
        for s in r["samples"]:
            if s["sample"] in seen:
                raise ValueError("Repeated source scene.")
            seen.add(s["sample"])
            rows.extend(s["reconstruction"]["quality_training"])
    # Existing leave-region-out calibration gate requires >=4 regions,
    # both classes in every fold and >=200 candidates. Never waive it.
    model = fit_quality(rows)
    if not model["development_supported"]:
        raise ValueError("Ranker did not improve held-region Brier score.")
    receipt = sealed(
        {
            **{k: v for k, v in model.items() if k != "sha256"},
            "dataset": reports[0]["dataset"],
            "feature_contract": "geometry-halo-quality-1",
            "reports": [r["sha256"] for r in reports],
            "implementation": reports[0]["implementation"],
        }
    )
    atomic_json(output, receipt)
    print(
        json.dumps(
            {
                "model": str(output),
                "regions": receipt["regions"],
                "rows": receipt["rows"],
                "oof_brier": receipt["oof_brier"],
                "oof_prior_brier": receipt["oof_prior_brier"],
                "qualified": False,
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    fit(a.report, a.output)
