"""Cache-only replay of the four previously measured Smoke experiments."""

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
from tooling import building_urban_upgrade as upgrade
from geospatial_vision.building_study_cache import sealed
from geospatial_vision.building_upgrade_cache import PredictionCache


def run(a):
    common = [
        "--dataset",
        str(a.dataset),
        "--results",
        str(a.results),
        "--study",
        str(a.study),
        "--data",
        str(a.data),
        "--output",
        str(a.output),
    ]
    specs = {
        "legacy30": [],
        "legacy44": ["--pix-detail-gsd", "0.44"],
        "complete": ["--roi-profile", "complete"],
        "courtyard": ["--roi-profile", "courtyard-legacy"],
    }
    prepared = {}
    scenes = PredictionCache(a.output / "cache" / "scenes")
    # Preflight every plan and cached scene before doing any evaluation.
    for name, flags in specs.items():
        args = upgrade.parser().parse_args(
            [
                "evaluate",
                "--scope",
                "smoke",
                *common,
                *flags,
                *(["--vectors"] if a.vectors else []),
            ]
        )
        ds, rows, plan, path = upgrade.plan(args)
        for row in rows:
            for model, tag in (
                ("pix2poly", "detail"),
                ("pix2poly", "context"),
                ("sampolybuild", "detail"),
            ):
                upgrade.load_scene(scenes, row, plan, model, tag)
        prepared[name] = (args, ds, rows, plan, path)
    output = {}
    for name, (args, ds, rows, plan, path) in prepared.items():
        if name == "legacy30":
            args.alternate_plan = [prepared["legacy44"][-1]]
        elif name == "legacy44":
            args.alternate_plan = [prepared["legacy30"][-1]]
        report = upgrade.evaluate(args, ds, rows, plan)
        candidates = {}
        for candidate, value in report["candidates"].items():
            stats = value["all"]
            c75 = stats["urban"]["complete75"]
            c50 = stats["urban"]["complete50"]
            candidates[candidate] = {
                "pixel_f1": stats["pixel"]["f1"],
                "all50": stats["all50"]["f1"],
                "all75": stats["all75"]["f1"],
                "core_complete50": c50["f1"] if c50["reference"] else None,
                "core_complete75": c75["f1"] if c75["reference"] else None,
                "core_complete_reference": c75["reference"],
                "courtyard_reference": c75["courtyard_reference"],
                "courtyard_preserved": c75["courtyard_preserved"],
                "one_to_many": c75["one_to_many"],
                "many_to_one": c75["many_to_one"],
                "many_to_many": c75["many_to_many"],
            }
        output[name] = {
            "report_sha256": report["sha256"],
            "evaluation_sha256": report["evaluation_sha256"],
            "plan_sha256": plan["sha256"],
            "roi_windows": report["roi_windows"],
            "candidates": candidates,
            "diagnostics": report["reconstruction"],
        }
    summary = sealed(
        {
            "schema": "urban-object-cache-diagnostics-1",
            "experiments": output,
            "neural_inference_executed": False,
            "qualification": "roi_diagnostic_only",
            "model_promoted": False,
            "test_evaluated": False,
            "limitations": [
                "Four diagnostic plans, including two resolutions of the same crop, not four independent geographic samples.",
                "No accuracy qualification or model selection on independent test data.",
            ],
        }
    )
    dest = a.output / "object-studies" / summary["sha256"] / "report.json"
    upgrade.atomic_json(dest, summary)
    print(
        json.dumps(
            {
                "report": str(dest),
                "neural_inference_executed": False,
                "experiments": {k: v["candidates"] for k, v in output.items()},
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name, default in (
        ("dataset", ROOT / "data/building-urban48-development/dataset.json"),
        ("results", ROOT / "data/building-urban48-results"),
        ("study", ROOT / "data/building-qualification-20261128-144423"),
        ("data", ROOT / "data"),
        ("output", ROOT / "data/building-urban48-upgrade"),
    ):
        p.add_argument("--" + name, type=Path, default=default)
    p.add_argument("--vectors", action="store_true")
    args = p.parse_args()
    for name in ("dataset", "results", "study", "data", "output"):
        setattr(args, name, getattr(args, name).resolve())
    run(args)
