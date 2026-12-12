"""Fresh 48-scene urban development workflow, primary area >=15 m2.

No old urban96 data, tile cache, or predictions are imported. Existing pinned
model weights and legacy unscored train/test splits remain unchanged.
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
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from imagery.store import file_sha256
from tooling.building_urban48_sources import SITES, LARGE_SCENES
from tooling.building_urban20_data import prepare, source_metadata, window_for, nonoverlap
from tooling.building_urban96 import run_large, large_window, workload
from tooling.building_urban20_study import verify_data
from tooling.building_external_study import read_bundle
from tooling.building_multiregion import MODELS
from geospatial_vision.building_study_cache import read_sealed

from tooling.building_urban48_admission import CORE, COUNTS, TARGETS, screen, development_admission


def plan48():
    m = source_metadata()
    windows = [window_for(s, m) for s in SITES]
    nonoverlap(windows)
    large = [
        large_window(w, LARGE_SCENES[w["id"]], m)
        for w in windows
        if w["id"] in LARGE_SCENES
    ]
    result = {
        "standard": workload(windows),
        "large": workload(large),
        "core_area_m2": CORE,
        "regions": dict(Counter(w["region"] for w in windows)),
        "scene_intentions": dict(Counter(w["intended_scene"] for w in windows)),
        "cumulative_targets": {str(k): v for k, v in TARGETS.items()},
        "qualification": "planning_only",
    }
    print(json.dumps(result, indent=2), flush=True)
    return result


def run(a):
    if a.action == "plan":
        plan48()
        return
    if not a.authorized:
        raise ValueError(
            "Review imagery, reference and model permissions before --authorized."
        )
    if a.action == "upgrade":
        # The incremental path defaults to an eight-scene pilot. Full48 and
        # large stress tests are never silently added to an iterative run.
        subprocess.run(
            [
                sys.executable,
                str(
                    ROOT
                    / "tooling/building_extraction/building_urban_upgrade.py"
                ),
                "all",
                "--dataset",
                str(a.dataset / "dataset.json"),
                "--results",
                str(a.results),
                "--study",
                str(a.study),
                "--data",
                str(a.data),
                "--scope",
                a.scope,
                "--authorized",
                *(["--vectors"] if a.vectors else []),
            ],
            cwd=ROOT,
            check=True,
        )
        return
    if a.action in ("prepare", "all") and not (
        a.development_admission and a.dataset.exists()
    ):
        a.dataset.parent.mkdir(parents=True, exist_ok=True)
        a.results.parent.mkdir(parents=True, exist_ok=True)
        if (
            not a.dataset.exists()
            and min(
                shutil.disk_usage(a.dataset.parent).free,
                shutil.disk_usage(a.results.parent).free,
            )
            < 30 * 1024**3
        ):
            raise ValueError(
                "Keep at least 30 GiB free for the urban48 workflow."
            )
        spec = {
            "name": "massgis-urban48-15m2-v1",
            "core_area_m2": CORE,
            "source_code_sha256": file_sha256(
                ROOT / "tooling/building_extraction/building_urban48_sources.py"
            ),
            "coverage_code_sha256": file_sha256(Path(__file__)),
            "large_scene_sizes": LARGE_SCENES,
            "targets": {str(k): v for k, v in TARGETS.items()},
        }
        prepare(
            SimpleNamespace(
                development=a.development, output=a.dataset, authorized=True
            ),
            sites_spec=SITES,
            screen=screen,
            extra_plan=spec,
            core_area_m2=CORE,
        )
    if a.development_admission and not a.dataset.exists():
        raise ValueError(
            "Development admission requires an existing frozen dataset."
        )
    if a.action in ("study", "large", "all"):
        ds, cov = verify_data(
            SimpleNamespace(
                dataset=a.dataset / "dataset.json",
                development_admission=a.development_admission,
            )
        )
        if a.development_admission:
            print(json.dumps(development_admission(cov), indent=2), flush=True)
        if (
            ds["definition"]["provenance"]["core_area_m2"] != CORE
            or ds["counts"]["validation"] != 48
        ):
            raise ValueError("Require the frozen 48-scene 15m2 dataset.")
        plan = read_sealed(a.dataset / "plan.json")
        if plan.get("extra_plan", {}).get("name") != "massgis-urban48-15m2-v1":
            raise ValueError("Unexpected urban48 source plan.")
    if a.action in ("study", "all"):
        report = a.results / "urban15-study" / "report.json"
        if report.exists():
            r = read_sealed(report)
            p = read_sealed(report.parent / "plan.json")
            if (
                r["plan_sha256"] != p["sha256"]
                or p["dataset_fingerprint"] != ds["fingerprint"]
                or r["coverage_sha256"] != cov["sha256"]
                or r["core_area_m2"] != CORE
                or r.get("development_admission")
                != (
                    development_admission(cov)
                    if a.development_admission
                    else None
                )
            ):
                raise ValueError("Completed urban48 study differs.")
            for n in MODELS:
                _, m, reader = read_bundle(a.results / n, ds, lazy=True)
                if p["bundles"][n] != m["sha256"]:
                    raise ValueError(
                        "Completed urban48 prediction bundle differs."
                    )
                reader.verify_all()
            for name, digest in r["sample_receipts"].items():
                if (
                    read_sealed(report.parent / "samples" / name)["sha256"]
                    != digest
                ):
                    raise ValueError(
                        "Completed urban48 sample receipt differs."
                    )
        else:
            subprocess.run(
                [
                    sys.executable,
                    str(
                        ROOT
                        / "tooling/building_extraction/building_urban20_study.py"
                    ),
                    "all",
                    "--dataset",
                    str(a.dataset / "dataset.json"),
                    "--results",
                    str(a.results),
                    "--study",
                    str(a.study),
                    "--data",
                    str(a.data),
                    "--authorized",
                    *(
                        ["--development-admission"]
                        if a.development_admission
                        else []
                    ),
                ],
                cwd=ROOT,
                check=True,
            )
    if a.action in ("large", "all"):
        run_large(
            a,
            large_scenes=LARGE_SCENES,
            core_area_m2=CORE,
            development_admission=a.development_admission,
        )
    if a.action == "all":
        print("URBAN48 WORKFLOW COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=("plan", "prepare", "study", "large", "all", "upgrade"),
    )
    p.add_argument(
        "--scope",
        choices=("smoke", "quick", "pilot", "full"),
        default="pilot",
        help="Incremental upgrade scope.",
    )
    p.add_argument(
        "--vectors",
        action="store_true",
        help="Export guarded footprints during incremental upgrade.",
    )
    p.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "data/building-urban48-development",
    )
    p.add_argument(
        "--results", type=Path, default=ROOT / "data/building-urban48-results"
    )
    p.add_argument(
        "--development",
        type=Path,
        default=ROOT / "data/building-multiregion-development/dataset.json",
    )
    p.add_argument(
        "--study",
        type=Path,
        default=ROOT / "data/building-qualification-20261128-144423",
    )
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--authorized", action="store_true")
    p.add_argument(
        "--development-admission",
        action="store_true",
        help="Use explicit post-inventory development-only policy on the existing frozen urban48 dataset.",
    )
    a = p.parse_args()
    for k in ("dataset", "results", "development", "study", "data"):
        setattr(a, k, getattr(a, k).resolve())
    # The new workflow must not be pointed at an earlier 96/26-scene run.
    if (
        a.dataset == a.results
        or a.dataset.is_relative_to(a.results)
        or a.results.is_relative_to(a.dataset)
    ):
        raise ValueError("Dataset and results must be separate.")
    run(a)
