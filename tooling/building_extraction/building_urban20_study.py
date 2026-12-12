"""New 20m² urban development workflow with frozen data and cached inference."""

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
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from imagery.store import file_sha256
from geospatial_vision.building_dataset import canonical_sha, load_dataset
from geospatial_vision.building_study_cache import sealed, read_sealed
from tooling.building_urban_study import summarize_urban, macro
from tooling.building_object_refinement import counts, write_json
from tooling.building_urban_audit import ground_sampling
from tooling.building_external_study import read_bundle
from tooling.building_multiregion import MODELS, reference_identity
from geospatial_vision.building_urban_metrics import urban_score
from geospatial_vision.building_external import vector_consensus
from geospatial_vision.building_instances import separate_components
from geospatial_vision.building_object_fusion import object_fusion, conservative_completion
from geospatial_vision.building_urban_fusion import selective_geometry, recover_coverage
from geospatial_vision.building_urban20_recovery import corroborated_core_recovery
from geospatial_vision.building_identity_risk import identity_examples, FEATURES
from geospatial_vision.building_object_risk import structural_calibration

NAMES = (
    "fast",
    "sam",
    "pix",
    "current",
    "pix_consensus",
    "completed_native",
    "selective_strict",
    "selective_balanced",
    "selective_graph",
    "coverage_only",
    "urban_balanced",
    "urban_graph",
    "core_evidence",
    "core_evidence_graph",
)


def code_hash():
    paths = sorted(
        [
            *list((ROOT / "vision").glob("building*.py")),
            Path(__file__),
            ROOT / "tooling/building_extraction/building_urban_study.py",
            ROOT / "tooling/building_extraction/building_object_refinement.py",
            ROOT / "tooling/building_extraction/building_urban_audit.py",
            ROOT / "tooling/building_extraction/building_external_study.py",
            ROOT / "tooling/building_extraction/building_urban48_admission.py",
        ]
    )
    return canonical_sha(
        {
            str(p.relative_to(ROOT)).replace("\\", "/"): file_sha256(p)
            for p in paths
        }
    )


def verify_data(a):
    ds = load_dataset(a.dataset)
    cov = read_sealed(a.dataset.parent / "coverage.json")
    plan = read_sealed(a.dataset.parent / "plan.json")
    provenance = ds["definition"]["provenance"]
    if (
        cov["dataset_fingerprint"] != ds["fingerprint"]
        or cov["plan_sha256"] != plan["sha256"]
        or provenance.get("development_only") is not True
        or provenance.get("core_area_m2") not in (15, 20)
        or cov.get("core_area_m2", 20) != provenance.get("core_area_m2")
        or provenance.get("source_plan_sha256") != plan["sha256"]
        or cov["coverage_screen_passed"] != all(cov["checks"].values())
    ):
        raise ValueError(
            "Urban dataset failed the pre-inference coverage screen. Inspect coverage.json before GPU work."
        )
    from tooling.building_urban20_data import verify_site

    receipts = []
    for w in plan["windows"]:
        r = verify_site(a.dataset.parent / "sites" / w["id"], plan["sha256"], w)
        if provenance["scene_receipts"][w["id"]] != r["sha256"]:
            raise ValueError("Urban reference receipt differs from dataset.")
        receipts.append(r)
    if getattr(a, "development_admission", False):
        from tooling.building_urban48_admission import screen, development_admission
        from tooling.building_urban48_sources import SITES
        from tooling.building_urban20_data import window_for

        if (
            provenance["core_area_m2"] != 15
            or ds["counts"]["validation"] != 48
            or plan.get("extra_plan", {}).get("name")
            != "massgis-urban48-15m2-v1"
            or plan["windows"]
            != [window_for(s, plan["sources"]) for s in SITES]
            or any(cov.get(k) != v for k, v in screen(receipts).items())
            or cov["coverage_screen_passed"]
            != provenance.get("coverage_screen_passed")
        ):
            raise ValueError(
                "Development admission requires the verified frozen urban48 coverage."
            )
        if not development_admission(cov)["development_admitted"]:
            raise ValueError("Urban48 development admission failed.")
    elif not cov["coverage_screen_passed"] or not all(cov["checks"].values()):
        raise ValueError(
            "Urban dataset failed the pre-inference coverage screen. Inspect coverage.json before GPU work."
        )
    return ds, cov


def compare(a, b):
    def delta(x, y):
        return x - y if x is not None and y is not None else None

    dm = {
        k: delta(a["macro"][k], b["macro"][k])
        for k in a["macro"]
        if k != "urban_complete75_regions"
    }
    regional = {
        g: delta(
            r["urban"]["complete75"]["f1"],
            b["regions"][g]["urban"]["complete75"]["f1"],
        )
        for g, r in a["regions"].items()
        if r["urban"]["complete75"]["reference"] > 0
    }
    bg_a = a["all"]["background_false_positive_rate"]
    bg_b = b["all"]["background_false_positive_rate"]

    # No truly empty-reference window means the background-only gate cannot
    # be established. Do not report success from missing evidence.
    def ge(key, value):
        return dm[key] is not None and dm[key] >= value

    checks = {
        "core_complete75_gain_ge_1pp": ge("urban_complete75", 0.01),
        "core_complete50_loss_le_1pp": ge("urban_complete50", -0.01),
        "region_macro_pixel_loss_le_1pp": ge("pixel", -0.01),
        "region_macro_all50_loss_le_1pp": ge("all50", -0.01),
        "region_macro_all75_loss_le_1pp": ge("all75", -0.01),
        "worst_region_core75_loss_le_5pp": bool(regional)
        and all(d is not None and d >= -0.05 for d in regional.values()),
        "background_only_evidence_present": bg_a is not None
        and bg_b is not None,
        "background_fp_rate_increase_le_0_1pp": bg_a is not None
        and bg_b is not None
        and bg_a <= bg_b + 0.001,
    }
    av = a["all"]["urban"]["complete75"]
    bv = b["all"]["urban"]["complete75"]
    checks["courtyard_matched_preservation_noninferior"] = (
        av["courtyard_preserved"] >= bv["courtyard_preserved"]
    )
    return {
        "delta_macro": dm,
        "region_core75_delta": regional,
        "checks": checks,
        "development_screen_passed": all(checks.values()),
        "qualified": False,
    }


def evaluate(a, ds, coverage):
    core = ds["definition"]["provenance"]["core_area_m2"]
    if coverage.get("core_area_m2", 20) != core:
        raise ValueError("Coverage core threshold differs.")
    admission = None
    if getattr(a, "development_admission", False):
        from tooling.building_urban48_admission import development_admission

        admission = development_admission(coverage)
    readers = {}
    models = {}
    for n in MODELS:
        actual, m, r = read_bundle(a.results / n, ds, lazy=True)
        identity, _ = reference_identity(a.study, n)
        if actual != n or m["model"] != identity:
            raise ValueError("New urban bundle differs from pinned checkpoint.")
        readers[n] = r
        models[n] = m["sha256"]
    rows = [r for r in ds["samples"] if r["split"] == "validation"]
    identity = sealed(
        {
            "schema": "geofathom-urban20-study-1",
            "dataset_fingerprint": ds["fingerprint"],
            "coverage_sha256": coverage["sha256"],
            "development_admission": admission,
            "bundles": models,
            "code_sha256": code_hash(),
            "policies": list(NAMES),
            "core_area_m2": core,
            "sample_ids": [r["id"] for r in rows],
            "test_evaluated": False,
            "qualification": "validation_only",
        }
    )
    out = a.results / f"urban{core}-study"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "plan.json"
    if path.exists():
        if read_sealed(path) != identity:
            raise ValueError(
                "Urban study identity differs; use a fresh results directory."
            )
    else:
        write_json(path, identity)
    if (out / "report.json").exists():
        raise ValueError("Completed urban20 report exists.")
    work = out / "samples"
    work.mkdir(exist_ok=True)
    all_rows = {n: [] for n in NAMES}
    risk = {n: [] for n in ("current", "urban_graph", "core_evidence_graph")}
    for i, row in enumerate(rows):
        key = row["id"]
        path = work / f"{i:04d}.json"
        if path.exists():
            receipt = read_sealed(path)
            if (
                receipt["plan_sha256"] != identity["sha256"]
                or receipt["sample_id"] != key
                or set(receipt["records"]) != set(NAMES)
                or set(receipt["risk"]) != set(risk)
            ):
                raise ValueError("Urban20 sample receipt differs.")
        else:
            uni = readers["unibuild"][key][0]
            sam = readers["sampolybuild"][key][1]
            pix = readers["pix2poly"][key][1]
            v = uni["valid"]
            p = uni["probability"]
            with rasterio.open(row["paths"]["image"]) as src:
                gsd = ground_sampling(src)
            with rasterio.open(row["paths"]["labels"]) as src:
                eligible = v & (src.read_masks(1) > 0)
            with rasterio.open(row["paths"]["instances"]) as src:
                truth = src.read(1)
            candidates = {}
            diagnostics = {}

            def add(n, fn, base=0.0):
                start = time.monotonic()
                result = fn()
                if isinstance(result, tuple):
                    ids, d = result
                    diagnostics[n] = d
                else:
                    ids = result
                candidates[n] = (ids, base + time.monotonic() - start)
                return ids

            fast = add(
                "fast",
                lambda: separate_components(
                    v & (p >= 0.5),
                    np.maximum(p, 0),
                    seed_distance=6,
                    graph=True,
                ).astype(np.int32),
            )
            add("sam", lambda: sam)
            add("pix", lambda: pix)
            base = add("current", lambda: vector_consensus(sam, pix, uni))
            add("pix_consensus", lambda: vector_consensus(pix, sam, uni))
            start = time.monotonic()
            native, _ = object_fusion(sam, pix, fast, uni, gsd)
            add(
                "completed_native",
                lambda: conservative_completion(native, uni, gsd),
                time.monotonic() - start + candidates["fast"][1],
            )
            for mode, n in (
                ("strict", "selective_strict"),
                ("balanced", "selective_balanced"),
                ("split", "selective_graph"),
            ):
                add(
                    n,
                    lambda mode=mode: selective_geometry(
                        base, pix, fast, uni, gsd, mode=mode
                    ),
                    candidates["fast"][1] + candidates["current"][1],
                )
            for n, source in (
                ("coverage_only", "current"),
                ("urban_balanced", "selective_balanced"),
                ("urban_graph", "selective_graph"),
            ):
                add(
                    n,
                    lambda source=source: recover_coverage(
                        candidates[source][0], fast, uni, gsd
                    ),
                    candidates[source][1]
                    + (candidates["fast"][1] if source == "current" else 0),
                )
            for n, source in (
                ("core_evidence", "current"),
                ("core_evidence_graph", "selective_graph"),
            ):
                add(
                    n,
                    lambda source=source: corroborated_core_recovery(
                        candidates[source][0],
                        sam,
                        pix,
                        fast,
                        uni,
                        gsd,
                        core_area_m2=core,
                    ),
                    candidates[source][1]
                    + (candidates["fast"][1] if source == "current" else 0),
                )
            records = {}
            for n, (ids, elapsed) in candidates.items():
                metrics = counts(ids, truth, eligible, gsd)
                urban = {
                    k: urban_score(
                        ids,
                        truth,
                        eligible,
                        gsd,
                        threshold=t,
                        complete_only=c,
                        core_area_m2=core,
                    )
                    for k, t, c in (
                        ("complete50", 0.5, True),
                        ("complete75", 0.75, True),
                        ("visible50", 0.5, False),
                        ("visible75", 0.75, False),
                    )
                }
                records[n] = {
                    "sample_id": key,
                    "region": row["region"],
                    "group": row["group"],
                    "metrics": metrics,
                    "urban": urban,
                    "postprocess_seconds": elapsed,
                }
            examples = {}
            for n in risk:
                ex = identity_examples(
                    candidates[n][0],
                    truth,
                    p,
                    v,
                    eligible,
                    gsd,
                    (pix, sam, *([np.zeros_like(pix)] * 3)),
                )
                examples[n] = [
                    {
                        **e,
                        "features": e["features"][:8],
                        "split": "validation",
                        "group": row["region"],
                    }
                    for e in ex
                ]
            receipt = sealed(
                {
                    "plan_sha256": identity["sha256"],
                    "sample_id": key,
                    "records": records,
                    "diagnostics": diagnostics,
                    "risk": examples,
                }
            )
            with TemporaryDirectory(prefix=".urban20-", dir=work) as temp:
                stage = Path(temp) / "receipt.json"
                write_json(stage, receipt)
                stage.replace(path)
        for n, r in receipt["records"].items():
            all_rows[n].append(r)
        for n, ex in receipt["risk"].items():
            risk[n].extend(ex)
        print(f"Urban20 evaluation {i+1}/{len(rows)}: {key}", flush=True)
    results = {}
    for n, rr in all_rows.items():
        regions = {
            g: summarize_urban([r for r in rr if r["region"] == g])
            for g in sorted({r["region"] for r in rr})
        }
        labels = {r["id"]: r["intended_scene"] for r in rows}
        scenes = {
            k: summarize_urban([r for r in rr if labels[r["sample_id"]] == k])
            for k in sorted(set(labels.values()))
        }
        results[n] = {
            "all": summarize_urban(rr),
            "regions": regions,
            "macro": macro(regions),
            "intended_scenes": scenes,
        }
    screens = {
        n: compare(r, results["current"])
        for n, r in results.items()
        if n not in ("fast", "sam", "pix", "current")
    }
    calibration = {
        n: {
            k: structural_calibration(ex, k, feature_names=FEATURES[:8])
            for k in ("correct", "correct75")
        }
        for n, ex in risk.items()
    }
    # Recheck all input bytes before publication, including resumed samples.
    if load_dataset(a.dataset)["fingerprint"] != ds["fingerprint"]:
        raise ValueError("Urban dataset changed during evaluation.")
    for r in readers.values():
        r.verify_all()
    report = sealed(
        {
            "plan_sha256": identity["sha256"],
            "qualification": "validation_only",
            "test_evaluated": False,
            "model_promoted": False,
            "core_area_m2": core,
            "coverage_sha256": coverage["sha256"],
            "development_admission": admission,
            "candidates": results,
            "screens": screens,
            "risk": calibration,
            "sample_receipts": {
                p.name: read_sealed(p)["sha256"]
                for p in sorted(work.glob("*.json"))
            },
            "limitations": [
                "MassGIS public roofprint references are mixed-vintage and AI-assisted, not independent surveyed truth.",
                f"All urban labels remain included in full-scale metrics. The >={core}m2 complete subset is the primary development metric.",
                "Intended scene labels are not independently verified; five Massachusetts metro areas do not establish global generalization.",
                "No automatic model promotion or test evaluation.",
            ],
        }
    )
    write_json(out / "report.json", report)
    print(
        json.dumps(
            {
                "report": str(out / "report.json"),
                "samples": len(rows),
                "core_area_m2": core,
                "candidates": {
                    n: {
                        "pixel": r["all"]["pixel"]["f1"],
                        "all50": r["all"]["all50"]["f1"],
                        "all75": r["all"]["all75"]["f1"],
                        "core_complete75": r["all"]["urban"]["complete75"][
                            "f1"
                        ],
                        "region_macro_core_complete75": r["macro"][
                            "urban_complete75"
                        ],
                    }
                    for n, r in results.items()
                },
                "development_screens": screens,
                "development_admission": admission,
                "qualification": "validation_only",
            },
            indent=2,
        )
    )


def run(a):
    ds, cov = verify_data(a)
    if a.action in ("predict", "all"):
        if not a.authorized:
            raise ValueError(
                "Review model and imagery permissions before --authorized."
            )
        subprocess.run(
            [
                sys.executable,
                str(
                    ROOT / "tooling/building_extraction/building_multiregion.py"
                ),
                "predict",
                "--dataset",
                str(a.dataset),
                "--study",
                str(a.study),
                "--data",
                str(a.data),
                "--output",
                str(a.results),
                "--authorized",
            ],
            cwd=ROOT,
            check=True,
        )
    if a.action in ("evaluate", "all"):
        evaluate(a, ds, cov)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("predict", "evaluate", "all"))
    p.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "data/building-urban20-development/dataset.json",
    )
    p.add_argument(
        "--study",
        type=Path,
        default=ROOT / "data/building-qualification-20261128-144423",
    )
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument(
        "--results", type=Path, default=ROOT / "data/building-urban20-results"
    )
    p.add_argument("--authorized", action="store_true")
    p.add_argument("--development-admission", action="store_true")
    a = p.parse_args()
    for k in ("dataset", "study", "data", "results"):
        setattr(a, k, getattr(a, k).resolve())
    run(a)
